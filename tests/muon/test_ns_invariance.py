"""The batch invariance, the free SMs, the freeze and the graph rules of the NS plans.

- Batch invariance. With ``batch_invariant=True``, the bf16 result of a matrix is the
  result of the specification (``tests/common/ns_bf16_spec.py``) on that matrix as a
  stack of batch 1. Thus a sub-range of a stack and each single matrix give the bits
  of the full stack. The preset mode gives the spec bits of each stack that it gets,
  which depend on the batch. The fp16 plans have no batch dependence in the two
  scalings.
- Free SMs. With the preset arguments, the plans and the single calls launch on a
  partition stream, and leave SMs - sm_budget SMs with no CTA. Probes that need an
  empty SM (:func:`_probe_chains`) then start at once on a second stream. The control:
  with ``partition=False`` the kernels launch on the stream of the caller, and the
  same probes are late. The stream does not change the bits.
- The freeze. After ``warmup(freeze=True)`` or ``freeze_plans()``, a call that needs a
  new compiled variant or a new plan raises ValueError. The plan caches have a size
  limit.
- Plain operations. The NS modules have no inline PTX. Each compiled level has FP
  fusion off and no flush to zero at a rounding point.
- CUDA graphs. A warmed plan with a caller workspace allocates nothing during a
  capture. A call that needs a new input table or a new copy buffer of the plan
  raises ValueError in a capture.
"""

from __future__ import annotations

import re
import statistics
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

from mockingbird import sm_partition as sm_partition_module  # noqa: E402
from mockingbird.kernels import _ns_probe as probe  # noqa: E402
from mockingbird.kernels import newton_schulz as ns  # noqa: E402
from mockingbird.kernels import newton_schulz_fp16 as ns16  # noqa: E402
from mockingbird.sm_partition import sm_partition  # noqa: E402
from tests.common import ns_bf16_spec  # noqa: E402
from tests.common.muon_checks import (  # noqa: E402
    NCCL_REGISTERS,
    PROBE_CTAS,
    PROBE_VALUES,
    PROBE_WARPS,
    assert_same_layout_bits,
    mark_kernel,
    probe_kernel,
)
from tests.muon.test_newton_schulz import momentum_like  # noqa: E402

pytestmark = pytest.mark.gpu


# The workload shape groups of the tests: two classes, wide, tall and short.
SHAPES = [(192, 2048), (128, 512), (1408, 2048), (2048, 1408)]
BATCH = 16
# Sub-ranges of a stack of BATCH matrices, as (first, last + 1).
SUB_RANGES = [(0, 1), (7, 8), (0, 5), (3, 12)]
# The groups of the probe test: each level of the plan runs for 0.1 ms or more.
PROBE_GROUPS = [(1408, 2048, 32), (2048, 1408, 32), (2816, 2048, 2), (192, 2048, 32)]
# One chain has 40 probes, one each 0.7 ms on an idle GPU. A plan has many levels and
# each level end is a free moment, thus one probe at a fixed time can land anywhere.
PROBE_SAMPLES = 40
PROBE_GAP_CYCLES = 1_000_000
# The host enqueues all the work during this sleep, before the calls start.
PROBE_LEAD_CYCLES = 60_000_000
PROBE_CALLS = 3
PROBE_RUNS = 3
PROBE_IGNORED_RUNS = 2
MIN_PROBE_SAMPLES = 10
# A probe that starts more than this time after its mark is late. Measured: at most
# 10 µs on free SMs, and 100 to 550 µs for the late probes of a plain stream.
LATE_DELAY_US = 30.0
# The median gap between probes is late by more than this time if the mark also waits.
# Measured: at most 131 µs on free SMs, and 1250 µs or more with a grid on all the SMs.
LATE_GAP_US = 400.0


def _has_ws() -> bool:
    """Give True if the WS kernels are available (sm_90 and Gluon)."""
    if not torch.cuda.is_available():
        return False
    return ns._ws_module("auto", torch.device("cuda", 0)) is not None


needs_ws = pytest.mark.skipif(not _has_ws(), reason="the WS kernels need sm_90")
needs_132_sms = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).multi_processor_count < 132,
    reason="the probe test is for an H100 or H200 of 132 SMs",
)
GEMMS = ["triton", pytest.param("ws", marks=needs_ws)]


def _stack(rows: int, cols: int, batch: int = BATCH, seed: int = 0) -> torch.Tensor:
    """Give an fp32 stack of momentum-like matrices."""
    return momentum_like(batch, rows, cols, kind="fp32", seed=seed).contiguous()


def _bf16(G: torch.Tensor, **options: object) -> torch.Tensor:
    """Give the output of a one-group bf16 plan as a new tensor."""
    spec = ns.NSGroupSpec(G.shape[1], G.shape[2], G.shape[0])
    plan = ns.GroupedNewtonSchulz([spec], g_dtype=G.dtype, **options)
    return plan([G])[0].clone()


def _fp16(G: torch.Tensor, **options: object) -> torch.Tensor:
    """Give the output of a one-group fp16 plan as a new tensor."""
    spec = ns.NSGroupSpec(G.shape[1], G.shape[2], G.shape[0])
    plan = ns16.GroupedNewtonSchulzFp16([spec], g_dtype=G.dtype, **options)
    return plan([G])[0].clone()


# ── Batch invariance ────────────────────────────────────────────────────────


@pytest.mark.parametrize("gemm", GEMMS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda shape: "x".join(map(str, shape)))
def test_batch_invariant_mode_gives_the_bits_of_each_matrix(
    shape: tuple[int, int], gemm: str
) -> None:
    """Each sub-range and each single matrix give the bits of the full stack, and
    each matrix has the spec bits of a stack of batch 1."""
    rows, cols = shape
    split = max(rows, cols) > 1024
    G = _stack(rows, cols)
    full = _bf16(G, gemm=gemm, batch_invariant=True)
    for first, last in SUB_RANGES:
        part = _bf16(G[first:last].contiguous(), gemm=gemm, batch_invariant=True)
        assert_same_layout_bits(part, full[first:last])
    for index in (0, BATCH - 1):
        single = G[index : index + 1]
        expected = ns_bf16_spec.ns_bf16(single, split=split)
        assert_same_layout_bits(full[index : index + 1], expected)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda shape: "x".join(map(str, shape)))
def test_preset_mode_gives_the_spec_bits_of_each_stack(
    shape: tuple[int, int],
) -> None:
    """The preset mode follows the specification for each stack: its bits are those
    of the spec call on that stack, also for a sub-range."""
    rows, cols = shape
    split = max(rows, cols) > 1024
    G = _stack(rows, cols)
    for first, last in [(0, BATCH), *SUB_RANGES]:
        part = G[first:last].contiguous()
        expected = ns_bf16_spec.ns_bf16(part, split=split)
        assert_same_layout_bits(_bf16(part), expected)


def test_batch_invariant_mode_refuses_a_cublas_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A group whose probe keeps cuBLAS raises ValueError in the invariant mode."""
    monkeypatch.setattr(probe, "probe_mode", lambda *args: probe.EPI_CUBLAS)
    spec = ns.NSGroupSpec(128, 512, 4)
    with pytest.raises(ValueError, match="batch_invariant=False"):
        ns.GroupedNewtonSchulz([spec], batch_invariant=True)


@pytest.mark.parametrize("gemm", GEMMS)
@pytest.mark.parametrize("scaling", ["default", "robust"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda shape: "x".join(map(str, shape)))
def test_fp16_sub_ranges_give_the_bits_of_the_full_stack(
    shape: tuple[int, int], scaling: str, gemm: str
) -> None:
    """The fp16 plans have no batch dependence: each sub-range and each single
    matrix give the bits of the full stack."""
    G = _stack(*shape)
    full = _fp16(G, scaling=scaling, gemm=gemm)
    for first, last in SUB_RANGES:
        part = _fp16(G[first:last].contiguous(), scaling=scaling, gemm=gemm)
        assert_same_layout_bits(part, full[first:last])


# ── Free SMs ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ProbeChain:
    """The probes of one run that start during the calls: device timer, in µs."""

    delays: list[float]
    gaps: list[float]

    def is_free(self, idle_gap: float) -> bool:
        """Give True if no probe waits for an SM, and no mark waits for its launch."""
        late_gap = statistics.median(self.gaps) - idle_gap
        return max(self.delays) < LATE_DELAY_US and late_gap < LATE_GAP_US


def _one_chain(
    call: Callable[[], object], stream: torch.cuda.Stream, side: torch.cuda.Stream
) -> ProbeChain:
    """Run ``call`` on ``stream`` and one chain of probes on ``side``.

    A delay is the time from the mark of a probe to the start of its last CTA. A mark on
    the probe stream can also wait, and then the delay does not show that wait. Thus a
    gap, the time between the last CTA starts of two probes, is also in the result. A
    probe counts only if it starts after the first mark of ``call`` and before the last
    mark. O(PROBE_SAMPLES) launches.
    """
    marks = torch.zeros(2, dtype=torch.int64, device="cuda")
    clocks = torch.zeros(PROBE_SAMPLES, dtype=torch.int64, device="cuda")
    rows = torch.zeros(PROBE_SAMPLES, 2 * PROBE_CTAS, dtype=torch.int64, device="cuda")
    ready = torch.cuda.Event()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(PROBE_LEAD_CYCLES)
        mark_kernel[(1,)](marks)
        ready.record()
        call()
        mark_kernel[(1,)](marks[1:])
    with torch.cuda.stream(side):
        side.wait_event(ready)
        for sample in range(PROBE_SAMPLES):
            torch.cuda._sleep(PROBE_GAP_CYCLES)
            mark_kernel[(1,)](clocks[sample:])
            probe_kernel[(PROBE_CTAS,)](
                rows[sample],
                4,
                CTAS=PROBE_CTAS,
                VALUES=PROBE_VALUES,
                num_warps=PROBE_WARPS,
            )
    torch.cuda.synchronize()
    begin, end = marks.tolist()
    starts = rows[:, :PROBE_CTAS].amax(dim=1).tolist()
    delays, gaps = [], []
    for sample, (clock, start) in enumerate(zip(clocks.tolist(), starts, strict=True)):
        if not begin < clock or not start < end:
            continue
        delays.append((start - clock) / 1e3)
        if sample:
            gaps.append((start - starts[sample - 1]) / 1e3)
    return ProbeChain(delays, gaps)


def _probe_chains(
    call: Callable, inputs: list, stream: torch.cuda.Stream
) -> tuple[list[ProbeChain], float]:
    """Give the chains beside PROBE_CALLS calls, and the median gap on an idle GPU.

    The first runs of each chain load the kernels, and the test ignores them. The probe
    is stricter than an NCCL CTA, and a check here makes sure of its registers. A probe
    with a large shared memory is not sufficient: the fp16 norm levels have no shared
    memory, thus such a probe starts beside them, and an NCCL CTA cannot.
    """
    side = torch.cuda.Stream()
    table = torch.zeros(2 * PROBE_CTAS, dtype=torch.int64, device="cuda")
    compiled = probe_kernel.warmup(
        table,
        4,
        CTAS=PROBE_CTAS,
        VALUES=PROBE_VALUES,
        num_warps=PROBE_WARPS,
        grid=(1,),
    )
    compiled._init_handles()
    assert compiled.n_regs * 32 * PROBE_WARPS >= NCCL_REGISTERS, compiled.n_regs

    def calls() -> None:
        for _ in range(PROBE_CALLS):
            call(inputs)

    for _ in range(PROBE_IGNORED_RUNS):
        _one_chain(calls, stream, side)
    chains = [_one_chain(calls, stream, side) for _ in range(PROBE_RUNS)]
    for chain in chains:
        assert len(chain.delays) >= MIN_PROBE_SAMPLES, chain
    idle = _one_chain(lambda: torch.cuda._sleep(100_000_000), stream, side)
    return chains, statistics.median(idle.gaps)


def _probe_inputs() -> tuple[list, list]:
    """Give the specs and the inputs of the probe test."""
    specs = [ns.NSGroupSpec(rows, cols, batch) for rows, cols, batch in PROBE_GROUPS]
    inputs = [_stack(rows, cols, batch) for rows, cols, batch in PROBE_GROUPS]
    return specs, inputs


def _build(precision: str, specs: list, **options: object) -> object:
    """Give a bf16 or an fp16 plan of ``specs``."""
    if precision == "bf16":
        return ns.GroupedNewtonSchulz(specs, **options)
    return ns16.GroupedNewtonSchulzFp16(specs, **options)


def _probe_call(kind: str, **options: object) -> tuple[Callable, list]:
    """Give a call and its inputs: a plan of the probe groups, or a single call."""
    specs, inputs = _probe_inputs()
    precision, shape = kind.split("-")
    if shape == "plan":
        return _build(precision, specs, **options), inputs
    if shape == "ws":
        return _build(precision, specs, gemm="ws", **options), inputs
    function = ns.orthogonalize if precision == "bf16" else ns16.orthogonalize_fp16
    return (lambda stacks: function(stacks[0], **options)), inputs[:1]


def _launch_streams(plan: object, method: str, inputs: list) -> set[int]:
    """Give the raw streams on which one call of ``plan`` runs one of its methods."""
    level_plan = plan._plan
    original = getattr(level_plan, method)
    seen: set[int] = set()

    def record(*args: object) -> object:
        seen.add(torch.cuda.current_stream().cuda_stream)
        return original(*args)

    setattr(level_plan, method, record)
    try:
        plan(inputs)
    finally:
        delattr(level_plan, method)
    torch.cuda.synchronize()
    return seen


FREE_SM_CALLS = [
    "bf16-plan",
    "fp16-plan",
    pytest.param("bf16-ws", marks=needs_ws),
    pytest.param("fp16-ws", marks=needs_ws),
    "bf16-call",
    "fp16-call",
]


@needs_132_sms
@pytest.mark.parametrize("kind", FREE_SM_CALLS)
def test_the_preset_arguments_leave_free_sms(kind: str) -> None:
    """With the preset arguments and no stream from the caller, a probe that needs an
    empty SM starts at once."""
    call, inputs = _probe_call(kind)
    chains, idle_gap = _probe_chains(call, inputs, torch.cuda.current_stream())
    for chain in chains:
        assert chain.is_free(idle_gap), (idle_gap, chain)


@needs_132_sms
@pytest.mark.parametrize(
    "kind, budget",
    [
        ("bf16-plan", 116),
        ("fp16-plan", 116),
        ("bf16-call", 116),
        ("fp16-call", 116),
        ("bf16-plan", 132),
        ("fp16-plan", 132),
    ],
)
def test_the_plain_stream_does_not_leave_free_sms(kind: str, budget: int) -> None:
    """The control: with ``partition=False`` the same rule finds late probes. A probe
    waits for the CTAs of a level at a budget of 116. At a budget of all the SMs, the
    mark also waits. Thus the result of the test above comes from the partition. The
    fp16 plan and the fp16 single call use the Triton levels. Their preset gives the WS
    levels where these are available, and a WS level has one CTA on each of 116 SMs,
    thus it leaves SMs free also without a partition."""
    options: dict = dict(sm_budget=budget, partition=False)
    if kind.startswith("fp16-"):
        options["gemm"] = "triton"
    call, inputs = _probe_call(kind, **options)
    chains, idle_gap = _probe_chains(call, inputs, torch.cuda.current_stream())
    for chain in chains:
        assert not chain.is_free(idle_gap), (idle_gap, chain)


@needs_132_sms
@pytest.mark.parametrize("partition", [True, False])
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_a_stream_of_sm_partition_leaves_free_sms_and_keeps_the_bits(
    precision: str, partition: bool
) -> None:
    """On a stream of ``sm_partition``, each value of the flag stays on that stream.
    The other SMs stay free, and the outputs have the bits of the plain stream."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    part = sm_partition(sms - 16)
    specs, inputs = _probe_inputs()
    plain = _build(precision, specs, sm_budget=sms, partition=False)
    expected = [output.clone() for output in plain(inputs)]
    torch.cuda.synchronize()
    with torch.cuda.stream(part.stream):
        plan = _build(precision, specs, sm_budget=part.sm_count, partition=partition)
        actual = [output.clone() for output in plan(inputs)]
        streams = _launch_streams(plan, "_run_level", inputs)
    torch.cuda.synchronize()
    assert streams == {part.stream.cuda_stream}
    for got, want in zip(actual, expected, strict=True):
        assert_same_layout_bits(got, want)
    chains, idle_gap = _probe_chains(plan, inputs, part.stream)
    for chain in chains:
        assert chain.is_free(idle_gap), (idle_gap, chain)


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_the_flag_selects_the_stream_and_the_grid_count(precision: str) -> None:
    """``partition=True`` launches on the partition stream with its SM count, and
    ``partition=False`` launches on the stream of the caller with the budget. A plain
    plan makes no partition."""
    specs = [ns.NSGroupSpec(128, 512, 2)]
    inputs = [_stack(128, 512, batch=2)]
    caller = torch.cuda.current_stream()
    part = sm_partition(100)
    plan = _build(precision, specs, sm_budget=100)
    assert plan.sm_budget == part.sm_count
    assert _launch_streams(plan, "_run_level", inputs) == {part.stream.cuda_stream}
    assert torch.cuda.current_stream() == caller
    known = set(sm_partition_module._PARTITIONS)
    plain = _build(precision, specs, sm_budget=101, partition=False)
    assert plain.sm_budget == 101
    assert _launch_streams(plain, "_run_level", inputs) == {caller.cuda_stream}
    assert set(sm_partition_module._PARTITIONS) == known


@pytest.mark.parametrize("partition", [True, False])
def test_the_fallbacks_stay_on_the_partition_only_with_the_flag(
    partition: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ATen norm calls and the copy of a stack run on the partition stream with
    ``partition=True``, and on the stream of the caller with ``partition=False``. The
    cuBLAS calls never run on the green context: on the primary stream of the plan
    from the partition, and on the stream of the caller (a stream of the primary
    context) with ``partition=False``."""
    caller = torch.cuda.current_stream().cuda_stream
    wanted = {sm_partition(116).stream.cuda_stream if partition else caller}
    strided = _stack(128, 512, batch=2).mT.contiguous().mT
    spec = ns.NSGroupSpec(128, 512, 2)
    plan = ns.GroupedNewtonSchulz([spec], g_dtype=strided.dtype, partition=partition)
    assert _launch_streams(plan, "_aten_norms", [strided]) == wanted
    fp16_plan = ns16.GroupedNewtonSchulzFp16(
        [spec], g_dtype=strided.dtype, partition=partition
    )
    assert _launch_streams(fp16_plan, "_copy_inputs", [strided]) == wanted
    monkeypatch.setattr(probe, "probe_mode", lambda *args: probe.EPI_CUBLAS)
    cublas_plan = ns.GroupedNewtonSchulz([spec], partition=partition)
    inputs = [_stack(128, 512, batch=2)]
    streams = _launch_streams(cublas_plan, "_cublas_step", inputs)
    assert streams == ({ns._PRIMARY_STREAMS[0].cuda_stream} if partition else {caller})


def test_the_primary_context_block_stays_on_a_stream_of_the_primary_context() -> None:
    """On a stream of the primary context, the cuBLAS block runs on that stream, thus
    its temporary tensors come from the pool of the caller. On a partition stream, it
    runs on the primary stream of the device."""
    device = torch.device("cuda", torch.cuda.current_device())
    caller = torch.cuda.current_stream(device)
    with ns._on_primary_context(device):
        assert torch.cuda.current_stream(device) == caller
    side = torch.cuda.Stream(device)
    with torch.cuda.stream(side), ns._on_primary_context(device):
        assert torch.cuda.current_stream(device) == side
    part = sm_partition(116)
    with torch.cuda.stream(part.stream), ns._on_primary_context(device):
        block = torch.cuda.current_stream(device)
    assert block == ns._PRIMARY_STREAMS[device.index]
    assert block not in (caller, part.stream)


def test_a_plan_built_on_the_default_stream_probes_in_the_pool_of_the_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The probe of a plan build on the default stream adds no free memory to the
    pool of a different stream."""
    monkeypatch.setattr(probe, "_MODES", OrderedDict())
    caller = torch.cuda.current_stream().cuda_stream

    def free_in_other_pools() -> int:
        """Give the cached bytes that no tensor holds, in the pools of other streams."""
        torch.cuda.synchronize()
        return sum(
            segment["total_size"] - segment["allocated_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["stream"] != caller
        )

    torch.cuda.empty_cache()
    before = free_in_other_pools()
    ns.GroupedNewtonSchulz([ns.NSGroupSpec(512, 1536, 3)])
    assert free_in_other_pools() <= before


@pytest.mark.parametrize("partition", [True, False])
@pytest.mark.parametrize(
    "case", [(300, 700, 3), (515, 1001, 1)], ids=lambda case: "x".join(map(str, case))
)
def test_a_cublas_group_gives_the_spec_bits_on_a_partition_stream(
    case: tuple[int, int, int], partition: bool
) -> None:
    """A shape that is not a multiple of 8 keeps cuBLAS with the two cuBLAS versions.
    A plan that the caller builds and calls on a partition stream gives the bits of the
    specification on the full device: the probe and the cuBLAS calls do not use the
    green context."""
    rows, cols, batch = case
    split = max(rows, cols) > 1024
    G = _stack(rows, cols, batch=batch)
    expected = ns_bf16_spec.ns_bf16(G, split=split)
    spec = ns.NSGroupSpec(rows, cols, batch)
    part = sm_partition(116)
    torch.cuda.synchronize()
    with torch.cuda.stream(part.stream):
        plan = ns.GroupedNewtonSchulz(
            [spec], sm_budget=part.sm_count, partition=partition
        )
        actual = plan([G])[0].clone()
    torch.cuda.synchronize()
    assert plan.modes == {0: "cublas"}
    assert_same_layout_bits(actual, expected)


@pytest.mark.parametrize("caller", ["plain", "partition"])
def test_the_cublas_step_and_the_levels_wait_for_each_other(caller: str) -> None:
    """The handoff between the partition stream and the stream of the primary context.

    Mark kernels write the device timer before and after each level, on the partition
    stream, and before and after each cuBLAS step, on the primary stream. All the marks
    in the sequence of the host must have times that do not decrease: the cuBLAS step
    starts after the level before it, and the next level starts after the step. The
    call does not synchronize the host, and it gives the spec bits.
    """
    G = _stack(300, 700, batch=3)
    expected = ns_bf16_spec.ns_bf16(G, split=False)
    part = sm_partition(116)
    stream = part.stream if caller == "partition" else torch.cuda.current_stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        plan = ns.GroupedNewtonSchulz([ns.NSGroupSpec(300, 700, 3)])
        plan([G])
    torch.cuda.synchronize()
    assert plan.modes == {0: "cublas"}
    level_plan = plan._plan
    marks = torch.zeros(256, dtype=torch.int64, device="cuda")
    record: list[tuple[str, int]] = []

    def mark(kind: str) -> None:
        record.append((kind, torch.cuda.current_stream().cuda_stream))
        mark_kernel[(1,)](marks[len(record) - 1 :])

    def wrap(method: str) -> None:
        original = getattr(level_plan, method)

        def marked(*args: object) -> object:
            mark(f"{method} start")
            result = original(*args)
            mark(f"{method} end")
            return result

        setattr(level_plan, method, marked)

    wrap("_run_level")
    wrap("_cublas_step")
    with torch.cuda.stream(stream):
        mark_kernel[(1,)](marks[255:])
    torch.cuda.synchronize()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with torch.cuda.stream(stream):
            actual = plan([G])[0]
    finally:
        torch.cuda.set_sync_debug_mode("default")
        delattr(level_plan, "_run_level")
        delattr(level_plan, "_cublas_step")
    torch.cuda.synchronize()
    times = marks[: len(record)].tolist()
    primary = ns._PRIMARY_STREAMS[0].cuda_stream
    steps = [kind for kind, _ in record if kind.startswith("_cublas_step")]
    assert len(steps) == 2 * 5, record
    for (kind, raw), _ in zip(record, times, strict=True):
        wanted = primary if kind.startswith("_cublas_step") else part.stream.cuda_stream
        assert raw == wanted, (kind, raw)
    for index in range(1, len(times)):
        assert times[index] >= times[index - 1], (record[index - 1 : index + 1], times)
    assert_same_layout_bits(actual, expected)


@pytest.mark.parametrize(
    "function", [ns.orthogonalize, ns16.orthogonalize_fp16], ids=["bf16", "fp16"]
)
def test_the_output_comes_from_the_stream_of_the_caller(function: Callable) -> None:
    """The allocator block of an output stays with the stream of the caller, thus the
    caller can free it with no new rule."""
    out = function(_stack(128, 512, batch=2))
    address = out.data_ptr()
    segments = [
        segment
        for segment in torch.cuda.memory_snapshot()
        if segment["address"] <= address < segment["address"] + segment["total_size"]
    ]
    assert len(segments) == 1
    assert segments[0]["stream"] == torch.cuda.current_stream().cuda_stream


@pytest.mark.parametrize(
    "kind",
    [
        "bf16-triton",
        pytest.param("bf16-ws", marks=needs_ws),
        "fp16-default",
        "fp16-robust",
        pytest.param("fp16-ws", marks=needs_ws),
    ],
)
def test_the_partition_does_not_change_the_bits(kind: str) -> None:
    """The preset, the partition stream and the plain stream give the same bits at
    each budget."""
    G = _stack(1408, 2048, batch=4)
    precision, option = kind.split("-")
    if precision == "bf16":
        run, options = _bf16, dict(gemm=option)
    elif option == "ws":
        run, options = _fp16, dict(gemm="ws")
    else:
        run, options = _fp16, dict(scaling=option)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    expected = run(G, sm_budget=sms, partition=False, **options)
    assert_same_layout_bits(run(G, **options), expected)
    for budget in (7, 100, 116):
        for partition in (True, False):
            actual = run(G, sm_budget=budget, partition=partition, **options)
            assert_same_layout_bits(actual, expected)


# ── The freeze and the cache limits ─────────────────────────────────────────


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_a_frozen_plan_refuses_a_new_variant(precision: str) -> None:
    """After warmup(freeze=True), an unaligned input needs a new variant: it raises."""
    spec = ns.NSGroupSpec(128, 512, 2)
    if precision == "bf16":
        plan = ns.GroupedNewtonSchulz([spec])
    else:
        plan = ns16.GroupedNewtonSchulzFp16([spec])
    plan.warmup(freeze=True)
    plan([_stack(128, 512, batch=2)])
    flat = torch.zeros(2 * 128 * 512 + 1, device="cuda")
    unaligned = flat[1:].view(2, 128, 512)
    with pytest.raises(ValueError, match="frozen"):
        plan([unaligned])


@pytest.mark.parametrize("module", [ns, ns16], ids=["bf16", "fp16"])
def test_a_frozen_cache_refuses_a_new_plan(
    module: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After freeze_plans(), a cached shape works and a new shape raises."""
    monkeypatch.setattr(module, "_SINGLE_PLANS", type(module._SINGLE_PLANS)())
    function = ns.orthogonalize if module is ns else ns16.orthogonalize_fp16
    function(_stack(128, 512, batch=2))
    module.freeze_plans()
    try:
        function(_stack(128, 512, batch=2))
        with pytest.raises(ValueError, match="frozen"):
            function(_stack(192, 512, batch=2))
    finally:
        module.freeze_plans(False)
    function(_stack(192, 512, batch=2))


@pytest.mark.parametrize("module", [ns, ns16], ids=["bf16", "fp16"])
def test_the_plan_cache_keeps_the_last_used_plans(
    module: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over MAX_SINGLE_PLANS, the plan that a call used last the longest ago goes."""
    monkeypatch.setattr(module, "_SINGLE_PLANS", type(module._SINGLE_PLANS)())
    monkeypatch.setattr(module, "MAX_SINGLE_PLANS", 2)
    function = ns.orthogonalize if module is ns else ns16.orthogonalize_fp16
    for batch in (1, 2, 1, 3):
        function(_stack(128, 512, batch=batch))
    batches = [key[2] for key in module._SINGLE_PLANS]
    assert batches == [1, 3]


def test_the_probe_cache_keeps_the_last_used_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over MAX_MODES, the probe result that a plan used last the longest ago goes."""
    monkeypatch.setattr(probe, "_MODES", type(probe._MODES)())
    monkeypatch.setattr(probe, "MAX_MODES", 2)
    device = torch.device("cuda", torch.cuda.current_device())
    for batch in (1, 2, 1, 3):
        probe.probe_mode(128, 512, batch, False, False, 3.7735, device)
    assert [key[2] for key in probe._MODES] == [1, 3]


# ── CUDA graphs ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_a_capture_of_a_warmed_plan_allocates_nothing(precision: str) -> None:
    """A warmed plan with a caller workspace allocates no memory in a capture, and
    the replay gives the bits of an eager call."""
    specs = [ns.NSGroupSpec(1408, 2048, 2), ns.NSGroupSpec(128, 512, 4)]
    inputs = [_stack(1408, 2048, batch=2), _stack(128, 512, batch=4)]
    if precision == "bf16":
        plan = ns.GroupedNewtonSchulz(specs, workspace="caller")
    else:
        plan = ns16.GroupedNewtonSchulzFp16(specs, workspace="caller")
    workspace = plan.new_workspace()
    expected = [output.clone() for output in plan(inputs, workspace=workspace)]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    with torch.cuda.graph(graph):
        outputs = plan(inputs, workspace=workspace)
    after = torch.cuda.memory_stats()["allocation.all.allocated"]
    assert after == before, f"{after - before} allocations in the capture"
    for output in outputs:
        output.zero_()
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(outputs, expected, strict=True):
        assert_same_layout_bits(got, want)


@pytest.mark.parametrize("capture", ["graph-stream", "partition-stream"])
@pytest.mark.parametrize("partition", [True, False])
def test_a_capture_of_a_cublas_group_gives_the_eager_bits(
    partition: bool, capture: str
) -> None:
    """The cuBLAS calls of a group that keeps cuBLAS go onto the stream of the primary
    context, also in a capture. A capture on a partition stream thus branches to a
    stream of a different context, and joins it again. The replay on the capture
    stream gives the bits of the eager call and of the specification."""
    G = _stack(300, 700, batch=3)
    expected = ns_bf16_spec.ns_bf16(G, split=False)
    stream = sm_partition(116).stream if capture == "partition-stream" else None
    plan = ns.GroupedNewtonSchulz(
        [ns.NSGroupSpec(300, 700, 3)], workspace="caller", partition=partition
    )
    assert plan.modes == {0: "cublas"}
    workspace = plan.new_workspace()
    eager = plan([G], workspace=workspace)[0].clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = plan([G], workspace=workspace)
    outputs[0].zero_()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream or torch.cuda.current_stream()):
        graph.replay()
    torch.cuda.synchronize()
    assert_same_layout_bits(outputs[0], eager)
    assert_same_layout_bits(outputs[0], expected)


def test_the_paths_that_allocate_raise_in_a_capture() -> None:
    """A new input table and a new fp16 copy buffer raise in a capture.

    The input table holds the offset of each input from the first input, thus a
    second group at a new distance needs a new table.
    """
    G = _stack(128, 512, batch=2)
    ns.orthogonalize(G)
    spec = ns.NSGroupSpec(128, 512, 2)
    plan = ns.GroupedNewtonSchulz([spec, spec])
    second = G.clone()
    plan([G, second])
    plan16 = ns16.GroupedNewtonSchulzFp16([spec])
    plan16([G])
    other = torch.empty(4 * 128 * 512, device="cuda")[-2 * 128 * 512 :]
    other = other.view(2, 128, 512).copy_(G)
    strided = torch.zeros(2, 512, 128, device="cuda").mT
    torch.cuda.synchronize()
    cases = [
        (lambda: plan([G, other]), "new input table"),
        (lambda: plan16([strided]), "not contiguous"),
    ]
    for function, message in cases:
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(ValueError, match=message):
            with torch.cuda.graph(graph):
                function()
        torch.cuda.synchronize()


# ── Plain operations ────────────────────────────────────────────────────────


def test_the_muon_modules_have_no_inline_ptx() -> None:
    """Each module of ``mockingbird.kernels`` uses plain Triton and Gluon operations.

    Plain operations with FP fusion off round to nearest and keep subnormal values,
    thus no kernel needs PTX for its rounding points. O(modules).
    """
    folder = Path(ns.__file__).parent
    modules = sorted(folder.glob("*.py"))
    assert len(modules) > 10, "the module list of mockingbird.kernels is empty"
    for module in modules:
        assert "inline_asm_elementwise" not in module.read_text(), module.name


def test_the_levels_have_no_fp_fusion_and_no_flush_to_zero() -> None:
    """Each compiled bf16 level has FP fusion off and rounds with no flush to zero.

    The one ``.ftz`` form is ``sqrt.approx.ftz.f32`` of ``tri_index``: an integer tile
    index with a correction after it, thus not a rounding point of the results.
    """
    specs = [
        ns.NSGroupSpec(1408, 2048, 2),
        ns.NSGroupSpec(128, 512, 3),
        ns.NSGroupSpec(2048, 192, 2),
    ]
    plan = ns.GroupedNewtonSchulz(specs)
    plan.warmup()
    phases = set()
    for launches in plan._plan._launches.values():
        for launch in launches:
            if launch.compiled is None:
                continue
            phases.add(launch.phase)
            assert launch.compiled.metadata.enable_fp_fusion is False, launch.level
            ptx = launch.compiled.asm["ptx"]
            forms = set(re.findall(r"[a-z0-9.]*\.ftz[a-z0-9.]*", ptx))
            assert forms <= {"sqrt.approx.ftz.f32"}, (launch.level, forms)
    assert phases == {
        ns.PHASE_NORM,
        ns.PHASE_FALLBACK,
        ns.PHASE_PROLOGUE,
        ns.PHASE_GRAM,
        ns.PHASE_POLYNOMIAL,
        ns.PHASE_UPDATE,
    }
