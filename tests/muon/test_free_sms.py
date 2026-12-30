"""The stage kernels leave whole SMs empty for NCCL: a whole-SM probe starts at once.

An NCCL ``SendRecv`` CTA uses 640 threads and 96 registers for each thread: 94 % of
the register file of an SM. The probe CTA of this test is stricter: it has 1024 threads
and 64 registers for each thread, thus all the registers and all the threads that a CTA
can have. Thus it can start only on an SM with no other CTA, and it writes its start
time. The fixture makes sure of the registers.

The probe must have 1024 threads. On an H200 and a plain stream, a CTA of 512 threads
with the same 65,536 registers can start at once, also for a stage where the
1024-thread probe waits (the gather on Triton 3.9, the epilogue on Triton 3.8). Thus
the register count alone does not make a probe that needs an empty SM.

The method. The stage call runs on its stream after a sleep, between two marks of
the device timer. The probe stream waits for an event after the first mark, then
for a short sleep, then it launches 16 probe CTAs. Thus the probe arrives a fixed
time after the stage starts, and the host does not change the result. If 16 SMs are
empty, all the probe CTAs start at once. If not, the last one waits until the stage
kernel retires CTAs.

A short delay alone does not prove free SMs: the probe can also start after the stage
stopped. Thus :class:`ProbeRun` keeps the three times on the device timer, and a free
result needs the last probe start before the end of the stage in each run. The control
proves that the probe can fail: the same probe is late on a plain stream.

- The preset arguments, with no stream from the caller: the plan switches to a
  partition of ``DEFAULT_SM_BUDGET`` SMs.
- The caller on a stream of ``mockingbird.sm_partition``: the plan stays on it.
- The control: ``partition=False`` on a plain stream puts CTAs on each SM, thus the
  probe waits for the stage. For the epilogue, it waits for the first kernel of two.

The GPU must have no other work: a process of a different user changes the result.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

from mockingbird.kernels import (  # noqa: E402
    ApplyPiece,
    ApplyPlan,
    GatherPiece,
    MomentumPack,
    PackPiece,
    ResidentGroup,
    ResidentPlan,
    ScatterPiece,
)
from mockingbird.sm_partition import sm_partition  # noqa: E402
from tests.common.muon_checks import (  # noqa: E402
    NCCL_REGISTERS,
    PROBE_CTAS,
    PROBE_VALUES,
    PROBE_WARPS,
    mark_kernel,
    probe_kernel,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() < (9, 0)
        or torch.cuda.get_device_properties(0).multi_processor_count < 132,
        reason="the test is for an H100 or H200 of 132 SMs",
    ),
]

BUDGET = 116
# The sleeps: before the stage (the host enqueues all the work first), and from the
# start of the stage to the probe launch.
LEAD_CYCLES = 10_000_000
PROBE_CYCLES = 40_000
# A probe delay of less than this part of the stage time is "at once". A longer delay is
# "late". The two results are far from this value in each configuration.
LATE_FRACTION = 0.25


@dataclass(frozen=True)
class ProbeRun:
    """The times of one run on the device timer, in µs from the start of the stage."""

    last_probe_start: float
    stage_end: float

    @property
    def starts_at_once(self) -> bool:
        """Give True if all the probe CTAs start early in the stage."""
        return self.last_probe_start < LATE_FRACTION * self.stage_end

    @property
    def overlaps_the_stage(self) -> bool:
        """Give True if all the probe CTAs start after the start of the stage and
        before its end."""
        return 0.0 < self.last_probe_start < self.stage_end


@pytest.fixture(scope="module")
def probe_out() -> torch.Tensor:
    """Give the output of the probe, and make sure of the registers of a probe CTA."""
    out = torch.zeros(2 * PROBE_CTAS, dtype=torch.int64, device="cuda")
    compiled = probe_kernel.warmup(
        out,
        1,
        CTAS=PROBE_CTAS,
        VALUES=PROBE_VALUES,
        num_warps=PROBE_WARPS,
        grid=(1,),
    )
    compiled._init_handles()
    registers = compiled.n_regs * 32 * PROBE_WARPS
    assert registers >= NCCL_REGISTERS, (
        f"the probe CTA holds {registers} registers, fewer than an NCCL CTA"
    )
    return out


def probe_runs(
    call: Callable[[], None], stream: torch.cuda.Stream, out: torch.Tensor
) -> list[ProbeRun]:
    """Give the times of 3 runs, after 2 runs that the test ignores."""
    marks = torch.zeros(2, dtype=torch.int64, device="cuda")
    side = torch.cuda.Stream()
    runs = []
    for run in range(5):
        torch.cuda.synchronize()
        ready = torch.cuda.Event()
        with torch.cuda.stream(stream):
            torch.cuda._sleep(LEAD_CYCLES)
            mark_kernel[(1,)](marks)
            ready.record()
            call()
            mark_kernel[(1,)](marks[1:])
        with torch.cuda.stream(side):
            side.wait_event(ready)
            torch.cuda._sleep(PROBE_CYCLES)
            probe_kernel[(PROBE_CTAS,)](
                out, 4, CTAS=PROBE_CTAS, VALUES=PROBE_VALUES, num_warps=PROBE_WARPS
            )
        torch.cuda.synchronize()
        if run < 2:
            continue
        start, end = marks.tolist()
        last_probe = max(out[:PROBE_CTAS].tolist())
        runs.append(ProbeRun((last_probe - start) / 1e3, (end - start) / 1e3))
    return runs


# ── the stage calls ─────────────────────────────────────────────────────────


def momentum_call(options: dict[str, object]) -> Callable[[], None]:
    """Give a momentum pack of 4 params of 8192 x 8192 (about 1 ms on an H200)."""
    shape = (8192, 8192)
    pieces = [
        PackPiece(param, 0, shape, (shape[1], 1), param * shape[0] * shape[1])
        for param in range(4)
    ]
    numel = 4 * shape[0] * shape[1]
    plan = MomentumPack([shape] * 4, pieces, numel, device="cuda", **options)
    grads = [torch.randn(shape, device="cuda") for _ in range(4)]
    momenta = [torch.randn(shape, device="cuda") for _ in range(4)]
    out = torch.empty(numel, dtype=torch.bfloat16, device="cuda")
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    return lambda: plan(
        grads, momenta, [0.9] * 4, out, counts, substitute_momentum=False
    )


def resident_call(options: dict[str, object], stage: str) -> Callable[[], None]:
    """Give the gather or the NorMuon epilogue of 16 items of 4096 x 4096."""
    rows, cols, batch = 4096, 4096, 16
    whole = ((0, rows), (0, cols))
    gather = [
        GatherPiece(0, item, whole, "recv", item * rows * cols) for item in range(batch)
    ]
    scatter = [
        ScatterPiece(0, item, whole, "rev_send", item * rows * cols)
        for item in range(batch)
    ]
    plan = ResidentPlan(
        [ResidentGroup(rows, cols, batch)],
        gather,
        scatter,
        device="cuda",
        use_normuon=True,
        **options,
    )
    numel = batch * rows * cols
    if stage == "gather":
        recv = torch.randn(numel, device="cuda").bfloat16()
        stack = torch.empty(plan.stack_numel, device="cuda")
        return lambda: plan.gather(recv, None, stack)
    outputs = [
        torch.randn(batch, rows, cols, device="cuda").mul_(rows**-0.5).bfloat16()
    ]
    states = [torch.rand(rows, 1, device="cuda") * 1e-3 for _ in range(batch)]
    rev_send = torch.empty(numel, dtype=torch.bfloat16, device="cuda")
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    return lambda: plan.epilogue(
        outputs, rev_send, states=states, beta2=0.95, counts=counts
    )


def apply_call(options: dict[str, object]) -> Callable[[], None]:
    """Give an apply of 4 params of 8192 x 8192."""
    shape = (8192, 8192)
    params = [torch.randn(shape, device="cuda") for _ in range(4)]
    numel = shape[0] * shape[1]
    plan = ApplyPlan(
        [ApplyPiece(param, index * numel, 0) for index, param in enumerate(params)],
        **options,
    )
    update = torch.randn(4 * numel, device="cuda").bfloat16()
    counters = torch.zeros(1, dtype=torch.int64, device="cuda")
    return lambda: plan(update, counters, lr=0.0, weight_decay=0.0, cautious=False)


def stage_call(stage: str, **options: object) -> Callable[[], None]:
    """Give the call of one stage kernel (or the two kernels of the epilogue)."""
    if stage == "momentum":
        return momentum_call(options)
    if stage == "apply":
        return apply_call(options)
    return resident_call(options, stage)


_STAGES = ["momentum", "gather", "epilogue", "apply"]


def assert_free_sms(runs: list[ProbeRun], name: str) -> None:
    """Assert that the probe starts at once, during the stage, in each run."""
    for run in runs:
        assert run.overlaps_the_stage, f"{name}: no overlap: {run}"
        assert run.starts_at_once, f"{name}: late probe: {run}"


@pytest.mark.parametrize("stage", _STAGES)
def test_the_preset_arguments_leave_whole_sms_empty(
    stage: str, probe_out: torch.Tensor
) -> None:
    """The preset on a plain stream of the caller: the probe starts during the stage."""
    runs = probe_runs(stage_call(stage), torch.cuda.Stream(), probe_out)
    assert_free_sms(runs, stage)


@pytest.mark.parametrize("stage", _STAGES)
def test_a_caller_on_a_partition_stream_leaves_whole_sms_empty(
    stage: str, probe_out: torch.Tensor
) -> None:
    """The caller on a partition of 116 SMs: the probe starts during the stage."""
    partition = sm_partition(BUDGET)
    call = stage_call(stage, sm_budget=partition.sm_count)
    assert_free_sms(probe_runs(call, partition.stream, probe_out), stage)


@pytest.mark.parametrize("stage", _STAGES)
def test_a_plain_stream_leaves_no_sm_empty(stage: str, probe_out: torch.Tensor) -> None:
    """The control: the CTAs go on each SM, thus the probe is late in each run."""
    call = stage_call(stage, sm_budget=BUDGET, partition=False)
    for run in probe_runs(call, torch.cuda.Stream(), probe_out):
        assert not run.starts_at_once, f"{stage}: the control did not fail: {run}"
