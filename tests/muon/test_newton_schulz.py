"""The bf16 Newton-Schulz kernels against their specification, bit for bit.

The specification is ``ns_bf16`` of ``tests/common/ns_bf16_spec.py``. Each GPU test
compares the integer view of the outputs, the shapes and the strides. A NaN element
must be NaN in the two outputs. The inputs cover the workload shapes, sizes that are
not multiples of the tiles, square groups, each input dtype, non-finite, overflowing
and subnormal values, the SM budgets, a CUDA graph and the host synchronization.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from functools import partial

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

from mockingbird.kernels import _ns_probe as probe  # noqa: E402
from mockingbird.kernels import newton_schulz as ns  # noqa: E402
from tests.common import ns_bf16_spec  # noqa: E402
from tests.common.muon_checks import assert_same_layout_bits  # noqa: E402

# (rows, cols) of each workload shape group, with its smallest and largest batch.
WORKLOAD = [
    ((1408, 2048), (8, 128)),
    ((2048, 1408), (8, 128)),
    ((2816, 2048), (1, 2)),
    ((10944, 2048), (1, 2)),
    ((192, 2048), (16, 256)),
    ((2048, 192), (16, 256)),
    ((128, 512), (16, 256)),
    ((192, 512), (16, 256)),
]
WORKLOAD_CASES = [
    (rows, cols, batch) for (rows, cols), batches in WORKLOAD for batch in batches
]
# A small set of groups of the two GEMM classes, tall and wide.
SMALL_GROUPS = [(128, 512, 3), (2048, 192, 2), (192, 512, 2), (1408, 2048, 2)]


def _case_id(case: tuple[int, ...]) -> str:
    """Give the test id of a (rows, cols, batch) case."""
    return "x".join(str(value) for value in case)


def momentum_like(
    batch: int, rows: int, cols: int, kind: str = "fp32_bf16vals", seed: int = 0
) -> torch.Tensor:
    """Give a CUDA stack with a power-law column profile, in one input kind.

    The kinds: "fp32_bf16vals" (fp32 values from a bf16 wire, the input of the
    routed step), "fp32", "bf16" and "fp16".
    """
    generator = torch.Generator("cuda").manual_seed(seed)
    profile = torch.arange(1, cols + 1, device="cuda", dtype=torch.float32).pow(-0.5)
    stack = torch.randn(batch, rows, cols, device="cuda", generator=generator)
    stack = stack * profile * 1e-3
    if kind == "fp32_bf16vals":
        return stack.bfloat16().float()
    dtypes = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    return stack.to(dtypes[kind])


def run_spec(G: torch.Tensor, split: bool, num_iters: int = 5) -> torch.Tensor:
    """Give the output of the specification."""
    return ns_bf16_spec.ns_bf16(G, split=split, num_iters=num_iters)


def check(G: torch.Tensor, split: bool | None = None, **kwargs: object) -> torch.Tensor:
    """Assert that ``orthogonalize`` gives the spec bits for G. Give the output."""
    split = max(G.shape[-2:]) > 1024 if split is None else split
    num_iters = int(kwargs.pop("num_iters", 5))
    actual = ns.orthogonalize(G, split_baddbmm=split, num_iters=num_iters, **kwargs)
    assert_same_layout_bits(actual, run_spec(G, split, num_iters))
    return actual


# ── CPU: the input checks ───────────────────────────────────────────────────


def test_ns_coefficients_agree_with_the_spec() -> None:
    """Do a test of the schedule for each num_iters, and of its check."""
    for num_iters in range(5, 9):
        assert ns.ns_coefficients(num_iters) == ns_bf16_spec.schedule(num_iters)
    for bad in (4, 9, 5.0, True):
        with pytest.raises(ValueError, match="num_iters must be an int from 5 to 8"):
            ns.ns_coefficients(bad)
        with pytest.raises(ValueError, match="num_iters must be an int from 5 to 8"):
            ns_bf16_spec.schedule(bad)


def test_the_spec_takes_only_a_cuda_tensor() -> None:
    """Do a test of the input checks of the specification."""
    with pytest.raises(ValueError, match="only a CUDA tensor"):
        ns_bf16_spec.ns_bf16(torch.randn(2, 8, 16))
    with pytest.raises(ValueError, match="torch.Tensor"):
        ns_bf16_spec.ns_bf16([[1.0]])


def test_a_cpu_tensor_gives_a_value_error() -> None:
    """Do a test of the device check: the caller keeps its torch path for the CPU."""
    with pytest.raises(ValueError, match="only a CUDA tensor"):
        ns.orthogonalize(torch.randn(2, 8, 16))


def test_other_variants_give_a_value_error() -> None:
    """Do a test of the variant and math_dtype checks."""
    G = torch.randn(2, 8, 16)
    with pytest.raises(ValueError, match="Use the torch path"):
        ns.orthogonalize(G, variant="other")
    with pytest.raises(ValueError, match="Use the torch path"):
        ns.orthogonalize(G, math_dtype=torch.float16)
    with pytest.raises(ValueError, match="num_iters"):
        ns.orthogonalize(G, num_iters=9)


def test_a_matrix_extent_past_int32_gives_a_value_error() -> None:
    """Do a test of the stride check: a meta tensor needs no memory for the strides."""
    strided = torch.empty_strided((1, 2, 2), (0, 2**31, 1), device="meta")
    with pytest.raises(ValueError, match="contiguous copy"):
        ns._check_extent(strided)
    ns._check_extent(torch.empty_strided((1, 2, 2), (0, 2**30, 1), device="meta"))


def test_bad_group_specs_give_a_value_error() -> None:
    """Do a test of the spec, dtype, gemm and device checks of the grouped plan."""
    spec = ns.NSGroupSpec(8, 16, 2)
    with pytest.raises(ValueError, match="at least one shape group"):
        ns.GroupedNewtonSchulz([])
    with pytest.raises(ValueError, match="batch of 1 or more"):
        ns.GroupedNewtonSchulz([ns.NSGroupSpec(8, 16, 0)])
    with pytest.raises(ValueError, match="2-D group has a batch of 1"):
        ns.GroupedNewtonSchulz([ns.NSGroupSpec(8, 16, 2, two_d=True)])
    with pytest.raises(ValueError, match="at least one row"):
        ns.GroupedNewtonSchulz([ns.NSGroupSpec(0, 16, 2)])
    with pytest.raises(ValueError, match="int32 offsets"):
        ns.GroupedNewtonSchulz([ns.NSGroupSpec(65536, 65536, 1)])
    with pytest.raises(ValueError, match="NSGroupSpec"):
        ns.GroupedNewtonSchulz([(8, 16, 2)])
    with pytest.raises(ValueError, match="g_dtype"):
        ns.GroupedNewtonSchulz([spec], g_dtype=torch.float64)
    with pytest.raises(ValueError, match="out_dtype"):
        ns.GroupedNewtonSchulz([spec], out_dtype=torch.int8)
    with pytest.raises(ValueError, match="gemm must be one of"):
        ns.GroupedNewtonSchulz([spec], gemm="cublas")
    with pytest.raises(ValueError, match="num_iters"):
        ns.GroupedNewtonSchulz([spec], num_iters=4)
    with pytest.raises(ValueError, match="CUDA device"):
        ns.GroupedNewtonSchulz([spec], device="cpu")


# ── GPU: the input checks ───────────────────────────────────────────────────


@pytest.mark.gpu
def test_bad_cuda_inputs_give_a_value_error(device: torch.device) -> None:
    """Do a test of each input rule of ``orthogonalize`` on a CUDA device."""
    with pytest.raises(ValueError, match="2 or 3 dimensions"):
        ns.orthogonalize(torch.randn(2, 2, 8, 16, device=device))
    with pytest.raises(ValueError, match="fp32, bf16 or fp16"):
        ns.orthogonalize(torch.randn(2, 8, 16, device=device, dtype=torch.float64))
    with pytest.raises(ValueError, match="batch of 0"):
        ns.orthogonalize(torch.randn(0, 8, 16, device=device))
    with pytest.raises(ValueError, match="at least one row"):
        ns.orthogonalize(torch.randn(2, 0, 16, device=device))
    with pytest.raises(ValueError, match="stats must be a dict"):
        ns.orthogonalize(torch.randn(2, 8, 16, device=device), stats=[])
    with pytest.raises(ValueError, match="sm_budget must be at least 1"):
        ns.orthogonalize(torch.randn(2, 8, 16, device=device), sm_budget=0)
    with pytest.raises(ValueError, match="torch.Tensor"):
        ns.orthogonalize([[1.0]])


@pytest.mark.gpu
def test_bad_grouped_inputs_give_a_value_error(device: torch.device) -> None:
    """Do a test of the input checks of a call of the grouped plan."""
    plan = ns.GroupedNewtonSchulz([ns.NSGroupSpec(64, 128, 2)], device=device)
    good = torch.randn(2, 64, 128, device=device)
    with pytest.raises(ValueError, match="1 shape groups, got 2 inputs"):
        plan([good, good])
    with pytest.raises(ValueError, match="does not match"):
        plan([good.bfloat16()])
    with pytest.raises(ValueError, match="does not match"):
        plan([good[:, :32]])
    with pytest.raises(ValueError, match="torch.Tensor"):
        plan([None])


# ── GPU: the bits ───────────────────────────────────────────────────────────


@pytest.mark.gpu
@pytest.mark.parametrize("case", WORKLOAD_CASES, ids=_case_id)
def test_workload_shapes_give_the_spec_bits(case: tuple[int, int, int]) -> None:
    """Do a test of each workload shape group at its smallest and largest batch."""
    rows, cols, batch = case
    check(momentum_like(batch, rows, cols))


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fp32", "bf16", "fp16"])
@pytest.mark.parametrize(
    "case", [(192, 512, 4), (2048, 192, 2), (1408, 2048, 2)], ids=_case_id
)
def test_each_input_dtype_gives_the_spec_bits(
    case: tuple[int, int, int], kind: str
) -> None:
    """Do a test of fp32 (full mantissa), bf16 and fp16 inputs."""
    rows, cols, batch = case
    check(momentum_like(batch, rows, cols, kind, seed=1))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "case",
    [
        (300, 700, 3),
        (700, 300, 2),
        (100, 130, 4),
        (130, 100, 3),
        (511, 129, 2),
        (1, 64, 2),
        (7, 9, 2),
        (520, 1000, 2),
        (515, 1001, 1),
    ],
    ids=_case_id,
)
def test_sizes_that_are_not_multiples_of_the_tile(case: tuple[int, int, int]) -> None:
    """Do a test of partial tiles, a long side of 128 to 511, and tiny matrices.

    7 × 9 has fewer than 128 values, thus the ATen calls give its norm. 515 × 1001
    is too large for the PTR tiles of the TMA rule, but not a multiple of 8.
    """
    rows, cols, batch = case
    check(momentum_like(batch, rows, cols, seed=2))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "case",
    [
        (64, 128, 3),
        (128, 256, 2),
        (64, 64, 4),
        (128, 128, 16),
        (256, 256, 8),
        (512, 512, 4),
        (1024, 1024, 2),
    ],
    ids=_case_id,
)
def test_one_tile_and_square_groups(case: tuple[int, int, int]) -> None:
    """Do a test of matrices of one tile and of square groups (no transpose)."""
    rows, cols, batch = case
    check(momentum_like(batch, rows, cols, seed=3))


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(192, 512), (512, 192), (2048, 1408)], ids=_case_id)
def test_batch_one_and_a_matrix(shape: tuple[int, int]) -> None:
    """Do a test of a stack of one matrix and of a 2-D input (the 2-D cuBLAS calls)."""
    G = momentum_like(1, *shape, seed=4)
    check(G)
    check(G[0])


@pytest.mark.gpu
@pytest.mark.parametrize("num_iters", [5, 6, 8])
def test_each_step_count_gives_the_spec_bits(num_iters: int) -> None:
    """Do a test of 5, 6 and 8 steps (the polish steps after step 5)."""
    for rows, cols, batch in [(192, 512, 4), (1408, 2048, 2)]:
        check(momentum_like(batch, rows, cols, seed=5), num_iters=num_iters)


@pytest.mark.gpu
@pytest.mark.parametrize("split", [False, True])
def test_each_split_flag_gives_the_spec_bits(split: bool) -> None:
    """Do a test of a·X + B X as one baddbmm and as bmm then add_."""
    for rows, cols, batch in [(192, 512, 4), (512, 192, 3), (1408, 2048, 2)]:
        check(momentum_like(batch, rows, cols, seed=6), split=split)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("case", [(192, 512, 6), (2048, 1408, 6)], ids=_case_id)
def test_non_finite_inputs_give_the_spec_bits(
    case: tuple[int, int, int], kind: str
) -> None:
    """Do a test of NaN, inf and -inf in some matrices: the others keep their bits."""
    rows, cols, batch = case
    G = momentum_like(batch, rows, cols, kind, seed=7)
    G[1, 5, 7] = float("nan")
    G[2, 3, 3] = float("inf")
    G[3, 0, 0] = float("-inf")
    G[4, 1, 1] = float("nan")
    G[4, 2, 2] = float("inf")
    out = check(G)
    assert torch.isnan(out[1]).all() and not torch.isnan(out[0]).any()


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fp32", "bf16"])
@pytest.mark.parametrize(
    "case", [(192, 512, 4), (2048, 192, 3), (1408, 2048, 3), (64, 64, 2)], ids=_case_id
)
def test_an_overflowing_matrix_takes_the_fallback(
    case: tuple[int, int, int], kind: str
) -> None:
    """Do a test of a group where one matrix overflows the fp32 sum of squares.

    The values of matrix 1 are near 1e30, thus the squares overflow, the norm is
    inf, and the specification takes its amax fallback. The other matrices keep the
    primary normalization.
    """
    rows, cols, batch = case
    G = momentum_like(batch, rows, cols, "fp32", seed=8)
    G[1] = G[1] / G[1].abs().amax() * 1e30
    G = G.to(torch.bfloat16) if kind == "bf16" else G
    norms = torch.linalg.vector_norm(G, dim=(-2, -1), dtype=torch.float32)
    assert torch.isinf(norms[1]) and torch.isfinite(norms[0])
    out = check(G)
    assert torch.isfinite(out.float()).all()


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fp32", "bf16"])
@pytest.mark.parametrize("case", [(192, 512, 4), (1408, 2048, 2)], ids=_case_id)
def test_subnormal_and_zero_inputs_give_the_spec_bits(
    case: tuple[int, int, int], kind: str
) -> None:
    """Do a test of subnormal inputs, subnormal squares, subnormal X and a zero matrix.

    Matrix 0 has values near 1e-21 (subnormal squares) and subnormal entries.
    Matrix 1 has one value 1 and values near 1e-36, thus X has subnormal values.
    The last matrix is zero: amax is clamped to the smallest normal value.
    """
    rows, cols, batch = case
    G = momentum_like(batch, rows, cols, "fp32", seed=9)
    G[0] = G[0] * 1e-18
    G[0].view(-1)[::97] = 1e-40 if kind == "fp32" else 1e-39
    G[1] = G[1] * 1e-33
    G[1, 0, 0] = 1.0
    G[-1] = 0.0
    G = G.to(torch.bfloat16) if kind == "bf16" else G
    check(G)


@pytest.mark.gpu
def test_strided_inputs_give_the_spec_bits(device: torch.device) -> None:
    """Do a test of views: transposed, sliced, and with an offset that is not aligned.

    A view that is not a contiguous aligned stack takes the ATen norm calls.
    """
    base = momentum_like(4, 192, 1024, seed=10)
    check(base.mT)
    check(base[:, :, ::2])
    check(base[1:3])
    check(base[:, :, 1:513])
    check(base[0, :, 3:515])


@pytest.mark.gpu
@pytest.mark.parametrize("partition", [True, False])
def test_sm_budgets_give_the_same_bits(device: torch.device, partition: bool) -> None:
    """Do a test of the budgets None, 7 and the SM count: the same spec bits."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    for rows, cols, batch in [(192, 512, 16), (2048, 1408, 2)]:
        G = momentum_like(batch, rows, cols, seed=11)
        expected = run_spec(G, max(rows, cols) > 1024)
        for budget in (None, 7, sms):
            actual = ns.orthogonalize(
                G,
                split_baddbmm=max(rows, cols) > 1024,
                sm_budget=budget,
                partition=partition,
            )
            assert_same_layout_bits(actual, expected)


@pytest.mark.gpu
def test_other_tiles_give_the_same_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do a test of different tiles, warps and stages: the k order does not change."""
    monkeypatch.setattr(ns, "_SINGLE_PLANS", OrderedDict())
    monkeypatch.setattr(ns, "_PTR_TILES", (32, 32, 32, 64, 32, 4, 0))
    monkeypatch.setattr(ns, "_TMA_TILES", (128, 64, 128, 128, 64, 4, 2))
    monkeypatch.setattr(ns, "_NUM_WARPS", 4)
    monkeypatch.setattr(ns, "_NUM_STAGES", 2)
    for rows, cols, batch in [(192, 512, 3), (1408, 2048, 2)]:
        check(momentum_like(batch, rows, cols, seed=12))


@pytest.mark.gpu
def test_cublas_mode_gives_the_spec_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do a test of a group if the probe keeps cuBLAS for a·X + B X."""
    monkeypatch.setattr(ns, "_SINGLE_PLANS", OrderedDict())
    monkeypatch.setattr(probe, "probe_mode", lambda *args: probe.EPI_CUBLAS)
    for rows, cols, batch in [(192, 512, 3), (2048, 192, 2), (1408, 2048, 2)]:
        G = momentum_like(batch, rows, cols, seed=13)
        check(G)
        split = max(rows, cols) > 1024
        stats: dict[str, torch.Tensor] = {}
        ns.orthogonalize(G, split_baddbmm=split, stats=stats)
        expected: dict[str, torch.Tensor] = {}
        ns_bf16_spec.ns_bf16(G, split=split, stats=expected)
        assert_same_stats(stats, expected)


@pytest.mark.gpu
def test_probe_tells_the_two_epilogues_apart(device: torch.device) -> None:
    """Do a test of the probe operands: the two forms give different bits."""
    for rows, cols, batch, split in [(192, 512, 2, False), (1408, 2048, 1, True)]:
        x_stack, matrix_b = probe.probe_operands(batch, rows, cols, 3.7735, device, 0)
        outputs = []
        for fma in (True, False):
            out = torch.empty_like(x_stack)
            probe.probe_update(matrix_b, x_stack, out, 3.7735, split, fma)
            outputs.append(out.view(torch.int16))
        assert not torch.equal(outputs[0], outputs[1])
        mode = probe.probe_mode(rows, cols, batch, split, False, 3.7735, device)
        assert mode in (probe.EPI_FMA, probe.EPI_SEPARATE, probe.EPI_CUBLAS)


@pytest.mark.gpu
def test_the_probe_operands_are_the_bits_of_their_formula(device: torch.device) -> None:
    """The in-place operand build gives the bits of 0.05·X and of -a·I + 1e-3·noise,
    with X and noise in the sequence of one generator."""
    batch, rows, cols, coef_a, seed = 2, 192, 512, 3.7735, 5
    x_stack, matrix_b = probe.probe_operands(batch, rows, cols, coef_a, device, seed)
    generator = torch.Generator(device).manual_seed(seed)
    x_values = torch.randn(batch, rows, cols, device=device, generator=generator)
    noise = torch.randn(batch, rows, rows, device=device, generator=generator)
    a_bf16 = float(torch.tensor(coef_a, dtype=torch.bfloat16))
    identity = torch.eye(rows, device=device).expand(batch, rows, rows)
    expected_b = (-a_bf16 * identity + noise * 1e-3).bfloat16()
    assert torch.equal(
        x_stack.view(torch.int16), (x_values * 0.05).bfloat16().view(torch.int16)
    )
    assert torch.equal(matrix_b.view(torch.int16), expected_b.view(torch.int16))


@pytest.mark.gpu
def test_the_probe_holds_one_operand_set_at_a_time(device: torch.device) -> None:
    """The temporary memory of the probe stays below 10·batch·m·n + 6·batch·m² bytes,
    plus the workspace of its cuBLAS call: one operand set, the cuBLAS output and the
    two candidate outputs. The stack of 64 MiB makes the operands larger than the
    cuBLAS workspace."""
    batch, rows, cols = 4, 2048, 4096

    def peak_of(call: Callable[[], object]) -> int:
        """Give the most bytes that ``call`` allocates at one time."""
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        call()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated(device) - before

    x_stack, matrix_b = probe.probe_operands(batch, rows, cols, 3.25, device, 0)
    operands = (matrix_b, x_stack, torch.empty_like(x_stack), 3.25, False, False)
    del x_stack, matrix_b
    workspace = peak_of(partial(probe.cublas_update, *operands))
    del operands
    probe._MODES.pop((rows, cols, batch, False, False, 3.25, device.index), None)
    peak = peak_of(
        partial(probe.probe_mode, rows, cols, batch, False, False, 3.25, device)
    )
    limit = 10 * batch * rows * cols + 6 * batch * rows * rows + workspace
    assert peak <= limit, (peak, limit, workspace)


def assert_same_stats(actual: dict, expected: dict) -> None:
    """Assert that two stats dicts hold the same values (each NaN equal to each NaN)."""
    assert set(actual) == set(expected)
    for name, value in expected.items():
        got = actual[name]
        assert got.dtype == value.dtype and got.shape == value.shape, name
        if value.dtype.is_floating_point and torch.isnan(value):
            assert torch.isnan(got), name
        else:
            assert torch.equal(got, value), (name, got, value)


@pytest.mark.gpu
@pytest.mark.parametrize("special", ["finite", "nan", "overflow"])
def test_stats_give_the_spec_values(special: str) -> None:
    """Do a test of the six stats of the specification, with no host synchronization."""
    for rows, cols, batch in [(192, 512, 4), (2048, 1408, 2)]:
        G = momentum_like(batch, rows, cols, "fp32", seed=14)
        if special == "nan":
            G[1, 2, 3] = float("nan")
        elif special == "overflow":
            G[1] = G[1] / G[1].abs().amax() * 1e30
        split = max(rows, cols) > 1024
        expected: dict[str, torch.Tensor] = {}
        ns_bf16_spec.ns_bf16(G, split=split, stats=expected)
        actual: dict[str, torch.Tensor] = {}
        ns.orthogonalize(G, split_baddbmm=split, stats=actual)
        assert_same_stats(actual, expected)


@pytest.mark.gpu
def test_no_host_sync_after_the_warmup(device: torch.device) -> None:
    """Do a test of the call path under the sync debug mode, after the plan build."""
    shapes = [(4, 192, 512), (2, 2048, 1408)]
    ns.warmup_orthogonalize(shapes, device=device)
    inputs = [momentum_like(*shape, seed=15) for shape in shapes]
    plan = ns.GroupedNewtonSchulz(
        [ns.NSGroupSpec(*shape[1:], shape[0]) for shape in shapes], device=device
    )
    plan.warmup()
    plan(inputs)
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        outputs = [
            ns.orthogonalize(G, split_baddbmm=max(G.shape[-2:]) > 1024) for G in inputs
        ]
        grouped = plan(inputs)
        stats: dict[str, torch.Tensor] = {}
        ns.orthogonalize(inputs[0], stats=stats)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    for G, out, grouped_out in zip(inputs, outputs, grouped, strict=True):
        expected = run_spec(G, max(G.shape[-2:]) > 1024)
        assert_same_layout_bits(out, expected)
        assert_same_layout_bits(grouped_out, expected)


@pytest.mark.gpu
def test_cuda_graph_replay_gives_the_same_bits(device: torch.device) -> None:
    """Do a test of a capture and replays: each replay gives the bits of its input."""
    for rows, cols, batch in [(192, 512, 4), (2048, 1408, 2)]:
        split = max(rows, cols) > 1024
        static_input = momentum_like(batch, rows, cols, seed=16)
        ns.orthogonalize(static_input, split_baddbmm=split)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_output = ns.orthogonalize(static_input, split_baddbmm=split)
        for seed in (17, 18):
            static_input.copy_(momentum_like(batch, rows, cols, seed=seed))
            graph.replay()
            assert_same_layout_bits(static_output, run_spec(static_input, split))


@pytest.mark.gpu
def test_repeat_calls_are_deterministic(device: torch.device) -> None:
    """Do a test of two calls with one input, and of a call with new values."""
    G = momentum_like(8, 192, 512, seed=19)
    first = ns.orthogonalize(G).clone()
    assert_same_layout_bits(ns.orthogonalize(G), first)
    other = momentum_like(8, 192, 512, seed=20)
    check(other)


@pytest.mark.gpu
@pytest.mark.slow
def test_a_stack_of_more_than_2_31_elements(device: torch.device) -> None:
    """Do a test of a stack whose element offsets need 64 bits (bf16, near 20 GB).

    The specification of the full stack needs more memory than the test has. For
    128 × 512 and a batch of 16 or more, the ATen norm order does not depend on the
    batch. Thus the specification of 16 matrices gives the bits of these matrices.
    """
    free, _ = torch.cuda.mem_get_info(device)
    if free < 32 * 2**30:
        pytest.skip("the test needs 32 GB of free device memory")
    batch = 2**31 // (128 * 512) + 3
    generator = torch.Generator("cuda").manual_seed(21)
    G = torch.randn(
        batch, 128, 512, device=device, dtype=torch.bfloat16, generator=generator
    )
    actual = ns.orthogonalize(G)
    assert_same_layout_bits(actual[-16:], run_spec(G[-16:].clone(), False))
    assert_same_layout_bits(actual[:16], run_spec(G[:16].clone(), False))


# ── GPU: the grouped plan ───────────────────────────────────────────────────


def make_inputs(
    groups: list[tuple[int, int, int]], kind: str = "fp32_bf16vals", seed: int = 0
) -> list[torch.Tensor]:
    """Give one input stack for each (rows, cols, batch) group."""
    return [
        momentum_like(batch, rows, cols, kind, seed + index)
        for index, (rows, cols, batch) in enumerate(groups)
    ]


def assert_grouped_bits(
    groups: list[tuple[int, int, int]],
    inputs: list[torch.Tensor],
    outputs: list[torch.Tensor],
    num_iters: int = 5,
) -> None:
    """Assert that each output of a grouped call has the spec bits of its input."""
    for (rows, cols, _), G, out in zip(groups, inputs, outputs, strict=True):
        expected = run_spec(G, max(rows, cols) > 1024, num_iters)
        assert_same_layout_bits(
            out.to(expected.dtype) if out.dtype != expected.dtype else out, expected
        )


def build_plan(
    groups: list[tuple[int, int, int]], **kwargs: object
) -> ns.GroupedNewtonSchulz:
    """Give a grouped plan of (rows, cols, batch) groups."""
    specs = [ns.NSGroupSpec(rows, cols, batch) for rows, cols, batch in groups]
    return ns.GroupedNewtonSchulz(specs, **kwargs)


@pytest.mark.gpu
def test_grouped_plan_of_the_workload_groups(device: torch.device) -> None:
    """Do a test of all workload groups in one plan, two calls with new values."""
    groups = [(rows, cols, min(batches)) for (rows, cols), batches in WORKLOAD]
    plan = build_plan(groups, device=device)
    # The TMA class needs sm_90: three (m, n) slots, else none.
    hopper = torch.cuda.get_device_capability(device) >= (9, 0)
    assert plan._plan.num_slots == (3 if hopper else 0)
    for seed in (0, 100):
        inputs = make_inputs(groups, seed=seed)
        assert_grouped_bits(groups, inputs, plan(inputs))


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fp32", "bf16", "fp16"])
def test_grouped_plan_of_each_input_dtype(kind: str, device: torch.device) -> None:
    """Do a test of the grouped plan with each input dtype."""
    dtypes = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    plan = build_plan(SMALL_GROUPS, g_dtype=dtypes[kind], device=device)
    inputs = make_inputs(SMALL_GROUPS, kind, seed=30)
    assert_grouped_bits(SMALL_GROUPS, inputs, plan(inputs))


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fp32", "fp16"])
def test_grouped_plan_gives_the_muon_step_output(
    kind: str, device: torch.device
) -> None:
    """Do a test of out_dtype: the spec bits in the state dtype, as the step needs.

    ``ns_bf16`` with its preset split rule, then a cast to the dtype of G.
    """
    dtype = {"fp32": torch.float32, "fp16": torch.float16}[kind]
    plan = build_plan(SMALL_GROUPS, g_dtype=dtype, out_dtype=dtype, device=device)
    inputs = make_inputs(SMALL_GROUPS, kind, seed=40)
    for G, out in zip(inputs, plan(inputs), strict=True):
        assert_same_layout_bits(out, ns_bf16_spec.ns_bf16(G).to(G.dtype))


@pytest.mark.gpu
def test_grouped_plan_budgets_and_steps(device: torch.device) -> None:
    """Do a test of the budgets None, 7 and the SM count, and of 6 and 8 steps."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    inputs = make_inputs(SMALL_GROUPS, seed=50)
    for budget in (None, 7, sms):
        plan = build_plan(SMALL_GROUPS, sm_budget=budget, device=device)
        assert_grouped_bits(SMALL_GROUPS, inputs, plan(inputs))
    for num_iters in (6, 8):
        plan = build_plan(SMALL_GROUPS, num_iters=num_iters, device=device)
        assert_grouped_bits(SMALL_GROUPS, inputs, plan(inputs), num_iters)


@pytest.mark.gpu
def test_grouped_plan_with_special_inputs(device: torch.device) -> None:
    """Do a test of a 2-D group, strided inputs, an overflow and a NaN in one call."""
    specs = [
        ns.NSGroupSpec(192, 512, 1, two_d=True),
        ns.NSGroupSpec(2048, 192, 3),
        ns.NSGroupSpec(1408, 2048, 2),
        ns.NSGroupSpec(512, 512, 2),
    ]
    plan = ns.GroupedNewtonSchulz(specs, device=device)
    wide = momentum_like(1, 192, 512, seed=60)[0]
    tall = momentum_like(3, 192, 2048, seed=61).mT
    dense = momentum_like(2, 1408, 2048, seed=62)
    dense[1] = dense[1] / dense[1].abs().amax() * 1e30
    square = momentum_like(2, 512, 512, seed=63)
    square[0, 4, 4] = float("nan")
    inputs = [wide, tall, dense, square]
    outputs = plan(inputs)
    for spec, G, out in zip(specs, inputs, outputs, strict=True):
        expected = run_spec(G, max(spec.rows, spec.cols) > 1024)
        assert_same_layout_bits(out, expected)
    contiguous = [wide, tall.contiguous(), dense, square]
    for spec, G, out in zip(specs, contiguous, plan(contiguous), strict=True):
        assert_same_layout_bits(out, run_spec(G, max(spec.rows, spec.cols) > 1024))


@pytest.mark.gpu
def test_grouped_plan_with_a_cublas_group(
    monkeypatch: pytest.MonkeyPatch, device: torch.device
) -> None:
    """Do a test of a plan where one group keeps cuBLAS for a·X + B X."""
    real_probe = probe.probe_mode

    def keep_cublas(rows: int, cols: int, *args: object) -> int:
        """Keep cuBLAS for the 192 × 2048 groups only."""
        if (rows, cols) == (192, 2048):
            return probe.EPI_CUBLAS
        return real_probe(rows, cols, *args)

    monkeypatch.setattr(probe, "probe_mode", keep_cublas)
    groups = [(128, 512, 2), (2048, 192, 2), (1408, 2048, 2)]
    plan = build_plan(groups, device=device)
    assert plan.modes[1] == "cublas"
    inputs = make_inputs(groups, seed=70)
    assert_grouped_bits(groups, inputs, plan(inputs))


@pytest.mark.gpu
def test_grouped_warmup_and_graph_replay(device: torch.device) -> None:
    """Do a test of warmup() and of a captured call of the grouped plan."""
    plan = build_plan(SMALL_GROUPS, device=device)
    plan.warmup()
    inputs = make_inputs(SMALL_GROUPS, seed=80)
    plan(inputs)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = plan(inputs)
    for index, new_input in enumerate(make_inputs(SMALL_GROUPS, seed=81)):
        inputs[index].copy_(new_input)
    graph.replay()
    assert_grouped_bits(SMALL_GROUPS, inputs, outputs)
