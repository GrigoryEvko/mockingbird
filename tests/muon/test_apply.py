"""The apply kernel of the Muon step against its expected values, bit for bit.

The expected values come from ``apply`` of ``tests/common/routed_step.py``: for each
piece, ``mockingbird.functional.apply_update_``, or the fused cautious formula of a
contiguous target. Each test compares the params on integer views (each NaN position
must agree) and the int64 tripwire counters exactly. The update buffers hold NaN,
+inf and -inf values.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

from mockingbird.kernels import apply as apply_module  # noqa: E402
from mockingbird.kernels._launch import device_sms  # noqa: E402
from mockingbird.kernels.apply import ApplyPiece, ApplyPlan  # noqa: E402
from tests.common.muon_checks import assert_same_bits, int_view  # noqa: E402
from tests.common.routed_step import apply  # noqa: E402

BF16, FP16, FP32 = torch.bfloat16, torch.float16, torch.float32
PARAM_DTYPES = [FP32, BF16]
WIRE_DTYPES = [BF16, FP16, FP32]
LR = 0.02
# The effective weight decay of the optimizer: the weight decay (0.1) times lr.
WEIGHT_DECAY = 0.1 * LR
# (effective weight decay, cautious) of each path. "plain" has cautious=True, thus
# it also does a test of the rule `weight_decay != 0 and cautious`.
PATHS = {
    "plain": (0.0, True),
    "decay": (WEIGHT_DECAY, False),
    "cautious": (WEIGHT_DECAY, True),
}

# The workload shapes: (name, item shape, batch of the test, split of the param).
# A "rows" param stacks the items along the rows, thus each piece is contiguous. A
# "cols" param puts the items side by side, thus each piece is strided.
WORKLOAD = (
    ("experts.w_up", (1408, 2048), 8, "rows"),
    ("experts.w_down", (2048, 1408), 8, "rows"),
    ("shared.w_up", (2816, 2048), 1, "rows"),
    ("dense.w_up", (10944, 2048), 1, "rows"),
    ("attn.q_heads", (192, 2048), 16, "rows"),
    ("attn.o_heads", (2048, 192), 16, "cols"),
    ("attn.kv_heads", (128, 512), 16, "rows"),
    ("attn.kvr_heads", (192, 512), 16, "rows"),
)
SMALL_WORKLOAD = (
    ("attn.o_heads", (2048, 192), 4, "cols"),
    ("attn.kv_heads", (128, 512), 16, "rows"),
    ("attn.kvr_heads", (192, 512), 16, "rows"),
)

Piece = tuple[torch.Tensor, int, int, int]


# ── helpers ─────────────────────────────────────────────────────────────────


def edge_values(numel: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Give fp32 params and updates: random values, then the edge cases of the decay.

    The edge cases: zeros of each sign, subnormal values, large values, and products
    p · u that underflow in fp32, or only in bf16 (|p · u| < 2^-133 rounds to a
    signed zero in bf16, but not in fp32).
    """
    generator = torch.Generator().manual_seed(seed)
    param = torch.randn(numel, generator=generator) * 0.02
    update = torch.randn(numel, generator=generator) * 0.2
    special = [
        (0.0, 0.0),
        (-0.0, 0.0),
        (0.0, -0.0),
        (-0.0, -0.0),
        (1e-30, -1e-12),
        (-1e-30, 1e-12),
        (1e-30, -1e-16),
        (3e-39, 1.0),
        (-3e-39, 1.0),
        (1e30, -1e-5),
        (-1e30, 1e-5),
        (1e-20, -1e-20),
        (2.0, -0.0),
        (-2.0, 0.0),
        (2.0**-70, -(2.0**-66)),
        (-(2.0**-70), 2.0**-66),
        (2.0**-70, -(2.0**-70)),
        (2.0**-130, -0.5),
        (-(2.0**-140), 3.0),
        (1e-40, 1e-40),
        # Updates that fp16 holds, with p · u in (-2^-134, 0)
        (2.0**-120, -(2.0**-20)),
        (-(2.0**-115), 2.0**-24),
    ]
    count = len(special)
    param[:count] = torch.tensor([pair[0] for pair in special])
    update[:count] = torch.tensor([pair[1] for pair in special])
    return param, update


def update_buffer(
    values: torch.Tensor, wire: torch.dtype, seed: int, pad: int = 0
) -> torch.Tensor:
    """Give an update buffer: ``pad`` elements, then ``values`` with non-finite values.

    One element in 500 becomes NaN, +inf or -inf, and the last element is -inf.
    """
    generator = torch.Generator().manual_seed(seed)
    buffer = torch.cat([torch.randn(pad, generator=generator), values]).to(wire)
    count = max(1, buffer.numel() // 500)
    places = torch.randint(0, buffer.numel(), (count,), generator=generator)
    choices = torch.tensor([float("nan"), float("inf"), float("-inf")])
    picks = torch.randint(0, 3, (count,), generator=generator)
    buffer[places] = choices[picks].to(wire)
    buffer[-1] = float("-inf")
    return buffer


def build_params(
    workload: tuple, dtype: torch.dtype, device: torch.device, seed: int
) -> list[torch.Tensor]:
    """Give one param for each family of the workload, with random values."""
    generator = torch.Generator().manual_seed(seed)
    params = []
    for _, (rows, cols), batch, split in workload:
        shape = (batch * rows, cols) if split == "rows" else (rows, batch * cols)
        params.append(
            (torch.randn(shape, generator=generator) * 0.02).to(device, dtype)
        )
    return params


def workload_pieces(workload: tuple, params: list[torch.Tensor]) -> list[Piece]:
    """Give the pieces of the workload: one for each item, packed in the update buffer.

    The counter row of param i is (params - 1 - i), thus the rows differ from the
    param indices.
    """
    pieces: list[Piece] = []
    offset = 0
    for index, ((_, (rows, cols), batch, split), param) in enumerate(
        zip(workload, params, strict=True)
    ):
        for item in range(batch):
            if split == "rows":
                view = param[item * rows : (item + 1) * rows]
            else:
                view = param[:, item * cols : (item + 1) * cols]
            pieces.append((view, offset, len(params) - 1 - index, index))
            offset += view.numel()
    return pieces


def hypers(config: str, num_params: int, lr_scale: float = 1.0) -> list[tuple]:
    """Give (lr, effective weight decay, cautious) of each param index for a config.

    "cautious": all cautious, param 2 with no weight decay. "mixed": cautious for the
    even indices, param 3 with no weight decay. "plain": no weight decay.
    """
    values = []
    for index in range(num_params):
        lr = LR * (1.0 + index / 10.0) * lr_scale
        decay = 0.1 * lr
        if config == "cautious":
            values.append((lr, 0.0 if index == 2 else decay, True))
        elif config == "mixed":
            values.append((lr, 0.0 if index == 3 else decay, index % 2 == 0))
        else:
            values.append((lr, 0.0, False))
    return values


def run_expected(
    pieces: list[Piece], back: torch.Tensor, values: list[tuple], counters: torch.Tensor
) -> None:
    """Run the expected apply on the pieces, with one set of values per param index."""
    apply(pieces, back.clone(), values, counters)


def run_plan(
    plan: ApplyPlan, back: torch.Tensor, values: list[tuple], counters: torch.Tensor
) -> None:
    """Run the plan with host sequences of the values of each param index."""
    plan(
        back,
        counters,
        lr=[value[0] for value in values],
        weight_decay=[value[1] for value in values],
        cautious=[value[2] for value in values],
    )


def make_target(buffer: torch.Tensor, layout: str, cols: int) -> torch.Tensor:
    """Give the target view of a buffer: all of it, or the columns 50 to 50 + cols."""
    return buffer if layout == "contiguous" else buffer[:, 50 : 50 + cols]


def one_piece_buffers(
    param: torch.Tensor,
    rows: int,
    cols: int,
    layout: str,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Give the param buffer of a one-piece test, with ``param`` in the target view."""
    if layout == "contiguous":
        return param.view(rows, cols).to(device, dtype)
    buffer = torch.randn(rows, cols + 99).to(device, dtype)
    buffer[:, 50 : 50 + cols] = param.view(rows, cols).to(device, dtype)
    return buffer


# ── CPU ─────────────────────────────────────────────────────────────────────


def test_a_cpu_target_gives_a_value_error() -> None:
    """Do a test of the device rule: the caller keeps its torch path for the CPU."""
    with pytest.raises(ValueError, match="must be on a CUDA device"):
        ApplyPlan([ApplyPiece(torch.zeros(4, 4), 0, 0)])


def test_an_empty_plan_does_nothing() -> None:
    """Do a test of a plan with no pieces: the call does no check and no launch."""
    plan = ApplyPlan([])
    assert plan.num_tiles == 0 and plan.device is None
    plan(None, None, lr=None, weight_decay=None, cautious=None)
    with pytest.raises(ValueError, match="sm_budget must be at least 1"):
        ApplyPlan([], sm_budget=0)


# ── GPU: one piece ──────────────────────────────────────────────────────────


@pytest.mark.gpu
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("wire", WIRE_DTYPES, ids=str)
@pytest.mark.parametrize("dtype", PARAM_DTYPES, ids=str)
def test_one_piece_gives_the_expected_bits(
    device: torch.device,
    dtype: torch.dtype,
    wire: torch.dtype,
    path: str,
    layout: str,
) -> None:
    """Do a test of each path, param dtype, wire dtype and layout on the edge values.

    The target has 37 x 301 elements (not a multiple of the tile), and the piece
    starts 5 elements into the update buffer (thus the tables are not aligned).
    The columns around a strided target must not change.
    """
    rows, cols = 37, 301
    param, update = edge_values(rows * cols, seed=1)
    weight_decay, cautious = PATHS[path]
    buffer = one_piece_buffers(param, rows, cols, layout, dtype, device)
    back = update_buffer(update, wire, seed=2, pad=5).to(device)
    back_bits = int_view(back).clone()
    expected, actual = buffer.clone(), buffer.clone()
    expected_counts = torch.zeros(3, dtype=torch.int64, device=device)
    actual_counts = torch.zeros_like(expected_counts)

    values = [(LR, weight_decay, cautious)]
    run_expected(
        [(make_target(expected, layout, cols), 5, 1, 0)], back, values, expected_counts
    )
    plan = ApplyPlan([ApplyPiece(make_target(actual, layout, cols), 5, 1)])
    plan(back, actual_counts, lr=LR, weight_decay=weight_decay, cautious=cautious)

    assert_same_bits(actual, expected, "param")
    assert torch.equal(actual_counts, expected_counts)
    assert int(expected_counts[1]) > 0
    assert torch.equal(int_view(back), back_bits), "the kernel changed the update"


@pytest.mark.gpu
def test_the_two_cautious_paths_differ_only_for_bf16_params(
    device: torch.device,
) -> None:
    """Do a test of the reason for the layout column: two results for bf16 params.

    The expected values are one result for a contiguous target and for a strided
    target of fp32, but two results for bf16. The kernel gives each of the four.
    """
    rows, cols = 64, 160
    param, update = edge_values(rows * cols, seed=3)
    back = update_buffer(update, BF16, seed=4).to(device)
    values = [(LR, WEIGHT_DECAY, True)]
    for dtype, agree in ((FP32, True), (BF16, False)):
        results = []
        for layout in ("contiguous", "strided"):
            buffer = one_piece_buffers(param, rows, cols, layout, dtype, device)
            expected, actual = buffer.clone(), buffer.clone()
            counts = torch.zeros(1, dtype=torch.int64, device=device)
            run_expected(
                [(make_target(expected, layout, cols), 0, 0, 0)], back, values, counts
            )
            plan = ApplyPlan([ApplyPiece(make_target(actual, layout, cols), 0, 0)])
            run_plan(plan, back, values, torch.zeros_like(counts))
            assert_same_bits(actual, expected, f"{dtype} {layout}")
            results.append(make_target(expected, layout, cols).contiguous())
        assert torch.equal(int_view(results[0]), int_view(results[1])) == agree


@pytest.mark.gpu
def test_the_fp32_cautious_rounding_does_not_depend_on_the_layout(
    device: torch.device,
) -> None:
    """Do a test of ``cautious_rounding="fp32"``: one result for each layout.

    With the preset, a bf16 param gets two results (the test above). With "fp32", a
    strided target gets the fused formula of a contiguous target, thus the two layouts
    give the expected bits of a contiguous target.
    """
    rows, cols = 64, 160
    param, update = edge_values(rows * cols, seed=3)
    back = update_buffer(update, BF16, seed=4).to(device)
    values = [(LR, WEIGHT_DECAY, True)]
    for dtype in (FP32, BF16):
        buffer = one_piece_buffers(param, rows, cols, "contiguous", dtype, device)
        expected = buffer.clone()
        counts = torch.zeros(1, dtype=torch.int64, device=device)
        run_expected(
            [(make_target(expected, "contiguous", cols), 0, 0, 0)], back, values, counts
        )
        expected = make_target(expected, "contiguous", cols).contiguous()
        for layout in ("contiguous", "strided"):
            actual = one_piece_buffers(param, rows, cols, layout, dtype, device)
            target = make_target(actual, layout, cols)
            plan = ApplyPlan([ApplyPiece(target, 0, 0)], cautious_rounding="fp32")
            run_plan(plan, back, values, torch.zeros_like(counts))
            assert_same_bits(target.contiguous(), expected, f"{dtype} {layout}")


def test_a_bad_cautious_rounding_gives_a_value_error() -> None:
    """An unknown formula name gives a ValueError with the permitted names."""
    target = torch.zeros(4, 4)
    with pytest.raises(ValueError, match="cautious_rounding must be one of"):
        ApplyPlan([ApplyPiece(target, 0, 0)], cautious_rounding="other")


@pytest.mark.gpu
def test_the_sign_product_of_the_torch_path_has_the_dtype_of_torch(
    device: torch.device,
) -> None:
    """Do a test of the dtype of p · u in the strided cautious path of bf16 params.

    For p = ±2^-112 and u = ∓2^-24, p · u = -2^-136: a negative fp32 value, but a
    signed zero in bf16. Thus the decay (wd = 0.5) applies only for a bf16 update.
    With lr = 2^-100, the decay shows in the result. The expected values are two
    results, and the kernel must give each of them.
    """
    rows, cols = 8, 64
    param, update = edge_values(rows * cols, seed=33)
    param[:2] = torch.tensor([2.0**-112, -(2.0**-112)])
    update[:2] = torch.tensor([-(2.0**-24), 2.0**-24])
    values = [(2.0**-100, 0.5, True)]
    results = {}
    for wire in WIRE_DTYPES:
        buffer = one_piece_buffers(param, rows, cols, "strided", BF16, device)
        expected, actual = buffer.clone(), buffer.clone()
        back = update_buffer(update, wire, seed=34).to(device)
        counts = torch.zeros(1, dtype=torch.int64, device=device)
        run_expected(
            [(make_target(expected, "strided", cols), 0, 0, 0)], back, values, counts
        )
        plan = ApplyPlan([ApplyPiece(make_target(actual, "strided", cols), 0, 0)])
        run_plan(plan, back, values, torch.zeros_like(counts))
        assert_same_bits(actual, expected, str(wire))
        results[wire] = int_view(make_target(expected, "strided", cols)[0, :2])
    assert not torch.equal(results[BF16], results[FP32])
    assert torch.equal(results[FP16], results[FP32])


@pytest.mark.gpu
@pytest.mark.parametrize("source", ["host", "device"])
def test_one_minus_the_weight_decay_rounds_one_time(
    device: torch.device, source: str
) -> None:
    """Do a test of the decay path with a weight decay where the rounding order shows.

    fp32(1 - wd) in fp64 and 1 - fp32(wd) in fp32 differ by one unit for this wd.
    ATen gives the first, thus the kernel must give the first.
    """
    weight_decay = 3 * 2.0**-25 - 2.0**-50
    rows, cols = 32, 128
    param, update = edge_values(rows * cols, seed=31)
    buffer = param.view(rows, cols).to(device)
    back = update_buffer(update, FP32, seed=32).to(device)
    expected, actual = buffer.clone(), buffer.clone()
    counts = torch.zeros(1, dtype=torch.int64, device=device)
    run_expected([(expected, 0, 0, 0)], back, [(LR, weight_decay, False)], counts)
    if source == "device":
        weight_decay = torch.tensor(weight_decay, dtype=torch.float64, device=device)
    plan = ApplyPlan([ApplyPiece(actual, 0, 0)])
    plan(
        back, torch.zeros_like(counts), lr=LR, weight_decay=weight_decay, cautious=False
    )
    assert_same_bits(actual, expected, "param")


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", PARAM_DTYPES, ids=str)
def test_non_finite_params_give_the_expected_bits(
    device: torch.device, dtype: torch.dtype
) -> None:
    """Do a test of NaN and inf params in each path: the expected bits."""
    rows, cols = 16, 128
    param, update = edge_values(rows * cols, seed=5)
    param[40:48] = torch.tensor([float("nan"), float("inf"), float("-inf")] * 3)[:8]
    back = update_buffer(update, BF16, seed=6).to(device)
    for path, (weight_decay, cautious) in PATHS.items():
        for layout in ("contiguous", "strided"):
            buffer = one_piece_buffers(param, rows, cols, layout, dtype, device)
            expected, actual = buffer.clone(), buffer.clone()
            counts = torch.zeros(1, dtype=torch.int64, device=device)
            values = [(LR, weight_decay, cautious)]
            run_expected(
                [(make_target(expected, layout, cols), 0, 0, 0)], back, values, counts
            )
            plan = ApplyPlan([ApplyPiece(make_target(actual, layout, cols), 0, 0)])
            run_plan(plan, back, values, torch.zeros_like(counts))
            assert_same_bits(actual, expected, f"{path} {layout}")


# ── GPU: many pieces ────────────────────────────────────────────────────────


@pytest.mark.gpu
@pytest.mark.parametrize("config", ["cautious", "mixed", "plain"])
@pytest.mark.parametrize("dtype", PARAM_DTYPES, ids=str)
def test_the_workload_gives_the_expected_bits(
    device: torch.device, dtype: torch.dtype, config: str
) -> None:
    """Do a test of all the workload shapes in one plan, for two steps.

    The second step has a different lr (as a schedule gives), thus the plan copies
    new host values to its table. The rows pieces are contiguous, and the cols
    pieces are strided.
    """
    expected_params = build_params(WORKLOAD, dtype, device, seed=7)
    actual_params = [param.clone() for param in expected_params]
    expected_pieces = workload_pieces(WORKLOAD, expected_params)
    actual_pieces = workload_pieces(WORKLOAD, actual_params)
    numel = sum(piece[0].numel() for piece in expected_pieces)
    rows = len(WORKLOAD)
    expected_counts = torch.zeros(rows, dtype=torch.int64, device=device)
    actual_counts = torch.zeros_like(expected_counts)
    plan = ApplyPlan([ApplyPiece(*piece) for piece in actual_pieces])
    assert plan.num_params == rows and plan.update_numel == numel

    for step in range(2):
        generator = torch.Generator().manual_seed(10 + step)
        values = torch.randn(numel, generator=generator) * 0.2
        back = update_buffer(values, BF16, seed=20 + step).to(device)
        step_hypers = hypers(config, rows, lr_scale=1.0 / (1 + step))
        run_expected(expected_pieces, back, step_hypers, expected_counts)
        run_plan(plan, back, step_hypers, actual_counts)

    for name, actual, expected in zip(
        (family[0] for family in WORKLOAD), actual_params, expected_params, strict=True
    ):
        assert_same_bits(actual, expected, name)
    assert torch.equal(actual_counts, expected_counts)
    assert bool((expected_counts > 0).all())


@pytest.mark.gpu
def test_the_sm_budget_does_not_change_the_bits(device: torch.device) -> None:
    """Do a test of the budgets and the two streams against the expected values.

    With a budget of 7 SMs, the grid is smaller than the tile count, thus each
    program does many tiles.
    """
    sms = device_sms(device)
    expected_params = build_params(WORKLOAD, BF16, device, seed=8)
    expected_pieces = workload_pieces(WORKLOAD, expected_params)
    numel = sum(piece[0].numel() for piece in expected_pieces)
    rows = len(WORKLOAD)
    values = torch.randn(numel, generator=torch.Generator().manual_seed(9)) * 0.2
    back = update_buffer(values, BF16, seed=9).to(device)
    step_hypers = hypers("mixed", rows)
    expected_counts = torch.zeros(rows, dtype=torch.int64, device=device)
    run_expected(expected_pieces, back, step_hypers, expected_counts)

    configs = [(None, True), (8, True), (sms, True), (116, False), (7, False)]
    for budget, partition in configs:
        actual_params = build_params(WORKLOAD, BF16, device, seed=8)
        actual_pieces = workload_pieces(WORKLOAD, actual_params)
        plan = ApplyPlan(
            [ApplyPiece(*piece) for piece in actual_pieces],
            sm_budget=budget,
            partition=partition,
        )
        actual_counts = torch.zeros_like(expected_counts)
        run_plan(plan, back, step_hypers, actual_counts)
        if budget == 7:
            grids = list(plan._grids.values())
            assert grids and max(grids) < plan.num_tiles, grids
        name = f"budget {budget}, partition {partition}"
        for index, (actual, expected) in enumerate(
            zip(actual_params, expected_params, strict=True)
        ):
            assert_same_bits(actual, expected, f"{name}, param {index}")
        assert torch.equal(actual_counts, expected_counts), name


@pytest.mark.gpu
def test_aligned_and_unaligned_tables_give_the_same_bits(device: torch.device) -> None:
    """Do a test of the two units of the piece table (16 and 1 element) on one workload.

    An update offset of 3 makes the table unaligned. The bits must not change.
    """
    _, _, aligned_back = _small_case(device)
    results = []
    for shift in (0, 3):
        params = build_params(SMALL_WORKLOAD, FP32, device, seed=11)
        pieces = [
            (view, offset + shift, row, index)
            for view, offset, row, index in workload_pieces(SMALL_WORKLOAD, params)
        ]
        padding = torch.zeros(shift, dtype=BF16, device=device)
        back = torch.cat([padding, aligned_back])
        plan = ApplyPlan([ApplyPiece(*piece) for piece in pieces])
        assert plan._unit == (16 if shift == 0 else 1)
        counts = torch.zeros(len(params), dtype=torch.int64, device=device)
        run_plan(plan, back, hypers("mixed", len(params)), counts)
        results.append((params, counts))
    for actual, expected in zip(results[1][0], results[0][0], strict=True):
        assert_same_bits(actual, expected, "param")
    assert torch.equal(results[1][1], results[0][1])


@pytest.mark.gpu
def test_small_pieces_and_views(device: torch.device) -> None:
    """Do a test of small pieces and unusual views against the expected values.

    The pieces: one of one tile, one of no elements, a 3-D view, a 1-row view with
    a large row stride, and a (rows, 1) view with a row stride of 3.
    """
    tile = apply_module._BLOCK
    generator = torch.Generator().manual_seed(14)

    def buffers() -> tuple[torch.Tensor, ...]:
        """Give the params of the test, with the same values at each call."""
        generator.manual_seed(15)
        return (
            torch.randn(2, tile // 2, generator=generator).to(device, BF16),
            torch.randn(0, 7, generator=generator).to(device, BF16),
            torch.randn(3, 24, 64, generator=generator).to(device, BF16),
            torch.randn(5, 300, generator=generator).to(device, BF16),
            torch.randn(40, 3, generator=generator).to(device, BF16),
        )

    def views(params: tuple[torch.Tensor, ...]) -> list[Piece]:
        """Give the pieces of the test on ``params``."""
        one_tile, empty, cube, wide, tall = params
        return [
            (one_tile, 0, 0, 0),
            (empty, tile, 1, 1),
            (cube[1:], tile, 1, 0),
            (wide[2:3, 10:290], tile + 2 * 24 * 64, 0, 1),
            (tall[:, 1:2], tile + 2 * 24 * 64 + 280, 1, 1),
        ]

    expected_params, actual_params = buffers(), buffers()
    numel = tile + 2 * 24 * 64 + 280 + 40
    back = update_buffer(torch.randn(numel, generator=generator), BF16, seed=16)
    back = back.to(device)
    values = [(LR, WEIGHT_DECAY, True), (LR / 2, WEIGHT_DECAY, True)]
    expected_counts = torch.zeros(2, dtype=torch.int64, device=device)
    actual_counts = torch.zeros_like(expected_counts)
    run_expected(views(expected_params), back, values, expected_counts)
    plan = ApplyPlan([ApplyPiece(*piece) for piece in views(actual_params)])
    run_plan(plan, back, values, actual_counts)
    for index, (actual, expected) in enumerate(
        zip(actual_params, expected_params, strict=True)
    ):
        assert_same_bits(actual, expected, f"param {index}")
    assert torch.equal(actual_counts, expected_counts)


@pytest.mark.gpu
def test_offsets_and_pieces_of_2_31_elements_or_more(device: torch.device) -> None:
    """Do a test of the int64 offsets and element counts of the kernel.

    The first piece has more than 2^31 elements. The second piece starts more than
    2^31 elements after the first, in the params and in the update buffer. The large
    piece is zero, except for 2^20 elements at its start and at its end. The
    expected apply runs on copies of these parts and of the second piece.
    """
    big = 2**31 + 1024
    part = 2**20
    free, _ = torch.cuda.mem_get_info(device)
    if free < 12 * 2**30:
        pytest.skip("the GPU has less than 12 GiB free for the 8.6 GiB buffers")
    storage = torch.zeros(big + 2 * part, dtype=BF16, device=device)
    back = torch.zeros(big + part, dtype=BF16, device=device)
    starts = {"head": 0, "tail": big - part, "second": big + part}
    update_starts = {"head": 0, "tail": big - part, "second": big}
    for seed, (name, start) in enumerate(starts.items()):
        param, update = edge_values(part, seed=30 + seed)
        storage[start : start + part] = param.to(device, BF16)
        update_start = update_starts[name]
        back[update_start : update_start + part] = update_buffer(
            update, BF16, seed=40 + seed
        ).to(device)
    expected = {
        name: storage[start : start + part].clone().view(-1, 1024)
        for name, start in starts.items()
    }
    large = storage[:big].view(-1, 1024)
    second = storage[big + part : big + 2 * part].view(-1, 1024)
    counts = torch.zeros(2, dtype=torch.int64, device=device)
    plan = ApplyPlan([ApplyPiece(large, 0, 0), ApplyPiece(second, big, 1)])
    plan(back, counts, lr=LR, weight_decay=WEIGHT_DECAY, cautious=True)

    expected_counts = torch.zeros(2, dtype=torch.int64, device=device)
    values = [(LR, WEIGHT_DECAY, True)]
    for name in starts:
        update_start = update_starts[name]
        row = 1 if name == "second" else 0
        piece_back = back[update_start : update_start + part]
        run_expected([(expected[name], 0, row, 0)], piece_back, values, expected_counts)
        actual = storage[starts[name] : starts[name] + part].view(-1, 1024)
        assert_same_bits(actual, expected[name], name)
    assert torch.equal(counts, expected_counts)
    middle = storage[2**30 : 2**30 + 4096]
    assert int(int_view(middle).abs().sum()) == 0, "the zero middle changed"


# ── GPU: hyperparameters ────────────────────────────────────────────────────


@pytest.mark.gpu
@pytest.mark.parametrize("scalar_dtype", [FP32, torch.float64], ids=str)
@pytest.mark.parametrize("shape", ["scalar", "per_param"])
def test_device_hyperparameters_give_the_bits_of_host_values(
    device: torch.device, scalar_dtype: torch.dtype, shape: str
) -> None:
    """Do a test of CUDA tensors of lr, the weight decay and the cautious flag.

    The host values are the tensor values as Python floats. The two calls must give
    the same bits, and the expected bits of these values.
    """
    num_params = len(SMALL_WORKLOAD)
    values = hypers("mixed", num_params)
    if shape == "scalar":
        values = [values[0]] * num_params
        lr = torch.tensor(values[0][0], dtype=scalar_dtype, device=device)
        decay = torch.tensor(values[0][1], dtype=scalar_dtype, device=device)
        cautious = torch.tensor(values[0][2], device=device)
    else:
        lr = torch.tensor(
            [value[0] for value in values], dtype=scalar_dtype, device=device
        )
        decay = torch.tensor(
            [value[1] for value in values], dtype=scalar_dtype, device=device
        )
        cautious = torch.tensor([value[2] for value in values], device=device)
    as_host = torch.stack([lr.expand(num_params), decay.expand(num_params)]).double()
    values = [
        (lr_value, decay_value, value[2])
        for (lr_value, decay_value), value in zip(
            as_host.T.tolist(), values, strict=True
        )
    ]

    _, _, back = _small_case(device)
    results = []
    for source in ("device", "host", "expected"):
        params = build_params(SMALL_WORKLOAD, BF16, device, seed=21)
        pieces = workload_pieces(SMALL_WORKLOAD, params)
        counts = torch.zeros(num_params, dtype=torch.int64, device=device)
        if source == "expected":
            run_expected(pieces, back, values, counts)
        else:
            plan = ApplyPlan([ApplyPiece(*piece) for piece in pieces])
            if source == "device":
                plan(back, counts, lr=lr, weight_decay=decay, cautious=cautious)
            else:
                run_plan(plan, back, values, counts)
        results.append((params, counts))
    for params, counts in results[1:]:
        for actual, expected in zip(params, results[0][0], strict=True):
            assert_same_bits(actual, expected, "param")
        assert torch.equal(counts, results[0][1])


@pytest.mark.gpu
def test_a_mix_of_host_and_device_hyperparameters(device: torch.device) -> None:
    """Do a test of lr on the device with the weight decay and the flag on the host.

    Then a call with host values for all three must use the new host lr, not the
    table values of the last call.
    """
    num_params = len(SMALL_WORKLOAD)
    first = hypers("cautious", num_params)
    second = hypers("cautious", num_params, lr_scale=0.5)
    expected_params = build_params(SMALL_WORKLOAD, FP32, device, seed=23)
    actual_params = [param.clone() for param in expected_params]
    expected_pieces = workload_pieces(SMALL_WORKLOAD, expected_params)
    plan = ApplyPlan(
        [ApplyPiece(*piece) for piece in workload_pieces(SMALL_WORKLOAD, actual_params)]
    )
    numel = plan.update_numel
    back = update_buffer(torch.randn(numel) * 0.2, BF16, seed=24).to(device)
    expected_counts = torch.zeros(num_params, dtype=torch.int64, device=device)
    actual_counts = torch.zeros_like(expected_counts)

    lr = torch.tensor([value[0] for value in first], dtype=torch.float64, device=device)
    plan(
        back,
        actual_counts,
        lr=lr,
        weight_decay=[value[1] for value in first],
        cautious=True,
    )
    run_expected(expected_pieces, back, first, expected_counts)
    run_plan(plan, back, second, actual_counts)
    run_expected(expected_pieces, back, second, expected_counts)
    for actual, expected in zip(actual_params, expected_params, strict=True):
        assert_same_bits(actual, expected, "param")
    assert torch.equal(actual_counts, expected_counts)


# ── GPU: graphs, host synchronization, launches ─────────────────────────────


def _small_case(
    device: torch.device, dtype: torch.dtype = BF16
) -> tuple[list[torch.Tensor], list[Piece], torch.Tensor]:
    """Give the params, the pieces and an update buffer of the small workload."""
    params = build_params(SMALL_WORKLOAD, dtype, device, seed=25)
    pieces = workload_pieces(SMALL_WORKLOAD, params)
    numel = sum(piece[0].numel() for piece in pieces)
    generator = torch.Generator().manual_seed(26)
    values = torch.randn(numel, generator=generator) * 0.2
    back = update_buffer(values, BF16, seed=27).to(device)
    return params, pieces, back


@pytest.mark.gpu
def test_graph_replay_gives_the_bits_of_eager_calls(device: torch.device) -> None:
    """Do a test of a CUDA graph with host values: three applications in each mode.

    Eager: three calls. Graph: one call before the capture, then two replays.
    """
    values = hypers("mixed", len(SMALL_WORKLOAD))
    eager_params, eager_pieces, back = _small_case(device)
    graph_params, graph_pieces, _ = _small_case(device)
    eager_counts = torch.zeros(len(SMALL_WORKLOAD), dtype=torch.int64, device=device)
    graph_counts = torch.zeros_like(eager_counts)
    eager = ApplyPlan([ApplyPiece(*piece) for piece in eager_pieces])
    for _ in range(3):
        run_plan(eager, back, values, eager_counts)

    plan = ApplyPlan([ApplyPiece(*piece) for piece in graph_pieces])
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        run_plan(plan, back, values, graph_counts)
    torch.cuda.current_stream(device).wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_plan(plan, back, values, graph_counts)
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize(device)
    for actual, expected in zip(graph_params, eager_params, strict=True):
        assert_same_bits(actual, expected, "param")
    assert torch.equal(graph_counts, eager_counts)


@pytest.mark.gpu
def test_graph_reads_device_hyperparameters_at_each_replay(
    device: torch.device,
) -> None:
    """Do a test of a CUDA graph with a device lr that changes between the replays."""
    num_params = len(SMALL_WORKLOAD)
    expected_params, expected_pieces, back = _small_case(device, FP32)
    actual_params, actual_pieces, _ = _small_case(device, FP32)
    expected_counts = torch.zeros(num_params, dtype=torch.int64, device=device)
    actual_counts = torch.zeros_like(expected_counts)
    lr = torch.full((), LR, dtype=torch.float64, device=device)
    plan = ApplyPlan([ApplyPiece(*piece) for piece in actual_pieces])

    def call() -> None:
        """Run the plan with the device lr and a host weight decay."""
        plan(back, actual_counts, lr=lr, weight_decay=WEIGHT_DECAY, cautious=True)

    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        call()
    torch.cuda.current_stream(device).wait_stream(side)
    run_expected(
        expected_pieces, back, [(LR, WEIGHT_DECAY, True)] * num_params, expected_counts
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for new_lr in (LR / 2, LR / 4):
        lr.fill_(new_lr)
        graph.replay()
        run_expected(
            expected_pieces,
            back,
            [(new_lr, WEIGHT_DECAY, True)] * num_params,
            expected_counts,
        )
    torch.cuda.synchronize(device)
    for actual, expected in zip(actual_params, expected_params, strict=True):
        assert_same_bits(actual, expected, "param")
    assert torch.equal(actual_counts, expected_counts)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
def test_new_host_values_in_a_capture_give_a_value_error(device: torch.device) -> None:
    """Do a test of the capture rule: no copy of new host values in a graph."""
    _, pieces, back = _small_case(device)
    plan = ApplyPlan([ApplyPiece(*piece) for piece in pieces])
    counts = torch.zeros(len(SMALL_WORKLOAD), dtype=torch.int64, device=device)
    plan(back, counts, lr=LR, weight_decay=WEIGHT_DECAY, cautious=True)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(ValueError, match="changed during the capture"):
        with torch.cuda.graph(graph):
            plan(back, counts, lr=LR / 2, weight_decay=WEIGHT_DECAY, cautious=True)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_the_plan_and_its_calls_do_not_sync_the_host(device: torch.device) -> None:
    """Do a test of the plan build and of three calls under the sync debug mode.

    The calls: the first (a compile and a table copy), one with new host values,
    and one with device tensors.
    """
    _, pieces, back = _small_case(device)
    counts = torch.zeros(len(SMALL_WORKLOAD), dtype=torch.int64, device=device)
    lr = torch.tensor(LR, device=device)
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        plan = ApplyPlan([ApplyPiece(*piece) for piece in pieces], sm_budget=7)
        plan(back, counts, lr=LR, weight_decay=WEIGHT_DECAY, cautious=True)
        plan(back, counts, lr=LR / 2, weight_decay=0.0, cautious=False)
        plan(back, counts, lr=lr, weight_decay=lr * 0.1, cautious=True)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.gpu
def test_one_call_is_one_kernel_launch(device: torch.device) -> None:
    """Do a test of the launch count: one kernel and no copy when the values stay."""
    _, pieces, back = _small_case(device)
    counts = torch.zeros(len(SMALL_WORKLOAD), dtype=torch.int64, device=device)
    plan = ApplyPlan([ApplyPiece(*piece) for piece in pieces])
    plan(back, counts, lr=LR, weight_decay=WEIGHT_DECAY, cautious=True)
    torch.cuda.synchronize(device)
    activities = [torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        plan(back, counts, lr=LR, weight_decay=WEIGHT_DECAY, cautious=True)
        torch.cuda.synchronize(device)
    events = [
        event.name
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert len(events) == 1 and "_apply_kernel" in events[0], events


# ── GPU: input checks ───────────────────────────────────────────────────────


def _bad_pieces(device: torch.device) -> list[tuple[str, Callable[[], object]]]:
    """Give (message, pieces) for each piece rule of the plan."""
    base = torch.zeros(8, 16, device=device)
    return [
        ("must be an ApplyPiece", lambda: [base]),
        ("must be an ApplyPiece", lambda: [(base, 0)]),
        ("must be a torch.Tensor", lambda: [(base.tolist(), 0, 0)]),
        ("update_offset must be an int of 0 or more", lambda: [(base, -1, 0)]),
        ("counter_row must be an int of 0 or more", lambda: [(base, 0, True)]),
        ("param_index must be an int of 0 or more", lambda: [(base, 0, 0, 1.5)]),
        ("must have a dtype in", lambda: [(base.half(), 0, 0)]),
        ("must have a dtype in", lambda: [(base.double(), 0, 0)]),
        ("must have 2 or more dimensions", lambda: [(base[0], 0, 0)]),
        ("must have a column stride of 1", lambda: [(base.t(), 0, 0)]),
        (
            "view\\(-1, cols\\) can make 2-D",
            lambda: [(base.view(2, 4, 16)[:, :3], 0, 0)],
        ),
        ("its rows overlap", lambda: [(base[0:1].expand(4, 16), 0, 0)]),
        ("one dtype and one device", lambda: [(base, 0, 0), (base.bfloat16(), 128, 0)]),
    ]


@pytest.mark.gpu
def test_each_piece_rule_gives_a_value_error(device: torch.device) -> None:
    """Do a test of each piece rule of the plan, and of the budget rule."""
    for message, make in _bad_pieces(device):
        with pytest.raises(ValueError, match=message):
            ApplyPlan(make())
    with pytest.raises(ValueError, match="sm_budget must be at least 1"):
        ApplyPlan([(torch.zeros(4, 4, device=device), 0, 0)], sm_budget=0)


@pytest.mark.gpu
def test_the_column_limit_gives_a_value_error(
    device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do a test of the int32 column rule with a smaller limit."""
    monkeypatch.setattr(apply_module, "_MAX_COLS", 8)
    with pytest.raises(ValueError, match="must have 8 columns or less"):
        ApplyPlan([(torch.zeros(4, 16, device=device), 0, 0)])


@pytest.mark.gpu
def test_each_call_rule_gives_a_value_error(device: torch.device) -> None:
    """Do a test of each rule of the update buffer, the counters and the values."""
    target = torch.zeros(4, 32, device=device)
    plan = ApplyPlan([(target, 0, 1, 1)])
    back = torch.zeros(128, dtype=BF16, device=device)
    counts = torch.zeros(2, dtype=torch.int64, device=device)
    good = {"lr": LR, "weight_decay": WEIGHT_DECAY, "cautious": True}
    bad_calls = [
        ("update must be a torch.Tensor", (None, counts), {}),
        ("update must be on", (back.cpu(), counts), {}),
        ("update must have a dtype in", (back.double(), counts), {}),
        ("contiguous 1-D", (back.view(2, 64), counts), {}),
        (
            "contiguous 1-D",
            (torch.zeros(256, dtype=BF16, device=device)[::2], counts),
            {},
        ),
        ("update must have 128 elements or more", (back[:100], counts), {}),
        ("counters must be on", (back, counts.cpu()), {}),
        ("1-D int64", (back, counts.int()), {}),
        ("1-D int64", (back, counts.view(1, 2)), {}),
        ("counters must have 2 elements or more", (back, counts[:1]), {}),
        ("lr must be an int or a float", (back, counts), {"lr": "0.02"}),
        ("lr must be an int or a float", (back, counts), {"lr": True}),
        ("lr must be an int or a float", (back, counts), {"lr": [LR]}),
        ("cautious must be a bool", (back, counts), {"cautious": 1}),
        ("lr must be on", (back, counts), {"lr": torch.tensor(LR)}),
        (
            "lr must have a dtype in",
            (back, counts),
            {"lr": torch.tensor(LR, device=device).half()},
        ),
        (
            "lr must have the shape",
            (back, counts),
            {"lr": torch.full((3,), LR, device=device)},
        ),
        (
            "cautious must have a dtype in",
            (back, counts),
            {"cautious": torch.ones((), device=device)},
        ),
    ]
    for message, args, overrides in bad_calls:
        with pytest.raises(ValueError, match=message):
            plan(*args, **{**good, **overrides})
