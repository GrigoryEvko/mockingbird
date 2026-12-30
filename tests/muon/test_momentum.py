"""The momentum pack against its expected values, bit for bit.

The expected values come from ``tests/common/routed_step.py``: the repair of the
inputs, the momentum and the Nesterov combine of ``mockingbird.functional``, then the
copy of each piece into ``out`` in the wire dtype. A test builds a synthetic routing
table: random cuts of each local tensor into pieces, each piece in a wave or in the
local region, and some regions in no piece. Then it compares the momenta, each region
of ``out`` and the two counters after each step. NaN values compare by their positions
only.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

from mockingbird.kernels._launch import (  # noqa: E402
    ARENA_ALIGN,
    DEFAULT_SM_BUDGET,
    carve,
)
from mockingbird.kernels.momentum import MomentumPack, PackPiece  # noqa: E402
from tests.common.muon_checks import (  # noqa: E402
    FLOATS,
    SENTINEL,
    assert_same_bits,
    cuts,
    record_grids,
)
from tests.common.routed_step import View, box_view, nesterov_, pack  # noqa: E402

_POLICIES = ("inherit", "repair")

# The local shapes of the workload: (rows, cols) and the parameter count of rank 0.
_WORKLOAD = (
    ((1408, 2048), 32),
    ((2048, 1408), 32),
    ((2816, 2048), 2),
    ((10944, 2048), 1),
    ((192, 2048), 32),
    ((2048, 192), 32),
    ((128, 512), 64),
    ((192, 512), 32),
)


# ── layouts ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Flat:
    """A ragged local slab: the flat storage of a (rows, cols) partition."""

    rows: int
    cols: int


class Part(NamedTuple):
    """One piece of the local tensor of one parameter.

    Attributes:
        param: The index of the parameter
        view: The piece as a strided view of the local tensor
    """

    param: int
    view: View

    @property
    def numel(self) -> int:
        """Give the element count of the piece."""
        return self.view.numel


@dataclass
class Layout:
    """The pieces of one synthetic routing table.

    Attributes:
        specs: The spec of each parameter: (rows, cols), (experts, rows, cols) or Flat
        sends: The (piece, offset in the send buffer) pairs of each wave
        send_totals: The element count of the send buffer of each wave
        local: The local pieces, and the offset of each in the local region
        regions: The offset in out of each send buffer, then of the local region
        out_numel: The element count of out
    """

    specs: list
    sends: list[list[tuple[Part, int]]]
    send_totals: list[int]
    local: list[tuple[Part, int]]
    regions: list[int]
    out_numel: int

    @property
    def shapes(self) -> list[tuple[int, ...]]:
        """Give the local shape of each parameter."""
        return [_local_shape(spec) for spec in self.specs]

    @property
    def local_total(self) -> int:
        """Give the element count of the local region."""
        return sum(part.numel for part, _ in self.local)

    def pack_pieces(self, locals_: Sequence[torch.Tensor]) -> list[PackPiece]:
        """Give the pieces of the plan, from views of the local tensors."""
        placed = [
            (part, self.regions[wave] + offset)
            for wave, copies in enumerate(self.sends)
            for part, offset in copies
        ]
        placed += [(part, self.regions[-1] + offset) for part, offset in self.local]
        return [
            PackPiece.from_view(
                part.param,
                locals_[part.param],
                part.view.of(locals_[part.param]),
                out_offset,
            )
            for part, out_offset in placed
        ]


def _local_shape(spec: object) -> tuple[int, ...]:
    """Give the local shape of a parameter spec."""
    if isinstance(spec, Flat):
        return (spec.rows * spec.cols,)
    return tuple(spec)


def _split(
    param: int, spec: object, rng: random.Random, col_multiple: int
) -> list[Part]:
    """Give random pieces that cover the local tensor of one parameter."""
    if isinstance(spec, Flat):
        return [
            Part(param, box_view((spec.rows, spec.cols), (rows, cols)))
            for rows in cuts(spec.rows, rng.randint(1, 3), rng)
            for cols in cuts(spec.cols, rng.randint(1, 2), rng, col_multiple)
        ]
    if len(spec) == 3:
        experts, rows, cols = spec
        col_count = rng.choice((1, 1, 2))
        return [
            Part(param, box_view(spec, ((expert, expert + 1), row_range, col_range)))
            for expert in range(experts)
            for row_range in cuts(rows, rng.randint(1, 2), rng)
            for col_range in cuts(cols, col_count, rng, col_multiple)
        ]
    rows, cols = spec
    col_count = rng.choice((1, 1, 2, 3))
    return [
        Part(param, box_view(spec, (row_range, col_range)))
        for row_range in cuts(rows, rng.randint(1, 4), rng)
        for col_range in cuts(cols, col_count, rng, col_multiple)
    ]


def make_layout(
    specs: Sequence[object],
    seed: int,
    *,
    num_waves: int = 3,
    gap_fraction: float = 0.15,
    local_fraction: float = 0.2,
    col_multiple: int = 1,
) -> Layout:
    """Give a random routing table of the parameters of ``specs``.

    A piece is in no region (a gap) with the probability ``gap_fraction``, in the
    local region with the probability ``local_fraction``, else in a random wave. The
    pieces of a region have a random sequence there.
    """
    rng = random.Random(seed)
    regions: list[list[Part]] = [[] for _ in range(num_waves + 1)]
    for param, spec in enumerate(specs):
        for part in _split(param, spec, rng, col_multiple):
            draw = rng.random()
            if draw < gap_fraction:
                continue
            index = num_waves if draw < gap_fraction + local_fraction else None
            regions[rng.randrange(num_waves) if index is None else index].append(part)
    placed: list[list[tuple[Part, int]]] = []
    for parts in regions:
        rng.shuffle(parts)
        offsets = [0]
        for part in parts:
            offsets.append(offsets[-1] + part.numel)
        placed.append(list(zip(parts, offsets[:-1], strict=True)))
    totals = [sum(part.numel for part, _ in region) for region in placed]
    offsets, out_numel = carve(totals)
    return Layout(
        specs=list(specs),
        sends=placed[:-1],
        send_totals=totals[:-1],
        local=placed[-1],
        regions=offsets,
        out_numel=out_numel,
    )


def workload_specs(batch_divisor: int) -> list[tuple[int, int]]:
    """Give the workload shapes of rank 0, with each batch divided by the divisor."""
    return [
        shape
        for shape, batch in _WORKLOAD
        for _ in range(max(1, batch // batch_divisor))
    ]


# ── tensors ─────────────────────────────────────────────────────────────────


def make_values(
    shapes: Sequence[tuple[int, ...]],
    dtype: torch.dtype,
    seed: int,
    *,
    special: bool,
) -> list[torch.Tensor]:
    """Give random CUDA tensors of ``dtype``, with special values if ``special``.

    The special values are NaN, infinities, large values that overflow an fp16 wire,
    fp32 subnormals and fp16 subnormals.
    """
    generator = torch.Generator().manual_seed(seed)
    tensors = []
    for shape in shapes:
        values = torch.randn(shape, generator=generator) * 1e-2
        flat = values.view(-1)
        if special and flat.numel():
            count = max(1, flat.numel() // 64)
            # Unique positions: for a repeated position, the value that stays is random.
            positions = torch.unique(
                torch.randint(0, flat.numel(), (count,), generator=generator)
            )
            count = positions.numel()
            specials = torch.tensor(
                [
                    float("nan"),
                    float("inf"),
                    float("-inf"),
                    7.0e4,
                    -65519.0,
                    3.0e38,
                    1.0e-40,
                    -3.0e-39,
                    1.0e-6,
                    -0.0,
                ]
            )
            choice = torch.randint(0, specials.numel(), (count,), generator=generator)
            flat[positions] = specials[choice]
        tensors.append(values.to(dtype).cuda())
    return tensors


# ── steps ───────────────────────────────────────────────────────────────────


@dataclass
class Case:
    """One routing table, its plan, and the momenta of the plan and of the expected run.

    Attributes:
        layout: The routing table
        plan: The plan of the layout
        pieces: The pieces of the plan
        momenta: The momenta that the plan updates
        expected_momenta: The momenta that the expected run updates
        wire_dtype: The dtype of out
    """

    layout: Layout
    plan: MomentumPack
    pieces: list[PackPiece]
    momenta: list[torch.Tensor]
    expected_momenta: list[torch.Tensor]
    wire_dtype: torch.dtype


def make_case(
    layout: Layout,
    *,
    grad_dtype: torch.dtype = torch.bfloat16,
    state_dtype: torch.dtype = torch.float32,
    wire_dtype: torch.dtype = torch.bfloat16,
    sm_budget: int | None = None,
    partition: bool = True,
    special: bool = True,
    seed: int = 0,
) -> Case:
    """Give a case: the plan of the layout and the two copies of the momenta."""
    momenta = make_values(layout.shapes, state_dtype, seed, special=special)
    pieces = layout.pack_pieces(momenta)
    plan = MomentumPack(
        layout.shapes,
        pieces,
        layout.out_numel,
        device="cuda",
        grad_dtype=grad_dtype,
        state_dtype=state_dtype,
        wire_dtype=wire_dtype,
        sm_budget=sm_budget,
        partition=partition,
    )
    return Case(
        layout,
        plan,
        pieces,
        momenta,
        [momentum.clone() for momentum in momenta],
        wire_dtype,
    )


def new_out(case: Case) -> torch.Tensor:
    """Give an output buffer of the wire dtype, with the sentinel in each element."""
    return torch.full(
        (case.layout.out_numel,), SENTINEL, dtype=case.wire_dtype, device="cuda"
    )


def expected_step(
    case: Case,
    grads: Sequence[torch.Tensor],
    betas: Sequence[float],
    policy: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the expected momentum stage and pack on the expected momenta.

    Give the expected out (the sentinel outside the pieces) and the counters.
    """
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    nesterov = nesterov_(
        grads,
        case.expected_momenta,
        betas,
        counts,
        substitute_momentum=policy == "repair",
    )
    out = new_out(case)
    pack(nesterov, case.pieces, out)
    return out, counts


def check_step(
    case: Case,
    grads: Sequence[torch.Tensor],
    betas: Sequence[float],
    policy: str,
    what: str,
    out: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one step of the plan and of the expected stage, and compare all the results.

    Give ``out`` of the plan.
    """
    out = new_out(case) if out is None else out
    counts = (
        torch.zeros(2, dtype=torch.int64, device="cuda") if counts is None else counts
    )
    counts_before = counts.clone()
    case.plan(
        grads, case.momenta, betas, out, counts, substitute_momentum=policy == "repair"
    )
    expected, expected_counts = expected_step(case, grads, betas, policy)
    compare_step(case, out, expected, what)
    assert torch.equal(counts - counts_before, expected_counts), (
        f"{what}: counts {counts.tolist()} - {counts_before.tolist()} != "
        f"{expected_counts.tolist()}"
    )
    return out


def compare_step(
    case: Case, out: torch.Tensor, expected: torch.Tensor, what: str
) -> None:
    """Compare the momenta, the send regions, the local region and the gaps of out."""
    layout = case.layout
    for param, (actual, want) in enumerate(
        zip(case.momenta, case.expected_momenta, strict=True)
    ):
        assert_same_bits(actual, want, f"{what}: momentum {param}")
    totals = [*layout.send_totals, layout.local_total]
    names = [f"wave {wave}" for wave in range(len(layout.sends))] + ["local pieces"]
    for name, start, total in zip(names, layout.regions, totals, strict=True):
        region = slice(start, start + total)
        assert_same_bits(out[region], expected[region], f"{what}: {name}")
    assert_same_bits(out, expected, f"{what}: the elements of out in no piece")


# ── checks of the plan ──────────────────────────────────────────────────────


def test_a_device_that_is_not_cuda_gives_a_value_error() -> None:
    """Do a test of the device check of the plan: the caller keeps its CPU path."""
    with pytest.raises(ValueError, match="CUDA device"):
        MomentumPack([(4, 4)], [], 16, device="cpu")


def _bad_layouts() -> dict[str, tuple[list, list[PackPiece], int, dict, str]]:
    """Give the layouts that the plan must reject.

    Each value is (shapes, pieces, out_numel, keywords, the pattern of the message).
    """
    rows = PackPiece(0, 0, (2, 8), (8, 1), 0)
    return {
        "overlap": (
            [(4, 8)],
            [rows, PackPiece(0, 8, (2, 8), (8, 1), 16)],
            64,
            {},
            "overlap",
        ),
        "outside the tensor": (
            [(4, 8)],
            [PackPiece(0, 24, (2, 8), (8, 1), 0)],
            64,
            {},
            "outside",
        ),
        "out overlap": (
            [(4, 8)],
            [rows, PackPiece(0, 16, (2, 8), (8, 1), 8)],
            64,
            {},
            "overlap",
        ),
        "outside out": ([(4, 8)], [rows], 15, {}, "outside out"),
        "param index": (
            [(4, 8)],
            [PackPiece(1, 0, (2, 8), (8, 1), 0)],
            64,
            {},
            "refers to param",
        ),
        "negative offset": (
            [(4, 8)],
            [PackPiece(0, -1, (2, 8), (8, 1), 0)],
            64,
            {},
            "negative",
        ),
        "stride count": (
            [(4, 8)],
            [PackPiece(0, 0, (2, 8), (8,), 0)],
            64,
            {},
            "one stride",
        ),
        "negative stride": (
            [(4, 8)],
            [PackPiece(0, 8, (2, 8), (-8, 1), 0)],
            64,
            {},
            "negative",
        ),
        "rows that overlap": (
            [(4, 8)],
            [PackPiece(0, 0, (4, 8), (2, 1), 0)],
            64,
            {},
            "overlap",
        ),
        "negative size": ([(4, -8)], [], 64, {}, "negative size"),
        "grad dtype": ([(4, 8)], [], 64, {"grad_dtype": torch.float64}, "grad_dtype"),
        "wire dtype": ([(4, 8)], [], 64, {"wire_dtype": torch.int8}, "wire_dtype"),
        "sm budget": ([(4, 8)], [], 64, {"sm_budget": 0}, "sm_budget"),
        "not a piece": ([(4, 8)], [(0, 0, (2, 8), (8, 1), 0)], 64, {}, "PackPiece"),
    }


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(_bad_layouts()))
def test_a_bad_layout_gives_a_value_error(name: str) -> None:
    """Do a test of each layout rule of the plan."""
    shapes, pieces, out_numel, keywords, pattern = _bad_layouts()[name]
    with pytest.raises(ValueError, match=pattern):
        MomentumPack(shapes, pieces, out_numel, device="cuda", **keywords)


@pytest.mark.gpu
def test_from_view_rejects_a_view_of_a_different_tensor() -> None:
    """Do a test of the check of ``PackPiece.from_view``."""
    local = torch.zeros(4, 8, device="cuda")
    other = torch.zeros(4, 8, device="cuda")
    assert PackPiece.from_view(0, local, local[1:3, 2:6], 5) == PackPiece(
        0, 10, (2, 4), (8, 1), 5
    )
    with pytest.raises(ValueError, match="view of local"):
        PackPiece.from_view(0, local, other[1:3], 0)
    with pytest.raises(ValueError, match="view of local"):
        PackPiece.from_view(0, local[2:], local[:1], 0)


def _call_case() -> tuple[MomentumPack, dict]:
    """Give a small plan and the valid arguments of one call."""
    shapes = [(4, 8), (2, 16)]
    pieces = [PackPiece(0, 0, (4, 8), (8, 1), 0), PackPiece(1, 0, (2, 16), (16, 1), 32)]
    plan = MomentumPack(shapes, pieces, 64, device="cuda", grad_dtype=torch.bfloat16)
    arguments = dict(
        grads=[
            torch.zeros(shape, dtype=torch.bfloat16, device="cuda") for shape in shapes
        ],
        momenta=[torch.zeros(shape, device="cuda") for shape in shapes],
        betas=[0.95, 0.9],
        out=torch.zeros(64, dtype=torch.bfloat16, device="cuda"),
        counts=torch.zeros(2, dtype=torch.int64, device="cuda"),
        substitute_momentum=False,
    )
    return plan, arguments


def _bad_calls() -> dict[str, tuple[str, object, str]]:
    """Give the bad arguments of a call.

    Each value is (argument, a function of the valid value, the pattern of the
    message).
    """
    return {
        "grad count": ("grads", lambda grads: grads[:1], "one tensor for each"),
        "momentum count": (
            "momenta",
            lambda momenta: momenta + momenta[:1],
            "one tensor",
        ),
        "grad on the cpu": (
            "grads",
            lambda grads: [grads[0].cpu(), grads[1]],
            "device",
        ),
        "grad dtype": (
            "grads",
            lambda grads: [grad.float() for grad in grads],
            "bfloat16",
        ),
        "momentum shape": (
            "momenta",
            lambda momenta: [momenta[0].reshape(8, 4), momenta[1]],
            "shape",
        ),
        "strided grad": (
            "grads",
            lambda grads: [grads[0].t().contiguous().t(), grads[1]],
            "contiguous",
        ),
        "not a tensor": ("grads", lambda grads: [1.0, grads[1]], "must be a tensor"),
        "out dtype": ("out", lambda out: out.float(), "bfloat16"),
        "out size": ("out", lambda out: out[:63], "64 elements"),
        "strided out": (
            "out",
            lambda out: torch.zeros_like(out.repeat(2))[::2],
            "contiguous",
        ),
        "counts dtype": ("counts", lambda counts: counts.int(), "int64"),
        "counts size": ("counts", lambda counts: counts.repeat(2), "2 elements"),
        "beta count": ("betas", lambda betas: betas[:1], "one muon_beta"),
        "beta value": ("betas", lambda betas: ["high", 0.9], "real number"),
        "policy": ("substitute_momentum", lambda value: "repair", "bool"),
    }


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(_bad_calls()))
def test_a_bad_call_gives_a_value_error(name: str) -> None:
    """Do a test of each input rule of a call, after a valid call."""
    plan, arguments = _call_case()
    plan(**arguments)
    argument, change, pattern = _bad_calls()[name]
    arguments[argument] = change(arguments[argument])
    with pytest.raises(ValueError, match=pattern):
        plan(**arguments)


# ── bits ────────────────────────────────────────────────────────────────────

_MIXED_SPECS = [
    (100, 77),
    (64, 128),
    (3, 8, 40),
    Flat(37, 50),
    (1, 1),
    (33, 129),
]


@pytest.mark.gpu
@pytest.mark.parametrize("policy", _POLICIES)
@pytest.mark.parametrize("wire_dtype", FLOATS)
@pytest.mark.parametrize("state_dtype", FLOATS)
@pytest.mark.parametrize("grad_dtype", FLOATS)
def test_each_dtype_and_policy_gives_the_expected_bits(
    grad_dtype: torch.dtype,
    state_dtype: torch.dtype,
    wire_dtype: torch.dtype,
    policy: str,
) -> None:
    """Do a test of each dtype and each input policy, with special values, two steps.

    The layout has full-width pieces, column pieces, 3-D expert pieces, ragged pieces,
    gaps, three waves and local pieces.
    """
    layout = make_layout(_MIXED_SPECS, seed=7)
    case = make_case(
        layout, grad_dtype=grad_dtype, state_dtype=state_dtype, wire_dtype=wire_dtype
    )
    betas = [0.95, 0.9, 0.5, 0.3, 0.0, 0.99]
    for step in range(2):
        grads = make_values(layout.shapes, grad_dtype, 100 + step, special=True)
        check_step(case, grads, betas, policy, f"step {step}")


@pytest.mark.gpu
@pytest.mark.parametrize("grad_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("wire_dtype", [torch.float32, torch.bfloat16])
def test_the_workload_shapes_give_the_expected_bits(
    grad_dtype: torch.dtype, wire_dtype: torch.dtype
) -> None:
    """Do a test of the workload shapes with finite inputs: the counters stay zero."""
    layout = make_layout(workload_specs(16), seed=3, col_multiple=64)
    case = make_case(
        layout, grad_dtype=grad_dtype, wire_dtype=wire_dtype, special=False
    )
    assert case.plan._scale == 8, "the workload layout must give 128-bit accesses"
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    for step in range(2):
        grads = make_values(layout.shapes, grad_dtype, 200 + step, special=False)
        check_step(
            case, grads, [0.95] * len(grads), "inherit", f"step {step}", counts=counts
        )
    assert counts.tolist() == [0, 0]


@pytest.mark.gpu
def test_the_full_workload_of_rank_0_gives_the_expected_bits() -> None:
    """Do a test of all the parameters of rank 0 (227 params, 251 M elements)."""
    free, _ = torch.cuda.mem_get_info()
    if free < 16 * 2**30:
        pytest.skip("the test needs 16 GiB of free GPU memory")
    layout = make_layout(workload_specs(1), seed=5, col_multiple=64, gap_fraction=0.05)
    case = make_case(layout, special=False)
    grads = make_values(layout.shapes, torch.bfloat16, 300, special=True)
    check_step(case, grads, [0.95] * len(grads), "inherit", "rank 0")


@pytest.mark.gpu
@pytest.mark.parametrize(
    "spec",
    [
        (1, 1),
        (1, 63),
        (15, 65),
        (16, 64),
        (17, 129),
        (33, 129),
        (100, 77),
        (2, 3, 5),
        Flat(7, 9),
    ],
)
def test_sizes_that_are_not_tile_multiples_give_the_expected_bits(
    spec: object,
) -> None:
    """Do a test of one parameter (batch 1) of sizes near the tile of 16 x 64."""
    layout = make_layout([spec], seed=11, num_waves=2)
    case = make_case(layout, grad_dtype=torch.float32)
    for step in range(2):
        grads = make_values(layout.shapes, torch.float32, 400 + step, special=True)
        check_step(case, grads, [0.9], "repair", f"step {step}")


@pytest.mark.gpu
def test_strided_pieces_give_the_expected_bits() -> None:
    """Do a test of pieces with a last stride that is not 1.

    The pieces are a transposed block (a view of ``as_strided``) and a column of one
    element.
    """
    transposed = Part(0, View(0, (8, 2), (1, 8)))
    column = Part(0, box_view((4, 8), ((2, 4), (0, 1))))
    rest = Part(0, box_view((4, 8), ((2, 4), (1, 8))))
    sends = [[(transposed, 0), (column, 16)], [(rest, 0)]]
    totals = [18, 14]
    regions, out_numel = carve([*totals, 0])
    layout = Layout([(4, 8)], sends, totals, [], regions, out_numel)
    case = make_case(layout, grad_dtype=torch.float32)
    for step in range(2):
        grads = make_values(layout.shapes, torch.float32, 450 + step, special=True)
        check_step(case, grads, [0.95], "inherit", f"step {step}")


@pytest.mark.gpu
@pytest.mark.parametrize("gap_fraction", [0.0, 1.0])
def test_all_pieces_or_no_pieces_give_the_expected_bits(gap_fraction: float) -> None:
    """Do a test of a layout with no gap, and of a layout with no piece (no output)."""
    layout = make_layout(_MIXED_SPECS, seed=13, gap_fraction=gap_fraction)
    case = make_case(layout)
    grads = make_values(layout.shapes, torch.bfloat16, 500, special=True)
    check_step(case, grads, [0.95] * len(grads), "repair", f"gaps {gap_fraction}")


@pytest.mark.gpu
def test_a_plan_with_no_elements_launches_nothing() -> None:
    """Do a test of a plan with no parameter and of a parameter with no element."""
    for shapes in ([], [(0, 8)]):
        plan = MomentumPack(shapes, [], 0, device="cuda")
        assert plan.num_tiles == 0
        counts = torch.zeros(2, dtype=torch.int64, device="cuda")
        out = torch.empty(0, dtype=torch.bfloat16, device="cuda")
        momenta = [torch.zeros(shape, device="cuda") for shape in shapes]
        plan(
            momenta,
            momenta,
            [0.9] * len(shapes),
            out,
            counts,
            substitute_momentum=False,
        )
        assert counts.tolist() == [0, 0]


@pytest.mark.gpu
def test_the_counters_add_to_their_values() -> None:
    """Do a test of the counters: the kernel adds to them, and does not set them."""
    layout = make_layout(_MIXED_SPECS, seed=17)
    case = make_case(layout)
    counts = torch.tensor([5, 7], dtype=torch.int64, device="cuda")
    grads = make_values(layout.shapes, torch.bfloat16, 600, special=True)
    check_step(case, grads, [0.95] * len(grads), "inherit", "counts", counts=counts)
    assert counts[0] > 5 and counts[1] > 7


@pytest.mark.gpu
def test_new_betas_reach_the_kernel() -> None:
    """Do a test of new betas in each step, with the same grad tensors."""
    layout = make_layout(_MIXED_SPECS, seed=19)
    case = make_case(layout)
    grads = make_values(layout.shapes, torch.bfloat16, 700, special=True)
    for step, beta in enumerate((0.95, 0.4999, 0.95, 0.0)):
        check_step(case, grads, [beta] * len(grads), "inherit", f"beta {beta}")
        assert case.plan._betas == (beta,) * len(grads), f"step {step}"


# ── the SM budget and the launch ────────────────────────────────────────────


@pytest.mark.gpu
@pytest.mark.parametrize("policy", _POLICIES)
def test_the_sm_budget_does_not_change_the_bits(policy: str) -> None:
    """Do a test of the budgets and the two streams: the same bits, and the grids.

    A budget of all the SMs and a partition give one program for each tile. On a plain
    stream, the budget gives at most its SMs times the CTAs that one SM holds, thus the
    programs loop over the tiles.
    """
    properties = torch.cuda.get_device_properties(0)
    sms = properties.multi_processor_count
    ctas_per_sm = properties.max_threads_per_multi_processor // (32 * 4)
    layout = make_layout(workload_specs(32), seed=23, col_multiple=64)
    outputs = []
    configs = [(None, True), (8, True), (sms, True), (116, False), (7, False)]
    for budget, partition in configs:
        case = make_case(layout, sm_budget=budget, partition=partition)
        name = f"budget {budget}, partition {partition}"
        for step in range(2):
            grads = make_values(layout.shapes, torch.bfloat16, 800 + step, special=True)
            with record_grids() as launches:
                out = check_step(case, grads, [0.95] * len(grads), policy, name)
            grids = launches.get("_momentum_pack_kernel", [])
            assert len(grids) == 1, f"{name}: {len(grids)} launches"
            if case.plan._tile_grid:
                assert grids[0] == case.plan.num_tiles, name
            else:
                limit = (DEFAULT_SM_BUDGET if budget is None else budget) * ctas_per_sm
                assert grids[0] <= limit < case.plan.num_tiles
        outputs.append(out)
    for out in outputs[1:]:
        assert_same_bits(out, outputs[0], "out of two budgets")


@pytest.mark.gpu
@pytest.mark.parametrize("split", ["rows", "columns", "single rows"])
def test_the_values_do_not_depend_on_the_piece_split(split: str) -> None:
    """Do a test of one param in one piece and in several pieces: the same values.

    The momentum, the Nesterov value of each element and the counts do not depend on
    the piece of the element, thus they do not depend on the routing.
    """
    rows, cols = 96, 640
    grad = make_values([(rows, cols)], torch.bfloat16, 41, special=True)[0]
    momentum = make_values([(rows, cols)], torch.float32, 42, special=True)[0]
    whole = [PackPiece(0, 0, (rows, cols), (cols, 1), 0)]
    if split == "rows":
        parts = [
            PackPiece(0, 0, (40, cols), (cols, 1), 0),
            PackPiece(0, 40 * cols, (56, cols), (cols, 1), 40 * cols),
        ]
    elif split == "columns":
        parts = [
            PackPiece(0, 0, (rows, 200), (cols, 1), 0),
            PackPiece(0, 200, (rows, 440), (cols, 1), rows * 200),
        ]
    else:
        parts = [
            PackPiece(0, row * cols, (1, cols), (cols, 1), row * cols)
            for row in range(rows)
        ]
    results = []
    for pieces in (whole, parts):
        plan = MomentumPack(
            [(rows, cols)], pieces, rows * cols, device="cuda", grad_dtype=grad.dtype
        )
        state = momentum.clone()
        out = torch.zeros(rows * cols, dtype=torch.bfloat16, device="cuda")
        counts = torch.zeros(2, dtype=torch.int64, device="cuda")
        plan([grad], [state], [0.95], out, counts, substitute_momentum=False)
        if split == "columns" and pieces is parts:
            left = out[: rows * 200].view(rows, 200)
            right = out[rows * 200 :].view(rows, 440)
            out = torch.cat([left, right], dim=1).reshape(-1)
        results.append((state, out, counts))
    assert_same_bits(results[1][0], results[0][0], f"{split}: momentum")
    assert_same_bits(results[1][1], results[0][1], f"{split}: Nesterov values")
    assert torch.equal(results[1][2], results[0][2]), f"{split}: counts"
    assert int(results[0][2].sum()) > 0, "the values have no non-finite value"


@pytest.mark.gpu
@pytest.mark.parametrize("budget", [None, 7])
def test_a_call_does_not_sync_the_host(budget: int | None) -> None:
    """Do a test of a call under the sync debug mode.

    The first call has the same tensors. The second call has new grads and new
    betas, thus two uploads.
    """
    layout = make_layout(_MIXED_SPECS, seed=29)
    case = make_case(layout, sm_budget=budget)
    grads = make_values(layout.shapes, torch.bfloat16, 900, special=True)
    out = new_out(case)
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    case.plan(
        grads, case.momenta, [0.95] * len(grads), out, counts, substitute_momentum=True
    )
    new_grads = [grad.clone() for grad in grads]
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        case.plan(
            grads,
            case.momenta,
            [0.95] * len(grads),
            out,
            counts,
            substitute_momentum=True,
        )
        case.plan(
            new_grads,
            case.momenta,
            [0.9] * len(grads),
            out,
            counts,
            substitute_momentum=True,
        )
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.gpu
@pytest.mark.parametrize("budget", [None, 7])
def test_a_cuda_graph_replay_gives_the_expected_bits(budget: int | None) -> None:
    """Do a test of a captured call.

    Each replay with new grad values in the same tensors gives the expected bits.
    """
    layout = make_layout(_MIXED_SPECS, seed=31)
    case = make_case(layout, sm_budget=budget)
    betas = [0.95] * len(layout.shapes)
    grads = make_values(layout.shapes, torch.bfloat16, 1000, special=True)
    out = new_out(case)
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    check_step(case, grads, betas, "repair", "before the capture", out, counts)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    # The capture records the launch and does not run it.
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        case.plan(grads, case.momenta, betas, out, counts, substitute_momentum=True)
    torch.cuda.current_stream().wait_stream(stream)
    for replay in range(3):
        new_values = make_values(
            layout.shapes, torch.bfloat16, 1001 + replay, special=True
        )
        for grad, value in zip(grads, new_values, strict=True):
            grad.copy_(value)
        out.fill_(SENTINEL)
        counts.zero_()
        graph.replay()
        expected, expected_counts = expected_step(case, grads, betas, "repair")
        compare_step(case, out, expected, f"replay {replay}")
        assert torch.equal(counts, expected_counts), f"replay {replay}: counts"


@pytest.mark.gpu
def test_new_tensors_during_a_capture_give_a_value_error() -> None:
    """Do a test of the capture rule: new tensors need an upload, thus an error."""
    layout = make_layout(_MIXED_SPECS, seed=37)
    case = make_case(layout)
    grads = make_values(layout.shapes, torch.bfloat16, 1100, special=False)
    out = new_out(case)
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    betas = [0.95] * len(grads)
    case.plan(grads, case.momenta, betas, out, counts, substitute_momentum=False)
    new_grads = [grad.clone() for grad in grads]
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), pytest.raises(ValueError, match="capture"):
        with torch.cuda.graph(graph, stream=stream):
            case.plan(
                new_grads, case.momenta, betas, out, counts, substitute_momentum=False
            )
    torch.cuda.synchronize()


# ── addresses ───────────────────────────────────────────────────────────────


def _views_of_one_buffer(
    buffer: torch.Tensor, values: Sequence[torch.Tensor], start: int
) -> list[torch.Tensor]:
    """Give contiguous views of ``buffer`` with ``values``, the first at ``start``."""
    views, offset = [], start
    for value in values:
        view = buffer[offset : offset + value.numel()].view(value.shape)
        view.copy_(value)
        views.append(view)
        offset += value.numel() + 1
    return views


@pytest.mark.gpu
def test_unaligned_tensors_give_the_expected_bits() -> None:
    """Do a test of grads and momenta that do not start on a 16-byte boundary."""
    layout = make_layout(workload_specs(64), seed=41, col_multiple=64)
    case = make_case(layout)
    total = sum(momentum.numel() + 1 for momentum in case.momenta) + 1
    buffer = torch.empty(total, device="cuda")
    case.momenta = _views_of_one_buffer(buffer, case.momenta, 1)
    grads = make_values(layout.shapes, torch.bfloat16, 1200, special=True)
    grad_buffer = torch.empty(total, dtype=torch.bfloat16, device="cuda")
    grads = _views_of_one_buffer(grad_buffer, grads, 1)
    check_step(case, grads, [0.95] * len(grads), "inherit", "unaligned")
    assert not case.plan._aligned


@pytest.mark.gpu
def test_new_storage_at_the_address_of_a_freed_grad_rebinds_the_plan() -> None:
    """Do a test of the key of the plan: a new storage at an old address is new.

    The test skips if the caching allocator gives the new buffer a different address.
    """
    layout = make_layout(_MIXED_SPECS, seed=43)
    case = make_case(layout)
    betas = [0.95] * len(layout.shapes)
    # A buffer of its own block of the caching allocator, thus a new allocation of the
    # same size takes the block again.
    total = max(sum(math.prod(shape) + 1 for shape in layout.shapes), 1 << 22)
    values = make_values(layout.shapes, torch.bfloat16, 1300, special=True)
    buffer = torch.empty(total, dtype=torch.bfloat16, device="cuda")
    address = buffer.data_ptr()
    check_step(case, _views_of_one_buffer(buffer, values, 0), betas, "inherit", "first")
    old_keys = list(case.plan._tensor_keys)
    values = make_values(layout.shapes, torch.bfloat16, 1301, special=True)
    torch.cuda.synchronize()
    del buffer
    buffer = torch.empty(total, dtype=torch.bfloat16, device="cuda")
    if buffer.data_ptr() != address:
        pytest.skip("the caching allocator gave the new buffer a different address")
    grads = _views_of_one_buffer(buffer, values, 0)
    check_step(case, grads, betas, "inherit", "the same address")
    new_keys = case.plan._tensor_keys
    assert [key[1] for key in new_keys] == [key[1] for key in old_keys]
    assert new_keys != old_keys, "the plan must see the new storage"


@pytest.mark.gpu
@pytest.mark.slow
def test_offsets_of_2_31_elements_or_more_give_the_expected_bits() -> None:
    """Do a test of a tensor of more than 2^31 elements: the int64 offsets.

    The expected stage runs on the first and the last rows only, because each element
    is independent. The pieces are at the end of the tensor, after the element 2^31.
    """
    free, _ = torch.cuda.mem_get_info()
    if free < 14 * 2**30:
        pytest.skip("the test needs 14 GiB of free GPU memory")
    cols, edge = 2048, 512
    rows = 2**31 // cols + edge
    shape = (rows, cols)
    momentum = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    for tensor in (momentum, grad):
        tensor[:2, :8] = float("nan")
        tensor[-2:, -8:] = float("inf")
    head = slice(0, edge)
    tail = slice(rows - edge, rows)
    full_rows = box_view(shape, ((rows - 64, rows), (0, cols)))
    column = box_view(shape, ((rows - edge, rows - 64), (64, 192)))
    pieces = [
        PackPiece.from_view(0, momentum, full_rows.of(momentum), 0),
        PackPiece.from_view(0, momentum, column.of(momentum), 64 * cols),
    ]
    out_numel = 64 * cols + (edge - 64) * 128
    plan = MomentumPack(
        [shape],
        pieces,
        out_numel,
        device="cuda",
        grad_dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
    )
    assert plan._offset_dtype.name == "int64"
    expected = {part: momentum[part].clone() for part in (head, tail)}
    out = torch.zeros(out_numel, dtype=torch.bfloat16, device="cuda")
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    plan([grad], [momentum], [0.95], out, counts, substitute_momentum=False)
    expected_counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    nesterov = {}
    for part in (head, tail):
        nesterov[part] = nesterov_(
            [grad[part]],
            [expected[part]],
            [0.95],
            expected_counts,
            substitute_momentum=False,
        )[0]
        assert_same_bits(momentum[part], expected[part], f"momentum rows {part}")
    assert torch.equal(counts, expected_counts)
    expected_rows = nesterov[tail][edge - 64 :].reshape(-1).to(torch.bfloat16)
    assert_same_bits(out[: 64 * cols], expected_rows, "the full-width piece")
    expected_column = nesterov[tail][: edge - 64, 64:192].reshape(-1)
    assert_same_bits(
        out[64 * cols :], expected_column.to(torch.bfloat16), "the column piece"
    )


def test_the_layout_helper_covers_each_element_one_time() -> None:
    """Do a test of the test layouts: the pieces and the gaps tile each tensor."""
    layout = make_layout(_MIXED_SPECS, seed=47, gap_fraction=0.0)
    for param, shape in enumerate(layout.shapes):
        parts = [
            part
            for region in [*layout.sends, layout.local]
            for part, _ in region
            if part.param == param
        ]
        assert sum(part.numel for part in parts) == math.prod(shape)
    assert all(offset % ARENA_ALIGN == 0 for offset in layout.regions)
