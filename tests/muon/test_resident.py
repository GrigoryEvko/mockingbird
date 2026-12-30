"""The gather and the NorMuon epilogue against their expected values, bit for bit.

The expected values come from ``gather`` and ``scatter`` of
``tests/common/routed_step.py``: the copy of each piece into its stack, then
``mockingbird.functional.scaled_update`` of each NS output and the copy of each piece
of the update into its buffer. A test builds a synthetic wave: random rectangle cuts
of each item into gather pieces (from ``recv`` or from the send arena) and into
scatter pieces (to ``rev_send`` or to the local update buffer, with replicas). The
plan and the expected epilogue get the same NS outputs. NaN values compare by their
positions only.
"""

from __future__ import annotations

import contextlib
import random
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

from mockingbird.kernels.apply import ApplyPiece, ApplyPlan  # noqa: E402
from mockingbird.kernels.momentum import MomentumPack, PackPiece  # noqa: E402
from mockingbird.kernels.newton_schulz import (  # noqa: E402
    GroupedNewtonSchulz,
    NSGroupSpec,
)
from mockingbird.kernels.resident import (  # noqa: E402
    GatherPiece,
    ResidentGroup,
    ResidentPlan,
    ScatterPiece,
)
from tests.common import routed_step  # noqa: E402
from tests.common.muon_checks import (  # noqa: E402
    FLOATS,
    SENTINEL,
    assert_same_bits,
    cuts,
    record_grids,
)
from tests.common.routed_step import View, box_view  # noqa: E402

# The workload shapes (rows, cols) of rank 0.
_WORKLOAD = (
    (1408, 2048),
    (2048, 1408),
    (2816, 2048),
    (10944, 2048),
    (192, 2048),
    (2048, 192),
    (128, 512),
    (192, 512),
)


# ── helpers ─────────────────────────────────────────────────────────────────


def _rectangles(
    rows: int, cols: int, rng: random.Random, col_pieces: bool, multiple: int = 1
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Give random rectangles that cover a (rows, cols) item."""
    col_count = rng.choice((1, 2, 3)) if col_pieces else 1
    return [
        (row_range, col_range)
        for row_range in cuts(rows, rng.randint(1, 3), rng, multiple)
        for col_range in cuts(cols, col_count, rng, multiple)
    ]


def _place(entries: list, rng: random.Random) -> tuple[list[tuple[object, int]], int]:
    """Give each entry (a tuple with the element count last) a place in one buffer.

    The entries go in a random sequence.
    """
    rng.shuffle(entries)
    placed, offset = [], 0
    for entry in entries:
        placed.append((entry, offset))
        offset += entry[-1]
    return placed, offset


@dataclass
class Wave:
    """One synthetic wave: the groups and the pieces of the plan.

    Attributes:
        groups: The shape groups
        gather: The gather pieces
        scatter: The scatter pieces
        recv_numel: The elements of recv
        arena_numel: The elements of the send arena
        rev_send_numel: The elements of rev_send
        local_numel: The elements of the local update buffer
    """

    groups: list[ResidentGroup]
    gather: list[GatherPiece] = field(default_factory=list)
    scatter: list[ScatterPiece] = field(default_factory=list)
    recv_numel: int = 0
    arena_numel: int = 0
    rev_send_numel: int = 0
    local_numel: int = 0


def make_wave(
    shapes: Sequence[tuple[int, int, int]],
    seed: int,
    *,
    local_fraction: float = 0.25,
    local_target_fraction: float = 0.2,
    replica_fraction: float = 0.2,
    col_pieces: bool = True,
    leading: bool = False,
    multiple: int = 1,
) -> Wave:
    """Give a random wave of the (rows, cols, batch) groups of ``shapes``.

    A gather piece comes from the send arena with the probability ``local_fraction``,
    else from recv. A scatter piece goes to the local update buffer with the
    probability ``local_target_fraction``, else to rev_send, and gets a replica in
    rev_send with the probability ``replica_fraction``. ``leading`` gives each item
    the extent (1, rows, cols) of an expert item. Each cut of an item is a multiple
    of ``multiple``.
    """
    rng = random.Random(seed)
    groups = [ResidentGroup(rows, cols, batch) for rows, cols, batch in shapes]
    lead = ((0, 1),) if leading else ()
    sources: dict[str, list] = {"recv": [], "arena": []}
    targets: dict[str, list] = {"rev_send": [], "local": []}
    for group_index, (rows, cols, batch) in enumerate(groups):
        for item in range(batch):
            for ranges in _rectangles(rows, cols, rng, col_pieces, multiple):
                numel = (ranges[0][1] - ranges[0][0]) * (ranges[1][1] - ranges[1][0])
                source = "arena" if rng.random() < local_fraction else "recv"
                sources[source].append((group_index, item, lead + ranges, numel))
            for ranges in _rectangles(rows, cols, rng, col_pieces, multiple):
                numel = (ranges[0][1] - ranges[0][0]) * (ranges[1][1] - ranges[1][0])
                target = "local" if rng.random() < local_target_fraction else "rev_send"
                targets[target].append((group_index, item, lead + ranges, numel))
                if rng.random() < replica_fraction:
                    targets["rev_send"].append(
                        (group_index, item, lead + ranges, numel)
                    )
    wave = Wave(groups)
    for source, entries in sources.items():
        placed, total = _place(entries, rng)
        setattr(wave, f"{source}_numel", total)
        for (group_index, item, ranges, _numel), offset in placed:
            wave.gather.append(GatherPiece(group_index, item, ranges, source, offset))
    for target, entries in targets.items():
        placed, total = _place(entries, rng)
        name = "rev_send_numel" if target == "rev_send" else "local_numel"
        setattr(wave, name, total)
        for (group_index, item, ranges, _numel), offset in placed:
            wave.scatter.append(ScatterPiece(group_index, item, ranges, target, offset))
    return wave


def random_values(
    numel: int,
    dtype: torch.dtype,
    generator: torch.Generator,
    *,
    scale: float = 1.0,
    special: bool = False,
) -> torch.Tensor:
    """Give random CUDA values, with special values if ``special``.

    The special values are NaN, infinities, values that overflow fp16, fp32
    subnormals and fp16 subnormals.
    """
    values = torch.randn(numel, generator=generator) * scale
    if special and numel:
        count = max(1, numel // 64)
        positions = torch.unique(torch.randint(0, numel, (count,), generator=generator))
        specials = torch.tensor(
            [float("nan"), float("inf"), float("-inf"), 7.0e4, 3.0e38, 1.0e-40,
             -3.0e-39, 1.0e-6, -0.0]
        )  # fmt: skip
        choice = torch.randint(0, specials.numel(), (positions.numel(),))
        values[positions] = specials[choice]
    return values.to(dtype).cuda()


@dataclass
class Buffers:
    """The input buffers of a gather: recv and the send arena."""

    recv: torch.Tensor
    arena: torch.Tensor

    def sources(self) -> dict[str, torch.Tensor]:
        """Give the buffers by the source names of the gather pieces."""
        return {"recv": self.recv, "arena": self.arena}


def make_buffers(
    wave: Wave, wire_dtype: torch.dtype, seed: int, *, special: bool = False
) -> Buffers:
    """Give recv and the send arena with random values of the wire dtype.

    The arena holds the local pieces, as MomentumPack writes them.
    """
    generator = torch.Generator().manual_seed(seed)
    recv = random_values(
        max(wave.recv_numel, 1), wire_dtype, generator, special=special
    )
    arena = random_values(
        max(wave.arena_numel, 1), wire_dtype, generator, special=special
    )
    return Buffers(recv, arena)


def ns_outputs(
    groups: Sequence[ResidentGroup],
    dtype: torch.dtype,
    seed: int,
    *,
    special: bool = False,
    scale: float = 1.0,
) -> list[torch.Tensor]:
    """Give a random NS output for each group, in the layout of the NS.

    A tall group gives the transposed view of a contiguous (batch, cols, rows) stack.
    The values have the scale ``scale`` / sqrt(short side), as an orthogonal factor.
    """
    generator = torch.Generator().manual_seed(seed)
    outputs = []
    for rows, cols, batch in groups:
        short, long_ = min(rows, cols), max(rows, cols)
        numel = batch * rows * cols
        values = random_values(
            numel, dtype, generator, scale=scale * short**-0.5, special=special
        )
        if rows > cols:
            outputs.append(values.view(batch, short, long_).mT)
        else:
            outputs.append(values.view(batch, rows, cols))
    return outputs


def normuon_states(
    groups: Sequence[ResidentGroup],
    seed: int,
    *,
    special: bool = False,
    scale: float = 2e-3,
) -> list[torch.Tensor]:
    """Give a random fp32 NorMuon state for each item, of ``normuon_shape``.

    With ``special``, each state holds a NaN and an infinity that the repair removes.
    """
    generator = torch.Generator().manual_seed(seed)
    states = []
    for rows, cols, batch in groups:
        shape = (rows, 1) if rows >= cols else (1, cols)
        for _ in range(batch):
            values = torch.rand(shape, generator=generator) * scale
            if special:
                flat = values.view(-1)
                flat[0] = float("nan")
                flat[-1] = float("inf")
            states.append(values.cuda())
    return states


@dataclass
class Result:
    """The outputs of one run of the plan or of the expected stages."""

    stacks: list[torch.Tensor]
    rev_send: torch.Tensor
    local: torch.Tensor
    states: list[torch.Tensor]
    counts: torch.Tensor


def _targets(wave: Wave, wire_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Give rev_send and the local update buffer, with the sentinel in each element."""
    rev_send = torch.full(
        (max(wave.rev_send_numel, 1),), SENTINEL, dtype=wire_dtype, device="cuda"
    )
    local = torch.full(
        (max(wave.local_numel, 1),), SENTINEL, dtype=wire_dtype, device="cuda"
    )
    return rev_send, local


def run_expected(
    wave: Wave,
    buffers: Buffers | None,
    outputs: Sequence[torch.Tensor],
    *,
    state_dtype: torch.dtype,
    wire_dtype: torch.dtype,
    use_normuon: bool = False,
    states: Sequence[torch.Tensor] | None = None,
    beta2: Sequence[float] | None = None,
) -> Result:
    """Run the expected gather (with ``buffers``) and epilogue, and give the results.

    The epilogue gets the NS outputs of the plan. The states change in place.
    """
    stacks = []
    if buffers is not None:
        stacks = routed_step.gather(
            wave.groups, wave.gather, buffers.sources(), state_dtype
        )
    rev_send, local = _targets(wave, wire_dtype)
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    routed_step.scatter(
        wave.groups,
        wave.scatter,
        outputs,
        {"rev_send": rev_send, "local": local},
        dtype=state_dtype,
        counts=counts,
        states=states if use_normuon else None,
        beta2=0.95 if beta2 is None else beta2,
    )
    return Result(stacks, rev_send, local, list(states or []), counts)


def make_plan(
    wave: Wave,
    *,
    state_dtype: torch.dtype = torch.float32,
    wire_dtype: torch.dtype = torch.bfloat16,
    ns_dtype: torch.dtype = torch.bfloat16,
    gather: bool = True,
    **options: object,
) -> ResidentPlan:
    """Give the plan of a wave."""
    return ResidentPlan(
        wave.groups,
        wave.gather if gather else [],
        wave.scatter,
        device="cuda",
        state_dtype=state_dtype,
        wire_dtype=wire_dtype,
        ns_dtype=ns_dtype,
        **options,
    )


def run_plan(
    plan: ResidentPlan,
    wave: Wave,
    buffers: Buffers | None,
    outputs: Sequence[torch.Tensor],
    *,
    states: Sequence[torch.Tensor] | None = None,
    beta2: object = None,
) -> Result:
    """Run the gather (with ``buffers``) and the epilogue of the plan."""
    stacks: list[torch.Tensor] = []
    if buffers is not None:
        out = torch.full(
            (plan.stack_numel,), SENTINEL, dtype=plan.state_dtype, device="cuda"
        )
        stacks = plan.gather(buffers.recv, buffers.arena, out)
    rev_send, local = _targets(wave, plan.wire_dtype)
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    beta2 = 0.95 if beta2 is None else beta2
    normuon = (
        dict(states=states, beta2=beta2, counts=counts) if plan.use_normuon else {}
    )
    plan.epilogue(outputs, rev_send, local, **normuon)
    return Result(stacks, rev_send, local, list(states or []), counts)


def compare(actual: Result, expected: Result, what: str) -> None:
    """Compare each output of two runs."""
    if actual.stacks:
        stacks = zip(actual.stacks, expected.stacks, strict=True)
        for index, (got, want) in enumerate(stacks):
            assert_same_bits(got, want, f"{what}: stack {index}")
    assert_same_bits(actual.rev_send, expected.rev_send, f"{what}: rev_send")
    assert_same_bits(actual.local, expected.local, f"{what}: local")
    states = zip(actual.states, expected.states, strict=True)
    for index, (got, want) in enumerate(states):
        assert_same_bits(got, want, f"{what}: state {index}")
    assert torch.equal(actual.counts, expected.counts), (
        f"{what}: counts {actual.counts.tolist()} != {expected.counts.tolist()}"
    )


def check_wave(
    wave: Wave,
    *,
    state_dtype: torch.dtype = torch.float32,
    wire_dtype: torch.dtype = torch.bfloat16,
    ns_dtype: torch.dtype = torch.bfloat16,
    use_normuon: bool = False,
    steps: int = 1,
    special: bool = False,
    gather: bool = True,
    beta2: Sequence[float] | None = None,
    seed: int = 0,
    output_scale: float = 1.0,
    state_scale: float = 2e-3,
    plan: ResidentPlan | None = None,
) -> list[Result]:
    """Run the plan and the expected stages on ``steps`` steps, and compare the results.

    Give the results of the plan in each step.
    """
    plan = plan or make_plan(
        wave,
        state_dtype=state_dtype,
        wire_dtype=wire_dtype,
        ns_dtype=ns_dtype,
        use_normuon=use_normuon,
        gather=gather,
    )
    states = (
        normuon_states(wave.groups, seed, special=special, scale=state_scale)
        if use_normuon
        else None
    )
    expected_states = [state.clone() for state in states] if states else None
    results = []
    for step in range(steps):
        buffers = (
            make_buffers(wave, wire_dtype, seed + 10 * step, special=special)
            if gather
            else None
        )
        outputs = ns_outputs(
            wave.groups,
            ns_dtype,
            seed + 10 * step + 1,
            special=special,
            scale=output_scale,
        )
        actual = run_plan(plan, wave, buffers, outputs, states=states, beta2=beta2)
        results.append(actual)
        expected = run_expected(
            wave,
            buffers,
            outputs,
            state_dtype=state_dtype,
            wire_dtype=wire_dtype,
            use_normuon=use_normuon,
            states=expected_states,
            beta2=beta2,
        )
        compare(actual, expected, f"step {step}")
    return results


# ── bits ────────────────────────────────────────────────────────────────────

# A wide group, a tall group, a square group, a 1 x 1 item, and odd sizes.
_MIXED = [(100, 77, 2), (64, 128, 3), (33, 33, 2), (1, 1, 1), (130, 514, 1)]


@pytest.mark.gpu
@pytest.mark.parametrize("wire_dtype", FLOATS)
@pytest.mark.parametrize("state_dtype", FLOATS)
def test_each_state_and_wire_dtype_gives_the_expected_bits(
    state_dtype: torch.dtype, wire_dtype: torch.dtype
) -> None:
    """Do a test of the gather and the plain epilogue for each state and wire dtype.

    The buffers and the NS outputs hold special values.
    """
    wave = make_wave(_MIXED, seed=1)
    check_wave(wave, state_dtype=state_dtype, wire_dtype=wire_dtype, special=True)


@pytest.mark.gpu
@pytest.mark.parametrize("ns_dtype", FLOATS)
@pytest.mark.parametrize("state_dtype", FLOATS)
def test_each_ns_dtype_gives_the_expected_bits(
    state_dtype: torch.dtype, ns_dtype: torch.dtype
) -> None:
    """Do a test of the plain epilogue for each NS output dtype and state dtype."""
    wave = make_wave(_MIXED, seed=2)
    check_wave(
        wave, state_dtype=state_dtype, ns_dtype=ns_dtype, gather=False, special=True
    )


@pytest.mark.gpu
@pytest.mark.parametrize("ns_dtype", FLOATS)
def test_normuon_takes_each_ns_dtype(ns_dtype: torch.dtype) -> None:
    """Do a test of NorMuon with each NS output dtype, two steps."""
    wave = make_wave(_MIXED, seed=3)
    check_wave(wave, use_normuon=True, ns_dtype=ns_dtype, steps=2)


# Wide, tall and square groups: the workload sizes, odd sizes, a long side below 128
# (the scalar order of the sums), a long side from 128 to 511 (fewer sum lanes than
# threads), and squares in the scalar and in the vectorized row order with the four
# row shifts.
_NORMUON_SHAPES = [
    (128, 512, 2),
    (192, 512, 2),
    (2048, 192, 2),
    (1408, 2048, 1),
    (100, 300, 2),
    (300, 100, 2),
    (3000, 257, 1),
    (2, 1, 2),
    (3, 2, 2),
    (80, 65, 2),
    (5, 100, 2),
    (127, 3, 2),
    (48, 112, 2),
    (2, 287, 2),
    (287, 2, 2),
    (200, 3, 2),
    (64, 511, 2),
    (511, 64, 1),
    (1, 1, 2),
    (17, 17, 2),
    (64, 64, 2),
    (127, 127, 2),
    (128, 128, 2),
    (129, 129, 2),
    (130, 130, 2),
    (131, 131, 2),
    (1000, 1000, 1),
]


@pytest.mark.gpu
@pytest.mark.parametrize(
    "shape", _NORMUON_SHAPES, ids=lambda shape: f"{shape[0]}x{shape[1]}"
)
def test_normuon_gives_the_expected_bits(shape: tuple[int, int, int]) -> None:
    """Do a test of the gather and NorMuon on one group, three steps."""
    wave = make_wave([shape], seed=shape[0] + shape[1])
    check_wave(wave, use_normuon=True, steps=3, beta2=[0.95, 0.3][: shape[2]])


@pytest.mark.gpu
@pytest.mark.parametrize("beta2", [0.95, 0.5, 0.4999, 0.3, 0.0])
def test_each_lerp_branch_gives_the_expected_bits(beta2: float) -> None:
    """Do a test of a weight 1 - beta2 below and from 0.5: the two lerp formulas."""
    wave = make_wave([(192, 512, 3), (2048, 192, 1)], seed=4)
    check_wave(wave, use_normuon=True, steps=2, beta2=[beta2] * 4)


@pytest.mark.gpu
def test_non_finite_values_give_the_expected_bits() -> None:
    """Do a test of NaN and infinities in the buffers, the NS outputs and the states.

    The repair of each state adds its non-finite values to counts[0].
    """
    wave = make_wave([*_MIXED, (2048, 192, 2)], seed=5)
    results = check_wave(wave, use_normuon=True, steps=2, special=True)
    items = sum(group.batch for group in wave.groups)
    assert int(results[0].counts[0]) >= items, "the repair must count the bad states"


@pytest.mark.gpu
@pytest.mark.parametrize("output_scale", [1e-18, 1e-21])
def test_subnormal_values_give_the_expected_bits(output_scale: float) -> None:
    """Do a test of subnormal squares, means and states: no flush to zero.

    The zero states of the first step and the small outputs give subnormal values in
    each fp32 operation of NorMuon.
    """
    wave = make_wave(
        [(192, 512, 2), (2048, 192, 2), (256, 256, 2), (130, 130, 2)], seed=6
    )
    check_wave(
        wave,
        use_normuon=True,
        steps=2,
        output_scale=output_scale,
        state_scale=0.0,
    )
    check_wave(
        wave, use_normuon=True, output_scale=output_scale, state_scale=1e-38, seed=1
    )


@pytest.mark.gpu
@pytest.mark.parametrize("use_normuon", [False, True])
def test_expert_items_give_the_expected_bits(use_normuon: bool) -> None:
    """Do a test of items with the extent (1, rows, cols) and of column pieces."""
    wave = make_wave(_MIXED, seed=7, leading=True)
    check_wave(wave, use_normuon=use_normuon, steps=2)


@pytest.mark.gpu
@pytest.mark.parametrize("use_normuon", [False, True])
def test_the_workload_shapes_give_the_expected_bits(use_normuon: bool) -> None:
    """Do a test of the eight workload shapes with pieces of full rows."""
    batches = (2, 2, 1, 1, 4, 4, 8, 4)
    shapes = [
        (rows, cols, batch)
        for (rows, cols), batch in zip(_WORKLOAD, batches, strict=True)
    ]
    wave = make_wave(shapes, seed=8, col_pieces=False, multiple=64)
    plan = make_plan(wave, use_normuon=use_normuon)
    check_wave(wave, use_normuon=use_normuon, steps=2 if use_normuon else 1, plan=plan)
    units = (plan._dest_unit, plan._start_unit, plan._x_unit, plan._rows_unit)
    assert units == (8, 8, 8, 8), f"the vector path, got the units {units}"


@pytest.mark.gpu
@pytest.mark.parametrize("use_normuon", [False, True])
def test_batch_one_and_two_dimensional_outputs(use_normuon: bool) -> None:
    """Do a test of groups of one item with 2-D NS outputs."""
    wave = make_wave([(192, 512, 1), (2048, 192, 1), (128, 128, 1)], seed=9)
    plan = make_plan(wave, use_normuon=use_normuon, gather=False)
    states = normuon_states(wave.groups, 9) if use_normuon else None
    expected_states = [state.clone() for state in states] if states else None
    outputs = ns_outputs(wave.groups, torch.bfloat16, 10)
    actual = run_plan(
        plan, wave, None, [output[0] for output in outputs], states=states
    )
    expected = run_expected(
        wave,
        None,
        outputs,
        state_dtype=torch.float32,
        wire_dtype=torch.bfloat16,
        use_normuon=use_normuon,
        states=expected_states,
    )
    compare(actual, expected, "2-D outputs")


@pytest.mark.gpu
def test_two_plans_of_one_step_give_the_expected_bits() -> None:
    """Do a test of the plans of two waves: their calls interleave, as in a step."""
    waves = [
        make_wave([(192, 512, 2), (2048, 192, 1)], seed=11),
        make_wave([(192, 512, 3), (128, 128, 2)], seed=12),
    ]
    plans = [make_plan(wave, use_normuon=True) for wave in waves]
    states = [
        normuon_states(wave.groups, 13 + index) for index, wave in enumerate(waves)
    ]
    expected_states = [[state.clone() for state in group] for group in states]
    buffers = [
        make_buffers(wave, torch.bfloat16, 20 + index)
        for index, wave in enumerate(waves)
    ]
    outputs = [
        ns_outputs(wave.groups, torch.bfloat16, 30 + index)
        for index, wave in enumerate(waves)
    ]
    stacks, sends = [], []
    for plan, buffer in zip(plans, buffers, strict=True):
        out = torch.full(
            (plan.stack_numel,), SENTINEL, dtype=torch.float32, device="cuda"
        )
        stacks.append(plan.gather(buffer.recv, buffer.arena, out))
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    for plan, wave, output, state in zip(plans, waves, outputs, states, strict=True):
        rev_send, local = _targets(wave, torch.bfloat16)
        plan.epilogue(output, rev_send, local, states=state, beta2=0.95, counts=counts)
        sends.append((rev_send, local))
    for index, wave in enumerate(waves):
        expected = run_expected(
            wave,
            buffers[index],
            outputs[index],
            state_dtype=torch.float32,
            wire_dtype=torch.bfloat16,
            use_normuon=True,
            states=expected_states[index],
        )
        actual = Result(stacks[index], *sends[index], states[index], expected.counts)
        compare(actual, expected, f"wave {index}")


# ── the SM budget, the host and CUDA graphs ─────────────────────────────────


_BUDGET_SHAPES = [(192, 512, 8), (2048, 192, 4), (128, 128, 4), (1408, 2048, 2)]


@pytest.mark.gpu
def test_the_sm_budget_does_not_change_the_bits() -> None:
    """Do a test of the budgets and the two streams: the same bits, and the grids.

    On a plain stream, the budget 7 gives each kernel at most 7 times the CTAs that one
    SM holds, thus the programs do many tiles. A partition and a budget of all the SMs
    give one program for each tile.
    """
    properties = torch.cuda.get_device_properties(0)
    sms = properties.multi_processor_count
    ctas_per_sm = properties.max_threads_per_multi_processor // (32 * 4)
    wave = make_wave(_BUDGET_SHAPES, seed=40, multiple=8)
    results = []
    configs = [(None, True), (8, True), (sms, True), (116, False), (7, False)]
    for budget, partition in configs:
        name = f"budget {budget}, partition {partition}"
        plan = make_plan(wave, use_normuon=True, sm_budget=budget, partition=partition)
        with record_grids() as grids:
            results.append(check_wave(wave, use_normuon=True, plan=plan)[-1])
        launches = {
            kernel: grid for kernel, grid in grids.items() if kernel in _KERNELS
        }
        assert sorted(launches) == sorted(_KERNELS), f"{name}: {launches}"
        tiles = {
            "gather_kernel": plan.num_gather_tiles,
            "normuon_reduce_kernel": plan.num_reduce_tiles,
            "scale_kernel": plan.num_scale_tiles,
        }
        for kernel, grid in launches.items():
            assert len(grid) == 1, f"{name}: {kernel} launched {len(grid)} times"
            assert grid[0] <= tiles[kernel], f"{name}: {kernel} grid {grid}"
            if budget == 7:
                assert grid[0] <= 7 * ctas_per_sm < tiles[kernel], f"{kernel}: {grid}"
    for result in results[1:]:
        compare(result, results[0], "two budgets")


def item_epilogue(
    groups: Sequence[ResidentGroup],
    place: tuple[int, int],
    item_output: torch.Tensor,
    item_state: torch.Tensor,
    budget: int | None,
    partition: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the NorMuon epilogue of a wave, and give the update and state of one item.

    The other items get random values. ``place`` is (group, item) of the item.
    """
    scatter_pieces, offset, item_offset = [], 0, 0
    for group_index, (rows, cols, batch) in enumerate(groups):
        for index in range(batch):
            if (group_index, index) == place:
                item_offset = offset
            ranges = ((0, rows), (0, cols))
            scatter_pieces.append(
                ScatterPiece(group_index, index, ranges, "rev_send", offset)
            )
            offset += rows * cols
    plan = ResidentPlan(
        groups,
        [],
        scatter_pieces,
        device="cuda",
        use_normuon=True,
        sm_budget=budget,
        partition=partition,
    )
    outputs = ns_outputs(groups, torch.bfloat16, seed=71)
    outputs[place[0]][place[1]].copy_(item_output)
    states = normuon_states(groups, seed=72)
    flat = sum(group.batch for group in groups[: place[0]]) + place[1]
    states[flat].copy_(item_state)
    rev_send = torch.zeros(offset, dtype=torch.bfloat16, device="cuda")
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    plan.epilogue(outputs, rev_send, states=states, beta2=0.95, counts=counts)
    rows, cols, _ = groups[place[0]]
    return rev_send[item_offset : item_offset + rows * cols], states[flat]


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(192, 2048), (512, 512), (2048, 192)])
def test_an_item_does_not_depend_on_its_group_or_its_place(
    shape: tuple[int, int],
) -> None:
    """Do a test of one item alone and in other groups: the same update and state.

    The item is alone, at the places 0, 3 and 6 of a group of 7, and after a
    different group, with the budgets 116 and 7 and the two streams. The order
    of the NorMuon sums is that of the item shape (``_aten_reduce``), thus the bits
    do not depend on the group size, the place, the other groups or the grid.
    """
    rows, cols = shape
    alone = [ResidentGroup(rows, cols, 1)]
    item_output = ns_outputs(alone, torch.bfloat16, seed=73)[0][0].clone()
    item_state = normuon_states(alone, seed=74)[0].clone()
    expected = item_epilogue(alone, (0, 0), item_output, item_state, 116, True)
    places = [
        ([ResidentGroup(rows, cols, 7)], (0, 0)),
        ([ResidentGroup(rows, cols, 7)], (0, 3)),
        ([ResidentGroup(rows, cols, 7)], (0, 6)),
        ([ResidentGroup(128, 512, 5), ResidentGroup(rows, cols, 3)], (1, 2)),
    ]
    for groups, place in places:
        for budget, partition in ((116, True), (7, False), (116, False)):
            name = f"{shape} at {place} of {groups}, {budget}, partition {partition}"
            update, state = item_epilogue(
                groups, place, item_output, item_state, budget, partition
            )
            assert_same_bits(update, expected[0], f"{name}: update")
            assert_same_bits(state, expected[1], f"{name}: state")


_KERNELS = ("gather_kernel", "normuon_reduce_kernel", "scale_kernel")


@pytest.mark.gpu
@pytest.mark.parametrize("budget", [None, 7])
def test_a_call_does_not_sync_the_host(budget: int | None) -> None:
    """Do a test of the calls under the sync debug mode.

    The second epilogue has new host values of beta2 and new NS output tensors, thus
    two uploads. The third has a device tensor of beta2.
    """
    wave = make_wave(_MIXED, seed=41)
    plan = make_plan(wave, use_normuon=True, sm_budget=budget)
    states = normuon_states(wave.groups, 41)
    buffers = make_buffers(wave, torch.bfloat16, 42)
    outputs = ns_outputs(wave.groups, torch.bfloat16, 43)
    out = torch.empty(plan.stack_numel, device="cuda")
    rev_send = torch.empty(max(plan.rev_send_numel, 1), dtype=torch.bfloat16).cuda()
    local = torch.empty(max(plan.local_numel, 1), dtype=torch.bfloat16).cuda()
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    beta2 = torch.full((plan.num_items,), 0.9, dtype=torch.float64, device="cuda")
    plan.gather(buffers.recv, buffers.arena, out)
    plan.epilogue(outputs, rev_send, local, states=states, beta2=0.95, counts=counts)
    plan.epilogue(outputs, rev_send, local, states=states, beta2=beta2, counts=counts)
    new_outputs = [output.clone() for output in outputs]
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        plan.gather(buffers.recv, buffers.arena, out)
        plan.epilogue(
            new_outputs, rev_send, local, states=states, beta2=0.9, counts=counts
        )
        plan.epilogue(
            outputs, rev_send, local, states=states, beta2=beta2, counts=counts
        )
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.gpu
@pytest.mark.parametrize("budget", [None, 7])
def test_a_cuda_graph_replay_gives_the_expected_bits(budget: int | None) -> None:
    """Do a test of a captured gather and epilogue with NorMuon.

    Each replay with new values in the same buffers, and a new beta2 in the device
    tensor, gives the expected bits. The states change at each replay.
    """
    wave = make_wave([*_MIXED, (2048, 192, 2)], seed=44)
    plan = make_plan(wave, use_normuon=True, sm_budget=budget)
    states = normuon_states(wave.groups, 44)
    expected_states = [state.clone() for state in states]
    buffers = make_buffers(wave, torch.bfloat16, 45)
    outputs = ns_outputs(wave.groups, torch.bfloat16, 46)
    out = torch.empty(plan.stack_numel, device="cuda")
    rev_send = torch.empty(max(wave.rev_send_numel, 1), dtype=torch.bfloat16).cuda()
    local = torch.empty(max(wave.local_numel, 1), dtype=torch.bfloat16).cuda()
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    beta2 = torch.full((plan.num_items,), 0.95, dtype=torch.float64, device="cuda")

    def step() -> None:
        """Run the gather and the epilogue of the plan."""
        plan.gather(buffers.recv, buffers.arena, out)
        plan.epilogue(
            outputs, rev_send, local, states=states, beta2=beta2, counts=counts
        )

    step()
    run_expected(
        wave,
        buffers,
        outputs,
        state_dtype=torch.float32,
        wire_dtype=torch.bfloat16,
        use_normuon=True,
        states=expected_states,
    )
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    # The capture records the launches and does not run them.
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    for replay, value in enumerate((0.9, 0.3, 0.99)):
        new = make_buffers(wave, torch.bfloat16, 50 + replay, special=True)
        buffers.recv.copy_(new.recv)
        buffers.arena.copy_(new.arena)
        new_outputs = ns_outputs(wave.groups, torch.bfloat16, 60 + replay)
        for output, new_output in zip(outputs, new_outputs, strict=True):
            output.copy_(new_output)
        beta2.fill_(value)
        for buffer in (out, rev_send, local):
            buffer.fill_(SENTINEL)
        counts.zero_()
        graph.replay()
        expected = run_expected(
            wave,
            new,
            outputs,
            state_dtype=torch.float32,
            wire_dtype=torch.bfloat16,
            use_normuon=True,
            states=expected_states,
            beta2=[value] * plan.num_items,
        )
        actual = Result(plan.stacks(out), rev_send, local, states, counts)
        compare(actual, expected, f"replay {replay}")


@pytest.mark.gpu
@pytest.mark.parametrize("change", ["outputs", "states", "beta2"])
def test_new_tables_during_a_capture_give_a_value_error(change: str) -> None:
    """Do a test of the capture rule: a table that must change gives an error."""
    wave = make_wave([(192, 512, 2), (2048, 192, 1)], seed=47)
    plan = make_plan(wave, use_normuon=True, gather=False)
    states = normuon_states(wave.groups, 47)
    outputs = ns_outputs(wave.groups, torch.bfloat16, 48)
    rev_send = torch.empty(max(wave.rev_send_numel, 1), dtype=torch.bfloat16).cuda()
    local = torch.empty(max(wave.local_numel, 1), dtype=torch.bfloat16).cuda()
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    arguments = dict(states=states, beta2=0.95, counts=counts)
    plan.epilogue(outputs, rev_send, local, **arguments)
    if change == "outputs":
        outputs = moved_outputs(outputs, 37)
    elif change == "states":
        arguments["states"] = [state.clone() for state in states]
    else:
        arguments["beta2"] = 0.9
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), pytest.raises(ValueError, match="capture"):
        with torch.cuda.graph(graph, stream=stream):
            plan.epilogue(outputs, rev_send, local, **arguments)
    torch.cuda.synchronize()


@pytest.mark.gpu
def test_a_new_storage_at_the_address_of_a_freed_state_rebinds_the_plan() -> None:
    """Do a test of the key of the state table: a new storage at an old address.

    The test skips if the caching allocator gives the new buffer a different address.
    """
    wave = make_wave([(192, 512, 2), (2048, 192, 1)], seed=49)
    plan = make_plan(wave, use_normuon=True, gather=False)
    shapes = [state.shape for state in normuon_states(wave.groups, 0)]
    total = max(sum(shape.numel() for shape in shapes), 1 << 20)

    def views(buffer: torch.Tensor, seed: int) -> list[torch.Tensor]:
        """Give the states as views of ``buffer``, with random values."""
        values = normuon_states(wave.groups, seed)
        result, offset = [], 0
        for value in values:
            view = buffer[offset : offset + value.numel()].view(value.shape)
            view.copy_(value)
            result.append(view)
            offset += value.numel()
        return result

    def step(buffer: torch.Tensor, seed: int) -> None:
        """Run one epilogue on states in ``buffer``, and compare the results."""
        states = views(buffer, seed)
        expected_states = [state.clone() for state in states]
        outputs = ns_outputs(wave.groups, torch.bfloat16, seed)
        actual = run_plan(plan, wave, None, outputs, states=states)
        expected = run_expected(
            wave,
            None,
            outputs,
            state_dtype=torch.float32,
            wire_dtype=torch.bfloat16,
            use_normuon=True,
            states=expected_states,
        )
        compare(actual, expected, f"seed {seed}")

    buffer = torch.empty(total, device="cuda")
    address = buffer.data_ptr()
    step(buffer, 50)
    old_keys = list(plan._state_keys)
    torch.cuda.synchronize()
    del buffer
    buffer = torch.empty(total, device="cuda")
    if buffer.data_ptr() != address:
        pytest.skip("the caching allocator gave the buffer a new address")
    step(buffer, 51)
    assert [key[1] for key in plan._state_keys] == [key[1] for key in old_keys]
    assert plan._state_keys != old_keys, "the plan must see the new storage"


def moved_outputs(outputs: Sequence[torch.Tensor], gap: int) -> list[torch.Tensor]:
    """Give copies of the NS outputs as views of one buffer, ``gap`` elements apart.

    The copies keep the layout of the NS. The first copy starts ``gap`` elements
    after the start of the buffer.
    """
    total = sum(output.numel() + gap for output in outputs) + gap
    buffer = torch.empty(total, dtype=outputs[0].dtype, device="cuda")
    moved, offset = [], gap
    for output in outputs:
        tall = output.stride(-2) == 1 and output.shape[-2] > 1
        contiguous = output.mT if tall else output
        view = buffer[offset : offset + output.numel()].view(contiguous.shape)
        view.copy_(contiguous)
        moved.append(view.mT if tall else view)
        offset += output.numel() + gap
    return moved


@pytest.mark.gpu
def test_ns_outputs_in_a_new_place_give_the_expected_bits() -> None:
    """Do a test of NS outputs that move: the plan uploads a new place table.

    The second outputs are views of one buffer, with gaps between the groups.
    """
    wave = make_wave([(192, 512, 2), (2048, 192, 2), (128, 128, 1)], seed=53)
    plan = make_plan(wave, use_normuon=True, gather=False)
    states = normuon_states(wave.groups, 53)
    expected_states = [state.clone() for state in states]
    for step in range(2):
        outputs = ns_outputs(wave.groups, torch.bfloat16, 54 + step)
        if step == 1:
            outputs = moved_outputs(outputs, 37)
        actual = run_plan(plan, wave, None, outputs, states=states)
        expected = run_expected(
            wave,
            None,
            outputs,
            state_dtype=torch.float32,
            wire_dtype=torch.bfloat16,
            use_normuon=True,
            states=expected_states,
        )
        compare(actual, expected, f"step {step}")


@pytest.mark.gpu
@pytest.mark.slow
def test_offsets_of_2_31_elements_or_more_give_the_expected_bits() -> None:
    """Do a test of recv and rev_send of more than 2^31 elements: int64 offsets.

    The gather piece and the scatter piece start 520 elements after the element 2^31
    of the two buffers. The expected stages run on the same pieces at the offset 0.
    """
    free, _ = torch.cuda.mem_get_info()
    if free < 12 * 2**30:
        pytest.skip("the test uses 12 GiB of free GPU memory")
    rows, cols = 192, 512
    numel = rows * cols
    size = 2**31 + 520 + numel
    ranges = ((0, rows), (0, cols))
    group = ResidentGroup(rows, cols, 1)
    plan = ResidentPlan(
        [group],
        [GatherPiece(0, 0, ranges, "recv", size - numel)],
        [ScatterPiece(0, 0, ranges, "rev_send", size - numel)],
        device="cuda",
        use_normuon=True,
    )
    assert plan._gather_offset_dtype.name == "int64"
    generator = torch.Generator().manual_seed(56)
    piece = random_values(numel, torch.bfloat16, generator)
    recv = torch.zeros(size, dtype=torch.bfloat16, device="cuda")
    recv[size - numel :] = piece
    rev_send = torch.zeros(size, dtype=torch.bfloat16, device="cuda")
    states = normuon_states([group], 57)
    expected_states = [state.clone() for state in states]
    outputs = ns_outputs([group], torch.bfloat16, 58)
    out = torch.empty(plan.stack_numel, device="cuda")
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    stacks = plan.gather(recv, None, out)
    plan.epilogue(outputs, rev_send, states=states, beta2=0.95, counts=counts)
    expected_stacks = routed_step.gather(
        [group], [GatherPiece(0, 0, ranges, "recv", 0)], {"recv": piece}, torch.float32
    )
    expected_rev_send = torch.zeros(numel, dtype=torch.bfloat16, device="cuda")
    expected_counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    routed_step.scatter(
        [group],
        [ScatterPiece(0, 0, ranges, "rev_send", 0)],
        outputs,
        {"rev_send": expected_rev_send},
        dtype=torch.float32,
        counts=expected_counts,
        states=expected_states,
    )
    assert_same_bits(stacks[0], expected_stacks[0], "the stack")
    assert_same_bits(rev_send[size - numel :], expected_rev_send, "the scatter piece")
    for start in (0, 2**31 - 1024, size - numel - 1024 - 8):
        untouched = rev_send[start : start + 1024]
        assert bool((untouched == 0).all()), f"the kernel wrote rev_send at {start}"
    assert_same_bits(states[0], expected_states[0], "the state")
    assert torch.equal(counts, expected_counts)


@contextlib.contextmanager
def gpu_load(seconds: float) -> Iterator[None]:
    """Run a second process that keeps the GPU busy with GEMMs for ``seconds``.

    The GPU then switches between the two processes, thus the warps of one CTA of
    the test drift apart. GEMMs on a side stream of the same process do not do that.
    """
    code = (
        "import time, torch\n"
        "matrix = torch.randn(4096, 4096, device='cuda')\n"
        "torch.cuda.synchronize()\n"
        "print('ready', flush=True)\n"
        f"end = time.monotonic() + {seconds}\n"
        "while time.monotonic() < end:\n"
        "    for _ in range(20):\n"
        "        matrix = (matrix @ matrix).clamp_(-1.0, 1.0)\n"
        "    torch.cuda.synchronize()\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True
    )
    try:
        assert process.stdout is not None
        process.stdout.readline()
        yield
    finally:
        process.terminate()
        process.wait(timeout=60)


_RACE_SECONDS = 8.0


@pytest.mark.gpu
@pytest.mark.slow
def test_the_finalize_gives_one_quotient_under_load() -> None:
    """Do a test of the finalize when two threads hold each lane of the sums.

    The long side 287 gives 64 sum lanes, and the CTA has 128 threads. Each call
    starts from zero states, thus each call must give the same rev_send. A second
    process keeps the GPU busy during the loop. The test counts the bad calls on the
    device, and synchronizes the host one time for each 200 calls.
    """
    batch = 64
    wave = make_wave([(2, 287, batch)], seed=59, col_pieces=False)
    plan = make_plan(wave, use_normuon=True, gather=False, sm_budget=1)
    assert plan._classes[0].sum_lanes < 32 * 4
    outputs = ns_outputs(wave.groups, torch.bfloat16, 60)
    zeros = [torch.zeros(1, 287, device="cuda") for _ in range(batch)]
    expected = run_expected(
        wave,
        None,
        outputs,
        state_dtype=torch.float32,
        wire_dtype=torch.bfloat16,
        use_normuon=True,
        states=[state.clone() for state in zeros],
    )
    states = [state.clone() for state in zeros]
    rev_send = torch.empty_like(expected.rev_send)
    local = torch.empty_like(expected.local)
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    arguments = dict(states=states, beta2=0.95, counts=counts)
    plan.epilogue(outputs, rev_send, local, **arguments)
    bad = torch.zeros((), dtype=torch.int64, device="cuda")
    calls = 0
    with gpu_load(_RACE_SECONDS + 2.0):
        end = time.monotonic() + _RACE_SECONDS
        while time.monotonic() < end:
            for _ in range(200):
                torch._foreach_zero_(states)
                rev_send.fill_(float("nan"))
                plan.epilogue(outputs, rev_send, local, **arguments)
                different = rev_send.view(torch.int16) != expected.rev_send.view(
                    torch.int16
                )
                bad += different.any()
            calls += 200
            torch.cuda.synchronize()
    assert int(bad) == 0, f"{int(bad)} of {calls} calls gave a different rev_send"


# ── the chain of one wave ───────────────────────────────────────────────────


@dataclass
class Chain:
    """One wave of a rank that sends to itself: the pieces of the four stages.

    Attributes:
        shapes: The local shape of each parameter
        groups: The shape groups, in the order of their shapes
        pack: The pieces of MomentumPack: the send region, then the local pieces
        arena_numel: The elements of the arena
        gather: The gather pieces of the plan
        scatter: The scatter pieces of the plan
        applies: (param, view of the param, target, offset) of each scatter piece,
            for the apply stage
        rev_send_numel: The elements of rev_send
        local_numel: The elements of the local update buffer
    """

    shapes: list[tuple[int, int]]
    groups: list[ResidentGroup]
    pack: list[PackPiece] = field(default_factory=list)
    arena_numel: int = 0
    gather: list[GatherPiece] = field(default_factory=list)
    scatter: list[ScatterPiece] = field(default_factory=list)
    applies: list[tuple[int, View, str, int]] = field(default_factory=list)
    rev_send_numel: int = 0
    local_numel: int = 0


# Each parameter: (rows, cols, items along the rows).
_CHAIN_PARAMS = [(192, 512, 1), (2048, 192, 1), (256, 128, 2), (128, 128, 1)]


def make_chain(seed: int) -> Chain:
    """Give a random wave of the parameters of ``_CHAIN_PARAMS`` on one rank.

    Each item comes from random rectangles of its parameter: some through the send
    region (recv is the arena), some as local pieces. The update of each item goes
    back in random rectangles to rev_send (back is rev_send) or to the local buffer.
    """
    rng = random.Random(seed)
    shapes = [(rows, cols) for rows, cols, _ in _CHAIN_PARAMS]
    by_shape: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for param, (rows, cols, count) in enumerate(_CHAIN_PARAMS):
        for index in range(count):
            item_rows = rows // count
            by_shape.setdefault((item_rows, cols), []).append(
                (param, index * item_rows)
            )
    ordered = sorted(by_shape.items())
    groups = [ResidentGroup(rows, cols, len(items)) for (rows, cols), items in ordered]
    chain = Chain(shapes, groups)
    sends, locals_, targets = [], [], {"rev_send": [], "local": []}
    for group, ((rows, cols), items) in enumerate(ordered):
        for item, (param, origin) in enumerate(items):
            for ranges in _rectangles(rows, cols, rng, col_pieces=True):
                (row0, row1), (col0, col1) = ranges
                numel = (row1 - row0) * (col1 - col0)
                box = ((origin + row0, origin + row1), (col0, col1))
                view = box_view(shapes[param], box)
                entry = (group, item, ranges, param, view, numel)
                (locals_ if rng.random() < 0.3 else sends).append(entry)
            for ranges in _rectangles(rows, cols, rng, col_pieces=True):
                (row0, row1), (col0, col1) = ranges
                numel = (row1 - row0) * (col1 - col0)
                target = "local" if rng.random() < 0.3 else "rev_send"
                box = ((origin + row0, origin + row1), (col0, col1))
                view = box_view(shapes[param], box)
                targets[target].append((group, item, param, view, ranges, numel))
    placed_sends, send_total = _place(sends, rng)
    placed_locals, local_total = _place(locals_, rng)
    local_start = -(-max(send_total, 1) // 128) * 128
    chain.arena_numel = local_start + max(local_total, 1)
    for start, source, placed in (
        (0, "recv", placed_sends),
        (local_start, "arena", placed_locals),
    ):
        for (group, item, ranges, param, view, _), offset in placed:
            chain.pack.append(PackPiece(param, *view, start + offset))
            chain.gather.append(
                GatherPiece(group, item, ranges, source, start + offset)
            )
    for target, entries in targets.items():
        placed, total = _place(entries, rng)
        setattr(chain, f"{target}_numel", total)
        for (group, item, param, view, ranges, _), offset in placed:
            chain.scatter.append(ScatterPiece(group, item, ranges, target, offset))
            chain.applies.append((param, view, target, offset))
    return chain


@pytest.mark.gpu
def test_the_chain_of_one_wave_gives_the_expected_bits() -> None:
    """Do a test of MomentumPack, the gather, the epilogue and ApplyPlan in a chain.

    The rank sends to itself: recv is the send arena, and the reverse buffer is
    rev_send. Two steps with NorMuon: the stacks, the parameters, the momenta, the
    NorMuon states, the counters and the reverse buffers have the expected bits. The
    two epilogues get the bf16 NS output of the stacks of the plan. The bit tests of
    the NS are in ``test_newton_schulz.py``.
    """
    chain = make_chain(61)
    generator = torch.Generator().manual_seed(62)

    def values(dtype: torch.dtype, scale: float) -> list[torch.Tensor]:
        """Give one random tensor of each parameter shape."""
        return [
            random_values(rows * cols, dtype, generator, scale=scale).view(rows, cols)
            for rows, cols in chain.shapes
        ]

    params = values(torch.float32, 1.0)
    momenta = values(torch.float32, 1e-2)
    expected_params = [param.clone() for param in params]
    expected_momenta = [momentum.clone() for momentum in momenta]
    states = normuon_states(chain.groups, 63)
    expected_states = [state.clone() for state in states]
    betas = [0.95, 0.9, 0.95, 0.8]
    beta2 = [0.95, 0.5, 0.95, 0.9, 0.95][: sum(group.batch for group in chain.groups)]
    hypers = [(0.02, 0.002, param % 2 == 1) for param in range(len(chain.shapes))]

    pack_plan = MomentumPack(
        chain.shapes,
        chain.pack,
        chain.arena_numel,
        device="cuda",
        grad_dtype=torch.bfloat16,
    )
    plan = ResidentPlan(
        chain.groups, chain.gather, chain.scatter, device="cuda", use_normuon=True
    )
    newton_schulz = GroupedNewtonSchulz(
        [NSGroupSpec(group.rows, group.cols, group.batch) for group in chain.groups],
        g_dtype=torch.float32,
        out_dtype=torch.bfloat16,
    )

    def apply_pieces(
        targets: Sequence[torch.Tensor], kind: str
    ) -> list[tuple[torch.Tensor, int, int, int]]:
        """Give the apply pieces of one buffer kind on the parameters ``targets``."""
        return [
            (view.of(targets[param]), offset, param, param)
            for param, view, target, offset in chain.applies
            if target == kind
        ]

    kinds = ("rev_send", "local")
    applies = {
        kind: ApplyPlan([ApplyPiece(*piece) for piece in apply_pieces(params, kind)])
        for kind in kinds
    }
    arena = torch.empty(chain.arena_numel, dtype=torch.bfloat16, device="cuda")
    stack_buffer = torch.empty(plan.stack_numel, device="cuda")
    wire = dict(dtype=torch.bfloat16, device="cuda")
    for step in range(2):
        what = f"step {step}"
        grads = values(torch.bfloat16, 1e-2)
        # ── the kernels
        counts = torch.zeros(2, dtype=torch.int64, device="cuda")
        events = torch.zeros(len(chain.shapes), dtype=torch.int64, device="cuda")
        pack_plan(grads, momenta, betas, arena, counts, substitute_momentum=False)
        stacks = [stack.clone() for stack in plan.gather(arena, arena, stack_buffer)]
        outputs = newton_schulz(stacks)
        buffers = {
            "rev_send": torch.full((chain.rev_send_numel,), SENTINEL, **wire),
            "local": torch.full((max(chain.local_numel, 1),), SENTINEL, **wire),
        }
        plan.epilogue(
            outputs,
            buffers["rev_send"],
            buffers["local"],
            states=states,
            beta2=beta2,
            counts=counts,
        )
        for kind in kinds:
            applies[kind](
                buffers[kind],
                events,
                lr=[value[0] for value in hypers],
                weight_decay=[value[1] for value in hypers],
                cautious=[value[2] for value in hypers],
            )
        # ── the expected stages
        expected_counts = torch.zeros_like(counts)
        expected_events = torch.zeros_like(events)
        nesterov = routed_step.nesterov_(
            grads, expected_momenta, betas, expected_counts, substitute_momentum=False
        )
        expected_arena = torch.full((chain.arena_numel,), SENTINEL, **wire)
        routed_step.pack(nesterov, chain.pack, expected_arena)
        expected_stacks = routed_step.gather(
            chain.groups,
            chain.gather,
            {"recv": expected_arena, "arena": expected_arena},
            torch.float32,
        )
        expected_buffers = {
            kind: torch.full_like(buffer, SENTINEL) for kind, buffer in buffers.items()
        }
        routed_step.scatter(
            chain.groups,
            chain.scatter,
            outputs,
            expected_buffers,
            dtype=torch.float32,
            counts=expected_counts,
            states=expected_states,
            beta2=beta2,
        )
        for kind in kinds:
            routed_step.apply(
                apply_pieces(expected_params, kind),
                expected_buffers[kind],
                hypers,
                expected_events,
            )
        # ── the comparisons, in the sequence of the stages
        for index, (got, want) in enumerate(zip(stacks, expected_stacks, strict=True)):
            assert_same_bits(got, want, f"{what}: stack {index}")
        for kind in kinds:
            assert_same_bits(buffers[kind], expected_buffers[kind], f"{what}: {kind}")
        for index, (got, want) in enumerate(zip(states, expected_states, strict=True)):
            assert_same_bits(got, want, f"{what}: state {index}")
        for name, ours, theirs in (
            ("param", params, expected_params),
            ("momentum", momenta, expected_momenta),
        ):
            for index, (got, want) in enumerate(zip(ours, theirs, strict=True)):
                assert_same_bits(got, want, f"{what}: {name} {index}")
        assert torch.equal(counts, expected_counts), f"{what}: counts"
        assert torch.equal(events, expected_events), f"{what}: events"


# ── checks ──────────────────────────────────────────────────────────────────


def test_a_device_that_is_not_cuda_gives_a_value_error() -> None:
    """Do a test of the device check of the plan: the caller keeps its CPU path."""
    with pytest.raises(ValueError, match="CUDA device"):
        ResidentPlan([ResidentGroup(4, 8, 1)], [], [], device="cpu")


_ROWS = ((0, 4), (0, 8))


def _bad_plans() -> dict[str, tuple[list, list, list, dict, str]]:
    """Give the plans that the constructor must reject.

    Each value is (groups, gather, scatter, keywords, the pattern of the message).
    """
    group = [ResidentGroup(4, 8, 2)]
    return {
        "no group": ([], [], [], {}, "one group"),
        "empty group": ([ResidentGroup(0, 8, 1)], [], [], {}, "1 or more"),
        "large item": ([ResidentGroup(65536, 65536, 1)], [], [], {}, "int32"),
        "group type": ([(4, 8)], [], [], {}, "ResidentGroup"),
        "state dtype": (group, [], [], {"state_dtype": torch.float64}, "state_dtype"),
        "wire dtype": (group, [], [], {"wire_dtype": torch.int8}, "wire_dtype"),
        "ns dtype": (group, [], [], {"ns_dtype": torch.float64}, "ns_dtype"),
        "flag type": (group, [], [], {"use_normuon": 1}, "bool"),
        "normuon state": (
            group,
            [],
            [],
            {"use_normuon": True, "state_dtype": torch.bfloat16},
            "float32",
        ),
        "sm budget": (group, [], [], {"sm_budget": 0}, "sm_budget"),
        "piece type": (group, [(0, 0, _ROWS, "recv", 0)], [], {}, "GatherPiece"),
        "group index": (
            group,
            [GatherPiece(1, 0, _ROWS, "recv", 0)],
            [],
            {},
            "group 1",
        ),
        "item index": (group, [GatherPiece(0, 2, _ROWS, "recv", 0)], [], {}, "item 2"),
        "source": (group, [GatherPiece(0, 0, _ROWS, "send", 0)], [], {}, "buffer"),
        "target": (group, [], [ScatterPiece(0, 0, _ROWS, "recv", 0)], {}, "buffer"),
        "offset": (group, [GatherPiece(0, 0, _ROWS, "recv", -1)], [], {}, "offset"),
        "ranges": (
            group,
            [GatherPiece(0, 0, ((0, 2), (0, 4), (0, 8)), "recv", 0)],
            [],
            {},
            "two ranges",
        ),
        "outside": (
            group,
            [GatherPiece(0, 0, ((0, 5), (0, 8)), "recv", 0)],
            [],
            {},
            "outside",
        ),
        "item overlap": (
            group,
            [
                GatherPiece(0, 0, ((0, 3), (0, 8)), "recv", 0),
                GatherPiece(0, 0, ((2, 4), (0, 8)), "arena", 0),
            ],
            [],
            {},
            "overlap in their item",
        ),
        "buffer overlap": (
            group,
            [],
            [
                ScatterPiece(0, 0, _ROWS, "rev_send", 0),
                ScatterPiece(0, 1, _ROWS, "rev_send", 31),
            ],
            {},
            "overlap in one buffer",
        ),
        "row order": (
            [ResidentGroup(8161, 8161, 1)],
            [],
            [],
            {"use_normuon": True},
            "warps",
        ),
    }


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(_bad_plans()))
def test_a_bad_plan_gives_a_value_error(name: str) -> None:
    """Do a test of each rule of the constructor."""
    groups, gather_pieces, scatter_pieces, keywords, pattern = _bad_plans()[name]
    with pytest.raises(ValueError, match=pattern):
        ResidentPlan(groups, gather_pieces, scatter_pieces, device="cuda", **keywords)


def _call_case() -> tuple[ResidentPlan, dict, dict]:
    """Give a small NorMuon plan and the valid arguments of a gather and an epilogue.

    Each of the four buffers holds two pieces or more: the first seed from 64 that
    gives such a wave.
    """
    for seed in range(64, 128):
        wave = make_wave(
            [(4, 8, 2), (16, 4, 1)],
            seed=seed,
            local_fraction=0.5,
            local_target_fraction=0.5,
        )
        sources = [piece.source for piece in wave.gather]
        targets = [piece.target for piece in wave.scatter]
        if (
            min(sources.count("recv"), sources.count("arena")) >= 2
            and min(targets.count("rev_send"), targets.count("local")) >= 2
        ):
            break
    plan = make_plan(wave, use_normuon=True)
    buffers = make_buffers(wave, torch.bfloat16, 65)
    gather_arguments = dict(
        recv=buffers.recv,
        arena=buffers.arena,
        out=torch.empty(plan.stack_numel, device="cuda"),
    )
    epilogue_arguments = dict(
        ns_outputs=ns_outputs(wave.groups, torch.bfloat16, 66),
        rev_send=torch.empty(max(plan.rev_send_numel, 1), dtype=torch.bfloat16).cuda(),
        local=torch.empty(max(plan.local_numel, 1), dtype=torch.bfloat16).cuda(),
        states=normuon_states(wave.groups, 67),
        beta2=0.95,
        counts=torch.zeros(2, dtype=torch.int64, device="cuda"),
    )
    return plan, gather_arguments, epilogue_arguments


def _bad_calls() -> dict[str, tuple[str, str, object, str]]:
    """Give the bad arguments of the calls.

    Each value is (call, argument, a function of the valid value, the pattern).
    """
    return {
        "recv dtype": ("gather", "recv", lambda value: value.float(), "bfloat16"),
        "recv size": ("gather", "recv", lambda value: value[:1], "elements or more"),
        "recv on the cpu": ("gather", "recv", lambda value: value.cpu(), "cuda"),
        "recv missing": ("gather", "recv", lambda value: None, "recv must be"),
        "arena missing": ("gather", "arena", lambda value: None, "arena must be"),
        "strided arena": (
            "gather",
            "arena",
            lambda value: value.repeat(2)[::2],
            "contiguous",
        ),
        "out dtype": ("gather", "out", lambda value: value.half(), "float32"),
        "out size": ("gather", "out", lambda value: value[:7], "elements or more"),
        "output count": (
            "epilogue",
            "ns_outputs",
            lambda value: value[:1],
            "NS outputs",
        ),
        "output dtype": (
            "epilogue",
            "ns_outputs",
            lambda value: [value[0].float(), value[1]],
            "bfloat16",
        ),
        "output shape": (
            "epilogue",
            "ns_outputs",
            lambda value: [value[0][:1], value[1]],
            "shape",
        ),
        "output layout": (
            "epilogue",
            "ns_outputs",
            lambda value: [value[0], value[1].contiguous()],
            "contiguous rows",
        ),
        "output type": ("epilogue", "ns_outputs", lambda value: [1, 2], "tensor"),
        "rev_send dtype": (
            "epilogue",
            "rev_send",
            lambda value: value.float(),
            "bfloat16",
        ),
        "local missing": ("epilogue", "local", lambda value: None, "local must be"),
        "state count": ("epilogue", "states", lambda value: value[:1], "one NorMuon"),
        "states missing": ("epilogue", "states", lambda value: None, "one NorMuon"),
        "state shape": (
            "epilogue",
            "states",
            lambda value: [value[0].view(-1), *value[1:]],
            "shape",
        ),
        "state dtype": (
            "epilogue",
            "states",
            lambda value: [value[0].double(), *value[1:]],
            "fp32",
        ),
        "beta2 value": ("epilogue", "beta2", lambda value: "high", "real number"),
        "beta2 count": ("epilogue", "beta2", lambda value: [0.9], "sequence"),
        "beta2 tensor": (
            "epilogue",
            "beta2",
            lambda value: torch.ones(2, device="cuda"),
            "shape",
        ),
        "counts": ("epilogue", "counts", lambda value: value.int(), "int64"),
        "counts missing": ("epilogue", "counts", lambda value: None, "int64"),
    }


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(_bad_calls()))
def test_a_bad_call_gives_a_value_error(name: str) -> None:
    """Do a test of each input rule of a call, after a valid call."""
    plan, gather_arguments, epilogue_arguments = _call_case()
    needs = {
        "local missing": plan.local_numel,
        "arena missing": plan.arena_numel,
        "recv missing": plan.recv_numel,
    }
    assert needs.get(name, 1) > 0, f"the wave of the call case has no {name} piece"
    plan.gather(**gather_arguments)
    plan.epilogue(**epilogue_arguments)
    call, argument, change, pattern = _bad_calls()[name]
    arguments = gather_arguments if call == "gather" else epilogue_arguments
    arguments[argument] = change(arguments[argument])
    with pytest.raises(ValueError, match=pattern):
        getattr(plan, call)(**arguments)


@pytest.mark.gpu
def test_normuon_arguments_to_a_plain_plan_give_a_value_error() -> None:
    """Do a test of the rule of the plain epilogue: no states, beta2 or counts."""
    wave = make_wave([(4, 8, 1)], seed=68)
    plan = make_plan(wave, gather=False)
    outputs = ns_outputs(wave.groups, torch.bfloat16, 69)
    rev_send = torch.empty(max(plan.rev_send_numel, 1), dtype=torch.bfloat16).cuda()
    local = torch.empty(max(plan.local_numel, 1), dtype=torch.bfloat16).cuda()
    with pytest.raises(ValueError, match="use_normuon=False"):
        plan.epilogue(outputs, rev_send, local, beta2=0.95)
