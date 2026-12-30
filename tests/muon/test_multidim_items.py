"""One routed Muon step of a world of 4 ranks on 2-D, 3-D and 4-D params.

The test simulates the four ranks of one step in one process, on one GPU. The items,
the slabs, the pieces and the wave tables of each rank come from the geometry of
``tests/common/routed_step.py``. Three layouts give the slabs: FSDP shards along dim 0
(the chunk rule of DTensor ``Shard(0)``), the ragged flat intervals of CFSDP2, and
these intervals in two EP (or TP) partitions of dim 0. Torch copies between the
buffers of the ranks do the two all-to-all operations of each wave.

For each rank, the plans of ``mockingbird.kernels`` do the step: ``MomentumPack``, the
gather of ``ResidentPlan``, the bf16 ``GroupedNewtonSchulz``, the epilogue of
``ResidentPlan`` (with and without NorMuon) and ``ApplyPlan``. The expected stages of
``routed_step`` do the same step on copies of the same tensors. The two epilogues get
the NS output of the stacks of the plan. The test compares the bits of each stage
output: the send regions and the local pieces of the arena, the stacks, ``rev_send``,
the local update buffer, the NorMuon states, the params, the momenta and the counters.
A NaN equals each other NaN. A second comparison makes sure that each stack holds the
item of the full Nesterov tensor: thus the geometry is correct, not only equal on the
two sides.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

from mockingbird.functional import normuon_shape  # noqa: E402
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
from tests.common.muon_checks import SENTINEL, assert_same_bits  # noqa: E402
from tests.common.routed_step import (  # noqa: E402
    Item,
    Slab,
    View,
    WaveTable,
    covers_exactly,
    fsdp_slabs,
    head_blocks,
    lower,
    ragged_slabs,
    shape_groups,
    wave_table,
)

_WORLD = 4
_GRAD_DTYPE = torch.bfloat16
_STATE_DTYPE = torch.float32
_WIRE_DTYPE = torch.bfloat16
_NS_DTYPE = torch.bfloat16
_STEPS = 2
_LAYOUTS = ("fsdp", "ragged", "ep_ragged")
_SIDES = ("kernels", "expected")  # the plans, and the expected stages

Hypers = dict[int, dict[str, float | bool]]
# (param, view of the local tensor, offset in the buffer) of one apply piece.
ApplyEntry = tuple[int, View, int]


# ── the parameter sets ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class Param:
    """One parameter of a parameter set, and the rule that cuts it into items.

    Attributes:
        name: The name of the parameter
        shape: The logical shape of the parameter
        batch_ndim: The leading dims that index independent matrices
        split_dim: The matrix dim of the head cut: 0 for the rows, 1 for the columns
        heads: The heads along ``split_dim``, or 1 for no cut
        group_size: The heads in one item, or None for the group size of the set
        sub_splits: The sizes that cut each head again, for example its K and V rows
    """

    name: str
    shape: tuple[int, ...]
    batch_ndim: int = 0
    split_dim: int = 0
    heads: int = 1
    group_size: int | None = None
    sub_splits: tuple[int, ...] = ()

    def items(self, param: int, group_size: int, first_id: int) -> list[Item]:
        """Give the items of the parameter, with the item ids from ``first_id``."""
        length = self.shape[self.batch_ndim + self.split_dim]
        size = (self.group_size or group_size) if self.heads > 1 else 1
        blocks = head_blocks(
            length, self.heads, group_size=size, sub_splits=self.sub_splits
        )
        return lower(
            param,
            self.shape,
            batch_ndim=self.batch_ndim,
            split_dim=self.split_dim,
            blocks=blocks,
            first_id=first_id,
        )


@dataclass(frozen=True)
class Case:
    """One parameter set and the schedule of its step.

    Attributes:
        params: The parameters, in the sequence of their param indices
        group_size: The heads in one item, for the params with no group size
        num_waves: The number of waves of the step
    """

    params: tuple[Param, ...]
    group_size: int = 1
    num_waves: int = 1


# Row heads (wq, wk, and wkv_b with sub-splits), column heads (wo), expert stacks
# (E, F, D) and (E, D, F), the fused (E, 2, F, D), an (E, H, m, n) with two batch dims,
# and experts with row heads or column heads in each expert. The FSDP chunks of dim 0
# cut across the head blocks, and give rank 3 no expert of the stacks of 3 and 5
# experts.
_WQ = Param("attention.wq", (90, 40), heads=6)
_WK = Param("attention.wk", (60, 40), heads=4)
_WKV_B = Param("attention.wkv_b", (54, 40), heads=3, sub_splits=(10, 8))
_WO = Param("attention.wo", (70, 72), split_dim=1, heads=6)
_W1 = Param("experts.w1", (5, 40, 24), batch_ndim=1)
_W2 = Param("experts.w2", (5, 24, 40), batch_ndim=1)
_W13 = Param("experts.w13", (3, 2, 40, 24), batch_ndim=2)
_HEADS = Param("attention.heads", (3, 2, 20, 36), batch_ndim=2)
_EXPERT_ROWS = Param(
    "experts.row_heads", (5, 48, 30), batch_ndim=1, heads=4, group_size=1
)
_EXPERT_COLS = Param(
    "experts.col_heads", (5, 30, 48), batch_ndim=1, split_dim=1, heads=4, group_size=2
)
_ALL = (_WQ, _WK, _WKV_B, _WO, _W1, _W2, _W13, _HEADS, _EXPERT_ROWS, _EXPERT_COLS)

_CASES = {
    "row_heads_g1": Case((_WQ, _WK, _WKV_B), group_size=1),
    "row_heads_g2": Case((_WQ, _WK), group_size=2),
    "col_heads_g1": Case((_WO,), group_size=1),
    "col_heads_g2": Case((_WO,), group_size=2),
    "experts": Case((_W1, _W2)),
    "fused_w13": Case((_W13,)),
    "batch2": Case((_HEADS,)),
    "expert_rows": Case((_EXPERT_ROWS,)),
    "expert_cols": Case((_EXPERT_COLS,)),
    "all": Case(_ALL),
    "all_two_waves": Case(_ALL, num_waves=2),
}


# ── the geometry of the world ───────────────────────────────────────────────


@dataclass
class Geometry:
    """The items, the slabs and the wave tables of one step of the world.

    Attributes:
        params: The parameters of the step
        items: The items, in the sequence of their item ids
        slabs: The slab of each rank, for each param index
        tables: The wave tables of each rank: ``tables[rank][wave]``
    """

    params: tuple[Param, ...]
    items: list[Item]
    slabs: dict[int, list[Slab]]
    tables: list[list[WaveTable]]

    @property
    def num_waves(self) -> int:
        """Give the number of waves of the step."""
        return len(self.tables[0])

    def local_shape(self, param: int, rank: int) -> tuple[int, ...]:
        """Give the shape of the local tensor of a param on a rank.

        A ragged local tensor is flat.
        """
        return self.slabs[param][rank].local_shape


def lower_items(case: Case) -> list[Item]:
    """Give the items of the params of a set, with one sequence of item ids."""
    items: list[Item] = []
    for index, param in enumerate(case.params):
        lowered = param.items(index, case.group_size, len(items))
        assert lowered, f"{param.name}: the parameter gives no item"
        items.extend(lowered)
    return items


def make_geometry(case: Case, layout: str, seed: int = 0) -> Geometry:
    """Give the geometry of one step of a parameter set.

    The schedule: in each block shape, the item at position k goes to the wave
    k mod num_waves and to the resident (k div num_waves) mod world. Thus rank 0 is
    the resident of an item of each block shape in each wave. The layout is "fsdp",
    "ragged" (CFSDP2) or "ep_ragged" (CFSDP2 in two EP or TP partitions of dim 0).
    """
    items = lower_items(case)
    rng = random.Random(seed)
    slabs: dict[int, list[Slab]] = {}
    for index, param in enumerate(case.params):
        if layout == "fsdp":
            slabs[index] = fsdp_slabs(param.shape, _WORLD)
        else:
            slabs[index] = ragged_slabs(
                param.shape,
                _WORLD,
                rng,
                partitions=2 if layout == "ep_ragged" else 1,
                empty_last=index % 3 == 2,
            )
        assert covers_exactly(slabs[index], param.shape), slabs[index]
    waves: list[list[Item]] = [[] for _ in range(case.num_waves)]
    residents: dict[int, int] = {}
    for _, group in shape_groups(items):
        for position, item in enumerate(group):
            waves[position % case.num_waves].append(item)
            residents[item.item_id] = (position // case.num_waves) % _WORLD
    tables = [
        [wave_table(wave, slabs, residents, rank, _WORLD) for wave in waves]
        for rank in range(_WORLD)
    ]
    return Geometry(case.params, items, slabs, tables)


# ── the inputs of the plans and of the expected stages for one rank ─────────


@dataclass
class RankLayout:
    """The inputs of the plans and of the expected stages for one rank.

    The arena of MomentumPack holds the send region of each wave, then the local
    pieces of all the waves.

    Attributes:
        shapes: The local shape of each param
        pack: The pieces of MomentumPack
        send_base: The offset of the send region of each wave in the arena
        local_base: The offset of the local pieces in the arena
        arena_numel: The elements of the arena
        groups: The shape groups of each wave, from ``shape_groups``
        gather: The gather pieces of each wave
        scatter: The scatter pieces of each wave
        applies: The apply pieces of each wave, for the buffer "rev_send" (the
            reverse receive buffer) and for "local"
    """

    shapes: list[tuple[int, ...]]
    pack: list[PackPiece] = field(default_factory=list)
    send_base: list[int] = field(default_factory=list)
    local_base: int = 0
    arena_numel: int = 0
    groups: list[list[tuple[tuple[int, int], list[Item]]]] = field(default_factory=list)
    gather: list[list[GatherPiece]] = field(default_factory=list)
    scatter: list[list[ScatterPiece]] = field(default_factory=list)
    applies: list[dict[str, list[ApplyEntry]]] = field(default_factory=list)


def make_layout(geometry: Geometry, rank: int) -> RankLayout:
    """Give the plan inputs and the expected-stage inputs of one rank from its tables.

    A received piece comes from recv in the gather, and its update goes back to its
    owner from the same offset of rev_send. A local piece goes into the arena, and its
    update goes to the local update buffer. The update of each sent piece comes back
    at its send offset of the reverse receive buffer.
    """
    tables = geometry.tables[rank]
    layout = RankLayout(
        [geometry.local_shape(param, rank) for param in range(len(geometry.params))]
    )
    offset = 0
    for table in tables:
        layout.send_base.append(offset)
        layout.pack.extend(
            PackPiece(piece.param, *piece.view, offset + place)
            for piece, place in table.send
        )
        offset += table.send_total
    layout.local_base = offset
    for table in tables:
        groups = shape_groups(table.items)
        places = {
            item.item_id: (group, index)
            for group, (_, group_items) in enumerate(groups)
            for index, item in enumerate(group_items)
        }
        gather: list[GatherPiece] = []
        scatter: list[ScatterPiece] = []
        for piece, place in table.recv:
            group, index = places[piece.item_id]
            gather.append(GatherPiece(group, index, piece.ranges, "recv", place))
            scatter.append(ScatterPiece(group, index, piece.ranges, "rev_send", place))
        for piece, place in table.local:
            group, index = places[piece.item_id]
            layout.pack.append(PackPiece(piece.param, *piece.view, offset))
            gather.append(GatherPiece(group, index, piece.ranges, "arena", offset))
            scatter.append(ScatterPiece(group, index, piece.ranges, "local", place))
            offset += piece.numel
        layout.groups.append(groups)
        layout.gather.append(gather)
        layout.scatter.append(scatter)
        layout.applies.append(
            {
                "rev_send": [
                    (piece.param, piece.view, place) for piece, place in table.send
                ],
                "local": [
                    (piece.param, piece.view, place) for piece, place in table.local
                ],
            }
        )
    layout.arena_numel = offset
    return layout


# ── values and comparisons ──────────────────────────────────────────────────


def random_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    generator: torch.Generator,
    *,
    scale: float = 1.0,
    special: bool = False,
) -> torch.Tensor:
    """Give a CUDA tensor of random values, with some special values if ``special``.

    The special values are NaN, the two infinities and an fp32 subnormal.
    """
    numel = math.prod(shape)
    values = torch.randn(numel, generator=generator) * scale
    if special and numel:
        positions = torch.randint(0, numel, (max(1, numel // 97),), generator=generator)
        specials = torch.tensor([float("nan"), float("inf"), float("-inf"), 1.0e-40])
        choice = torch.randint(0, 4, (positions.numel(),), generator=generator)
        values[positions] = specials[choice]
    return values.view(shape).to(dtype).cuda()


def wire_buffer(numel: int) -> torch.Tensor:
    """Give a wire buffer of ``numel`` elements (1 or more), full of the sentinel."""
    return torch.full((max(numel, 1),), SENTINEL, dtype=_WIRE_DTYPE, device="cuda")


def all_to_all(
    sends: Sequence[torch.Tensor],
    splits: Sequence[Sequence[int]],
    rank: int,
    recv_splits: Sequence[int],
) -> torch.Tensor:
    """Give the receive buffer of one rank, as ``all_to_all_single`` fills it.

    ``sends[src]`` is the send buffer of rank src in the sequence of the destination
    ranks, and ``splits[src]`` gives its element count for each destination. The
    region of each source rank comes after the region of the source rank before it.
    The buffer has one element or more, thus an empty buffer is a valid allocation.
    """
    parts = []
    for src in range(_WORLD):
        if src == rank:
            continue
        start = sum(splits[src][:rank])
        part = sends[src][start : start + splits[src][rank]]
        assert part.numel() == recv_splits[src], (rank, src)
        parts.append(part)
    total = sum(part.numel() for part in parts)
    recv = sends[0].new_empty(max(total, 1))
    if total:
        recv[:total] = torch.cat(parts)
    return recv


def full_tensor(
    geometry: Geometry, nesterov: Sequence[Sequence[torch.Tensor]], param: int
) -> torch.Tensor:
    """Give the full logical tensor of a param from the local tensors of the ranks.

    The ranks of one ragged box hold its flat intervals in rank sequence. The boxes
    (the partitions, or the FSDP slabs) follow each other along dim 0.
    """
    blocks: dict[tuple[tuple[int, int], ...], list[torch.Tensor]] = {}
    for rank, slab in enumerate(geometry.slabs[param]):
        blocks.setdefault(slab.box, []).append(nesterov[rank][param])
    parts = []
    for box, locals_ in sorted(blocks.items(), key=lambda entry: entry[0]):
        slab = next(s for s in geometry.slabs[param] if s.box == box)
        if slab.interval is None:
            parts.extend(locals_)
        else:
            parts.append(torch.cat(locals_).view(slab.extent))
    return torch.cat(parts, dim=0)


# ── the world ───────────────────────────────────────────────────────────────


@dataclass
class Side:
    """The tensors of one side (the plans or the expected stages) of all the ranks.

    Attributes:
        params: The local params: ``params[rank][param]``
        momenta: The local momenta: ``momenta[rank][param]``
        states: The NorMuon states: ``states[rank][wave]``, one for each item of
            the plan, in the sequence of the groups and of their items
    """

    params: list[list[torch.Tensor]]
    momenta: list[list[torch.Tensor]]
    states: list[list[list[torch.Tensor]]]

    def clone(self) -> Side:
        """Give a copy with new storages."""
        return Side(
            [[tensor.clone() for tensor in tensors] for tensors in self.params],
            [[tensor.clone() for tensor in tensors] for tensors in self.momenta],
            [
                [[state.clone() for state in states] for states in waves]
                for waves in self.states
            ],
        )


@dataclass
class RankPlans:
    """The plans of one rank.

    Attributes:
        pack: The MomentumPack of all the waves
        residents: The ResidentPlan of each wave, or None for a wave with no item
        newton_schulz: The GroupedNewtonSchulz of each wave, or None
        applies: The ApplyPlan of each wave, for "rev_send" and for "local"
    """

    pack: MomentumPack
    residents: list[ResidentPlan | None]
    newton_schulz: list[GroupedNewtonSchulz | None]
    applies: list[dict[str, ApplyPlan]]


@dataclass
class World:
    """The geometry, the inputs, the plans and the two sides of one world.

    Attributes:
        geometry: The items, the slabs and the wave tables
        layouts: The plan inputs and the expected-stage inputs of each rank
        plans: The plans of each rank
        sides: The tensors of the plans ("kernels") and of the expected stages
            ("expected")
        hypers: The hyperparameters of each param index
        use_normuon: True for the NorMuon epilogue
    """

    geometry: Geometry
    layouts: list[RankLayout]
    plans: list[RankPlans]
    sides: dict[str, Side]
    hypers: Hypers
    use_normuon: bool


@dataclass
class Step:
    """The buffers and the counters of one step.

    Attributes:
        what: The label of the step in the assert messages
        counts: The two input counters of each rank, for each side
        events: The tripwire counters of each rank, for each side
        arenas: The MomentumPack arena of each rank, for each side
        nesterov: The expected Nesterov tensors of each rank
        full: The full expected Nesterov tensor of each param
    """

    what: str
    counts: dict[str, list[torch.Tensor]]
    events: dict[str, list[torch.Tensor]]
    arenas: dict[str, list[torch.Tensor]] = field(
        default_factory=lambda: {side: [] for side in _SIDES}
    )
    nesterov: list[list[torch.Tensor]] = field(default_factory=list)
    full: list[torch.Tensor] = field(default_factory=list)


def make_side(
    layouts: Sequence[RankLayout], param_dtype: torch.dtype, seed: int
) -> Side:
    """Give random params, momenta and NorMuon states for all the ranks.

    The momenta and the NorMuon states hold some non-finite values, thus the repair
    counts are not zero.
    """
    generator = torch.Generator().manual_seed(seed)
    params, momenta, states = [], [], []
    for layout in layouts:
        params.append(
            [random_tensor(shape, param_dtype, generator) for shape in layout.shapes]
        )
        momenta.append(
            [
                random_tensor(shape, _STATE_DTYPE, generator, scale=1e-2, special=True)
                for shape in layout.shapes
            ]
        )
        waves = []
        for groups in layout.groups:
            wave_states = []
            for block, group_items in groups:
                for _ in group_items:
                    shape = normuon_shape(*block)
                    state = torch.rand(shape, generator=generator) * 2e-3
                    if len(wave_states) % 2 == 0:
                        state.view(-1)[0] = float("nan")
                    wave_states.append(state.cuda())
            waves.append(wave_states)
        states.append(waves)
    return Side(params, momenta, states)


def apply_pieces(
    entries: Sequence[ApplyEntry], params: Sequence[torch.Tensor]
) -> list[tuple[torch.Tensor, int, int, int]]:
    """Give the apply pieces of the entries on the local params of one rank.

    The counter row and the hyperparameter row of a piece are its param index.
    """
    return [
        (view.of(params[param]), place, param, param) for param, view, place in entries
    ]


def make_plans(
    layout: RankLayout, side: Side, rank: int, use_normuon: bool
) -> RankPlans:
    """Give the plans of one rank. The apply targets are views of ``side.params``."""
    pack = MomentumPack(
        layout.shapes,
        layout.pack,
        layout.arena_numel,
        device="cuda",
        grad_dtype=_GRAD_DTYPE,
        state_dtype=_STATE_DTYPE,
        wire_dtype=_WIRE_DTYPE,
    )
    residents: list[ResidentPlan | None] = []
    newton_schulz: list[GroupedNewtonSchulz | None] = []
    applies = []
    for wave, groups in enumerate(layout.groups):
        if groups:
            residents.append(
                ResidentPlan(
                    [ResidentGroup(*block, len(items)) for block, items in groups],
                    layout.gather[wave],
                    layout.scatter[wave],
                    device="cuda",
                    state_dtype=_STATE_DTYPE,
                    wire_dtype=_WIRE_DTYPE,
                    ns_dtype=_NS_DTYPE,
                    use_normuon=use_normuon,
                )
            )
            newton_schulz.append(
                GroupedNewtonSchulz(
                    [NSGroupSpec(*block, len(items)) for block, items in groups],
                    g_dtype=_STATE_DTYPE,
                    out_dtype=_NS_DTYPE,
                )
            )
        else:
            residents.append(None)
            newton_schulz.append(None)
        applies.append(
            {
                buffer: ApplyPlan(
                    [
                        ApplyPiece(*piece)
                        for piece in apply_pieces(entries, side.params[rank])
                    ]
                )
                for buffer, entries in layout.applies[wave].items()
            }
        )
    return RankPlans(pack, residents, newton_schulz, applies)


def make_hypers(num_params: int) -> Hypers:
    """Give the hyperparameters of each param index, with two values of each."""
    return {
        param: {
            "lr": 0.02,
            "weight_decay": 0.002,
            "cautious": param % 2 == 1,
            "muon_beta": (0.95, 0.9)[param % 2],
            "beta2": (0.95, 0.9)[param % 2],
        }
        for param in range(num_params)
    }


def make_world(
    case: Case,
    layout: str,
    *,
    use_normuon: bool,
    param_dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> World:
    """Give the world of one parameter set: the geometry, the plans and the sides."""
    geometry = make_geometry(case, layout, seed)
    layouts = [make_layout(geometry, rank) for rank in range(_WORLD)]
    kernels = make_side(layouts, param_dtype, seed + 1)
    expected = kernels.clone()
    plans = [
        make_plans(layouts[rank], kernels, rank, use_normuon) for rank in range(_WORLD)
    ]
    return World(
        geometry,
        layouts,
        plans,
        {"kernels": kernels, "expected": expected},
        make_hypers(len(case.params)),
        use_normuon,
    )


# ── the stages of one step ──────────────────────────────────────────────────


def momentum_stage(world: World, step: Step, seed: int) -> None:
    """Do the momentum and the pack of each rank on the two sides, and compare.

    The two sides write the send regions and the local pieces into their arenas. The
    expected side also gives the Nesterov tensors.
    """
    geometry, hypers = world.geometry, world.hypers
    num_params = len(geometry.params)
    generator = torch.Generator().manual_seed(seed)
    betas = [hypers[param]["muon_beta"] for param in range(num_params)]
    for rank, layout in enumerate(world.layouts):
        grads = [
            random_tensor(shape, _GRAD_DTYPE, generator, scale=1e-2, special=True)
            for shape in layout.shapes
        ]
        arenas = {side: wire_buffer(layout.arena_numel) for side in _SIDES}
        world.plans[rank].pack(
            grads,
            world.sides["kernels"].momenta[rank],
            betas,
            arenas["kernels"],
            step.counts["kernels"][rank],
            substitute_momentum=False,
        )
        nesterov = routed_step.nesterov_(
            grads,
            world.sides["expected"].momenta[rank],
            betas,
            step.counts["expected"][rank],
            substitute_momentum=False,
        )
        routed_step.pack(nesterov, layout.pack, arenas["expected"])
        for side in _SIDES:
            step.arenas[side].append(arenas[side])
        step.nesterov.append(nesterov)
        tables = geometry.tables[rank]
        regions = [
            (f"wave {wave}: the send region", start, table.send_total)
            for wave, (start, table) in enumerate(
                zip(layout.send_base, tables, strict=True)
            )
        ]
        local_total = layout.arena_numel - layout.local_base
        regions.append(("the local pieces", layout.local_base, local_total))
        for name, start, total in regions:
            part = slice(start, start + total)
            assert_same_bits(
                arenas["kernels"][part],
                arenas["expected"][part],
                f"{step.what}: rank {rank}: {name}",
            )
    step.full = [
        full_tensor(geometry, step.nesterov, param) for param in range(num_params)
    ]


def resident_stage(
    world: World, step: Step, rank: int, wave: int, recv: dict[str, torch.Tensor]
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Do the gather, the NS and the epilogue of one rank, and compare the outputs.

    Give (rev_send, the local update buffer) of each side.
    """
    label = f"{step.what}: rank {rank} wave {wave}"
    table = world.geometry.tables[rank][wave]
    layout = world.layouts[rank]
    plans = world.plans[rank]
    kernels, expected = world.sides["kernels"], world.sides["expected"]
    outputs = {
        side: (wire_buffer(table.recv_total), wire_buffer(table.local_total))
        for side in _SIDES
    }
    groups = layout.groups[wave]
    if not groups:
        return outputs
    resident_groups = [ResidentGroup(*block, len(items)) for block, items in groups]
    beta2 = [
        world.hypers[item.param]["beta2"]
        for _, group_items in groups
        for item in group_items
    ]

    # ── the plans
    plan = plans.residents[wave]
    stack_buffer = torch.full(
        (plan.stack_numel,), SENTINEL, dtype=_STATE_DTYPE, device="cuda"
    )
    stacks = plan.gather(recv["kernels"], step.arenas["kernels"][rank], stack_buffer)
    stacks = [stack.clone() for stack in stacks]
    ns_outputs = plans.newton_schulz[wave](stacks)
    normuon = (
        dict(
            states=kernels.states[rank][wave],
            beta2=beta2,
            counts=step.counts["kernels"][rank],
        )
        if world.use_normuon
        else {}
    )
    plan.epilogue(ns_outputs, *outputs["kernels"], **normuon)

    # ── the expected stages, on the NS output of the plan
    sources = {"recv": recv["expected"], "arena": step.arenas["expected"][rank]}
    expected_stacks = routed_step.gather(
        resident_groups, layout.gather[wave], sources, _STATE_DTYPE
    )
    rev_send, local = outputs["expected"]
    states = expected.states[rank][wave]
    routed_step.scatter(
        resident_groups,
        layout.scatter[wave],
        ns_outputs,
        {"rev_send": rev_send, "local": local},
        dtype=_STATE_DTYPE,
        counts=step.counts["expected"][rank],
        states=states if world.use_normuon else None,
        beta2=beta2,
    )

    # ── the comparisons, in the sequence of the stages
    for index, (got, want) in enumerate(zip(stacks, expected_stacks, strict=True)):
        assert_same_bits(got, want, f"{label}: stack {index}")
    for index, ((_, group_items), stack) in enumerate(zip(groups, stacks, strict=True)):
        for position, item in enumerate(group_items):
            matrix = step.full[item.param][item.slices].reshape(item.block_shape)
            assert_same_bits(
                stack[position],
                matrix.to(_WIRE_DTYPE).to(_STATE_DTYPE),
                f"{label}: stack {index} item {item.item_id} of param {item.param} "
                "against the full Nesterov tensor",
            )
    assert_same_bits(outputs["kernels"][0], rev_send, f"{label}: rev_send")
    assert_same_bits(outputs["kernels"][1], local, f"{label}: the local update buffer")
    if world.use_normuon:
        pairs = zip(kernels.states[rank][wave], states, strict=True)
        for index, (got, want) in enumerate(pairs):
            assert_same_bits(got, want, f"{label}: NorMuon state {index}")
    return outputs


def apply_stage(
    world: World,
    step: Step,
    rank: int,
    wave: int,
    buffers: dict[str, dict[str, torch.Tensor]],
) -> None:
    """Apply the returned pieces and the local pieces of one rank, on the two sides.

    ``buffers[side]`` holds the reverse receive buffer ("rev_send") and the local
    update buffer ("local") of the side.
    """
    layout = world.layouts[rank]
    hypers = [
        (values["lr"], values["weight_decay"], values["cautious"])
        for _, values in sorted(world.hypers.items())
    ]
    for name, entries in layout.applies[wave].items():
        plan = world.plans[rank].applies[wave][name]
        indices = range(plan.num_params)
        plan(
            buffers["kernels"][name],
            step.events["kernels"][rank],
            **{
                key: [world.hypers[param][key] for param in indices]
                for key in ("lr", "weight_decay", "cautious")
            },
        )
        routed_step.apply(
            apply_pieces(entries, world.sides["expected"].params[rank]),
            buffers["expected"][name],
            hypers,
            step.events["expected"][rank],
        )


def do_step(world: World, seed: int, what: str) -> None:
    """Do one step of the world with the plans and with the expected stages.

    The comparisons go in the sequence of the stages, thus the first failure tells
    the stage. The sides of the world change in place.
    """
    geometry = world.geometry
    num_params = len(geometry.params)

    def zeros(numel: int) -> list[torch.Tensor]:
        """Give one int64 counter tensor of ``numel`` zeros for each rank."""
        return [
            torch.zeros(numel, dtype=torch.int64, device="cuda") for _ in range(_WORLD)
        ]

    step = Step(
        what,
        counts={side: zeros(2) for side in _SIDES},
        events={side: zeros(num_params) for side in _SIDES},
    )
    momentum_stage(world, step, seed)
    for wave in range(geometry.num_waves):
        tables = [geometry.tables[rank][wave] for rank in range(_WORLD)]
        send_splits = [table.send_splits for table in tables]
        starts = [world.layouts[rank].send_base[wave] for rank in range(_WORLD)]
        sends = {
            side: [
                step.arenas[side][rank][start : start + table.send_total]
                for rank, (start, table) in enumerate(zip(starts, tables, strict=True))
            ]
            for side in _SIDES
        }
        resident = [
            resident_stage(
                world,
                step,
                rank,
                wave,
                {
                    side: all_to_all(
                        sends[side], send_splits, rank, tables[rank].recv_splits
                    )
                    for side in _SIDES
                },
            )
            for rank in range(_WORLD)
        ]
        # The reverse all-to-all is the transpose of the forward one.
        reverse_splits = [table.recv_splits for table in tables]
        for rank in range(_WORLD):
            buffers = {
                side: {
                    "rev_send": all_to_all(
                        [resident[src][side][0] for src in range(_WORLD)],
                        reverse_splits,
                        rank,
                        tables[rank].send_splits,
                    ),
                    "local": resident[rank][side][1],
                }
                for side in _SIDES
            }
            apply_stage(world, step, rank, wave, buffers)

    kernels, expected = world.sides["kernels"], world.sides["expected"]
    for rank in range(_WORLD):
        for name, got_tensors, want_tensors in (
            ("param", kernels.params[rank], expected.params[rank]),
            ("momentum", kernels.momenta[rank], expected.momenta[rank]),
        ):
            pairs = zip(got_tensors, want_tensors, strict=True)
            for param, (got, want) in enumerate(pairs):
                assert_same_bits(got, want, f"{what}: rank {rank}: {name} {param}")
        for name, counters in (("counts", step.counts), ("events", step.events)):
            got, want = counters["kernels"][rank], counters["expected"][rank]
            assert torch.equal(got, want), (
                f"{what}: rank {rank}: {name} {got.tolist()} != {want.tolist()}"
            )
    assert any(int(count.sum()) for count in step.counts["kernels"]), (
        f"{what}: the repair counts are all zero"
    )


def check_world(
    case: Case,
    layout: str,
    *,
    use_normuon: bool,
    param_dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> None:
    """Do ``_STEPS`` steps of a world with the plans and the expected stages."""
    world = make_world(
        case, layout, use_normuon=use_normuon, param_dtype=param_dtype, seed=seed
    )
    for step in range(_STEPS):
        do_step(world, seed + 10 * step + 2, f"step {step}")


# ── tests ───────────────────────────────────────────────────────────────────


def _partial_row(geometry: Geometry, rank: int) -> bool:
    """Give True if a piece of the tables of a rank is one row of an item of more rows.

    Only a cut of a flat interval inside a row gives such a piece. The pieces are
    those that the rank sends, receives or holds as local pieces.
    """
    for table in geometry.tables[rank]:
        for piece, _ in table.send + table.recv + table.local:
            row0, row1 = piece.ranges[-2]
            if row1 - row0 == 1 and geometry.items[piece.item_id].block_shape[0] > 1:
                return True
    return False


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("case", list(_CASES))
def test_rank_0_holds_items_and_pieces_of_each_kind(case: str, layout: str) -> None:
    """Make sure that the step of rank 0 is not empty in each parameter set.

    Rank 0 is the resident of an item of each block shape in each wave. It receives
    pieces from other ranks, and it holds pieces of items of other residents. With the
    ragged slabs, a piece of rank 0 is a part of one row. With the EP partitions, the
    slab of rank 2 starts after dim 0 index 0. The extent of each item has the size 1
    for each leading dim, and the block shape for the last two dims.
    """
    geometry = make_geometry(_CASES[case], layout)
    shapes = {item.block_shape for item in geometry.items}
    for wave, table in enumerate(geometry.tables[0]):
        assert {item.block_shape for item in table.items} == shapes, wave
    assert any(table.recv for table in geometry.tables[0])
    assert any(table.send for table in geometry.tables[0])
    if layout != "fsdp":
        assert _partial_row(geometry, 0)
    if layout == "ep_ragged":
        assert all(slabs[2].box[0][0] > 0 for slabs in geometry.slabs.values())
    for item in geometry.items:
        extent = item.extent
        assert extent[:-2] == (1,) * (len(extent) - 2), item
        assert extent[-2:] == item.block_shape, item


def test_the_items_of_each_parameter_kind() -> None:
    """Do a test of the lowering: the count and the block shape of the items.

    The head cuts follow the rows or the columns, the sub-splits cut each head, and
    the batch dims give one item for each index.
    """
    expected = {
        _WQ: (6, {(15, 40)}),
        _WK: (4, {(15, 40)}),
        _WKV_B: (6, {(10, 40), (8, 40)}),
        _WO: (6, {(70, 12)}),
        _W1: (5, {(40, 24)}),
        _W2: (5, {(24, 40)}),
        _W13: (6, {(40, 24)}),
        _HEADS: (6, {(20, 36)}),
        _EXPERT_ROWS: (20, {(12, 30)}),
        _EXPERT_COLS: (10, {(30, 24)}),
    }
    for param, (count, shapes) in expected.items():
        items = param.items(0, 1, 0)
        assert len(items) == count, param.name
        assert {item.block_shape for item in items} == shapes, param.name
        total = sum(math.prod(item.extent) for item in items)
        assert total == math.prod(param.shape), param.name
    assert {item.block_shape for item in _WQ.items(0, 2, 0)} == {(30, 40)}
    assert {item.block_shape for item in _WO.items(0, 2, 0)} == {(70, 24)}


def _return_stacks(
    layout: RankLayout, wave: int, stacks: Sequence[torch.Tensor], table: WaveTable
) -> dict[str, torch.Tensor]:
    """Give rev_send and the local update buffer of a resident with no update.

    Each scatter piece copies its rectangle of the stack, with no change.
    """
    buffers = {
        "rev_send": torch.zeros(max(table.recv_total, 1)),
        "local": torch.zeros(max(table.local_total, 1)),
    }
    for piece in layout.scatter[wave]:
        (row0, row1), (col0, col1) = piece.ranges[-2:]
        block = stacks[piece.group][piece.item, row0:row1, col0:col1]
        start = piece.offset
        buffers[piece.target][start : start + block.numel()] = block.reshape(-1)
    return buffers


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("case", ["all", "all_two_waves"])
def test_the_reverse_routing_inverts_the_forward_routing(
    case: str, layout: str
) -> None:
    """Make sure that each piece comes back to its place: a step with no update.

    The local tensors of each rank go to the residents in the forward all-to-all.
    Each resident sends its stacks back with no change, and each rank writes the
    returned pieces into new local tensors. Then each element gets one write, and the
    new tensors equal the first tensors.
    """
    geometry = make_geometry(_CASES[case], layout)
    layouts = [make_layout(geometry, rank) for rank in range(_WORLD)]
    generator = torch.Generator().manual_seed(3)
    sources = [
        [torch.randn(shape, generator=generator) for shape in rank_layout.shapes]
        for rank_layout in layouts
    ]
    results = [
        [torch.full(shape, float("nan")) for shape in rank_layout.shapes]
        for rank_layout in layouts
    ]
    arenas = []
    for rank_layout, tensors in zip(layouts, sources, strict=True):
        arena = torch.zeros(max(rank_layout.arena_numel, 1))
        routed_step.pack(tensors, rank_layout.pack, arena)
        arenas.append(arena)
    for wave in range(geometry.num_waves):
        tables = [geometry.tables[rank][wave] for rank in range(_WORLD)]
        starts = [rank_layout.send_base[wave] for rank_layout in layouts]
        sends = [
            arenas[rank][start : start + tables[rank].send_total]
            for rank, start in enumerate(starts)
        ]
        returned = []
        for rank, rank_layout in enumerate(layouts):
            recv = all_to_all(
                sends,
                [table.send_splits for table in tables],
                rank,
                tables[rank].recv_splits,
            )
            groups = [
                ResidentGroup(*block, len(items))
                for block, items in rank_layout.groups[wave]
            ]
            stacks = routed_step.gather(
                groups,
                rank_layout.gather[wave],
                {"recv": recv, "arena": arenas[rank]},
                torch.float32,
            )
            returned.append(_return_stacks(rank_layout, wave, stacks, tables[rank]))
        for rank, rank_layout in enumerate(layouts):
            buffers = {
                "rev_send": all_to_all(
                    [buffers["rev_send"] for buffers in returned],
                    [table.recv_splits for table in tables],
                    rank,
                    tables[rank].send_splits,
                ),
                "local": returned[rank]["local"],
            }
            for name, entries in rank_layout.applies[wave].items():
                for param, view, place in entries:
                    target = view.of(results[rank][param])
                    assert bool(target.isnan().all()), (rank, param, "two writes")
                    values = buffers[name][place : place + view.numel]
                    target.copy_(values.view(view.shape))
    for rank in range(_WORLD):
        pairs = zip(results[rank], sources[rank], strict=True)
        for param, (got, want) in enumerate(pairs):
            assert torch.equal(got, want), f"rank {rank}: param {param}"


@pytest.mark.gpu
@pytest.mark.parametrize("use_normuon", [False, True])
@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("case", list(_CASES))
def test_one_step_of_each_parameter_set_gives_the_expected_bits(
    case: str, layout: str, use_normuon: bool
) -> None:
    """Do a test of the four plans on one parameter set, for all the ranks."""
    check_world(_CASES[case], layout, use_normuon=use_normuon)


@pytest.mark.gpu
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_bf16_params_give_the_expected_bits(layout: str) -> None:
    """Do a test of the step with bf16 params and all the parameter kinds.

    A bf16 target that is not contiguous takes the cautious formula with a rounding
    after each op, thus the layout of each N-D target has an effect on the bits.
    """
    check_world(_CASES["all"], layout, use_normuon=True, param_dtype=torch.bfloat16)
