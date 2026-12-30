"""Measure the Muon kernels of mockingbird against the torch form of the same step.

The script builds the routed Muon step of one rank that sends to itself: the send
arena is also the receive buffer, thus no communication is necessary. It measures
each stage of the step two times. The torch column runs the stages of
``mockingbird.functional`` and a plain bf16 Newton-Schulz iteration with cuBLAS
calls (:func:`plain_ns`), with the layout code of this script. The kernels column
is ``mockingbird.kernels``.

The workload
------------
The workload is the resident work of rank 0: the shape groups of ``WORKLOAD``, with
an fp32 state, a bf16 wire and cautious weight decay. Each shape group is one
parameter of batch x rows rows, and each item is one block of rows of it.

The rows of each parameter go into ``--ranks`` shards, as FSDP shards dim 0. A piece
is the part of one item in one shard. A piece of shard 0 is a local piece: it goes
through the local part of the send arena and through the local update buffer. A
different piece goes through the send region of its wave and through ``rev_send``.
Each piece holds full rows, thus each target of the apply is contiguous.

The items go into ``--waves`` waves by bytes: the largest item first, each item into
the wave that has the smallest number of bytes.

The stages
----------
- The momentum, Nesterov and the pack of one step, for all the waves
- The gather of each wave, and of all the waves
- The Newton-Schulz (NS) iteration of each wave and of all the waves, against
  :func:`plain_ns`: the bf16 NS and the fp16 NS with its two
  scalings, "default" and "robust". Each one has a row for the Triton levels
  (``gemm="triton"``), the WS levels (``gemm="ws"``) and ``gemm="auto"``
- The epilogue, plain and NorMuon, for all the waves
- The apply, for all the waves
- The full step in eager mode, and the kernels of the full step in one CUDA graph.

Some rows do not compare the same work:

- The kernel pack also writes the local pieces in the wire dtype. The torch column
  does that conversion in its gather.
- The torch NS has the normalization of the specification
  (``ns_bf16_spec.normalize``), then three bf16 cuBLAS calls in each step. It has
  no split of a·X + B X, and cuBLAS can split k. Thus it does not give the bits of
  the kernels for each shape.
- The fp16 NS has an fp32 output. Its default scaling has the 5 base steps of the
  bf16 NS. Its robust scaling has the 6 steps of CERT6_ROBUST and the fp8 split
  storage of X in the steps 1 to 3. The torch NS has 5 steps.

The method
----------
CUDA events give the time of each call. A row gives the median of ``--iters`` calls
after ``--warmup`` calls. The kernel rows of the NS take their calls in turns: round
r calls each NS row one time, in a random order with the seed r. The NS runs at the
power limit of the GPU, thus its clock depends on the work before a call. In a
sequence of rows, a later row gets a lower clock, also for the same plan. With
``--flush-l2``, a write of a 256 MB buffer comes before each call, thus a call does
not find its data in the L2 cache. The events of a call also include the time that
the GPU waits for the host. For the torch code, that time is the launch cost of
eager mode.

The profiler of torch counts the kernels, the copies and the memsets of one call.
For a CUDA graph, the count is the node count of the graph.

Before the measurements, the script does one NorMuon step from one state with the
torch code, with the eager kernels and with the CUDA graph, and compares the bits.
In this check, the NS of the torch code is ``ns_bf16`` of the bf16 specification
``tests/common/ns_bf16_spec.py``, because the plain torch NS does not give the bits
of the kernels for each shape. No timed row calls ``ns_bf16``. The two columns use
the input policy "repair": a non-finite gradient value becomes the momentum value.

Run::

    python benchmarks/bench_muon.py
    python benchmarks/bench_muon.py --sm-budget 116 --flush-l2 --iters 20
"""

from __future__ import annotations

import argparse
import ctypes
import functools
import random
import statistics
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import triton
from _bootstrap import REPO_ROOT, ensure_mockingbird_importable
from torch.autograd import DeviceType

# The imports of mockingbird and of the specification below need these two paths.
ensure_mockingbird_importable()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.common.ns_bf16_spec import normalize, ns_bf16, schedule  # noqa: E402

from mockingbird import functional  # noqa: E402
from mockingbird.kernels import (  # noqa: E402
    ApplyPiece,
    ApplyPlan,
    GatherPiece,
    GroupedNewtonSchulz,
    GroupedNewtonSchulzFp16,
    MomentumPack,
    NSGroupSpec,
    PackPiece,
    ResidentGroup,
    ResidentPlan,
    ScatterPiece,
)

# ── constants ───────────────────────────────────────────────────────────────

# The shape groups of rank 0: (rows, cols, batch).
WORKLOAD: tuple[tuple[int, int, int], ...] = (
    (1408, 2048, 32),
    (2048, 1408, 32),
    (2816, 2048, 2),
    (10944, 2048, 1),
    (192, 2048, 32),
    (2048, 192, 32),
    (128, 512, 64),
    (192, 512, 32),
)
STATE_DTYPE = torch.float32
WIRE_DTYPE = torch.bfloat16
GRAD_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
NUM_ITERS = 5
MUON_BETA = 0.95
BETA2 = 0.95
LR = 0.02
# The effective weight decay of the apply: the weight decay 0.1 times lr.
WEIGHT_DECAY = 0.1 * LR
# Each region of the send arena starts on this element boundary.
ALIGN = 128
FLUSH_BYTES = 256 * 2**20
PARAM_SCALE = 2e-2
MOMENTUM_SCALE = 1e-2
GRAD_SCALE = 1e-2
STATE_SCALE = 2e-3
# The NS variants of the table: the gemm of GroupedNewtonSchulz, or a key of
# FP16_VARIANTS for GroupedNewtonSchulzFp16.
NS_VARIANTS = {
    "triton": "bf16 Triton",
    "ws": "bf16 WS",
    "auto": "bf16 auto",
    "fp16_default_triton": "fp16 default Triton",
    "fp16_default_ws": "fp16 default WS",
    "fp16_default": "fp16 default auto",
    "fp16_robust_triton": "fp16 robust Triton",
    "fp16_robust_ws": "fp16 robust WS",
    "fp16_robust": "fp16 robust auto",
}
# The (scaling, gemm) of each fp16 variant. The keys with no gemm have the preset
# gemm of GroupedNewtonSchulzFp16, "auto".
FP16_VARIANTS = {
    "fp16_default_triton": ("default", "triton"),
    "fp16_default_ws": ("default", "ws"),
    "fp16_default": ("default", "auto"),
    "fp16_robust_triton": ("robust", "triton"),
    "fp16_robust_ws": ("robust", "ws"),
    "fp16_robust": ("robust", "auto"),
}


# ── the workload ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Item:
    """One matrix of the workload: ``rows`` rows of one parameter from ``origin``."""

    param: int
    origin: int
    rows: int
    cols: int

    @property
    def numel(self) -> int:
        """Give the element count of the item."""
        return self.rows * self.cols


class Piece(NamedTuple):
    """One piece of one item: full rows of its parameter, in one shard.

    The kernel plans and the torch column read the layout of the step from the
    pieces.

    Attributes:
        group: The index of the shape group in the wave
        item: The index of the item in its group
        param: The index of the parameter
        item_rows: The (first, end) rows of the piece in the item
        param_rows: The (first, end) rows of the piece in the parameter
        cols: The columns of the item and of the parameter
        local: True for a piece of shard 0
        send_offset: The element offset of the piece in the send region of the
            wave. 0 for a local piece: it has no place in the send region
        update_offset: The element offset of the update of the piece in
            ``rev_send``, or in the local update buffer for a local piece
    """

    group: int
    item: int
    param: int
    item_rows: tuple[int, int]
    param_rows: tuple[int, int]
    cols: int
    local: bool
    send_offset: int
    update_offset: int

    @property
    def shape(self) -> tuple[int, int]:
        """Give the (rows, cols) of the piece."""
        return (self.item_rows[1] - self.item_rows[0], self.cols)

    @property
    def numel(self) -> int:
        """Give the element count of the piece."""
        return (self.item_rows[1] - self.item_rows[0]) * self.cols

    @property
    def ranges(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Give the ranges of the piece in its item, as the kernel plans take them."""
        return (self.item_rows, (0, self.cols))


@dataclass
class Wave:
    """The pieces of one wave, for the kernel plans and for the torch column.

    Attributes:
        groups: The shape groups, sorted by shape
        items: The items of each group
        send_base: The first element of the send region of the wave in the arena
        pieces: The pieces of all the items of the wave
        gather: The gather pieces of the ResidentPlan
        scatter: The scatter pieces of the ResidentPlan
        send_total: The elements of the send region
        rev_send_numel: The elements of rev_send
        local_numel: The elements of the local update buffer
    """

    groups: list[ResidentGroup]
    items: list[list[Item]]
    send_base: int
    pieces: list[Piece] = field(default_factory=list)
    gather: list[GatherPiece] = field(default_factory=list)
    scatter: list[ScatterPiece] = field(default_factory=list)
    send_total: int = 0
    rev_send_numel: int = 0
    local_numel: int = 0

    @property
    def first_items(self) -> list[int]:
        """Give the index of the first item of each group in the items of the wave."""
        firsts, count = [], 0
        for group in self.groups:
            firsts.append(count)
            count += group.batch
        return firsts


def align(offset: int) -> int:
    """Give the first multiple of ALIGN at or after ``offset``."""
    return -(-offset // ALIGN) * ALIGN


def workload_items() -> list[Item]:
    """Give the items of WORKLOAD, in the order of the groups. O(items)."""
    return [
        Item(param, index * rows, rows, cols)
        for param, (rows, cols, batch) in enumerate(WORKLOAD)
        for index in range(batch)
    ]


def split_waves(items: Sequence[Item], num_waves: int) -> list[list[Item]]:
    """Divide the items between the waves by bytes.

    The largest item goes first. Each item goes into the first wave that has the
    smallest number of bytes. Two items of one size keep their order. A wave with
    no item goes away. O(items · (log items + waves)).
    """
    loads = [0] * num_waves
    waves: list[list[Item]] = [[] for _ in range(num_waves)]
    for item in sorted(items, key=lambda item: item.numel, reverse=True):
        lightest = min(range(num_waves), key=loads.__getitem__)
        waves[lightest].append(item)
        loads[lightest] += item.numel
    return [wave for wave in waves if wave]


def item_pieces(item: Item, shard_rows: int) -> list[tuple[int, int, bool]]:
    """Give the pieces of an item: (first row, end row, local), in item rows.

    A piece is the part of the item in one shard of ``shard_rows`` rows of its
    parameter. The piece in shard 0 is local. O(pieces).
    """
    end = item.origin + item.rows
    pieces = []
    for start in range(item.origin // shard_rows * shard_rows, end, shard_rows):
        first, last = max(start, item.origin), min(start + shard_rows, end)
        pieces.append((first - item.origin, last - item.origin, start == 0))
    return pieces


def new_wave(items: Sequence[Item], send_base: int) -> Wave:
    """Give an empty wave of the shape groups of ``items``. O(items log items)."""
    by_shape: dict[tuple[int, int], list[Item]] = {}
    for item in items:
        by_shape.setdefault((item.rows, item.cols), []).append(item)
    ordered = sorted(by_shape.items())
    return Wave(
        groups=[
            ResidentGroup(rows, cols, len(group)) for (rows, cols), group in ordered
        ],
        items=[group for _, group in ordered],
        send_base=send_base,
    )


def add_item(
    wave: Wave,
    group: int,
    index: int,
    item: Item,
    shard_rows: int,
    pack: list[tuple[int, int, int, int]],
    pending: list[tuple[Wave, Piece]],
) -> None:
    """Add the pieces of one item to the wave and to the pack.

    A send piece gets its place in the send region of the wave. A local piece waits
    in ``pending`` for its place in the local region of the arena. O(pieces).
    """
    for first, end, local in item_pieces(item, shard_rows):
        param_rows = (item.origin + first, item.origin + end)
        numel = (end - first) * item.cols
        if local:
            send_offset, target, update_offset = 0, "local", wave.local_numel
            wave.local_numel += numel
        else:
            send_offset, target = wave.send_total, "rev_send"
            update_offset = wave.rev_send_numel
            wave.send_total += numel
            wave.rev_send_numel += numel
        piece = Piece(
            group,
            index,
            item.param,
            (first, end),
            param_rows,
            item.cols,
            local,
            send_offset,
            update_offset,
        )
        if local:
            pending.append((wave, piece))
        else:
            wave.gather.append(
                GatherPiece(group, index, piece.ranges, "recv", send_offset)
            )
            pack.append((item.param, *param_rows, wave.send_base + send_offset))
        wave.scatter.append(
            ScatterPiece(group, index, piece.ranges, target, update_offset)
        )
        wave.pieces.append(piece)


def build_waves(
    num_waves: int, ranks: int
) -> tuple[list[Wave], list[tuple[int, int, int, int]], int]:
    """Give the waves, the pack pieces and the element count of the send arena.

    The arena holds the send region of each wave, then the local pieces of all the
    waves. Each region starts on ALIGN. A pack piece is (param, first row, end row,
    offset in the arena). O(pieces).
    """
    shard_rows = [-(-rows * batch // ranks) for rows, _, batch in WORKLOAD]
    waves: list[Wave] = []
    pack: list[tuple[int, int, int, int]] = []
    pending: list[tuple[Wave, Piece]] = []
    position = 0
    for wave_items in split_waves(workload_items(), num_waves):
        wave = new_wave(wave_items, position)
        for group, members in enumerate(wave.items):
            for index, item in enumerate(members):
                add_item(
                    wave, group, index, item, shard_rows[item.param], pack, pending
                )
        position = align(wave.send_base + wave.send_total)
        waves.append(wave)
    for wave, piece in pending:
        wave.gather.append(
            GatherPiece(piece.group, piece.item, piece.ranges, "arena", position)
        )
        pack.append((piece.param, *piece.param_rows, position))
        position += piece.numel
    return waves, pack, max(position, ALIGN)


# ── the state ───────────────────────────────────────────────────────────────


@dataclass
class State:
    """The tensors that a step changes. The torch code and the kernels have one each.

    Attributes:
        params: The fp32 parameters
        momenta: The momenta, of the state dtype
        normuon: The NorMuon state of each item of each wave, in the order of the
            groups of the wave and of their items
        counts: The two input counters
        events: The tripwire counter of each parameter
    """

    params: list[torch.Tensor]
    momenta: list[torch.Tensor]
    normuon: list[list[torch.Tensor]]
    counts: torch.Tensor
    events: torch.Tensor

    def tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Give each tensor of the state with its name."""
        for index, param in enumerate(self.params):
            yield f"param {index}", param
        for index, momentum in enumerate(self.momenta):
            yield f"momentum {index}", momentum
        for wave, states in enumerate(self.normuon):
            for index, state in enumerate(states):
                yield f"NorMuon state {index} of wave {wave}", state
        yield "counts", self.counts
        yield "events", self.events

    def clone(self) -> State:
        """Give a copy of the state in new tensors. O(elements)."""
        return State(
            [param.clone() for param in self.params],
            [momentum.clone() for momentum in self.momenta],
            [[state.clone() for state in states] for states in self.normuon],
            self.counts.clone(),
            self.events.clone(),
        )

    def copy_(self, other: State) -> None:
        """Copy the values of ``other`` into the tensors of this state. O(elements)."""
        for (_, mine), (_, theirs) in zip(self.tensors(), other.tensors(), strict=True):
            mine.copy_(theirs)


def make_state(
    waves: Sequence[Wave], device: torch.device, generator: torch.Generator
) -> State:
    """Give a state of random values for the workload. O(elements)."""
    params, momenta = [], []
    for rows, cols, batch in WORKLOAD:
        shape = (rows * batch, cols)
        params.append(
            torch.randn(shape, device=device, generator=generator).mul_(PARAM_SCALE)
        )
        momenta.append(
            torch.randn(shape, device=device, generator=generator).mul_(MOMENTUM_SCALE)
        )
    normuon = []
    for wave in waves:
        states = []
        for group in wave.groups:
            shape = functional.normuon_shape(group.rows, group.cols)
            states += [
                torch.rand(shape, device=device, generator=generator).mul_(STATE_SCALE)
                for _ in range(group.batch)
            ]
        normuon.append(states)
    counts = torch.zeros(2, dtype=torch.int64, device=device)
    events = torch.zeros(len(WORKLOAD), dtype=torch.int64, device=device)
    return State(params, momenta, normuon, counts, events)


# ── the plans ───────────────────────────────────────────────────────────────


@dataclass
class WavePlans:
    """The kernel plans and the buffers of one wave.

    Attributes:
        plain: The ResidentPlan with no NorMuon
        normuon: The ResidentPlan with NorMuon
        ns: The NS plan of the full step
        applies: (ApplyPlan, update buffer) for rev_send and for the local buffer
        recv: The send region of the wave: a view of the arena
        stack: The stack buffer of the gather
        rev_send: The reverse buffer
        local: The local update buffer, or None if the wave has no local piece
    """

    plain: ResidentPlan
    normuon: ResidentPlan
    ns: GroupedNewtonSchulz
    applies: list[tuple[ApplyPlan, torch.Tensor]]
    recv: torch.Tensor
    stack: torch.Tensor
    rev_send: torch.Tensor
    local: torch.Tensor | None


@dataclass
class Bench:
    """The workload, the two states, the kernel plans and the arena of one run.

    Attributes:
        device: The CUDA device
        budget: The SM budget of the kernel plans
        waves: The waves of the step
        grads: The gradient of each parameter. The two columns only read it
        kernel: The state of the kernels
        torch_state: The state of the torch column
        pack: The MomentumPack of all the waves
        arena: The send arena: the send regions, then the local pieces
        plans: The kernel plans of each wave
    """

    device: torch.device
    budget: int | None
    waves: list[Wave]
    grads: list[torch.Tensor]
    kernel: State
    torch_state: State
    pack: MomentumPack
    arena: torch.Tensor
    plans: list[WavePlans]

    @property
    def betas(self) -> list[float]:
        """Give the muon_beta of each parameter."""
        return [MUON_BETA] * len(WORKLOAD)


def build_wave_plans(
    wave: Wave, kernel: State, arena: torch.Tensor, budget: int | None, gemm: str
) -> WavePlans:
    """Build the kernel plans and the buffers of one wave.

    The constructor of the NS plan does a probe, which synchronizes the host.
    """
    device = arena.device
    plain, normuon = (
        ResidentPlan(
            wave.groups,
            wave.gather,
            wave.scatter,
            device=device,
            state_dtype=STATE_DTYPE,
            wire_dtype=WIRE_DTYPE,
            use_normuon=use_normuon,
            sm_budget=budget,
        )
        for use_normuon in (False, True)
    )
    rev_send = torch.empty(max(wave.rev_send_numel, 1), dtype=WIRE_DTYPE, device=device)
    local = (
        torch.empty(wave.local_numel, dtype=WIRE_DTYPE, device=device)
        if wave.local_numel
        else None
    )
    applies = []
    for is_local, buffer in ((False, rev_send), (True, local)):
        pieces = [
            ApplyPiece(
                kernel.params[piece.param][slice(*piece.param_rows)],
                piece.update_offset,
                piece.param,
                piece.param,
            )
            for piece in wave.pieces
            if piece.local == is_local
        ]
        if pieces and buffer is not None:
            applies.append((ApplyPlan(pieces, sm_budget=budget), buffer))
    return WavePlans(
        plain=plain,
        normuon=normuon,
        ns=build_ns(wave, gemm, budget, device),
        applies=applies,
        recv=arena[wave.send_base : wave.send_base + wave.send_total],
        stack=torch.empty(plain.stack_numel, dtype=STATE_DTYPE, device=device),
        rev_send=rev_send,
        local=local,
    )


def build_ns(
    wave: Wave, variant: str, budget: int | None, device: torch.device
) -> GroupedNewtonSchulz | GroupedNewtonSchulzFp16:
    """Build the NS plan of one wave for a key of NS_VARIANTS.

    Raises:
        ValueError: If the device or Triton has no kernels for the variant
    """
    specs = [NSGroupSpec(group.rows, group.cols, group.batch) for group in wave.groups]
    if variant in FP16_VARIANTS:
        scaling, gemm = FP16_VARIANTS[variant]
        return GroupedNewtonSchulzFp16(
            specs,
            g_dtype=STATE_DTYPE,
            scaling=scaling,
            sm_budget=budget,
            device=device,
            gemm=gemm,
        )
    return GroupedNewtonSchulz(
        specs,
        g_dtype=STATE_DTYPE,
        out_dtype=torch.bfloat16,
        num_iters=NUM_ITERS,
        sm_budget=budget,
        device=device,
        gemm=variant,
    )


def build_bench(args: argparse.Namespace, device: torch.device) -> Bench:
    """Build the workload, the two states and the kernel plans of a run."""
    waves, pack_pieces, arena_numel = build_waves(args.waves, args.ranks)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    kernel = make_state(waves, device, generator)
    torch_state = kernel.clone()
    grad_dtype = GRAD_DTYPES[args.grad_dtype]
    grads = [
        torch.randn(
            param.shape, device=device, generator=generator, dtype=grad_dtype
        ).mul_(GRAD_SCALE)
        for param in kernel.params
    ]
    pack = MomentumPack(
        [tuple(param.shape) for param in kernel.params],
        [
            PackPiece.from_view(
                param, kernel.momenta[param], kernel.momenta[param][first:end], offset
            )
            for param, first, end, offset in pack_pieces
        ],
        arena_numel,
        device=device,
        grad_dtype=grad_dtype,
        state_dtype=STATE_DTYPE,
        wire_dtype=WIRE_DTYPE,
        sm_budget=args.sm_budget,
    )
    arena = torch.empty(arena_numel, dtype=WIRE_DTYPE, device=device)
    plans = [
        build_wave_plans(wave, kernel, arena, args.sm_budget, args.step_gemm)
        for wave in waves
    ]
    return Bench(
        device=device,
        budget=args.sm_budget,
        waves=waves,
        grads=grads,
        kernel=kernel,
        torch_state=torch_state,
        pack=pack,
        arena=arena,
        plans=plans,
    )


# ── the torch code ──────────────────────────────────────────────────────────


def torch_momentum(bench: Bench) -> list[torch.Tensor]:
    """Do the momentum and Nesterov of the torch column, and give the Nesterov tensors.

    Each parameter takes ``functional.finite_gradient_`` (the input policy
    "repair") and ``functional.momentum_``.
    """
    state = bench.torch_state
    combined = []
    for grad, momentum in zip(bench.grads, state.momenta, strict=True):
        repaired = functional.finite_gradient_(grad, momentum, state.counts)
        combined.append(functional.momentum_(repaired, momentum, MUON_BETA))
    return combined


def torch_pack(
    bench: Bench, wave: Wave, combined: Sequence[torch.Tensor]
) -> torch.Tensor:
    """Give the send region of one wave: each piece that is not local, in wire dtype.

    O(elements of the pieces).
    """
    send = torch.empty(max(wave.send_total, 1), dtype=WIRE_DTYPE, device=bench.device)
    for piece in wave.pieces:
        if not piece.local:
            target = send[piece.send_offset : piece.send_offset + piece.numel]
            target.view(piece.shape).copy_(
                combined[piece.param][slice(*piece.param_rows)]
            )
    return send


def torch_pack_all(bench: Bench) -> list[torch.Tensor]:
    """Do the momentum, Nesterov and the pack of all the waves with the torch code."""
    combined = torch_momentum(bench)
    return [torch_pack(bench, wave, combined) for wave in bench.waves]


def torch_gather(
    bench: Bench, wave: Wave, recv: torch.Tensor, combined: Sequence[torch.Tensor]
) -> list[torch.Tensor]:
    """Give the stack of each shape group of one wave, in the state dtype.

    A piece that is not local comes from ``recv``. A local piece comes from the
    Nesterov tensor through the wire dtype, as the kernel pack puts it into the
    send arena. O(elements of the pieces).
    """
    stacks = [
        torch.empty(
            group.batch, group.rows, group.cols, dtype=STATE_DTYPE, device=bench.device
        )
        for group in wave.groups
    ]
    for piece in wave.pieces:
        target = stacks[piece.group][piece.item, slice(*piece.item_rows)]
        if piece.local:
            block = combined[piece.param][slice(*piece.param_rows)]
            target.copy_(block.to(WIRE_DTYPE))
        else:
            block = recv[piece.send_offset : piece.send_offset + piece.numel]
            target.copy_(block.view(piece.shape))
    return stacks


def plain_ns(stack: torch.Tensor) -> torch.Tensor:
    """Give a plain bf16 Newton-Schulz iteration of one stack: the timed torch NS.

    X0 comes from the normalization of the specification. Each step (a, b, c) of
    the NUM_ITERS steps does three bf16 cuBLAS calls: A = X Xᵀ (``bmm``),
    B = b·A + c·A A (``baddbmm``) and X = a·X + B X (``baddbmm``). For some shapes
    the bits differ from those of the kernels. No host synchronization.
    O(steps·batch·m²·n).

    Args:
        stack: A (batch, rows, cols) stack on a CUDA device, fp32, bf16 or fp16

    Returns:
        A bf16 tensor with the shape of ``stack``. For rows > cols, it is the
        transposed view of a contiguous tensor
    """
    X, _ = normalize(stack)
    for coef_a, coef_b, coef_c in schedule(NUM_ITERS):
        matrix_a = torch.bmm(X, X.mT)
        matrix_b = torch.baddbmm(
            matrix_a, matrix_a, matrix_a, beta=coef_b, alpha=coef_c
        )
        X = torch.baddbmm(X, matrix_b, X, beta=coef_a)
    return X.mT if stack.size(-2) > stack.size(-1) else X


def torch_ns(stacks: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Give the output of :func:`plain_ns` for each stack: the timed torch NS."""
    return [plain_ns(stack) for stack in stacks]


def spec_ns(stacks: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Give ``ns_bf16`` of the specification for each stack: the bit check only.

    ``ns_bf16`` has the preset split rule of the kernel plans.
    """
    return [ns_bf16(stack, num_iters=NUM_ITERS) for stack in stacks]


def update_buffers(bench: Bench, wave: Wave) -> tuple[torch.Tensor, torch.Tensor]:
    """Give new rev_send and local update buffers of one wave for the torch column."""
    return tuple(
        torch.empty(max(numel, 1), dtype=WIRE_DTYPE, device=bench.device)
        for numel in (wave.rev_send_numel, wave.local_numel)
    )


def torch_epilogue(
    bench: Bench,
    wave: Wave,
    outputs: Sequence[torch.Tensor],
    buffers: tuple[torch.Tensor, torch.Tensor],
    use_normuon: bool,
    states: Sequence[torch.Tensor],
) -> None:
    """Write the scaled update of each piece of one wave into its update buffer.

    ``functional.scaled_update`` reads each NS output in the state dtype, as the
    kernel epilogue does. The update of a piece goes into ``rev_send`` or into the
    local buffer in the wire dtype. O(elements of the wave).
    """
    counts = bench.torch_state.counts
    firsts = wave.first_items
    updates = []
    for first, group, output in zip(firsts, wave.groups, outputs, strict=True):
        ortho_out = output.to(STATE_DTYPE)
        for index in range(group.batch):
            state = states[first + index] if use_normuon else None
            updates.append(
                functional.scaled_update(ortho_out[index], state, BETA2, counts)
            )
    rev_send, local = buffers
    for piece in wave.pieces:
        update = updates[firsts[piece.group] + piece.item]
        buffer = local if piece.local else rev_send
        target = buffer[piece.update_offset : piece.update_offset + piece.numel]
        target.view(piece.shape).copy_(update[slice(*piece.item_rows)])


def torch_epilogue_all(
    bench: Bench,
    outputs: Sequence[Sequence[torch.Tensor]],
    buffers: Sequence[tuple[torch.Tensor, torch.Tensor]],
    use_normuon: bool,
) -> None:
    """Do the epilogue of all the waves with the torch code."""
    for wave, wave_outputs, wave_buffers, states in zip(
        bench.waves, outputs, buffers, bench.torch_state.normuon, strict=True
    ):
        torch_epilogue(bench, wave, wave_outputs, wave_buffers, use_normuon, states)


def torch_apply(
    bench: Bench, wave: Wave, buffers: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """Apply the update of each piece of one wave with ``functional.apply_update_``.

    Cautious weight decay. The tripwire row of a piece is its parameter.
    O(elements of the wave).
    """
    state = bench.torch_state
    rev_send, local = buffers
    for piece in wave.pieces:
        buffer = local if piece.local else rev_send
        update = buffer[piece.update_offset : piece.update_offset + piece.numel]
        functional.apply_update_(
            state.params[piece.param][slice(*piece.param_rows)],
            update.view(piece.shape),
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            cautious=True,
            counters=state.events,
            row=piece.param,
        )


def torch_apply_all(
    bench: Bench, buffers: Sequence[tuple[torch.Tensor, torch.Tensor]]
) -> None:
    """Do the apply of all the waves with the torch code."""
    for wave, wave_buffers in zip(bench.waves, buffers, strict=True):
        torch_apply(bench, wave, wave_buffers)


def torch_step(
    bench: Bench,
    use_normuon: bool,
    ns: Callable[[Sequence[torch.Tensor]], list[torch.Tensor]] = torch_ns,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Do one full step with the torch code, and give rev_send and local of each wave.

    The order: the momentum of all the parameters, then for each wave the pack, the
    gather, the NS, the epilogue and the apply. ``ns`` is the NS of the stacks of
    one wave: :func:`torch_ns` for a timed step, :func:`spec_ns` for the bit check.
    """
    combined = torch_momentum(bench)
    buffers = []
    for wave, states in zip(bench.waves, bench.torch_state.normuon, strict=True):
        recv = torch_pack(bench, wave, combined)
        outputs = ns(torch_gather(bench, wave, recv, combined))
        wave_buffers = update_buffers(bench, wave)
        torch_epilogue(bench, wave, outputs, wave_buffers, use_normuon, states)
        torch_apply(bench, wave, wave_buffers)
        buffers.append(wave_buffers)
    return buffers


# ── the kernels ─────────────────────────────────────────────────────────────


def kernel_pack(bench: Bench) -> None:
    """Do the momentum, Nesterov and the pack of all the waves: one launch."""
    bench.pack(
        bench.grads,
        bench.kernel.momenta,
        bench.betas,
        bench.arena,
        bench.kernel.counts,
        substitute_momentum=True,
    )


def kernel_gather(bench: Bench, plans: WavePlans) -> list[torch.Tensor]:
    """Do the gather of one wave, and give the stacks."""
    return plans.plain.gather(plans.recv, bench.arena, plans.stack)


def kernel_epilogue(
    bench: Bench,
    plans: WavePlans,
    states: Sequence[torch.Tensor],
    outputs: Sequence[torch.Tensor],
    use_normuon: bool,
) -> None:
    """Do the epilogue of one wave from its bf16 NS outputs."""
    if use_normuon:
        plans.normuon.epilogue(
            outputs,
            plans.rev_send,
            plans.local,
            states=states,
            beta2=BETA2,
            counts=bench.kernel.counts,
        )
    else:
        plans.plain.epilogue(outputs, plans.rev_send, plans.local)


def kernel_apply(bench: Bench, plans: WavePlans) -> None:
    """Do the apply of one wave: one launch for each update buffer."""
    for plan, buffer in plans.applies:
        plan(
            buffer,
            bench.kernel.events,
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            cautious=True,
        )


def kernel_step(bench: Bench, use_normuon: bool) -> None:
    """Do one full step with the kernels, in the order of :func:`torch_step`."""
    kernel_pack(bench)
    for plans, states in zip(bench.plans, bench.kernel.normuon, strict=True):
        plan = plans.normuon if use_normuon else plans.plain
        stacks = plan.gather(plans.recv, bench.arena, plans.stack)
        kernel_epilogue(bench, plans, states, plans.ns(stacks), use_normuon)
        kernel_apply(bench, plans)


def call_all(functions: Sequence[Callable[[], object]]) -> None:
    """Call each function, in sequence."""
    for function in functions:
        function()


# ── the method ──────────────────────────────────────────────────────────────


class Launches(NamedTuple):
    """The device work of one call: kernels, and copies and memsets."""

    kernels: int
    memory: int

    @property
    def total(self) -> int:
        """Give the number of all the device operations."""
        return self.kernels + self.memory


@dataclass
class Row:
    """One line of the table. A kernels time of None: no kernels for this row."""

    stage: str
    torch_ms: float
    torch_launches: Launches
    kernel_ms: float | None = None
    kernel_launches: Launches | None = None


class Timer:
    """The method of a run: the warm-up calls, the timed calls and the L2 flush."""

    def __init__(
        self, warmup: int, iters: int, flush_l2: bool, device: torch.device
    ) -> None:
        """Keep the options, and allocate the flush buffer if ``flush_l2``."""
        self.warmup = warmup
        self.iters = iters
        self.flush = (
            torch.empty(FLUSH_BYTES // 4, dtype=torch.int32, device=device)
            if flush_l2
            else None
        )

    def ms(self, function: Callable[[], object]) -> float:
        """Give the median time of ``iters`` calls in ms, after ``warmup`` calls.

        CUDA events record each call. The flush write comes before the start event.
        """
        for _ in range(self.warmup):
            function()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(self.iters)
        ]
        torch.cuda.synchronize()
        for start, end in events:
            if self.flush is not None:
                self.flush.zero_()
            start.record()
            function()
            end.record()
        torch.cuda.synchronize()
        return statistics.median(start.elapsed_time(end) for start, end in events)

    def interleaved_ms(self, functions: Sequence[Callable[[], object]]) -> list[float]:
        """Give the median time in ms of each function, with the calls in turns.

        Each function gets ``warmup`` calls. Then round r calls each function one
        time, in a random order with the seed r, and waits for the device. Thus each
        function gets the same mix of clocks and of work before its calls: the clock
        of the GPU changes with its power, and a sequence of rows gives each
        function a different clock. The flush write comes before each start event.
        O(n·iters) calls.
        """
        for function in functions:
            for _ in range(self.warmup):
                function()
        count = len(functions)
        times: list[list[float]] = [[] for _ in range(count)]
        torch.cuda.synchronize()
        for round_index in range(self.iters):
            order = list(range(count))
            random.Random(round_index).shuffle(order)
            events = []
            for index in order:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                if self.flush is not None:
                    self.flush.zero_()
                start.record()
                functions[index]()
                end.record()
                events.append((index, start, end))
            torch.cuda.synchronize()
            for index, start, end in events:
                times[index].append(start.elapsed_time(end))
        return [statistics.median(values) for values in times]

    def measure(self, function: Callable[[], object]) -> tuple[float, Launches]:
        """Give the median time in ms and the launches of one call of ``function``."""
        return self.ms(function), count_launches(function)

    def row(
        self,
        stage: str,
        torch_result: tuple[float, Launches],
        kernel_function: Callable[[], object],
    ) -> Row:
        """Measure the kernel function, and give the row with the torch result."""
        return Row(stage, *torch_result, *self.measure(kernel_function))


def count_launches(function: Callable[[], object]) -> Launches:
    """Count the kernels, and the copies and memsets, of one call with the profiler."""
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        function()
        torch.cuda.synchronize()
    kernels = memory = 0
    for event in profile.events():
        if event.device_type != DeviceType.CUDA:
            continue
        if event.name.startswith(("Memcpy", "Memset")):
            memory += 1
        else:
            kernels += 1
    return Launches(kernels, memory)


@dataclass
class Captured:
    """A CUDA graph of the kernel step, its node count, or the reason of a failure."""

    graph: torch.cuda.CUDAGraph | None
    nodes: int | None
    error: str


def graph_nodes(graph: torch.cuda.CUDAGraph) -> int | None:
    """Give the node count of a graph that keeps its cudaGraph_t, or None."""
    count = ctypes.c_size_t()
    result = ctypes.CDLL("libcuda.so.1").cuGraphGetNodes(
        ctypes.c_void_p(graph.raw_cuda_graph()), None, ctypes.byref(count)
    )
    return count.value if result == 0 else None


def capture(step: Callable[[], None]) -> Captured:
    """Record ``step`` in a CUDA graph.

    Call ``step`` one time before, thus the plans have their tables. With
    ``keep_graph`` (torch 2.7 or a subsequent version), the script reads the node
    count of the graph before the instantiation.
    """
    try:
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        keep = True
    except TypeError:
        graph, keep = torch.cuda.CUDAGraph(), False
    torch.cuda.synchronize()
    try:
        with torch.cuda.graph(graph):
            step()
    except (RuntimeError, ValueError) as error:
        torch.cuda.synchronize()
        return Captured(None, None, f"{type(error).__name__}: {error}")
    nodes = graph_nodes(graph) if keep else None
    if keep:
        graph.instantiate()
    return Captured(graph, nodes, "")


# ── the bit check ───────────────────────────────────────────────────────────


def same_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Give True if the two tensors have the same dtype, shape and bits."""
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    width = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    view = width[left.element_size()]
    return torch.equal(left.contiguous().view(view), right.contiguous().view(view))


def differences(bench: Bench, buffers: Sequence[tuple[torch.Tensor, ...]]) -> list[str]:
    """Give the names of the kernel results that differ from the torch results."""
    names = [
        name
        for (name, mine), (_, theirs) in zip(
            bench.kernel.tensors(), bench.torch_state.tensors(), strict=True
        )
        if not same_bits(mine, theirs)
    ]
    for index, (wave, plans, (rev_send, local)) in enumerate(
        zip(bench.waves, bench.plans, buffers, strict=True)
    ):
        numel = wave.rev_send_numel
        if not same_bits(plans.rev_send[:numel], rev_send[:numel]):
            names.append(f"rev_send of wave {index}")
        if plans.local is not None and not same_bits(
            plans.local, local[: wave.local_numel]
        ):
            names.append(f"local of wave {index}")
    return names


def check_step(
    bench: Bench, start: State, graph: torch.cuda.CUDAGraph | None
) -> list[str]:
    """Do one NorMuon step from ``start`` with each path, and compare the bits.

    The torch code goes first, with the NS of the specification (:func:`spec_ns`).
    Then the eager kernels and the replay of the graph each start from ``start``.
    Give one line for each comparison.
    """
    bench.torch_state.copy_(start)
    buffers = torch_step(bench, use_normuon=True, ns=spec_ns)
    runs: list[tuple[str, Callable[[], object]]] = [
        ("eager kernels", functools.partial(kernel_step, bench, True))
    ]
    if graph is not None:
        runs.append(("CUDA graph of the kernels", graph.replay))
    lines = []
    for name, run in runs:
        bench.kernel.copy_(start)
        run()
        names = differences(bench, buffers)
        result = (
            "the same bits"
            if not names
            else f"{len(names)} tensors differ: {', '.join(names[:6])}"
        )
        lines.append(
            "bit check of one NorMuon step, torch code with the NS of the "
            f"specification and {name}: {result}"
        )
    return lines


# ── the stages ──────────────────────────────────────────────────────────────


def measure_pack(bench: Bench, timer: Timer) -> list[Row]:
    """Measure the momentum, Nesterov and the pack of one step."""
    return [
        timer.row(
            "momentum + Nesterov + pack",
            timer.measure(functools.partial(torch_pack_all, bench)),
            functools.partial(kernel_pack, bench),
        )
    ]


def measure_gather(bench: Bench, timer: Timer) -> list[Row]:
    """Measure the gather of each wave and of all the waves."""
    combined = torch_momentum(bench)
    recvs = [torch_pack(bench, wave, combined) for wave in bench.waves]
    torch_functions = [
        functools.partial(torch_gather, bench, wave, recv, combined)
        for wave, recv in zip(bench.waves, recvs, strict=True)
    ]
    kernel_functions = [
        functools.partial(kernel_gather, bench, plans) for plans in bench.plans
    ]
    rows = [
        timer.row(
            f"gather, wave {index}", timer.measure(torch_function), kernel_function
        )
        for index, (torch_function, kernel_function) in enumerate(
            zip(torch_functions, kernel_functions, strict=True)
        )
    ]
    rows.append(
        timer.row(
            "gather, all waves",
            timer.measure(functools.partial(call_all, torch_functions)),
            functools.partial(call_all, kernel_functions),
        )
    )
    return rows


def measure_ns(bench: Bench, timer: Timer, step_gemm: str) -> list[Row]:
    """Measure each NS variant on each wave and on all the waves.

    The torch time of a wave comes from one measurement for all the variants. A
    variant with no kernels on this device or Triton gives rows with no kernel time.
    The kernel rows take their calls in turns (:meth:`Timer.interleaved_ms`): the NS
    runs at the power limit, thus the clock depends on the work before a call, and
    a row that comes later in a sequence gets a lower clock.
    """
    stacks = [plans.plain.stacks(plans.stack) for plans in bench.plans]
    torch_functions = [functools.partial(torch_ns, stack) for stack in stacks]
    torch_functions.append(functools.partial(call_all, torch_functions[:]))
    torch_results = [timer.measure(function) for function in torch_functions]
    labels = [f"wave {index}" for index in range(len(stacks))] + ["all waves"]
    rows: list[Row] = []
    timed: list[tuple[Row, Callable[[], object]]] = []
    for variant, name in NS_VARIANTS.items():
        try:
            ns_plans = [
                wave_plans.ns
                if variant == step_gemm
                else build_ns(wave, variant, bench.budget, bench.device)
                for wave, wave_plans in zip(bench.waves, bench.plans, strict=True)
            ]
        except ValueError as error:
            print(f"NS {name}: no kernels: {error}")
            rows += [
                Row(f"NS {name}, {label}", *result)
                for label, result in zip(labels, torch_results, strict=True)
            ]
            continue
        kernel_functions = [
            functools.partial(plan, stack)
            for plan, stack in zip(ns_plans, stacks, strict=True)
        ]
        kernel_functions.append(functools.partial(call_all, kernel_functions[:]))
        for label, result, function in zip(
            labels, torch_results, kernel_functions, strict=True
        ):
            row = Row(f"NS {name}, {label}", *result)
            rows.append(row)
            timed.append((row, function))
    times = timer.interleaved_ms([function for _, function in timed])
    for (row, function), kernel_ms in zip(timed, times, strict=True):
        row.kernel_ms = kernel_ms
        row.kernel_launches = count_launches(function)
    return rows


def measure_epilogue(
    bench: Bench, timer: Timer
) -> tuple[list[Row], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Measure the plain and the NorMuon epilogue of all the waves.

    The two columns read the bf16 NS outputs of the same stacks. Give the rows, and
    the torch update buffers of each wave for the apply.
    """
    stacks = [plans.plain.stacks(plans.stack) for plans in bench.plans]
    kernel_outputs = [
        plans.ns(stack) for plans, stack in zip(bench.plans, stacks, strict=True)
    ]
    torch_outputs = [torch_ns(group) for group in stacks]
    buffers = [update_buffers(bench, wave) for wave in bench.waves]
    rows = []
    for use_normuon in (False, True):
        kernel_functions = [
            functools.partial(
                kernel_epilogue, bench, plans, states, outputs, use_normuon
            )
            for plans, states, outputs in zip(
                bench.plans, bench.kernel.normuon, kernel_outputs, strict=True
            )
        ]
        torch_function = functools.partial(
            torch_epilogue_all, bench, torch_outputs, buffers, use_normuon
        )
        rows.append(
            timer.row(
                f"epilogue, {'NorMuon' if use_normuon else 'plain'}, all waves",
                timer.measure(torch_function),
                functools.partial(call_all, kernel_functions),
            )
        )
    return rows, buffers


def measure_apply(
    bench: Bench, timer: Timer, buffers: Sequence[tuple[torch.Tensor, torch.Tensor]]
) -> list[Row]:
    """Measure the apply of all the waves: cautious decay and the update."""
    kernel_functions = [
        functools.partial(kernel_apply, bench, plans) for plans in bench.plans
    ]
    return [
        timer.row(
            "apply, all waves",
            timer.measure(functools.partial(torch_apply_all, bench, buffers)),
            functools.partial(call_all, kernel_functions),
        )
    ]


def measure_steps(
    bench: Bench, timer: Timer, graphs: dict[bool, Captured]
) -> list[Row]:
    """Measure the full step in eager mode, and the replay of each kernel graph.

    The torch time of a graph row is the torch time of the eager row.
    """
    rows = []
    for use_normuon in (False, True):
        label = "NorMuon" if use_normuon else "plain"
        eager = timer.row(
            f"full step, {label}, eager",
            timer.measure(functools.partial(torch_step, bench, use_normuon)),
            functools.partial(kernel_step, bench, use_normuon),
        )
        rows.append(eager)
        captured = graphs[use_normuon]
        graph_row = Row(
            f"full step, {label}, kernels in one CUDA graph",
            eager.torch_ms,
            eager.torch_launches,
        )
        if captured.graph is not None:
            graph_row.kernel_ms = timer.ms(captured.graph.replay)
            if captured.nodes is not None:
                graph_row.kernel_launches = Launches(captured.nodes, 0)
        rows.append(graph_row)
    return rows


# ── the report ──────────────────────────────────────────────────────────────


def describe(args: argparse.Namespace, device: torch.device) -> list[str]:
    """Give the lines of the versions, the device and the options."""
    properties = torch.cuda.get_device_properties(device)
    major, minor = torch.cuda.get_device_capability(device)
    l2_mb = getattr(properties, "L2_cache_size", 0) / 2**20
    budget = "None (the preset 116)" if args.sm_budget is None else args.sm_budget
    return [
        f"torch {torch.__version__} (CUDA {torch.version.cuda}), "
        f"triton {triton.__version__}",
        f"GPU {properties.name}, {properties.multi_processor_count} SMs, "
        f"sm_{major}{minor}, L2 {l2_mb:.0f} MB",
        f"waves {args.waves}, ranks {args.ranks}, grad dtype {args.grad_dtype}, "
        f"NS of the full step: bf16 gemm={args.step_gemm}",
        f"SM budget {budget}, warmup {args.warmup}, iters {args.iters}, "
        f"L2 flush {'on' if args.flush_l2 else 'off'}",
    ]


def describe_waves(waves: Sequence[Wave]) -> list[str]:
    """Give one line for each wave: its groups and the MB of its fp32 stacks."""
    lines = []
    for index, wave in enumerate(waves):
        groups = ", ".join(
            f"{group.rows}x{group.cols}x{group.batch}" for group in wave.groups
        )
        numel = sum(group.rows * group.cols * group.batch for group in wave.groups)
        lines.append(f"wave {index}: {groups} ({numel * 4 / 2**20:.0f} MB)")
    return lines


def table(rows: Sequence[Row]) -> list[str]:
    """Give the markdown table of the rows."""
    lines = [
        "| stage | torch ms | kernels ms | speedup | launches (torch / kernels) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        kernel_ms = "n/a" if row.kernel_ms is None else f"{row.kernel_ms:.3f}"
        speedup = (
            "n/a" if row.kernel_ms is None else f"{row.torch_ms / row.kernel_ms:.2f}x"
        )
        kernel_launches = (
            "n/a" if row.kernel_launches is None else row.kernel_launches.total
        )
        lines.append(
            f"| {row.stage} | {row.torch_ms:.3f} | {kernel_ms} | {speedup} | "
            f"{row.torch_launches.total} / {kernel_launches} |"
        )
    return lines


def memory_notes(rows: Sequence[Row]) -> list[str]:
    """Give the copies and memsets of each eager full step: a part of its launches."""
    notes = []
    for row in rows:
        if row.stage.endswith("eager") and row.kernel_launches is not None:
            notes.append(
                f"{row.stage}: copies and memsets, torch "
                f"{row.torch_launches.memory}, kernels {row.kernel_launches.memory}"
            )
    return notes


# ── the command line ────────────────────────────────────────────────────────


def positive(value: str) -> int:
    """Give an int of 1 or more from the command line.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not such an int
    """
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"give an int, got {value!r}") from error
    if number < 1:
        raise argparse.ArgumentTypeError(f"give an int of 1 or more, got {number}")
    return number


def budget(value: str) -> int | None:
    """Give the SM budget from the command line: None for "none".

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not "none" or an int of 1 or more
    """
    return None if value.lower() == "none" else positive(value)


def parse_args() -> argparse.Namespace:
    """Give the options of the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--waves", type=positive, default=4, help="the waves of the step (4)"
    )
    parser.add_argument(
        "--ranks",
        type=positive,
        default=8,
        help="the shards of the rows of each parameter (8)",
    )
    parser.add_argument(
        "--warmup", type=positive, default=3, help="the calls before the timed calls"
    )
    parser.add_argument(
        "--iters", type=positive, default=10, help="the timed calls of each row"
    )
    parser.add_argument(
        "--flush-l2",
        action="store_true",
        help="write a 256 MB buffer before each timed call",
    )
    parser.add_argument(
        "--sm-budget",
        type=budget,
        default=None,
        help="the SM budget of the kernels: none (the preset 116), 132 (all the "
        "SMs of an H200) or a different int",
    )
    parser.add_argument(
        "--grad-dtype",
        choices=sorted(GRAD_DTYPES),
        default="fp32",
        help="the dtype of the gradients (fp32)",
    )
    parser.add_argument(
        "--step-gemm",
        choices=("triton", "ws", "auto"),
        default="auto",
        help="the gemm of the bf16 NS in the full step (auto)",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="the seed of the random values"
    )
    return parser.parse_args()


def main() -> int:
    """Build the workload, do the bit check, measure each stage, and print the table."""
    args = parse_args()
    if not torch.cuda.is_available():
        print("no CUDA device: the Muon kernels need one")
        return 1
    device = torch.device("cuda", torch.cuda.current_device())
    for line in describe(args, device):
        print(line)
    bench = build_bench(args, device)
    for line in describe_waves(bench.waves):
        print(line)
    print()

    # The first eager steps compile the kernels and upload the tables of the plans.
    # The graph capture then finds no change of a table.
    start = bench.kernel.clone()
    for use_normuon in (False, True):
        kernel_step(bench, use_normuon)
    graphs = {
        use_normuon: capture(functools.partial(kernel_step, bench, use_normuon))
        for use_normuon in (False, True)
    }
    for use_normuon, captured in graphs.items():
        if captured.graph is None:
            label = "NorMuon" if use_normuon else "plain"
            print(f"CUDA graph of the {label} step: not possible: {captured.error}")
    for line in check_step(bench, start, graphs[True].graph):
        print(line)
    del start
    print()

    timer = Timer(args.warmup, args.iters, args.flush_l2, device)
    rows = measure_pack(bench, timer)
    rows += measure_gather(bench, timer)
    rows += measure_ns(bench, timer, args.step_gemm)
    epilogue_rows, buffers = measure_epilogue(bench, timer)
    rows += epilogue_rows
    rows += measure_apply(bench, timer, buffers)
    rows += measure_steps(bench, timer, graphs)
    for line in table(rows):
        print(line)
    print()
    for line in memory_notes(rows):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
