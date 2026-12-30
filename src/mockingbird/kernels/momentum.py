"""Momentum, Nesterov and the pack of the routed Muon step, in one Triton launch.

What the kernel computes
------------------------
For each Muon parameter, the routed Muon step does these operations on the local
tensors:

1. The finite gradient. A non-finite momentum value becomes 0, and ``counts[0]``
   counts it. A non-finite gradient value becomes 0, or the repaired momentum value
   for the input policy "repair" (``substitute_momentum``). ``counts[1]`` counts it.
   The result has the state dtype.
2. ``momentum.mul_(beta).add_(grad, alpha=1 - beta)``.
3. ``nesterov = grad.mul_(1 - beta).add_(momentum, alpha=beta)``.
4. The pack. Each piece of ``nesterov`` goes into a send buffer in the wire dtype. A
   local piece (a piece that its own rank holds as the resident) goes through the
   wire dtype into the assembly of the resident.

The kernel does the four steps for all the parameters of a step in one launch. It
updates each momentum in place and writes the Nesterov values directly into ``out``.
It does not write the Nesterov tensor, because only the pack reads it. ``out`` holds
the send buffers of all the waves and the local pieces. The caller gives the place of
each piece in ``out``. A local piece in ``out`` has the wire dtype, thus the assembly
gets the values with the wire rounding, as a piece through the network does.

The bit contract
----------------
The momentum, ``out`` and the counters have the bits of the torch operations of
steps 1 to 4, with the rounding points below. Only the NaN payloads can be
different. :func:`mockingbird.functional.finite_gradient_` and
:func:`mockingbird.functional.momentum_` hold steps 1 to 3 for one tensor, and
``tests/common/routed_step.py`` builds the routed pieces. The rounding points:

- Step 1 is a ``tl.where`` on the dtypes of the tensors. Its type rule gives the
  dtype of the selection: the gradient dtype, or for the policy "repair" fp32 if one
  of the two dtypes is fp32, else fp16 if one is fp16, else bf16. Then the result
  rounds to the state dtype.
- ATen ``mul_`` with a Python scalar converts the scalar to fp32 and rounds the
  product one time.
- ATen ``add_`` with ``alpha`` on CUDA is one FMA: ``fma(alpha, other, self)``
  (``tl.fma``).
- Each in-place result rounds to the state dtype. The Nesterov value rounds to the
  state dtype and then to the wire dtype, to nearest even, as the copy into ``send``
  does.

The launch sets ``enable_fp_fusion=False``, thus the compiler does not contract a
product and an add. Each FMA is an explicit ``tl.fma``.

Work layout
-----------
The plan divides each local tensor into tiles of at most 16 rows of 64 columns. A tile
of a piece writes into ``out``. An element that no piece holds gets a tile with no
output, thus the kernel also updates its momentum and counts its non-finite values.
For example, a replica holds a region that a different rank sends. A contiguous
region (a piece across the full width of its tensor, or a region with no output)
gets flat tiles of 16 runs of 64 consecutive elements. The tile table has one int64
row for each tile (the ``_TILE_*`` columns). The tiles are in the sequence of the
parameters, then of the source offsets.

The SM budget and the stream. The plan launches in ``partition_scope``: on a partition
of ``sm_budget`` SMs, or on the current stream with ``partition=False`` (``_launch``).
On a partition and at a budget of all the SMs, the kernel has one program for each
tile. On a plain stream it has a static split: the module docstring of ``_launch``
gives the timing. The tile of an element does not change its arithmetic, thus the
budget and the stream do not change the bits.
The kernel adds to the counters with integer atomics only.

The prerequisites
-----------------
- The gradients and the momenta are contiguous tensors on the CUDA device of the
  plan, with the shapes and the dtypes of the plan.
- ``out`` is contiguous and has the wire dtype. ``counts`` is a contiguous int64
  tensor of two elements.
- The pieces of one parameter do not overlap. The places of the pieces in ``out`` do
  not overlap.

Public names: :class:`PackPiece`, :class:`MomentumPack`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.multiprocessing.reductions import StorageWeakRef

from mockingbird.kernels._launch import (
    INT32_LIMIT,
    TRITON_DTYPES,
    check_device,
    check_dtype,
    owner_index,
    resolve_sm_budget,
    stage_grid,
    table_unit,
    tensor_key,
    tile_grid_stream,
    upload,
)
from mockingbird.sm_partition import partition_scope

__all__ = ["MomentumPack", "PackPiece"]


# ── constants ───────────────────────────────────────────────────────────────

# The counters keep two flags for each element until the reduction. With 16 rows, a
# thread holds 8 elements of each tensor, thus the kernel holds fewer registers and
# one SM holds more CTAs.
_BLOCK_ROWS = 16
# 64 divides the column counts of the workload pieces (2048, 1408, 512, 192), thus
# few lanes have a mask.
_BLOCK_COLS = 64
_NUM_WARPS = 4

# The columns of the tile table, one int64 row of _TILE_COLUMNS values for each tile.
# The offsets, the strides and the column count are divided by the scale of the plan,
# thus the compiler knows that they are multiples of the scale and makes 128-bit loads
# and stores. _TILE_OUT is -1 for a tile with no output.
_TILE_PARAM = tl.constexpr(0)  # the index of the parameter
_TILE_SOURCE = tl.constexpr(1)  # the first element in the local tensor, / scale
_TILE_OUT = tl.constexpr(2)  # the first element in out, / scale, or -1
_TILE_SOURCE_STRIDE = tl.constexpr(3)  # the row stride in the local tensor, / scale
_TILE_OUT_STRIDE = tl.constexpr(4)  # the row stride in out, / scale
_TILE_ROWS = tl.constexpr(5)  # the rows of the tile
_TILE_COLS = tl.constexpr(6)  # the columns of the tile, / scale
_TILE_COLUMNS = tl.constexpr(7)

# The columns of the address table: one int64 row for each parameter.
_ADDRESS_GRAD = tl.constexpr(0)
_ADDRESS_MOMENTUM = tl.constexpr(1)
_ADDRESS_COLUMNS = tl.constexpr(2)

# The columns of the weight table: one fp32 row for each parameter, the two scalars
# of the ATen ops after the conversion of the Python floats to fp32.
_WEIGHT_BETA = tl.constexpr(0)
_WEIGHT_ONE_MINUS_BETA = tl.constexpr(1)
_WEIGHT_COLUMNS = tl.constexpr(2)

# The two input counters of ``counts``.
_COUNT_STATE = tl.constexpr(0)  # non-finite momentum values
_COUNT_GRADIENT = tl.constexpr(1)  # non-finite gradient values


# ── kernel ──────────────────────────────────────────────────────────────────


@triton.jit
def _load_tile(
    tile,
    tiles_ptr,
    addresses_ptr,
    weights_ptr,
    GRAD_DTYPE: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
    OFFSET_DTYPE: tl.constexpr,
    SCALE: tl.constexpr,
    ALIGNED: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Give the fields of one tile, and its gradient and momentum blocks.

    The blocks keep the dtypes of the tensors. The 16-byte hint must be on the
    pointer: a hint on the integer address does not go through the cast, and then the
    loads stay scalar.
    """
    row_ptr = tiles_ptr + tile.to(tl.int64) * _TILE_COLUMNS
    param = tl.load(row_ptr + _TILE_PARAM)
    source = tl.load(row_ptr + _TILE_SOURCE).to(OFFSET_DTYPE) * SCALE
    out_start = tl.load(row_ptr + _TILE_OUT).to(OFFSET_DTYPE) * SCALE
    source_stride = tl.load(row_ptr + _TILE_SOURCE_STRIDE).to(OFFSET_DTYPE) * SCALE
    out_stride = tl.load(row_ptr + _TILE_OUT_STRIDE).to(OFFSET_DTYPE) * SCALE
    num_rows = tl.load(row_ptr + _TILE_ROWS)
    num_cols = tl.load(row_ptr + _TILE_COLS) * SCALE

    address_row = addresses_ptr + param * _ADDRESS_COLUMNS
    grad_base = tl.load(address_row + _ADDRESS_GRAD).to(tl.pointer_type(GRAD_DTYPE))
    momentum_base = tl.load(address_row + _ADDRESS_MOMENTUM).to(
        tl.pointer_type(STATE_DTYPE)
    )
    if ALIGNED:
        grad_base = tl.multiple_of(grad_base, 16)
        momentum_base = tl.multiple_of(momentum_base, 16)
    beta = tl.load(weights_ptr + param * _WEIGHT_COLUMNS + _WEIGHT_BETA)
    one_minus_beta = tl.load(
        weights_ptr + param * _WEIGHT_COLUMNS + _WEIGHT_ONE_MINUS_BETA
    )

    rows = tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    mask = (rows < num_rows)[:, None] & (cols < num_cols)[None, :]
    source_offsets = source + rows[:, None] * source_stride + cols[None, :]
    out_offsets = out_start + rows[:, None] * out_stride + cols[None, :]
    grad = tl.load(grad_base + source_offsets, mask=mask, other=0.0)
    momentum = tl.load(momentum_base + source_offsets, mask=mask, other=0.0)
    return (
        grad,
        momentum,
        momentum_base + source_offsets,
        out_offsets,
        out_start >= 0,
        mask,
        beta,
        one_minus_beta,
    )


@triton.jit
def _update_tile(
    loaded,
    out_ptr,
    counts_ptr,
    STATE_DTYPE: tl.constexpr,
    SUBSTITUTE_MOMENTUM: tl.constexpr,
):
    """Update the momentum of one loaded tile in place, and store its Nesterov values.

    ``loaded`` is the result of ``_load_tile``. Each comment line with ``──`` gives
    the torch operation of the step.
    """
    (
        grad,
        momentum,
        momentum_ptrs,
        out_offsets,
        has_out,
        mask,
        beta,
        one_minus_beta,
    ) = loaded

    # ── finite_gradient_(grad, momentum, counts), or 0 for a bad gradient value
    # The selection keeps the dtypes of the tensors. The type rule of tl.where then
    # sets the dtype of the selection: for example fp16 for a bf16 momentum and fp16
    # gradients. The conversion to the state dtype gives the repaired gradient.
    momentum_bad = (tl.abs(momentum) == float("inf")) | (momentum != momentum)
    grad_bad = (tl.abs(grad) == float("inf")) | (grad != grad)
    momentum = tl.where(momentum_bad, 0.0, momentum)
    replacement = momentum if SUBSTITUTE_MOMENTUM else 0.0
    grad = tl.where(grad_bad, replacement, grad).to(STATE_DTYPE).to(tl.float32)
    momentum = momentum.to(tl.float32)

    # ── momentum.mul_(beta).add_(grad, alpha=1 - beta)
    momentum = (momentum * beta).to(STATE_DTYPE).to(tl.float32)
    momentum = tl.fma(one_minus_beta, grad, momentum).to(STATE_DTYPE)
    tl.store(momentum_ptrs, momentum, mask=mask)

    # ── nesterov = grad.mul_(1 - beta).add_(momentum, alpha=beta)
    # ── the copy of each piece of nesterov into out, in the wire dtype
    if has_out:
        nesterov = (grad * one_minus_beta).to(STATE_DTYPE).to(tl.float32)
        nesterov = tl.fma(beta, momentum.to(tl.float32), nesterov).to(STATE_DTYPE)
        tl.store(
            out_ptr + out_offsets, nesterov.to(out_ptr.dtype.element_ty), mask=mask
        )

    # ── counts[0] and counts[1] of finite_gradient_
    # One reduction adds the two flags of each element: the momentum flag in the low
    # 16 bits, the gradient flag in the high bits. A tile has fewer than 2^16
    # elements, thus the two sums stay apart. Each reduction has a barrier.
    flags = (momentum_bad & mask).to(tl.int32) + ((grad_bad & mask).to(tl.int32) << 16)
    total = tl.sum(flags)
    if total > 0:
        bad_momentum = (total & 0xFFFF).to(tl.int64)
        bad_grad = (total >> 16).to(tl.int64)
        tl.atomic_add(counts_ptr + _COUNT_STATE, bad_momentum, sem="relaxed")
        tl.atomic_add(counts_ptr + _COUNT_GRADIENT, bad_grad, sem="relaxed")


@triton.jit(do_not_specialize=["num_tiles"])
def _momentum_pack_kernel(
    tiles_ptr,  # (num_tiles, _TILE_COLUMNS) int64 tile table
    addresses_ptr,  # (params, _ADDRESS_COLUMNS) int64: gradient and momentum addresses
    weights_ptr,  # (params, _WEIGHT_COLUMNS) fp32: beta and 1 - beta
    out_ptr,  # (out_numel,) wire dtype: the send buffers and the local pieces
    counts_ptr,  # (2,) int64: non-finite momentum values, non-finite gradient values
    num_tiles,  # the rows of the tile table
    GRAD_DTYPE: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
    OFFSET_DTYPE: tl.constexpr,
    SUBSTITUTE_MOMENTUM: tl.constexpr,
    SCALE: tl.constexpr,
    ALIGNED: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Do the momentum, the Nesterov combine and the pack of the tiles of the plan.

    Program pid does the tiles pid, pid + grid, and so on. OFFSET_DTYPE is int32 when no
    lane offset of the plan is 2^31 or more.
    ALIGNED tells that all the gradient and momentum addresses are 16-byte aligned.
    """
    tl.static_assert(BLOCK_ROWS * BLOCK_COLS < 65536, "the packed counts need 16 bits")
    for tile in tl.range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        loaded = _load_tile(
            tile,
            tiles_ptr,
            addresses_ptr,
            weights_ptr,
            GRAD_DTYPE,
            STATE_DTYPE,
            OFFSET_DTYPE,
            SCALE,
            ALIGNED,
            BLOCK_ROWS,
            BLOCK_COLS,
        )
        _update_tile(loaded, out_ptr, counts_ptr, STATE_DTYPE, SUBSTITUTE_MOMENTUM)


# ── host: the pieces ────────────────────────────────────────────────────────


class PackPiece(NamedTuple):
    """One piece of the local tensor of one parameter, and its place in ``out``.

    The piece is the strided view ``local.as_strided(shape, strides,
    local.storage_offset() + offset)``. It goes into ``out[out_offset:]`` in
    row-major order, as ``send[...].view(block.shape).copy_(block)`` puts it.

    Attributes:
        param: The index of the parameter in the sequences of the plan
        offset: The element offset of the first element in the local tensor
        shape: The shape of the view
        strides: The element strides of the view, not negative. A last stride of 1
            gives rows of consecutive elements, and thus the fastest tiles
        out_offset: The element offset of the first element in ``out``
    """

    param: int
    offset: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    out_offset: int

    @property
    def numel(self) -> int:
        """Give the element count of the piece. O(dims)."""
        return math.prod(self.shape)

    @classmethod
    def from_view(
        cls, param: int, local: torch.Tensor, view: torch.Tensor, out_offset: int
    ) -> PackPiece:
        """Give the piece of a view of a local tensor, for example a routed piece.

        Args:
            param: The index of the parameter
            local: The local tensor of the parameter
            view: A view of ``local``
            out_offset: The element offset of the piece in ``out``

        Returns:
            The piece

        Raises:
            ValueError: If ``view`` is not a view of ``local`` with the same dtype, or
                starts before ``local``
        """
        same_storage = view.untyped_storage().data_ptr() == (
            local.untyped_storage().data_ptr()
        )
        offset = view.storage_offset() - local.storage_offset()
        if not same_storage or view.dtype != local.dtype or offset < 0:
            raise ValueError(
                "view must be a view of local with the same dtype that starts at or "
                f"after local, got a view of dtype {view.dtype} at the element offset "
                f"{offset} (same storage: {same_storage}). Give the view of the piece "
                "that comes from local."
            )
        return cls(param, offset, tuple(view.shape), tuple(view.stride()), out_offset)


class _Blocks(NamedTuple):
    """The 2-D blocks of the pieces, as int64 CPU tensors of one value for each block.

    A block has ``rows`` rows of ``cols`` elements, ``stride`` elements apart in the
    local tensor and ``cols`` elements apart in ``out``. ``out`` is -1 for a region with
    no output.
    """

    param: torch.Tensor
    source: torch.Tensor
    out: torch.Tensor
    rows: torch.Tensor
    cols: torch.Tensor
    stride: torch.Tensor


def _piece_blocks(piece: PackPiece) -> list[tuple[int, int, int, int, int]]:
    """Give the 2-D blocks of a piece: (source, out, rows, cols, row stride).

    Dims of size 1 go away. If the last dim then does not have the stride 1 (for
    example a column of one element), a dim of size 1 and stride 1 comes after it. Two
    dims that are contiguous together become one. Each index of the dims before the
    last two gives one block. O(blocks + dims).

    Raises:
        ValueError: If a stride is negative
    """
    if any(stride < 0 for stride in piece.strides):
        raise ValueError(f"the strides of a piece must not be negative, got {piece}")
    dims = [
        (size, stride)
        for size, stride in zip(piece.shape, piece.strides, strict=True)
        if size != 1
    ]
    if not dims or dims[-1][1] != 1:
        dims.append((1, 1))
    merged: list[tuple[int, int]] = []
    for size, stride in dims:
        if merged and merged[-1][1] == size * stride:
            merged[-1] = (merged[-1][0] * size, stride)
        else:
            merged.append((size, stride))
    if len(merged) == 1:
        return [(piece.offset, piece.out_offset, 1, merged[0][0], merged[0][0])]
    (rows, row_stride), (cols, _) = merged[-2], merged[-1]
    leading = merged[:-2]
    blocks = []
    positions = itertools.product(*(range(size) for size, _ in leading))
    for index, position in enumerate(positions):
        source = piece.offset + sum(
            coordinate * stride
            for coordinate, (_, stride) in zip(position, leading, strict=True)
        )
        blocks.append(
            (source, piece.out_offset + index * rows * cols, rows, cols, row_stride)
        )
    return blocks


def _gap_blocks(
    pieces: Sequence[PackPiece], blocks: _Blocks, numels: Sequence[int]
) -> _Blocks:
    """Give the flat regions that no piece holds, as blocks with no output.

    Each row of each block is an interval of its local tensor. After a sort, two
    consecutive intervals of one parameter must not overlap, and the gaps between
    them are the regions with no output. O(R log R) for R rows of all the blocks.

    Raises:
        ValueError: If two pieces of a parameter overlap, or a piece is outside its
            local tensor
    """
    owner, row = owner_index(blocks.rows)
    starts = blocks.source[owner] + row * blocks.stride[owner]
    ends = starts + blocks.cols[owner]
    params = blocks.param[owner]
    order = torch.argsort(starts, stable=True)
    order = order[torch.argsort(params[order], stable=True)]
    starts, ends, params = starts[order], ends[order], params[order]

    empty = torch.zeros(0, dtype=torch.int64)
    gap_params, gap_starts, gap_ends = [empty], [empty], [empty]
    for param, numel in enumerate(numels):
        first, last = torch.searchsorted(params, torch.tensor([param, param + 1]))
        param_starts, param_ends = starts[first:last], ends[first:last]
        # Gap k goes from the end of interval k - 1 (or 0) to the start of interval k
        # (or numel).
        gap_from = torch.cat([torch.zeros(1, dtype=torch.int64), param_ends])
        gap_to = torch.cat([param_starts, torch.tensor([numel])])
        if param_starts.numel() and (
            int(param_starts[0]) < 0 or int(param_ends[-1]) > numel
        ):
            raise ValueError(
                f"a piece of param {param} is outside its local tensor of {numel} "
                "elements. Give pieces inside the local shape of the plan."
            )
        overlap = torch.nonzero(gap_to[1:-1] < gap_from[1:-1]).flatten()
        if overlap.numel():
            element = int(param_starts[int(overlap[0]) + 1])
            param_pieces = [piece for piece in pieces if piece.param == param]
            raise ValueError(
                f"two pieces of param {param} overlap at the element {element} of the "
                "local tensor. Each element can be in one piece only. The pieces of "
                f"this param: {param_pieces[:4]}"
            )
        gap = torch.nonzero(gap_to > gap_from).flatten()
        gap_params.append(torch.full((gap.numel(),), param, dtype=torch.int64))
        gap_starts.append(gap_from[gap])
        gap_ends.append(gap_to[gap])
    gap_start = torch.cat(gap_starts)
    length = torch.cat(gap_ends) - gap_start
    return _Blocks(
        param=torch.cat(gap_params),
        source=gap_start,
        out=torch.full_like(gap_start, -1),
        rows=torch.ones_like(gap_start),
        cols=length,
        stride=length,
    )


def _check_out_places(pieces: Sequence[PackPiece], out_numel: int) -> None:
    """Check that the places of the pieces in ``out`` do not overlap and fit in it.

    O(P log P) for P pieces.

    Raises:
        ValueError: If two places overlap, or a place is outside ``out``
    """
    places = sorted(
        (piece.out_offset, piece.out_offset + piece.numel, piece)
        for piece in pieces
        if piece.numel
    )
    for (_, end, first), (start, _, second) in itertools.pairwise(places):
        if start < end:
            raise ValueError(
                f"the places of two pieces in out overlap: {first} and {second}. "
                "Give each piece its own range of out."
            )
    if places and (places[0][0] < 0 or places[-1][1] > out_numel):
        raise ValueError(
            f"a piece is outside out of {out_numel} elements: the places go from "
            f"{places[0][0]} to {places[-1][1]}. Make out_numel larger, or correct "
            "the out offsets."
        )


def _flat_tiles(blocks: _Blocks) -> list[torch.Tensor]:
    """Give the tile columns of contiguous blocks: flat tiles, then one tail tile.

    The tiles of a block of n elements are runs of 64 elements, 16 runs for each tile,
    and one tile for the last n mod 64 elements. O(tiles).
    """
    length = blocks.rows * blocks.cols
    full_rows = length // _BLOCK_COLS
    owner, index = owner_index(-(-full_rows // _BLOCK_ROWS))
    first_row = index * _BLOCK_ROWS
    start = first_row * _BLOCK_COLS
    out = blocks.out[owner]
    body = [
        blocks.param[owner],
        blocks.source[owner] + start,
        torch.where(out < 0, out, out + start),
        torch.full_like(start, _BLOCK_COLS),
        torch.full_like(start, _BLOCK_COLS),
        torch.clamp(full_rows[owner] - first_row, max=_BLOCK_ROWS),
        torch.full_like(start, _BLOCK_COLS),
    ]
    tail = torch.nonzero(length % _BLOCK_COLS).flatten()
    tail_start = full_rows[tail] * _BLOCK_COLS
    tail_out = blocks.out[tail]
    tails = [
        blocks.param[tail],
        blocks.source[tail] + tail_start,
        torch.where(tail_out < 0, tail_out, tail_out + tail_start),
        torch.full_like(tail_start, _BLOCK_COLS),
        torch.full_like(tail_start, _BLOCK_COLS),
        torch.ones_like(tail_start),
        length[tail] % _BLOCK_COLS,
    ]
    return [torch.cat([part, extra]) for part, extra in zip(body, tails, strict=True)]


def _strided_tiles(blocks: _Blocks) -> list[torch.Tensor]:
    """Give the tile columns of strided blocks: tiles of 16 rows of 64 columns.

    O(tiles).
    """
    row_tiles = -(-blocks.rows // _BLOCK_ROWS)
    col_tiles = -(-blocks.cols // _BLOCK_COLS)
    owner, index = owner_index(row_tiles * col_tiles)
    first_row = index // col_tiles[owner] * _BLOCK_ROWS
    first_col = index % col_tiles[owner] * _BLOCK_COLS
    cols = blocks.cols[owner]
    return [
        blocks.param[owner],
        blocks.source[owner] + first_row * blocks.stride[owner] + first_col,
        blocks.out[owner] + first_row * cols + first_col,
        blocks.stride[owner],
        cols,
        torch.clamp(blocks.rows[owner] - first_row, max=_BLOCK_ROWS),
        torch.clamp(cols - first_col, max=_BLOCK_COLS),
    ]


def _select(blocks: _Blocks, keep: torch.Tensor) -> _Blocks:
    """Give the blocks where ``keep`` is True."""
    return _Blocks(*(column[keep] for column in blocks))


def _concat(first: _Blocks, second: _Blocks) -> _Blocks:
    """Give the blocks of ``first`` and then of ``second``."""
    return _Blocks(*(torch.cat(pair) for pair in zip(first, second, strict=True)))


class _TileTable(NamedTuple):
    """The tile table of a plan and the constexpr values that come from it."""

    table: torch.Tensor  # (tiles, _TILE_COLUMNS) int64 on the CPU
    scale: int
    offset_dtype: tl.dtype


def _tile_table(blocks: _Blocks) -> _TileTable:
    """Give the tile table of all the blocks, sorted by parameter and source offset.

    The scale is the largest of 8, 4 and 2 that divides each offset, stride and column
    count, or 1. The offsets are int32 when the offset of each lane of each tile (the
    lanes with a mask included) is less than 2^31. O(T log T) for T tiles.
    """
    flat = (blocks.rows == 1) | (blocks.stride == blocks.cols)
    columns = [
        torch.cat(pair)
        for pair in zip(
            _flat_tiles(_select(blocks, flat)),
            _strided_tiles(_select(blocks, ~flat)),
            strict=True,
        )
    ]
    param, source, out, source_stride, out_stride, rows, cols = columns
    order = torch.argsort(source, stable=True)
    order = order[torch.argsort(param[order], stable=True)]
    param, source, out, source_stride, out_stride, rows, cols = (
        column[order] for column in columns
    )

    has_out = out >= 0
    scale = table_unit(
        torch.cat([source, out[has_out], source_stride, out_stride, cols])
    )
    last_lanes = (
        _BLOCK_COLS
        - 1
        + torch.cat(
            [
                source + (_BLOCK_ROWS - 1) * source_stride,
                torch.where(has_out, out + (_BLOCK_ROWS - 1) * out_stride, 0),
            ]
        )
    )
    widest = int(last_lanes.max()) if last_lanes.numel() else 0
    table = torch.stack(
        [
            param,
            source // scale,
            torch.where(has_out, out // scale, -1),
            source_stride // scale,
            out_stride // scale,
            rows,
            cols // scale,
        ],
        dim=1,
    )
    offset_dtype = tl.int32 if widest < INT32_LIMIT else tl.int64
    return _TileTable(table.contiguous(), scale, offset_dtype)


# ── host: checks ────────────────────────────────────────────────────────────


def _check_shapes(shapes: Sequence[Sequence[int]]) -> list[tuple[int, ...]]:
    """Give the local shapes as tuples.

    Raises:
        ValueError: If a size is negative
    """
    result = [tuple(int(size) for size in shape) for shape in shapes]
    for param, shape in enumerate(result):
        if any(size < 0 for size in shape):
            raise ValueError(f"the shape of param {param} has a negative size: {shape}")
    return result


def _check_pieces(pieces: Sequence[PackPiece], num_params: int) -> list[PackPiece]:
    """Give the pieces that have elements, after the checks of their fields. O(pieces).

    Raises:
        ValueError: If a piece is not a PackPiece, has a parameter index out of range,
            a negative offset, or a shape and strides of different lengths
    """
    result = []
    for piece in pieces:
        if not isinstance(piece, PackPiece):
            raise ValueError(
                f"each piece must be a PackPiece, got {type(piece).__name__}"
            )
        if not 0 <= piece.param < num_params:
            raise ValueError(
                f"the piece {piece} refers to param {piece.param}, but the plan has "
                f"{num_params} params. Give the index of the param in shapes."
            )
        if piece.offset < 0 or piece.out_offset < 0:
            raise ValueError(
                f"the offsets of a piece must not be negative, got {piece}"
            )
        if len(piece.shape) != len(piece.strides):
            raise ValueError(
                f"a piece must have one stride for each dim, got {piece}. Give "
                "tuple(view.shape) and tuple(view.stride())."
            )
        if piece.numel > 0:
            result.append(piece)
    return result


def _check_tensors(
    name: str,
    tensors: Sequence[torch.Tensor],
    shapes: Sequence[tuple[int, ...]],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Check one sequence of local tensors against the plan. O(params).

    Raises:
        ValueError: If the count, the type, the device, the dtype, the shape or the
            layout of a tensor is not that of the plan
    """
    if len(tensors) != len(shapes):
        raise ValueError(
            f"{name} must have one tensor for each of the {len(shapes)} params of the "
            f"plan, got {len(tensors)}"
        )
    for param, (tensor, shape) in enumerate(zip(tensors, shapes, strict=True)):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"{name}[{param}] must be a tensor, got {type(tensor).__name__}"
            )
        if tensor.device != device:
            raise ValueError(
                f"{name}[{param}] must be on {device}, the device of the plan, got "
                f"{tensor.device}. Keep the torch code for tensors that are not on "
                "CUDA."
            )
        if tensor.dtype != dtype or tuple(tensor.shape) != shape:
            raise ValueError(
                f"{name}[{param}] must be {dtype} of the shape {shape}, got "
                f"{tensor.dtype} of the shape {tuple(tensor.shape)}. Build a plan for "
                "these dtypes and shapes."
            )
        if not tensor.is_contiguous():
            raise ValueError(
                f"{name}[{param}] must be contiguous, got the strides "
                f"{tensor.stride()}. Give a contiguous copy."
            )


def _check_out(
    out: torch.Tensor, out_numel: int, dtype: torch.dtype, device: torch.device
) -> None:
    """Check the output buffer of a call.

    Raises:
        ValueError: If ``out`` is not a contiguous tensor of the wire dtype on the
            device of the plan with ``out_numel`` elements or more
    """
    if not isinstance(out, torch.Tensor):
        raise ValueError(f"out must be a tensor, got {type(out).__name__}")
    if out.device != device or out.dtype != dtype:
        raise ValueError(
            f"out must be {dtype} on {device}, got {out.dtype} on {out.device}. Give "
            "the send buffer of the wire dtype of the plan."
        )
    if out.numel() < out_numel or not out.is_contiguous():
        raise ValueError(
            f"out must be contiguous with {out_numel} elements or more, got "
            f"{out.numel()} elements, contiguous={out.is_contiguous()}"
        )


def _check_counts(counts: torch.Tensor, device: torch.device) -> None:
    """Check the two non-finite counters of a call.

    Raises:
        ValueError: If ``counts`` is not a contiguous int64 tensor of two elements on
            the device of the plan
    """
    if not isinstance(counts, torch.Tensor):
        raise ValueError(f"counts must be a tensor, got {type(counts).__name__}")
    if (
        counts.device != device
        or counts.dtype != torch.int64
        or counts.numel() != 2
        or not counts.is_contiguous()
    ):
        raise ValueError(
            f"counts must be a contiguous int64 tensor of 2 elements on {device} (the "
            f"state and the gradient counters), got {counts.dtype} of the shape "
            f"{tuple(counts.shape)} on {counts.device}"
        )


def _check_betas(betas: Sequence[float], num_params: int) -> tuple[float, ...]:
    """Give the momentum coefficients as floats.

    Raises:
        ValueError: If the count is not the parameter count, or a value is not a real
            number
    """
    if len(betas) != num_params:
        raise ValueError(
            f"betas must have one muon_beta for each of the {num_params} params, got "
            f"{len(betas)}"
        )
    try:
        return tuple(float(beta) for beta in betas)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"each muon_beta must be a real number, got {betas!r}"
        ) from error


# ── host: the plan ──────────────────────────────────────────────────────────


class MomentumPack:
    """The plan of the momentum pack of one routing table: one launch for each step.

    Build it one time from the static description of the step: the local shape of
    each parameter, the pieces and their places in ``out``, and the dtypes. Then call
    it in each step with the tensors of the step.

    A call does no host synchronization. Its host work is O(params): it compares the
    tensors and the betas with those of the last call. New tensors (for example after
    ``zero_grad(set_to_none=True)``) or new betas cause one asynchronous upload of a
    small table. During the capture of a CUDA graph, such an upload is not permitted:
    call the plan one time with the same tensors and betas before the capture.

    The first call of a variant compiles the kernel. The variants are the values of
    ``substitute_momentum`` and the 16-byte alignment of the tensors.

    The memory. The plan keeps ``device_bytes`` of tables. Each call gets these
    buffers of the caller: the gradients and the momenta (the local shapes of the
    plan), ``out`` (``out_numel`` values of the wire dtype) and ``counts`` (two int64
    values). The plan keeps no reference to them. It keeps the key of each tensor
    (``_launch.tensor_key``) and a weak reference to its storage, thus a new tensor
    needs no new plan.
    """

    def __init__(
        self,
        shapes: Sequence[Sequence[int]],
        pieces: Sequence[PackPiece],
        out_numel: int,
        *,
        device: torch.device | str | int,
        grad_dtype: torch.dtype = torch.float32,
        state_dtype: torch.dtype = torch.float32,
        wire_dtype: torch.dtype = torch.bfloat16,
        sm_budget: int | None = None,
        partition: bool = True,
    ) -> None:
        """Check the layout and build the tile table on the device.

        Args:
            shapes: The local shape of each parameter: the shape of its local shard
            pieces: The pieces of all the waves (the send pieces and the local pieces).
                An element of a local tensor can be in one piece or in none
            out_numel: The element count of ``out``
            device: The CUDA device of the tensors
            grad_dtype: The dtype of the gradients
            state_dtype: The dtype of the momenta (the state dtype of the step)
            wire_dtype: The dtype of ``out`` (the wire dtype of the step)
            sm_budget: The SMs that the kernel can use, or None for the preset
                ``DEFAULT_SM_BUDGET`` (116)
            partition: True (the preset) launches on a partition of ``sm_budget``
                SMs. False launches on the current stream (``_launch``)

        Raises:
            ValueError: If the device is not a CUDA device, a dtype is not supported,
                a piece is not valid, two pieces of a parameter overlap, two places in
                ``out`` overlap, a place is outside ``out``, or ``sm_budget`` is
                less than 1

        Complexity: O(R log R + T log T) host work for R rows of the pieces and T
        tiles, one time. The upload of the tile table does not synchronize the host.
        """
        self.device = check_device(device, "the momentum pack runs")
        self.shapes = _check_shapes(shapes)
        self.out_numel = int(out_numel)
        self.grad_dtype = grad_dtype
        self.state_dtype = state_dtype
        self.wire_dtype = wire_dtype
        self._grad_tl = TRITON_DTYPES[check_dtype("grad_dtype", grad_dtype)]
        self._state_tl = TRITON_DTYPES[check_dtype("state_dtype", state_dtype)]
        check_dtype("wire_dtype", wire_dtype)
        self._sm_budget = resolve_sm_budget(sm_budget)
        self.partition = bool(partition)
        pieces = _check_pieces(pieces, len(self.shapes))
        _check_out_places(pieces, self.out_numel)

        numels = [math.prod(shape) for shape in self.shapes]
        piece_blocks = [
            (piece.param, *block) for piece in pieces for block in _piece_blocks(piece)
        ]
        blocks = _Blocks(
            *torch.tensor(piece_blocks, dtype=torch.int64).reshape(-1, 6).T
        )
        blocks = _concat(blocks, _gap_blocks(pieces, blocks, numels))
        tiles = _tile_table(_select(blocks, blocks.rows * blocks.cols > 0))
        if tiles.table.shape[0] >= INT32_LIMIT:
            raise ValueError(
                f"the plan has {tiles.table.shape[0]} tiles, more than one launch "
                "takes. Divide the parameters between two plans."
            )
        self.num_tiles = int(tiles.table.shape[0])
        self._scale = tiles.scale
        self._offset_dtype = tiles.offset_dtype
        self._tile_grid = tile_grid_stream(self._sm_budget, self.device, self.partition)
        with torch.cuda.device(self.device):
            self._tiles = upload(tiles.table, self.device)
        self._addresses: torch.Tensor | None = None
        self._aligned = False
        self._tensor_keys: list[tuple | None] = []
        self._storage_refs: list[StorageWeakRef] = []
        self._weights: torch.Tensor | None = None
        self._betas: tuple[float, ...] | None = None

    def _device_tensors(self) -> list[torch.Tensor]:
        """Give the device tensors that the plan keeps at this time."""
        tables = (self._tiles, self._addresses, self._weights)
        return [table for table in tables if table is not None]

    @property
    def device_bytes(self) -> int:
        """Give the device bytes that the plan keeps for as long as it exists.

        The tile table, and the two tables that the first call makes: the addresses (16
        bytes for each parameter) and the betas (8 bytes for each parameter). The
        caching allocator rounds each tensor up to a multiple of 512 bytes. O(1).
        """
        num_params = len(self.shapes)
        held = sum(tensor.nbytes for tensor in self._device_tensors())
        if self._addresses is None:
            held += 16 * num_params
        if self._weights is None:
            held += 8 * num_params
        return held

    def __call__(
        self,
        grads: Sequence[torch.Tensor],
        momenta: Sequence[torch.Tensor],
        betas: Sequence[float],
        out: torch.Tensor,
        counts: torch.Tensor,
        *,
        substitute_momentum: bool,
    ) -> None:
        """Update each momentum in place, and write the Nesterov pieces into ``out``.

        The kernel does the finite gradient, the momentum and Nesterov ops, the pack
        of each wave and the wire copy of each local piece. The elements of ``out``
        that no piece holds stay as they are.

        Args:
            grads: The local gradient of each parameter: the local shard of its grad
            momenta: The local momentum of each parameter
            betas: The momentum coefficient β of each parameter
            out: The send buffers and the local pieces, of the wire dtype
            counts: The two input counters of the step: the kernel adds the
                non-finite momentum values to ``counts[0]`` and the non-finite
                gradient values to ``counts[1]``
            substitute_momentum: True for the input policy "repair": a non-finite
                gradient value becomes the repaired momentum value, not 0

        Raises:
            ValueError: If a tensor does not agree with the plan, the count of
                ``betas`` is not the parameter count, ``substitute_momentum`` is not a
                bool, or the tables must change during the capture of a CUDA graph

        Complexity: O(params) host work, and one launch.
        """
        if not isinstance(substitute_momentum, bool):
            raise ValueError(
                "substitute_momentum must be a bool (True for the input policy "
                f"'repair'), got {substitute_momentum!r}"
            )
        _check_out(out, self.out_numel, self.wire_dtype, self.device)
        _check_counts(counts, self.device)
        keys = [tensor_key(tensor) for tensor in itertools.chain(grads, momenta)]
        num_params = len(self.shapes)
        new_tensors = (
            len(grads) != num_params
            or len(momenta) != num_params
            or keys != self._tensor_keys
        )
        new_betas = tuple(betas) != self._betas
        if new_tensors:
            _check_tensors("grads", grads, self.shapes, self.grad_dtype, self.device)
            _check_tensors(
                "momenta", momenta, self.shapes, self.state_dtype, self.device
            )
        betas = _check_betas(betas, len(self.shapes)) if new_betas else self._betas
        if (new_tensors or new_betas) and torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "the tensors or the betas of the plan changed during the capture of a "
                "CUDA graph, and the new tables need an upload. Call the plan one time "
                "with these tensors and betas before the capture."
            )
        with torch.cuda.device(self.device):
            if new_tensors:
                self._bind_tensors(grads, momenta, keys)
            if new_betas:
                self._bind_betas(betas)
            if self.num_tiles:
                self._launch(out, counts, substitute_momentum)

    def _bind_tensors(
        self,
        grads: Sequence[torch.Tensor],
        momenta: Sequence[torch.Tensor],
        keys: list[tuple | None],
    ) -> None:
        """Upload the addresses of new tensors, and keep their key. O(params)."""
        addresses = [
            (grad.data_ptr(), momentum.data_ptr())
            for grad, momentum in zip(grads, momenta, strict=True)
        ]
        host = torch.tensor(addresses, dtype=torch.int64).reshape(-1, 2)
        self._addresses = upload(host, self.device)
        self._aligned = all(address % 16 == 0 for pair in addresses for address in pair)
        self._storage_refs = [
            StorageWeakRef(tensor.untyped_storage())
            for tensor in itertools.chain(grads, momenta)
        ]
        self._tensor_keys = keys

    def _bind_betas(self, betas: tuple[float, ...]) -> None:
        """Upload fp32(beta) and fp32(1 - beta) of each parameter, as ATen makes them.

        The Python floats are fp64: 1 - beta rounds in fp64, then each value rounds to
        fp32. O(params).
        """
        host = torch.tensor([(beta, 1 - beta) for beta in betas], dtype=torch.float64)
        self._weights = upload(host.reshape(-1, 2).to(torch.float32), self.device)
        self._betas = betas

    def _launch(
        self, out: torch.Tensor, counts: torch.Tensor, substitute: bool
    ) -> None:
        """Launch the kernel on the grid of the SM budget. O(1)."""
        args = (
            self._tiles,
            self._addresses,
            self._weights,
            out,
            counts,
            self.num_tiles,
        )
        meta = dict(
            GRAD_DTYPE=self._grad_tl,
            STATE_DTYPE=self._state_tl,
            OFFSET_DTYPE=self._offset_dtype,
            SUBSTITUTE_MOMENTUM=substitute,
            SCALE=self._scale,
            ALIGNED=self._aligned,
            BLOCK_ROWS=_BLOCK_ROWS,
            BLOCK_COLS=_BLOCK_COLS,
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )
        kernel = _momentum_pack_kernel
        with partition_scope(self._sm_budget, self.device, self.partition) as sm_count:
            grid = stage_grid(
                self._tile_grid, kernel, args, meta, self.num_tiles, sm_count
            )
            kernel[(grid,)](*args, **meta)
