"""The resident stage of the routed Muon step: the gather and the NorMuon epilogue.

What the kernels compute
------------------------
In each wave, the resident rank of an item assembles the item from its pieces,
orthogonalizes each shape group, and sends the scaled update of each piece back to its
owners. :class:`ResidentPlan` does the two stages around the Newton-Schulz (NS)
iteration for all the shape groups of one wave:

1. :meth:`ResidentPlan.gather`, one launch. Each piece of an item comes from ``recv``
   (the buffer of the forward all-to-all) or from the send arena of
   :class:`~mockingbird.kernels.momentum.MomentumPack` (a local piece). The kernel
   copies it into the stack of its group, (batch, rows, cols) in the state dtype. The
   stack is the input of the NS.
2. :meth:`ResidentPlan.epilogue`. For each item: the NorMuon variance reduction (if
   ``use_normuon``), with the repair of the NorMuon state, then the Muon scale
   0.2·sqrt(max(rows, cols)). Each scatter piece of the update goes into ``rev_send`` or
   into the local update buffer (the pieces that stay on the rank) in the wire dtype.
   Without NorMuon this is one launch. With NorMuon it is two launches: the reduction,
   then the scale.

The bit contract
----------------
The stacks, the NorMuon states, the counters, ``rev_send`` and the local update buffer
have the bits of the torch form of the stage for the same NS output. Only the NaN
payloads can be different. For each item, the torch form is
:func:`mockingbird.functional.scaled_update`, with
:func:`mockingbird.functional.normuon_` for NorMuon. ``tests/common/routed_step.py``
builds the routed pieces. The epilogue does no RMS normalization of the update, and
the NorMuon state holds one value for each index of the long side. The rounding
points:

- The gather converts the wire dtype to the state dtype, as ``copy_`` does: a
  conversion to a wider dtype is exact, a conversion to a narrower dtype rounds to
  nearest even.
- The NS output goes to ``ortho_out`` in the state dtype, as ``.to(state_dtype)``
  converts it.
- The NorMuon reductions (the mean of squares, and the two sums over the state) have
  the order of the ATen reduction kernel for the shape of the item and the SM count of
  the device (``_aten_reduce``). The order of an item that is not square is the mean
  along its strided short side. The order of a square item is the mean of each
  contiguous row of the new tensor of ``square``.
- Each fp32 operation rounds to nearest one time: the square, each add of a
  reduction, the mean factor, ``lerp`` (one FMA, as the ATen kernel), ``tl.rsqrt``
  (``rsqrt.approx``, as CUDA ``rsqrtf``), ``tl.sqrt_rn``, ``tl.div_rn`` and the
  products. Each launch sets ``enable_fp_fusion=False``, thus the compiler does not
  contract a product and an add. The input of ``tl.rsqrt`` is 1e-10 or more, thus
  its flush of subnormal values to zero has no effect.
- The Python scalars round to fp32 one time, as ATen converts them: 1 - beta2 and
  0.2·sqrt(n) in fp64 first.
- The Muon scale rounds to the dtype of ``ortho_out``, then the store rounds to the
  wire dtype, to nearest even.

The work layout
---------------
The gather tile table has one int64 row for each tile of at most 16 rows of 256
columns of one piece (the ``GATHER_*`` columns of ``_resident_kernel``). A piece of
full rows gets flat tiles of 16 runs of 256 elements.

The epilogue has two tile types:

- A reduction tile gives the mean of squares of ``width`` kept indices of one item,
  over the full reduced side. The last reduction tile of an item in time (an int32
  counter for each item, no float atomics, no wait) adds the two sums, repairs and
  updates the state, and stores the step sizes and the norm quotient of the item.
- A scale tile reads one block of one scatter piece from the NS output, and writes it
  into its target. A tall item has contiguous rows in the NS output, thus its tiles are
  tall. A replica is one more scatter piece of the same item.

The group, scalar, segment and order tables of the epilogue are the ``GROUP_*``,
``SCALAR_*``, segment and order tables of ``_resident_kernel``. The segments of the
reduction tiles go in the order of the values that one tile reads, largest first. A
call uploads the table of the places of the NS outputs (``X_*``) and the table of the
NorMuon state addresses when they change.
The reduction constants of a shape are compile-time values of a class: the groups of
one class share one compiled tile body. The units of the tables are compile-time
values too: the largest of 8, 4 and 2 that divides the target offsets and the piece
widths, the values of the place table, the first row (tall group) or column of each
piece, the rows of each piece of a tall group, and the kept length of a class. Thus
the compiler makes vector loads and stores.

The input prerequisites
-----------------------
- The pieces of one item do not overlap in the gather. The pieces of one target buffer
  do not overlap. A piece is a rectangle of its item: two ranges, or more with the
  range (0, 1) for each first dim of size 1 (an expert item).
- ``recv``, the send arena, ``rev_send`` and the local update buffer are contiguous
  tensors of the wire dtype on the device of the plan. The stack buffer is contiguous
  and has the state dtype.
- The NS output of a group has the layout that the NS plans give: for a tall group
  the transposed view of a (batch, cols, rows) stack (a row stride of 1), else a
  (batch, rows, cols) stack with a column stride of 1. The other strides can have any
  value.
- The NorMuon state of an item is a contiguous fp32 tensor of the shape of
  :func:`mockingbird.functional.normuon_shape`: (rows, 1) for rows >= cols, else
  (1, cols).
- Two calls of one plan do not run at the same time, because they share the scratch,
  the counters and the block queue. Two plans (for example of two waves) can.

What sm_budget does
-------------------
``sm_budget`` is the number of SMs that the kernels can use. None gives the preset
``DEFAULT_SM_BUDGET`` (116). The plan launches in ``partition_scope``: on a partition
of ``sm_budget`` SMs, or on the current stream with ``partition=False`` (``_launch``).
On a partition and at a budget of all the SMs, each kernel has one program for each
tile. On a plain stream, each kernel has the grid of the budget, and its programs claim
their tiles from the block queue: the module docstring of ``_launch`` gives the timing.
The tile of an element does not change its arithmetic, thus the budget and the stream
never change the bits.

Public names: :class:`ResidentGroup`, :class:`GatherPiece`, :class:`ScatterPiece`,
:class:`ResidentPlan`.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import NamedTuple

import torch
import triton.language as tl
from torch.multiprocessing.reductions import StorageWeakRef

from mockingbird.kernels import _resident_kernel as kernels
from mockingbird.kernels._aten_reduce import (
    RowOrder,
    StridedMeanOrder,
    row_order,
    strided_mean_order,
    sum_order,
)
from mockingbird.kernels._launch import (
    INT32_LIMIT,
    SCALAR_DTYPES,
    TABLE_UNITS,
    TRITON_DTYPES,
    block_queue,
    carve,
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

__all__ = ["GatherPiece", "ResidentGroup", "ResidentPlan", "ScatterPiece"]

# ── constants ───────────────────────────────────────────────────────────────

# The Muon scale: 0.2·sqrt(max(rows, cols)).
MUON_SCALE = 0.2

_SOURCES = {"recv": 0, "arena": 1}
_TARGETS = {"rev_send": 0, "local": 1}

# The gather tile: 16 rows of 256 columns, 4 warps.
_GATHER_ROWS = 16
_GATHER_COLS = 256
_GATHER_WARPS = 4

# The epilogue: 4 warps. A reduction tile of the strided order covers at most 128 kept
# indices. A tile of the row order covers 32 rows.
_EPILOGUE_WARPS = 4
_STRIDED_WIDTH = 128
_ROW_WIDTH = 32


# ── public records ──────────────────────────────────────────────────────────


class ResidentGroup(NamedTuple):
    """One shape group of a wave: ``batch`` items of (rows, cols).

    Attributes:
        rows: The rows of each item
        cols: The columns of each item
        batch: The number of items, in the order of the stack
    """

    rows: int
    cols: int
    batch: int


class GatherPiece(NamedTuple):
    """One piece of one item that the gather copies into the stack.

    The values of the piece are contiguous in the source, in row-major order, as
    ``recv[offset : offset + numel].view(shape)`` reads them.

    Attributes:
        group: The index of the group in the plan
        item: The index of the item in its group
        ranges: The half-open (lo, hi) of each dim of the item extent. The first
            dims of an expert item must have the range (0, 1)
        source: "recv" for a piece from the forward all-to-all, "arena" for a local
            piece (its place in the send arena of MomentumPack)
        offset: The element offset of the first value in the source
    """

    group: int
    item: int
    ranges: tuple[tuple[int, int], ...]
    source: str
    offset: int


class ScatterPiece(NamedTuple):
    """One piece of the update of one item that the epilogue writes.

    Attributes:
        group: The index of the group in the plan
        item: The index of the item in its group
        ranges: The ranges of the piece, as in :class:`GatherPiece`
        target: "rev_send" for a piece to the reverse all-to-all, "local" for a
            piece that stays on the rank (the local update buffer)
        offset: The element offset of the first value in the target
    """

    group: int
    item: int
    ranges: tuple[tuple[int, int], ...]
    target: str
    offset: int


# ── host: checks ────────────────────────────────────────────────────────────


def _check_flag(name: str, value: object) -> bool:
    """Give a bool option.

    Raises:
        ValueError: If ``value`` is not a bool
    """
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _check_normuon(use_normuon: object, state_dtype: torch.dtype) -> bool:
    """Do a check of use_normuon, and give it.

    Raises:
        ValueError: If ``use_normuon`` is not a bool, or if it is True with a state
            dtype other than fp32
    """
    use_normuon = _check_flag("use_normuon", use_normuon)
    if use_normuon and state_dtype != torch.float32:
        raise ValueError(
            "the kernels copy the NorMuon epilogue only for state_dtype=torch.float32, "
            f"got {state_dtype}. Keep the torch path for this state dtype."
        )
    return use_normuon


def _check_groups(groups: Sequence[ResidentGroup]) -> list[ResidentGroup]:
    """Give the groups as ResidentGroup values. O(groups).

    Raises:
        ValueError: If there is no group, or a group has a size less than 1, or an
            item has 2^31 elements or more
    """
    if not groups:
        raise ValueError("a resident plan must have one group or more. Give the groups")
    result = []
    for index, group in enumerate(groups):
        if not isinstance(group, tuple) or len(group) != 3:
            raise ValueError(
                f"groups[{index}] must be a ResidentGroup (rows, cols, batch), got "
                f"{group!r}"
            )
        rows, cols, batch = (int(value) for value in group)
        if rows < 1 or cols < 1 or batch < 1:
            raise ValueError(
                f"groups[{index}] must have rows, cols and batch of 1 or more, got "
                f"{group!r}. Remove the empty group."
            )
        if rows * cols >= INT32_LIMIT:
            raise ValueError(
                f"groups[{index}] has items of {rows * cols} elements, but the kernels "
                "address one item with int32 offsets. Divide the item."
            )
        result.append(ResidentGroup(rows, cols, batch))
    return result


class _Rect(NamedTuple):
    """One piece as a rectangle of its item, and its place in its buffer."""

    group: int
    item: int
    row: int
    col: int
    rows: int
    cols: int
    buffer: int
    offset: int


def _check_piece(
    name: str,
    piece: object,
    kind: type,
    buffers: dict[str, int],
    groups: Sequence[ResidentGroup],
) -> _Rect | None:
    """Give one piece as a rectangle, or None for a piece with no element. O(dims).

    Raises:
        ValueError: If the piece is not of ``kind``, refers to a group or an item that
            does not exist, names a buffer that does not exist, has a negative offset,
            or has ranges that are not a rectangle inside its item
    """
    if not isinstance(piece, kind):
        raise ValueError(f"{name} must be a {kind.__name__}, got {piece!r}")
    group, item, ranges, buffer, offset = piece
    if not 0 <= group < len(groups):
        raise ValueError(
            f"{name} refers to group {group}, but the plan has {len(groups)} groups"
        )
    rows, cols, batch = groups[group]
    if not 0 <= item < batch:
        raise ValueError(
            f"{name} refers to item {item}, but group {group} has {batch} items"
        )
    if buffer not in buffers:
        raise ValueError(
            f"{name} names the buffer {buffer!r}, expected one of {sorted(buffers)}"
        )
    if type(offset) is not int or offset < 0:
        raise ValueError(f"{name} must have an int offset of 0 or more, got {offset!r}")
    ranges = tuple(tuple(pair) for pair in ranges)
    leading, matrix = ranges[:-2], ranges[-2:]
    if len(matrix) != 2 or any(pair != (0, 1) for pair in leading):
        raise ValueError(
            f"{name} must have two ranges, or more with (0, 1) for each first dim, "
            f"got {ranges}. Give the ranges in the item extent."
        )
    (row0, row1), (col0, col1) = matrix
    if not (0 <= row0 <= row1 <= rows and 0 <= col0 <= col1 <= cols):
        raise ValueError(
            f"{name} has the ranges {ranges}, outside its item of {rows} x {cols}"
        )
    if row0 == row1 or col0 == col1:
        return None
    return _Rect(
        group, item, row0, col0, row1 - row0, col1 - col0, buffers[buffer], offset
    )


def _check_buffer_overlap(name: str, rects: Sequence[_Rect]) -> None:
    """Make sure that the ranges of the pieces in one buffer do not overlap.

    O(P log P) for P pieces.

    Raises:
        ValueError: If two pieces overlap in one buffer
    """
    places = sorted(
        (rect.buffer, rect.offset, rect.offset + rect.rows * rect.cols, rect)
        for rect in rects
    )
    for first, second in itertools.pairwise(places):
        if first[0] == second[0] and second[1] < first[2]:
            raise ValueError(
                f"two {name} pieces overlap in one buffer: {first[3]} and {second[3]}. "
                "Give each piece its own range of its buffer."
            )


def _check_item_overlap(
    rects: Sequence[_Rect], groups: Sequence[ResidentGroup]
) -> None:
    """Make sure that the gather pieces of one item do not overlap.

    Each row of each piece is an interval of the flat stack. After a sort, two
    consecutive intervals must not overlap. O(R log R) for R rows of the pieces.

    Raises:
        ValueError: If two gather pieces of one item overlap
    """
    if not rects:
        return
    starts, ends = [], []
    item_base = [0] * len(groups)
    total = 0
    for index, (rows, cols, batch) in enumerate(groups):
        item_base[index] = total
        total += batch * rows * cols
    for rect in rects:
        rows, cols, _ = groups[rect.group]
        first = item_base[rect.group] + rect.item * rows * cols
        row = torch.arange(rect.row, rect.row + rect.rows, dtype=torch.int64)
        start = first + row * cols + rect.col
        starts.append(start)
        ends.append(start + rect.cols)
    start = torch.cat(starts)
    end = torch.cat(ends)
    order = torch.argsort(start)
    start, end = start[order], end[order]
    clash = torch.nonzero(start[1:] < end[:-1]).flatten()
    if clash.numel():
        raise ValueError(
            "two gather pieces overlap in their item at the flat stack element "
            f"{int(start[int(clash[0]) + 1])}. Each element of an item can come from "
            "one piece only."
        )


def _check_buffer(
    name: str,
    tensor: object,
    numel: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Do a check of one flat buffer of a call, and give it as a 1-D view.

    Raises:
        ValueError: If ``tensor`` is not a contiguous tensor of ``dtype`` on
            ``device`` with ``numel`` elements or more
    """
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a tensor, got {type(tensor).__name__}")
    if tensor.device != device or tensor.dtype != dtype:
        raise ValueError(
            f"{name} must be {dtype} on {device}, got {tensor.dtype} on "
            f"{tensor.device}. Give the buffer of the dtype of the plan."
        )
    if not tensor.is_contiguous() or tensor.numel() < numel:
        raise ValueError(
            f"{name} must be contiguous with {numel} elements or more, got "
            f"{tensor.numel()} elements, contiguous={tensor.is_contiguous()}"
        )
    return tensor.view(-1)


# ── host: the tables ────────────────────────────────────────────────────────


class _GatherTiles(NamedTuple):
    """The gather tile table and the constexpr values that come from it."""

    table: torch.Tensor  # (tiles, GATHER_COLUMNS) int64 on the CPU
    scale: int
    offset_dtype: tl.dtype


def _gather_tiles(
    rects: Sequence[_Rect],
    groups: Sequence[ResidentGroup],
    stack_offsets: Sequence[int],
) -> _GatherTiles:
    """Give the gather tile table of the pieces. O(tiles).

    A piece of full rows (or of one row) is one flat block: tiles of 16 runs of 256
    elements, and one tail tile. A different piece gets tiles of 16 rows of 256
    columns. The scale is the largest of 8, 4 and 2 that divides each offset, stride
    and column count, or 1.
    """
    if not rects:
        empty = torch.zeros((0, kernels.GATHER_COLUMNS.value), dtype=torch.int64)
        return _GatherTiles(empty, 1, tl.int32)
    columns = list(zip(*rects, strict=True))
    group = torch.tensor(columns[0], dtype=torch.int64)
    item, row, col, rows, cols, source, src = (
        torch.tensor(column, dtype=torch.int64) for column in columns[1:]
    )
    group_rows = torch.tensor([entry.rows for entry in groups])[group]
    group_cols = torch.tensor([entry.cols for entry in groups])[group]
    stack = torch.tensor(stack_offsets, dtype=torch.int64)[group]
    dst = stack + item * group_rows * group_cols + row * group_cols + col
    flat = (cols == group_cols) | (rows == 1)

    # Flat blocks: runs of _GATHER_COLS, _GATHER_ROWS runs for each tile, then a tail.
    keep = torch.nonzero(flat).flatten()
    length = rows[keep] * cols[keep]
    full_runs = length // _GATHER_COLS
    owner, index = owner_index(-(-full_runs // _GATHER_ROWS))
    first_run = index * _GATHER_ROWS
    start = first_run * _GATHER_COLS
    block = keep[owner]
    width = torch.full_like(start, _GATHER_COLS)
    flat_body = [
        source[block],
        src[block] + start,
        dst[block] + start,
        width,
        width,
        torch.clamp(full_runs[owner] - first_run, max=_GATHER_ROWS),
        width,
    ]
    tail = torch.nonzero(length % _GATHER_COLS).flatten()
    tail_block = keep[tail]
    tail_start = full_runs[tail] * _GATHER_COLS
    tail_width = torch.full_like(tail_start, _GATHER_COLS)
    flat_tail = [
        source[tail_block],
        src[tail_block] + tail_start,
        dst[tail_block] + tail_start,
        tail_width,
        tail_width,
        torch.ones_like(tail_start),
        length[tail] % _GATHER_COLS,
    ]

    # Strided blocks: tiles of _GATHER_ROWS rows of _GATHER_COLS columns.
    keep = torch.nonzero(~flat).flatten()
    row_tiles = -(-rows[keep] // _GATHER_ROWS)
    col_tiles = -(-cols[keep] // _GATHER_COLS)
    owner, index = owner_index(row_tiles * col_tiles)
    block = keep[owner]
    first_row = index // col_tiles[owner] * _GATHER_ROWS
    first_col = index % col_tiles[owner] * _GATHER_COLS
    strided = [
        source[block],
        src[block] + first_row * cols[block] + first_col,
        dst[block] + first_row * group_cols[block] + first_col,
        cols[block],
        group_cols[block],
        torch.clamp(rows[block] - first_row, max=_GATHER_ROWS),
        torch.clamp(cols[block] - first_col, max=_GATHER_COLS),
    ]
    table_columns = [
        torch.cat(parts) for parts in zip(flat_body, flat_tail, strided, strict=True)
    ]
    source_col, src_col, dst_col, src_stride, dst_stride, rows_col, cols_col = (
        table_columns
    )
    order = torch.argsort(dst_col, stable=True)
    table_columns = [column[order] for column in table_columns]
    source_col, src_col, dst_col, src_stride, dst_stride, rows_col, cols_col = (
        table_columns
    )
    scale = table_unit(torch.cat([src_col, dst_col, src_stride, dst_stride, cols_col]))
    last_lanes = (
        _GATHER_COLS
        - 1
        + torch.cat(
            [
                src_col + (_GATHER_ROWS - 1) * src_stride,
                dst_col + (_GATHER_ROWS - 1) * dst_stride,
            ]
        )
    )
    widest = int(last_lanes.max())
    table = torch.stack(
        [
            source_col,
            src_col // scale,
            dst_col // scale,
            src_stride // scale,
            dst_stride // scale,
            rows_col,
            cols_col // scale,
        ],
        dim=1,
    )
    offset_dtype = tl.int32 if widest < INT32_LIMIT else tl.int64
    return _GatherTiles(table.contiguous(), scale, offset_dtype)


def _kind(group: ResidentGroup) -> int:
    """Give the kind of a group: KIND_WIDE, KIND_SQUARE or KIND_TALL."""
    if group.rows > group.cols:
        return kernels.KIND_TALL.value
    if group.rows == group.cols:
        return kernels.KIND_SQUARE.value
    return kernels.KIND_WIDE.value


class _ScaleTiles(NamedTuple):
    """The scatter piece table, the scale tile table and their units."""

    pieces: torch.Tensor  # (pieces, PIECE_COLUMNS) int64 on the CPU
    tiles: torch.Tensor  # (tiles, TILE_COLUMNS) int32 on the CPU
    dest_unit: int  # divides each target offset and piece width
    start_unit: int  # divides the first row (tall) or column of each piece
    rows_unit: int  # divides the rows of each piece of a tall group


def _scale_tiles(
    rects: Sequence[_Rect], groups: Sequence[ResidentGroup]
) -> _ScaleTiles:
    """Give the scatter piece table and the scale tile table. O(pieces + tiles).

    The pieces go in the order of (group, item, row, column). The tile of a piece of a
    tall group is ``TALL_TILE``, else ``WIDE_TILE``. The first row of a piece of a
    tall group, and the first column of a different piece, start the contiguous axis
    of the NS output. The rows of a piece of a tall group limit its loads along that
    axis, thus their unit lets the compiler make vector loads.
    """
    rects = sorted(rects, key=lambda rect: (rect.group, rect.item, rect.row, rect.col))
    piece_table = torch.tensor(
        [
            [
                rect.group,
                rect.item,
                rect.row,
                rect.col,
                rect.rows,
                rect.cols,
                rect.buffer,
                rect.offset,
            ]
            for rect in rects
        ],
        dtype=torch.int64,
    ).reshape(-1, kernels.PIECE_COLUMNS.value)
    tall = torch.tensor(
        [_kind(groups[rect.group]) == kernels.KIND_TALL.value for rect in rects],
        dtype=torch.bool,
    )
    tile_rows = torch.where(tall, kernels.TALL_TILE[0], kernels.WIDE_TILE[0])
    tile_cols = torch.where(tall, kernels.TALL_TILE[1], kernels.WIDE_TILE[1])
    piece_rows = piece_table[:, kernels.PIECE_ROWS.value]
    piece_cols = piece_table[:, kernels.PIECE_COLS.value]
    col_tiles = -(-piece_cols // tile_cols)
    owner, index = owner_index(-(-piece_rows // tile_rows) * col_tiles)
    tile_table = torch.stack(
        [
            owner,
            index // col_tiles[owner] * tile_rows[owner],
            index % col_tiles[owner] * tile_cols[owner],
        ],
        dim=1,
    ).to(torch.int32)
    starts = torch.where(
        tall,
        piece_table[:, kernels.PIECE_ROW.value],
        piece_table[:, kernels.PIECE_COL.value],
    )
    dest = torch.cat([piece_table[:, kernels.PIECE_OFFSET.value], piece_cols])
    return _ScaleTiles(
        piece_table.contiguous(),
        tile_table.contiguous(),
        table_unit(dest),
        table_unit(starts),
        table_unit(piece_rows[tall]),
    )


class _ReductionClass(NamedTuple):
    """The compile-time constants of the reduction of one shape class.

    The fields have the names of the ``CLASS_*`` arguments of the reduction kernel.
    """

    row_order: bool
    block_height: int
    stride: int
    ctas: int
    steps: int
    width: int
    row_lanes: int
    row_steps: int
    row_vectorized: bool
    sum_lanes: int
    sum_steps: int
    sum_tail: int
    sum_vectorized: bool
    kept_unit: int


def _reduction_class(
    group: ResidentGroup, num_sms: int, max_threads_per_sm: int
) -> _ReductionClass:
    """Give the reduction constants of a group from the ATen orders. O(1).

    Raises:
        ValueError: If ATen uses an order for this shape that the kernels do not copy
    """
    kept, reduced = max(group.rows, group.cols), min(group.rows, group.cols)
    sums: RowOrder = sum_order(kept)
    sum_steps = -(-(kept - kept % 4) // (4 * sums.lanes)) if sums.vectorized else 0
    sum_tail = kept % 4 if sums.vectorized else 0
    if group.rows == group.cols:
        rows: RowOrder = row_order(reduced, kept)
        row_steps = -(-(reduced // 4) // rows.lanes) if rows.vectorized else 0
        return _ReductionClass(
            row_order=True,
            block_height=1,
            stride=1,
            ctas=1,
            steps=1,
            width=_ROW_WIDTH,
            row_lanes=rows.lanes,
            row_steps=row_steps,
            row_vectorized=rows.vectorized,
            sum_lanes=sums.lanes,
            sum_steps=sum_steps,
            sum_tail=sum_tail,
            sum_vectorized=sums.vectorized,
            kept_unit=1,
        )
    mean: StridedMeanOrder = strided_mean_order(
        reduced, kept, num_sms, max_threads_per_sm
    )
    return _ReductionClass(
        row_order=False,
        block_height=mean.block_height,
        stride=mean.stride,
        ctas=mean.ctas,
        steps=-(-reduced // (4 * mean.stride)),
        width=min(_STRIDED_WIDTH, max(32, 512 // mean.block_height)),
        row_lanes=1,
        row_steps=0,
        row_vectorized=False,
        sum_lanes=sums.lanes,
        sum_steps=sum_steps,
        sum_tail=sum_tail,
        sum_vectorized=sums.vectorized,
        kept_unit=next((unit for unit in TABLE_UNITS if kept % unit == 0), 1),
    )


# ── host: the plan ──────────────────────────────────────────────────────────


class ResidentPlan:
    """The tables of the gather and the epilogue of the shape groups of one wave.

    Build one plan for each wave, before the training steps: the plans of two waves
    can exist and run at the same time. Then call :meth:`gather` and :meth:`epilogue`
    in each step. A call does no host synchronization. New NS outputs, new NorMuon
    states or new host values of beta2 cause one asynchronous upload of a small table.
    During the capture of a CUDA graph, such an upload is not permitted: call the plan
    one time with the same tensors and values before the capture.

    The first call of a variant compiles its kernel. The variants are the dtypes of
    the buffers, the alignment of their addresses, and the reduction classes.

    The memory. The plan keeps ``device_bytes`` of tables and NorMuon scratch. The
    calls get these buffers of the caller:

    - :meth:`gather`: ``recv`` (``recv_numel`` values of the wire dtype), the send
      arena (``arena_numel`` values of the wire dtype) and the stack buffer ``out``
      (``stack_numel`` values of the state dtype)
    - :meth:`epilogue`: the NS outputs, ``rev_send`` (``rev_send_numel`` values of
      the wire dtype), ``local`` (``local_numel`` values of the wire dtype), and with
      NorMuon the states (one fp32 state of max(rows, cols) values for each item)
      and ``counts`` (two int64 values).

    The plan keeps no reference to these buffers. A call compares the places of the
    NS outputs and the keys of the states with those of the last call, thus a new
    tensor needs no new plan.
    """

    def __init__(
        self,
        groups: Sequence[ResidentGroup],
        gather: Sequence[GatherPiece],
        scatter: Sequence[ScatterPiece],
        *,
        device: torch.device | str | int,
        state_dtype: torch.dtype = torch.float32,
        wire_dtype: torch.dtype = torch.bfloat16,
        ns_dtype: torch.dtype = torch.bfloat16,
        use_normuon: bool = False,
        sm_budget: int | None = None,
        partition: bool = True,
    ) -> None:
        """Do a check of the layout and the options, and build the tables.

        Args:
            groups: The shape groups of the wave, in the order of the NS outputs
            gather: The pieces of the items: the pieces from ``recv`` and the local
                pieces from the send arena
            scatter: The pieces of the updates: the pieces to ``rev_send`` and the
                pieces to the local update buffer. A replica is one more piece
            device: The CUDA device of the tensors
            state_dtype: The state dtype of the step: the dtype of the stacks
            wire_dtype: The wire dtype of the step: the dtype of the four flat buffers
            ns_dtype: The dtype of the NS outputs that the epilogue reads: bf16 for
                the bf16 NS, fp16 or fp32 for the fp16 NS
            use_normuon: True for the NorMuon epilogue
            sm_budget: The SMs that the kernels can use, or None for the preset
                ``DEFAULT_SM_BUDGET`` (116)
            partition: True (the preset) launches on a partition of ``sm_budget``
                SMs. False launches on the current stream (``_launch``)

        Raises:
            ValueError: If the device is not a CUDA device, a dtype or an option is
                not supported (the message gives the reason), a group or a piece is
                not valid, two gather pieces of an item overlap, two pieces overlap
                in a buffer, ATen uses a reduction order for a group that the kernels
                do not copy, or ``sm_budget`` is less than 1

        Complexity: O(R log R + T) host work for R rows of the gather pieces and T
        tiles, one time. The uploads do not synchronize the host.
        """
        self.device = check_device(device, "the resident kernels run")
        self.state_dtype = check_dtype("state_dtype", state_dtype)
        self.wire_dtype = check_dtype("wire_dtype", wire_dtype)
        self.ns_dtype = check_dtype("ns_dtype", ns_dtype)
        self.use_normuon = _check_normuon(use_normuon, self.state_dtype)
        self.groups = _check_groups(groups)
        self._sm_budget = resolve_sm_budget(sm_budget)
        self.partition = bool(partition)
        gather_rects = [
            rect
            for index, piece in enumerate(gather)
            if (
                rect := _check_piece(
                    f"gather[{index}]", piece, GatherPiece, _SOURCES, self.groups
                )
            )
            is not None
        ]
        scatter_rects = [
            rect
            for index, piece in enumerate(scatter)
            if (
                rect := _check_piece(
                    f"scatter[{index}]", piece, ScatterPiece, _TARGETS, self.groups
                )
            )
            is not None
        ]
        _check_item_overlap(gather_rects, self.groups)
        _check_buffer_overlap("gather", gather_rects)
        _check_buffer_overlap("scatter", scatter_rects)
        self.recv_numel = _buffer_numel(gather_rects, _SOURCES["recv"])
        self.arena_numel = _buffer_numel(gather_rects, _SOURCES["arena"])
        self.rev_send_numel = _buffer_numel(scatter_rects, _TARGETS["rev_send"])
        self.local_numel = _buffer_numel(scatter_rects, _TARGETS["local"])
        self.num_items = sum(group.batch for group in self.groups)

        stack_sizes = [group.batch * group.rows * group.cols for group in self.groups]
        self._stack_offsets, self.stack_numel = carve(stack_sizes)
        gather_tiles = _gather_tiles(gather_rects, self.groups, self._stack_offsets)
        scale_tiles = _scale_tiles(scatter_rects, self.groups)
        if max(gather_tiles.table.shape[0], scale_tiles.tiles.shape[0]) >= INT32_LIMIT:
            raise ValueError(
                "the plan has more tiles than one launch takes. Divide the groups "
                "between two plans."
            )
        self.num_gather_tiles = int(gather_tiles.table.shape[0])
        self.num_scale_tiles = int(scale_tiles.tiles.shape[0])
        self._gather_scale = gather_tiles.scale
        self._gather_offset_dtype = gather_tiles.offset_dtype
        self._dest_unit = scale_tiles.dest_unit
        self._start_unit = scale_tiles.start_unit
        self._rows_unit = scale_tiles.rows_unit
        self._tile_grid = tile_grid_stream(self._sm_budget, self.device, self.partition)
        self._build_epilogue_tables()
        with torch.cuda.device(self.device):
            self._gather_table = upload(gather_tiles.table, self.device)
            self._gather_queue = block_queue(self.device)
            self._reduce_queue = block_queue(self.device)
            self._scale_queue = block_queue(self.device)
            self._piece_table = upload(scale_tiles.pieces, self.device)
            self._tile_table = upload(scale_tiles.tiles, self.device)
            self._group_table = upload(self._group_rows, self.device)
            self._scalar_table = upload(self._scalar_rows, self.device)
            self._segment_table = upload(self._segments, self.device)
            self._order_table = upload(self._order, self.device)
            if self.use_normuon:
                self._mean = torch.empty(
                    self._state_numel, dtype=torch.float32, device=self.device
                )
                self._step = torch.empty_like(self._mean)
                self._quotient = torch.empty(
                    self.num_items, dtype=torch.float32, device=self.device
                )
                self._counter = torch.zeros(
                    self.num_items, dtype=torch.int32, device=self.device
                )
                self._beta2_table = torch.zeros(
                    self.num_items, dtype=torch.float64, device=self.device
                )
        self._x_table: torch.Tensor | None = None
        self._x_key: tuple | None = None
        self._x_unit = 1
        self._state_addresses: torch.Tensor | None = None
        self._state_keys: list[tuple] = []
        self._state_refs: list[StorageWeakRef] = []
        self._beta2_values: tuple[float, ...] | None = None

    def _device_tensors(self) -> list[torch.Tensor]:
        """Give the device tensors that the plan keeps at this time."""
        tensors = [
            self._gather_table,
            self._gather_queue,
            self._reduce_queue,
            self._scale_queue,
            self._piece_table,
            self._tile_table,
            self._group_table,
            self._scalar_table,
            self._segment_table,
            self._order_table,
        ]
        if self.use_normuon:
            tensors += [
                self._mean,
                self._step,
                self._quotient,
                self._counter,
                self._beta2_table,
            ]
        tables = (self._x_table, self._state_addresses)
        return tensors + [table for table in tables if table is not None]

    @property
    def device_bytes(self) -> int:
        """Give the device bytes that the plan keeps for as long as it exists.

        The gather, scale and epilogue tables, the three block queues, the NorMuon
        scratch, and the tables that the first epilogue makes: the places of the NS
        outputs (24 bytes for each group) and, with NorMuon, the state addresses (8
        bytes for each item). The caching allocator rounds each tensor up to a
        multiple of 512 bytes. O(1).
        """
        held = sum(tensor.nbytes for tensor in self._device_tensors())
        if self._x_table is None:
            held += 24 * len(self.groups)
        if self.use_normuon and self._state_addresses is None:
            held += 8 * self.num_items
        return held

    # ── tables ──

    def _build_epilogue_tables(self) -> None:
        """Make the group, scalar, segment and order tables and the reduction classes.

        The segments of the reduction tiles go in the order of the values that one
        tile reads, largest first, thus the small tiles fill the end of the launch.
        The sort is stable. O(groups log groups) host work.

        Raises:
            ValueError: If ATen uses a reduction order that the kernels do not copy
        """
        properties = torch.cuda.get_device_properties(self.device)
        classes: dict[_ReductionClass, int] = {}
        group_rows, scalar_rows, group_tiles, tile_values = [], [], [], []
        item0 = 0
        state_sizes = [
            group.batch * max(group.rows, group.cols) for group in self.groups
        ]
        state_offsets, self._state_numel = carve(state_sizes)
        for group, state_offset in zip(self.groups, state_offsets, strict=True):
            kept, reduced = max(group.rows, group.cols), min(group.rows, group.cols)
            class_index, tiles, values = 0, 0, 0
            if self.use_normuon:
                constants = _reduction_class(
                    group,
                    properties.multi_processor_count,
                    properties.max_threads_per_multi_processor,
                )
                class_index = classes.setdefault(constants, len(classes))
                tiles = -(-kept // constants.width)
                values = reduced * constants.width
            row = [0] * kernels.GROUP_COLUMNS.value
            row[kernels.GROUP_KIND.value] = _kind(group)
            row[kernels.GROUP_ITEM0.value] = item0
            row[kernels.GROUP_KEPT.value] = kept
            row[kernels.GROUP_REDUCED.value] = reduced
            row[kernels.GROUP_STATE.value] = state_offset
            row[kernels.GROUP_CLASS.value] = class_index
            row[kernels.GROUP_REDUCE_TILES.value] = tiles
            group_rows.append(row)
            scalars = [0.0] * kernels.SCALAR_COLUMNS.value
            scalars[kernels.SCALAR_MUON.value] = MUON_SCALE * kept**0.5
            # MeanOps of ATen: factor = float(kept) / float(kept · reduced) in fp32.
            factor = torch.tensor(float(kept), dtype=torch.float32) / torch.tensor(
                float(kept * reduced), dtype=torch.float32
            )
            scalars[kernels.SCALAR_FACTOR.value] = float(factor)
            scalars[kernels.SCALAR_REDUCED.value] = float(reduced)
            scalar_rows.append(scalars)
            group_tiles.append(group.batch * tiles)
            tile_values.append(values)
            item0 += group.batch
        order = sorted(range(len(self.groups)), key=lambda index: -tile_values[index])
        segments = [0]
        for index in order:
            segments.append(segments[-1] + group_tiles[index])
        self._classes = list(classes)
        self.num_reduce_tiles = segments[-1]
        self._group_rows = torch.tensor(group_rows, dtype=torch.int64)
        # The fp64 values round to fp32 one time, as ATen converts a Python scalar.
        self._scalar_rows = torch.tensor(scalar_rows, dtype=torch.float64).to(
            torch.float32
        )
        self._segments = torch.tensor(segments, dtype=torch.int64)
        self._order = torch.tensor(order, dtype=torch.int64)

    def stacks(self, out: torch.Tensor) -> list[torch.Tensor]:
        """Give the stack of each group as a (batch, rows, cols) view of ``out``.

        Raises:
            ValueError: If ``out`` is not a contiguous tensor of the state dtype on
                the device of the plan with ``stack_numel`` elements or more
        """
        flat = _check_buffer(
            "out", out, self.stack_numel, self.state_dtype, self.device
        )
        return [
            flat[offset : offset + group.batch * group.rows * group.cols].view(
                group.batch, group.rows, group.cols
            )
            for group, offset in zip(self.groups, self._stack_offsets, strict=True)
        ]

    # ── the gather ──

    def gather(
        self,
        recv: torch.Tensor | None,
        arena: torch.Tensor | None,
        out: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Copy the pieces of all items into the stacks, in one launch.

        The elements of ``out`` that no piece holds stay as they are.

        Args:
            recv: The buffer of the forward all-to-all, of the wire dtype. None if no
                piece comes from it
            arena: The send arena of MomentumPack, of the wire dtype (it can be
                ``recv``). None if no piece comes from it
            out: The stack buffer: contiguous, of the state dtype, with
                ``stack_numel`` elements or more

        Returns:
            The stack of each group (:meth:`stacks`)

        Raises:
            ValueError: If a buffer does not agree with the plan

        Complexity: one launch, O(1) host work.
        """
        stacks = self.stacks(out)
        if recv is None and self.recv_numel:
            raise ValueError(
                f"recv must be a tensor: {self.recv_numel} elements come from it"
            )
        if arena is None and self.arena_numel:
            raise ValueError(
                f"arena must be a tensor: {self.arena_numel} elements come from it"
            )
        recv_flat = (
            None
            if recv is None
            else _check_buffer(
                "recv", recv, self.recv_numel, self.wire_dtype, self.device
            )
        )
        arena_flat = (
            None
            if arena is None
            else _check_buffer(
                "arena", arena, self.arena_numel, self.wire_dtype, self.device
            )
        )
        if not self.num_gather_tiles:
            return stacks
        recv_flat = arena_flat if recv_flat is None else recv_flat
        arena_flat = recv_flat if arena_flat is None else arena_flat
        args = (
            self._gather_table,
            recv_flat,
            arena_flat,
            out,
            self._gather_queue,
            self.num_gather_tiles,
        )
        meta = dict(
            OFFSET_DTYPE=self._gather_offset_dtype,
            SCALE=self._gather_scale,
            QUEUE=not self._tile_grid,
            BLOCK_ROWS=_GATHER_ROWS,
            BLOCK_COLS=_GATHER_COLS,
            num_warps=_GATHER_WARPS,
            enable_fp_fusion=False,
        )
        kernel = kernels.gather_kernel
        with (
            torch.cuda.device(self.device),
            partition_scope(self._sm_budget, self.device, self.partition) as sm_count,
        ):
            grid = stage_grid(
                self._tile_grid, kernel, args, meta, self.num_gather_tiles, sm_count
            )
            kernel[(grid,)](*args, **meta)
        return stacks

    # ── the epilogue ──

    def _check_outputs(self, outputs: Sequence[torch.Tensor]) -> list[list[int]]:
        """Do a check of the NS outputs, and give the x table row of each group.

        Raises:
            ValueError: If the count, a type, the dtype, the device, a shape or the
                contiguous axis of an output does not agree with the plan
        """
        if len(outputs) != len(self.groups):
            raise ValueError(
                f"the plan has {len(self.groups)} groups, got {len(outputs)} NS "
                "outputs. Give one output for each group, in the order of the groups."
            )
        rows_table = []
        base = outputs[0] if isinstance(outputs[0], torch.Tensor) else None
        for index, (group, tensor) in enumerate(zip(self.groups, outputs, strict=True)):
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(
                    f"ns_outputs[{index}] must be a tensor, got {type(tensor).__name__}"
                )
            stack = tensor.unsqueeze(0) if tensor.dim() == 2 else tensor
            expected = (group.batch, group.rows, group.cols)
            if (
                tensor.dtype != self.ns_dtype
                or tensor.device != self.device
                or tuple(stack.shape) != expected
                or (tensor.dim() == 2 and group.batch != 1)
            ):
                raise ValueError(
                    f"ns_outputs[{index}] must be {self.ns_dtype} of the shape "
                    f"{expected} on {self.device}, got {tensor.dtype} of the shape "
                    f"{tuple(tensor.shape)} on {tensor.device}"
                )
            stride_batch, stride_row, stride_col = stack.stride()
            tall = group.rows > group.cols
            unit, other = (stride_row, stride_col) if tall else (stride_col, stride_row)
            if unit != 1 and (group.rows if tall else group.cols) > 1:
                axis = "rows" if tall else "columns"
                raise ValueError(
                    f"ns_outputs[{index}] must have contiguous {axis}, the layout of "
                    f"the NS output, got the strides {tuple(tensor.stride())}. Give "
                    "the output of the NS as it is."
                )
            distance = tensor.data_ptr() - base.data_ptr()
            rows_table.append([distance // tensor.element_size(), stride_batch, other])
        return rows_table

    def _bind_outputs(self, outputs: Sequence[torch.Tensor]) -> None:
        """Upload the x table if the places of the NS outputs changed. O(groups).

        The table holds offsets from the first output, not addresses, and its key
        holds each value of the table. Thus a new output at the address of a freed
        output gives a correct table. The method also sets the unit of the table: the
        largest of 8, 4 and 2 that divides each value, or 1.

        Raises:
            ValueError: As :meth:`_check_outputs`, or if the table must change during
                the capture of a CUDA graph
        """
        rows = self._check_outputs(outputs)
        key = (outputs[0].dtype, tuple(map(tuple, rows)))
        if key == self._x_key:
            return
        if torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "the places of the NS outputs changed during the capture of a CUDA "
                "graph, and the plan must upload a new table. Call the plan one time "
                "with these outputs before the capture."
            )
        table = torch.tensor(rows, dtype=torch.int64)
        self._x_table = upload(table, self.device)
        self._x_unit = table_unit(table.view(-1))
        self._x_key = key

    def _bind_states(self, states: Sequence[torch.Tensor] | None) -> None:
        """Upload the addresses of the NorMuon states if they changed. O(items).

        Raises:
            ValueError: If the count, a type, the dtype, the device, the shape or the
                layout of a state is not correct, or if the table must change during
                the capture of a CUDA graph
        """
        if states is None or len(states) != self.num_items:
            count = None if states is None else len(states)
            raise ValueError(
                f"states must have one NorMuon state for each of the {self.num_items} "
                f"items, got {count}"
            )
        if not all(isinstance(state, torch.Tensor) for state in states):
            raise ValueError("each NorMuon state must be a tensor")
        keys = [tensor_key(state) for state in states]
        if keys == self._state_keys:
            return
        position = 0
        for group in self.groups:
            shape = (group.rows, 1) if group.rows >= group.cols else (1, group.cols)
            for _ in range(group.batch):
                state = states[position]
                if (
                    state.device != self.device
                    or state.dtype != torch.float32
                    or tuple(state.shape) != shape
                    or not state.is_contiguous()
                ):
                    raise ValueError(
                        f"states[{position}] must be a contiguous fp32 tensor of the "
                        f"shape {shape} on {self.device}, got {state.dtype} of the "
                        f"shape {tuple(state.shape)} on {state.device}, contiguous="
                        f"{state.is_contiguous()}"
                    )
                position += 1
        if torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "the NorMuon states changed during the capture of a CUDA graph, and "
                "the plan must upload a new table. Call the plan one time with these "
                "states before the capture."
            )
        host = torch.tensor([state.data_ptr() for state in states], dtype=torch.int64)
        self._state_addresses = upload(host, self.device)
        self._state_refs = [StorageWeakRef(state.untyped_storage()) for state in states]
        self._state_keys = keys

    def _beta2_argument(
        self, beta2: float | Sequence[float] | torch.Tensor | None
    ) -> tuple[torch.Tensor, int]:
        """Give the beta2 tensor of the kernel and its stride. O(items).

        A host value goes to the fp64 table of the plan. A device tensor goes to the
        kernel as it is.

        Raises:
            ValueError: If ``beta2`` is not a real number, a sequence of one for each
                item, or a CUDA fp32 or fp64 tensor of the shape () or (items,), or if
                the host values changed during the capture of a CUDA graph
        """
        if isinstance(beta2, torch.Tensor):
            if beta2.device != self.device or beta2.dtype not in SCALAR_DTYPES:
                raise ValueError(
                    f"beta2 must be an fp32 or fp64 tensor on {self.device}, got "
                    f"{beta2.dtype} on {beta2.device}"
                )
            if beta2.dim() == 0:
                return beta2, 0
            if beta2.dim() != 1 or beta2.numel() != self.num_items:
                raise ValueError(
                    f"beta2 must have the shape () or ({self.num_items},), got "
                    f"{tuple(beta2.shape)}"
                )
            return beta2, beta2.stride(0)
        if isinstance(beta2, (int, float)) and not isinstance(beta2, bool):
            values = (float(beta2),) * self.num_items
        elif (
            isinstance(beta2, Sequence)
            and len(beta2) == self.num_items
            and all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in beta2
            )
        ):
            values = tuple(float(value) for value in beta2)
        else:
            raise ValueError(
                "beta2 must be a real number, a sequence of one for each of the "
                f"{self.num_items} items, or a CUDA tensor, got {beta2!r}"
            )
        if values != self._beta2_values:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError(
                    "the host values of beta2 changed during the capture of a CUDA "
                    "graph. Call the plan one time with these values before the "
                    "capture, or give a CUDA tensor."
                )
            host = torch.tensor(values, dtype=torch.float64)
            self._beta2_table.copy_(host.pin_memory(), non_blocking=True)
            self._beta2_values = values
        return self._beta2_table, 1

    def epilogue(
        self,
        ns_outputs: Sequence[torch.Tensor],
        rev_send: torch.Tensor,
        local: torch.Tensor | None = None,
        *,
        states: Sequence[torch.Tensor] | None = None,
        beta2: float | Sequence[float] | torch.Tensor | None = None,
        counts: torch.Tensor | None = None,
    ) -> None:
        """Write the update of each scatter piece into ``rev_send`` or ``local``.

        The kernels do the NorMuon epilogue and the Muon scale of each item, and the
        scatter of its pieces. With NorMuon, the states change in place and the
        kernel adds the repaired state values to ``counts[0]``. The elements of the
        buffers that no piece holds stay as they are.

        Args:
            ns_outputs: The NS output of each group (the module docstring gives the
                layout), of ``ns_dtype``
            rev_send: The buffer of the reverse all-to-all, of the wire dtype
            local: The local update buffer of the wire dtype, or None if no piece
                goes there
            states: With NorMuon, the live NorMuon state of each item, in the order
                of the groups and of their items
            beta2: With NorMuon, the beta2 of each item: one host value, a sequence
                with one value for each item, or a CUDA fp32 or fp64 tensor of the
                shape () or (items,). The kernel reads a tensor when it runs, thus a
                CUDA graph can read new values at each replay
            counts: With NorMuon, the two input counters of the step: an int64
                tensor of 2 elements

        Raises:
            ValueError: If an input does not agree with the plan, if a NorMuon input
                is missing or is given to a plan with no NorMuon, or if a table must
                change during the capture of a CUDA graph

        Complexity: one launch without NorMuon, two with NorMuon. O(groups + items)
        host work.
        """
        rev_flat = _check_buffer(
            "rev_send", rev_send, self.rev_send_numel, self.wire_dtype, self.device
        )
        if local is None:
            if self.local_numel:
                raise ValueError(
                    f"local must be a tensor: {self.local_numel} elements go there"
                )
            local_flat = rev_flat
        else:
            local_flat = _check_buffer(
                "local", local, self.local_numel, self.wire_dtype, self.device
            )
        if not self.use_normuon and (
            states is not None or beta2 is not None or counts is not None
        ):
            raise ValueError(
                "the plan has use_normuon=False: give no states, beta2 or counts"
            )
        if self.use_normuon:
            if (
                not isinstance(counts, torch.Tensor)
                or counts.device != self.device
                or counts.dtype != torch.int64
                or counts.numel() != 2
                or not counts.is_contiguous()
            ):
                raise ValueError(
                    "counts must be a contiguous int64 tensor of 2 elements on "
                    f"{self.device} (the state and the gradient counters), got "
                    f"{counts!r}"
                )
            beta2_tensor, beta2_stride = self._beta2_argument(beta2)
            self._bind_states(states)
        self._bind_outputs(ns_outputs)
        base = ns_outputs[0]
        with (
            torch.cuda.device(self.device),
            partition_scope(self._sm_budget, self.device, self.partition) as sm_count,
        ):
            if self.use_normuon and self.num_reduce_tiles:
                self._launch_reduce(base, beta2_tensor, beta2_stride, counts, sm_count)
            if self.num_scale_tiles:
                self._launch_scale(base, rev_flat, local_flat, sm_count)

    def _launch_reduce(
        self,
        base: torch.Tensor,
        beta2: torch.Tensor,
        beta2_stride: int,
        counts: torch.Tensor,
        sm_count: int,
    ) -> None:
        """Launch the reduction kernel on its grid. O(classes)."""
        args = (
            base,
            self._group_table,
            self._scalar_table,
            self._x_table,
            self._segment_table,
            self._order_table,
            self._state_addresses,
            beta2,
            self._mean,
            self._step,
            self._quotient,
            self._counter,
            counts,
            self._reduce_queue,
            beta2_stride,
            self.num_reduce_tiles,
            len(self.groups),
        )
        meta = {
            f"CLASS_{name.upper()}": tuple(
                getattr(constants, name) for constants in self._classes
            )
            for name in _ReductionClass._fields
        }
        meta.update(
            NUM_CLASSES=len(self._classes),
            X_UNIT=self._x_unit,
            QUEUE=not self._tile_grid,
            num_warps=_EPILOGUE_WARPS,
            enable_fp_fusion=False,
        )
        kernel = kernels.normuon_reduce_kernel
        grid = stage_grid(
            self._tile_grid, kernel, args, meta, self.num_reduce_tiles, sm_count
        )
        kernel[(grid,)](*args, **meta)

    def _launch_scale(
        self,
        base: torch.Tensor,
        rev_send: torch.Tensor,
        local: torch.Tensor,
        sm_count: int,
    ) -> None:
        """Launch the scale kernel on its grid. O(1)."""
        normuon = self.use_normuon
        args = (
            self._tile_table,
            self._piece_table,
            base,
            self._group_table,
            self._scalar_table,
            self._x_table,
            self._step if normuon else self._scalar_table,
            self._quotient if normuon else self._scalar_table,
            rev_send,
            local,
            self._scale_queue,
            self.num_scale_tiles,
        )
        meta = dict(
            NORMUON=normuon,
            BLOCK_DTYPE=TRITON_DTYPES[self.state_dtype],
            QUEUE=not self._tile_grid,
            WIDE_ROWS=kernels.WIDE_TILE[0],
            WIDE_COLS=kernels.WIDE_TILE[1],
            TALL_ROWS=kernels.TALL_TILE[0],
            TALL_COLS=kernels.TALL_TILE[1],
            DEST_UNIT=self._dest_unit,
            X_UNIT=min(self._x_unit, self._start_unit),
            ROWS_UNIT=self._rows_unit,
            num_warps=_EPILOGUE_WARPS,
            enable_fp_fusion=False,
        )
        kernel = kernels.scale_kernel
        grid = stage_grid(
            self._tile_grid, kernel, args, meta, self.num_scale_tiles, sm_count
        )
        kernel[(grid,)](*args, **meta)

    def __repr__(self) -> str:
        """Give the size and the options of the plan."""
        shapes = [(group.rows, group.cols, group.batch) for group in self.groups]
        return (
            f"ResidentPlan(groups={shapes}, gather_tiles={self.num_gather_tiles}, "
            f"scale_tiles={self.num_scale_tiles}, use_normuon={self.use_normuon}, "
            f"device={self.device}, sm_budget={self._sm_budget})"
        )


def _buffer_numel(rects: Sequence[_Rect], buffer: int) -> int:
    """Give the end of the last piece in one buffer: the elements that it uses."""
    return max(
        (
            rect.offset + rect.rows * rect.cols
            for rect in rects
            if rect.buffer == buffer
        ),
        default=0,
    )
