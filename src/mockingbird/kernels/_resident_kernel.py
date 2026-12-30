"""The Triton kernels of the resident stage: the gather, NorMuon and the scale.

:mod:`mockingbird.kernels.resident` builds the tables of these kernels and gives their
contract. This module holds the kernels and the column names of their tables.

- :func:`gather_kernel` copies the tiles of the gather pieces from ``recv`` or from the
  send arena into the stack, with a cast from the wire dtype to the state dtype.
- :func:`normuon_reduce_kernel` gives the mean of squares of each kept index of each
  item (the reduction tiles). The last reduction tile of an item, in time, adds the two
  sums over the item, repairs and updates the NorMuon state, and stores the step size
  of each kept index and the norm quotient of the item.
- :func:`scale_kernel` multiplies each tile of each scatter piece by the NorMuon factor
  (if NorMuon is on) and by the Muon scale, and writes it into ``rev_send`` or into the
  local update buffer in the wire dtype.

No kernel waits for a different CTA. An int32 counter for each item selects the tile
that finalizes the item, and that tile sets the counter to zero again.
"""

from __future__ import annotations

import triton
import triton.language as tl

from mockingbird.kernels._aten_reduce import tree_cols, tree_rows, tree_vector
from mockingbird.kernels._launch import queue_claim, queue_done, round_to

__all__ = ["gather_kernel", "normuon_reduce_kernel", "scale_kernel"]

# ── ATen lerp ─────────────────────────────────────────────────────────────────


@triton.jit
def lerp(start, end, weight):
    """Give ATen ``lerp(start, end, weight)`` in fp32, with the FMA of its CUDA build.

    If |weight| < 0.5, the result is start + weight·(end - start). If not, the
    result is end - (end - start)·(1 - weight). Each form is one FMA. ``weight``
    is a scalar or a tensor. The function uses plain Triton operations: they keep
    subnormal values, and no product stands alone, thus the compiler cannot
    contract a product with a different add.
    """
    difference = end - start
    small_weight = tl.fma(difference, weight, start)
    large_weight = tl.fma(-difference, 1.0 - weight, end)
    return tl.where(tl.abs(weight) < 0.5, small_weight, large_weight)


# ── table columns ───────────────────────────────────────────────────────────

# The gather tile table: int64 (tiles, GATHER_COLUMNS). The offsets, the strides and
# the column count are divided by the scale of the plan, thus the compiler knows that
# they are multiples of the scale.
GATHER_SOURCE = tl.constexpr(0)  # 0: recv, 1: the send arena
GATHER_SRC = tl.constexpr(1)  # the first source element, / scale
GATHER_DST = tl.constexpr(2)  # the first stack element, / scale
GATHER_SRC_STRIDE = tl.constexpr(3)  # the row stride in the source, / scale
GATHER_DST_STRIDE = tl.constexpr(4)  # the row stride in the stack, / scale
GATHER_ROWS = tl.constexpr(5)  # the rows of the tile
GATHER_COLS = tl.constexpr(6)  # the columns of the tile, / scale
GATHER_COLUMNS = tl.constexpr(7)

# The group table: int64 (groups, GROUP_COLUMNS).
GROUP_KIND = tl.constexpr(0)  # KIND_WIDE, KIND_SQUARE or KIND_TALL
GROUP_ITEM0 = tl.constexpr(1)  # the index of the first item of the group in the wave
GROUP_KEPT = tl.constexpr(2)  # the kept length: the length of the NorMuon state
GROUP_REDUCED = tl.constexpr(3)  # the reduced length
GROUP_STATE = tl.constexpr(4)  # the first element of the group in the mean and step
GROUP_CLASS = tl.constexpr(5)  # the reduction class of the group
GROUP_REDUCE_TILES = tl.constexpr(6)  # the reduction tiles of one item
GROUP_COLUMNS = tl.constexpr(7)

# The kinds of a group. The kind sets the contiguous axis of the NS output and the
# kept axis of NorMuon.
KIND_WIDE = tl.constexpr(0)  # rows < cols: contiguous columns, the columns are kept
KIND_SQUARE = tl.constexpr(1)  # rows == cols: contiguous columns, the rows are kept
KIND_TALL = tl.constexpr(2)  # rows > cols: contiguous rows, the rows are kept

# The fp32 scalar table: (groups, SCALAR_COLUMNS).
SCALAR_MUON = tl.constexpr(0)  # fp32(0.2 · sqrt(max(rows, cols)))
SCALAR_FACTOR = tl.constexpr(1)  # the fp32 factor of the ATen mean
SCALAR_REDUCED = tl.constexpr(2)  # fp32(the reduced length)
SCALAR_COLUMNS = tl.constexpr(3)

# The NS output table: int64 (groups, X_COLUMNS), for each call.
X_OFFSET = tl.constexpr(0)  # the first element of the output, from the base output
X_STRIDE_BATCH = tl.constexpr(1)  # the stride between two items
X_STRIDE = tl.constexpr(2)  # the stride of the axis that is not contiguous
X_COLUMNS = tl.constexpr(3)

# The scatter piece table: int64 (pieces, PIECE_COLUMNS).
PIECE_GROUP = tl.constexpr(0)  # the group of the piece
PIECE_ITEM = tl.constexpr(1)  # the index of the item in its group
PIECE_ROW = tl.constexpr(2)  # the first item row of the piece
PIECE_COL = tl.constexpr(3)  # the first item column of the piece
PIECE_ROWS = tl.constexpr(4)  # the rows of the piece
PIECE_COLS = tl.constexpr(5)  # the columns of the piece
PIECE_TARGET = tl.constexpr(6)  # 0: rev_send, 1: the local update buffer
PIECE_OFFSET = tl.constexpr(7)  # the first element of the piece in its target
PIECE_COLUMNS = tl.constexpr(8)

# The scale tile table: int32 (tiles, TILE_COLUMNS).
TILE_PIECE = tl.constexpr(0)  # the row of the piece in the piece table
TILE_ROW = tl.constexpr(1)  # the first piece row of the tile
TILE_COL = tl.constexpr(2)  # the first piece column of the tile
TILE_COLUMNS = tl.constexpr(3)

# The scale tiles of each kind: (rows, columns). A tall item has contiguous rows in
# the NS output and contiguous columns in the target, thus its tiles are tall.
WIDE_TILE = (16, 256)
TALL_TILE = (128, 64)


# ── the gather ──────────────────────────────────────────────────────────────


@triton.jit
def _gather_load(
    tile,
    tiles_ptr,
    recv_ptr,
    arena_ptr,
    OFFSET_DTYPE: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Give the source values of one gather tile, their stack offsets and the mask."""
    row_ptr = tiles_ptr + tile.to(tl.int64) * GATHER_COLUMNS
    source = tl.load(row_ptr + GATHER_SOURCE)
    src_start = tl.load(row_ptr + GATHER_SRC).to(OFFSET_DTYPE) * SCALE
    dst_start = tl.load(row_ptr + GATHER_DST).to(OFFSET_DTYPE) * SCALE
    src_stride = tl.load(row_ptr + GATHER_SRC_STRIDE).to(OFFSET_DTYPE) * SCALE
    dst_stride = tl.load(row_ptr + GATHER_DST_STRIDE).to(OFFSET_DTYPE) * SCALE
    num_rows = tl.load(row_ptr + GATHER_ROWS)
    num_cols = tl.load(row_ptr + GATHER_COLS) * SCALE
    rows = tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    mask = (rows < num_rows)[:, None] & (cols < num_cols)[None, :]
    src_offsets = src_start + rows[:, None] * src_stride + cols[None, :]
    dst_offsets = dst_start + rows[:, None] * dst_stride + cols[None, :]
    if source == 0:
        values = tl.load(recv_ptr + src_offsets, mask=mask)
    else:
        values = tl.load(arena_ptr + src_offsets, mask=mask)
    return values, dst_offsets, mask


@triton.jit(do_not_specialize=["num_tiles"])
def gather_kernel(
    tiles_ptr,  # (num_tiles, GATHER_COLUMNS) int64 gather tile table
    recv_ptr,  # (recv elements,) wire dtype: the buffer of the forward all-to-all
    arena_ptr,  # (arena elements,) wire dtype: the send arena of MomentumPack
    out_ptr,  # (stack elements,) state dtype: the stacks of all groups
    queue_ptr,  # (2,) int32 counters of the block queue, zero before the launch
    num_tiles,  # the rows of the tile table
    OFFSET_DTYPE: tl.constexpr,  # int32 if each lane offset is less than 2^31
    SCALE: tl.constexpr,  # the unit of the offsets of the tile table
    QUEUE: tl.constexpr,  # True: take the next tiles from the block queue
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Copy each gather tile into the stack, with the cast to the state dtype.

    QUEUE False: program pid does the tiles pid, pid + grid, and so on. QUEUE True:
    program pid starts with tile pid, and claims each next tile from the block queue
    after the loads of its current tile. A copy does not depend on its program, thus
    each grid gives the same bits.
    """
    if QUEUE:
        num_programs = tl.num_programs(0)
        tile = tl.program_id(0)
        while tile < num_tiles:
            values, dst_offsets, mask = _gather_load(
                tile,
                tiles_ptr,
                recv_ptr,
                arena_ptr,
                OFFSET_DTYPE,
                SCALE,
                BLOCK_ROWS,
                BLOCK_COLS,
            )
            next_tile = queue_claim(queue_ptr, num_programs, 1)
            tl.store(
                out_ptr + dst_offsets, values.to(out_ptr.dtype.element_ty), mask=mask
            )
            tile = next_tile
        queue_done(queue_ptr, num_programs)
    else:
        for tile in tl.range(tl.program_id(0), num_tiles, tl.num_programs(0)):
            values, dst_offsets, mask = _gather_load(
                tile,
                tiles_ptr,
                recv_ptr,
                arena_ptr,
                OFFSET_DTYPE,
                SCALE,
                BLOCK_ROWS,
                BLOCK_COLS,
            )
            tl.store(
                out_ptr + dst_offsets, values.to(out_ptr.dtype.element_ty), mask=mask
            )


# ── the NorMuon reduction ───────────────────────────────────────────────────


@triton.jit
def _add_square(total, pointers, mask):
    """Give total + x·x for the values at ``pointers``, with two roundings.

    A masked value adds +0, which changes no accumulator: each one is +0 or more, or
    NaN.
    """
    value = tl.load(pointers, mask=mask, other=0.0).to(tl.float32)
    return total + value * value


@triton.jit
def _strided_thread_sums(
    item_ptr,
    cta,
    reduced_limit,
    kept,
    kept_mask,
    reduced_stride,
    BLOCK_HEIGHT: tl.constexpr,
    STRIDE: tl.constexpr,
    STEPS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """Give the result of each thread of ATen CTA ``cta`` for WIDTH kept indices.

    Accumulator i of thread y adds the reduced indices y + cta·BLOCK_HEIGHT +
    i·STRIDE + 4·STRIDE·k (k increasing) that are less than ``reduced_limit``. Then
    ((a0 + a1) + a2) + a3, and the tree over the threads. Row i·BLOCK_HEIGHT + y of a
    (4·BLOCK_HEIGHT, WIDTH) tile is accumulator i of thread y. Thus one load gives the
    values of the four accumulators of a step, and these loads go out together.
    """
    ROWS: tl.constexpr = 4 * BLOCK_HEIGHT
    row = tl.arange(0, ROWS)
    first = (row % BLOCK_HEIGHT) + (row // BLOCK_HEIGHT) * STRIDE + cta * BLOCK_HEIGHT
    accumulators = tl.zeros((ROWS, WIDTH), dtype=tl.float32)
    columns = kept[None, :]
    for step in tl.static_range(STEPS):
        index = first + 4 * STRIDE * step
        mask = (index < reduced_limit)[:, None] & kept_mask[None, :]
        pointers = item_ptr + index[:, None].to(tl.int64) * reduced_stride + columns
        accumulators = _add_square(accumulators, pointers, mask)
    # (4, BLOCK_HEIGHT, WIDTH) to (BLOCK_HEIGHT, WIDTH, 2, 2): the last two axes are
    # (i // 2, i % 2), thus each split takes one bit of i.
    lanes = tl.reshape(
        tl.permute(tl.reshape(accumulators, (4, BLOCK_HEIGHT, WIDTH)), (1, 2, 0)),
        (BLOCK_HEIGHT, WIDTH, 2, 2),
    )
    even, odd = tl.split(lanes)
    acc0, acc2 = tl.split(even)
    acc1, acc3 = tl.split(odd)
    thread_sums = ((acc0 + acc1) + acc2) + acc3
    return tree_rows(thread_sums, BLOCK_HEIGHT, WIDTH)


@triton.jit
def _strided_sums(
    item_ptr,
    kept_start,
    reduced,
    kept_length,
    reduced_stride,
    BLOCK_HEIGHT: tl.constexpr,
    STRIDE: tl.constexpr,
    CTAS: tl.constexpr,
    STEPS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """Give the sum of x·x over the reduced axis for WIDTH kept indices, as ATen does.

    The kept axis has the stride 1. With CTAS > 1, thread y of the last ATen CTA adds
    the CTA results y, y + BLOCK_HEIGHT, ... in sequence, and a halving tree over the
    threads follows. Each loop step adds the result of one ATen CTA.
    """
    kept = kept_start + tl.arange(0, WIDTH)
    kept_mask = kept < kept_length
    if CTAS == 1:
        sums = _strided_thread_sums(
            item_ptr,
            0,
            reduced,
            kept,
            kept_mask,
            reduced_stride,
            BLOCK_HEIGHT,
            STRIDE,
            STEPS,
            WIDTH,
        )
    else:
        thread = tl.arange(0, BLOCK_HEIGHT)
        totals = tl.zeros((BLOCK_HEIGHT, WIDTH), dtype=tl.float32)
        for cta in range(0, CTAS):
            partial = _strided_thread_sums(
                item_ptr,
                cta,
                reduced,
                kept,
                kept_mask,
                reduced_stride,
                BLOCK_HEIGHT,
                STRIDE,
                STEPS,
                WIDTH,
            )
            take = thread[:, None] == cta % BLOCK_HEIGHT
            added = totals + tl.broadcast_to(partial[None, :], totals.shape)
            totals = tl.where(take, added, totals)
        sums = tree_rows(totals, BLOCK_HEIGHT, WIDTH)
    return sums


@triton.jit
def _row_sums(
    item_ptr,
    kept_start,
    reduced,
    kept_length,
    kept_stride,
    WIDTH: tl.constexpr,
    LANES: tl.constexpr,
    STEPS: tl.constexpr,
    VECTORIZED: tl.constexpr,
):
    """Give the sum of x·x over each of WIDTH contiguous rows, in the ATen row order.

    The order is that of ``row_order`` for the new tensor of ``square``: row l starts
    (l·reduced) mod 4 values after a 16-byte boundary. Row r of a (WIDTH, LANES) tile
    is the thread row of one output, and column x is its lane x. VECTORIZED (128
    values or more): accumulator 0 of the lanes [shift, 4) takes the head of the row,
    STEPS steps add the aligned 4-value vectors (value i into accumulator i), and
    accumulator 0 of the first lanes takes the tail. Else lane x adds the value
    x + i·LANES into accumulator i, in one step, because a row has fewer than
    4·LANES values. Then ((a0 + a1) + a2) + a3, and the tree over the lanes.
    """
    rows = kept_start + tl.arange(0, WIDTH)
    row_mask = rows < kept_length
    row_ptr = (item_ptr + rows.to(tl.int64) * kept_stride)[:, None]
    lane = tl.arange(0, LANES)[None, :]
    acc0 = tl.zeros((WIDTH, LANES), dtype=tl.float32)
    acc1 = tl.zeros((WIDTH, LANES), dtype=tl.float32)
    acc2 = tl.zeros((WIDTH, LANES), dtype=tl.float32)
    acc3 = tl.zeros((WIDTH, LANES), dtype=tl.float32)
    if VECTORIZED:
        shift = ((rows.to(tl.int64) * reduced) % 4).to(tl.int32)[:, None]
        head = (4 - shift) % 4
        vectors = (reduced - head) // 4
        head_mask = row_mask[:, None] & (shift > 0) & (lane >= shift) & (lane < 4)
        acc0 = _add_square(acc0, row_ptr + (lane - shift), head_mask)
        values = tl.arange(0, 4 * LANES)[None, :]
        for step in range(STEPS):
            mask = row_mask[:, None] & (values // 4 + step * LANES < vectors)
            loaded = tl.load(
                row_ptr + head + (4 * LANES * step + values), mask=mask, other=0.0
            ).to(tl.float32)
            squares = tl.reshape(loaded * loaded, (WIDTH, LANES, 2, 2))
            # tl.split takes the last axis of size 2: values 0 and 2, and 1 and 3.
            even, odd = tl.split(squares)
            square0, square2 = tl.split(even)
            square1, square3 = tl.split(odd)
            acc0 = acc0 + square0
            acc1 = acc1 + square1
            acc2 = acc2 + square2
            acc3 = acc3 + square3
        tail = row_mask[:, None] & (lane < reduced - head - 4 * vectors)
        acc0 = _add_square(acc0, row_ptr + head + 4 * vectors + lane, tail)
    else:
        acc0 = _add_square(acc0, row_ptr + lane, row_mask[:, None] & (lane < reduced))
        acc1 = _add_square(
            acc1, row_ptr + lane + LANES, row_mask[:, None] & (lane + LANES < reduced)
        )
        acc2 = _add_square(
            acc2,
            row_ptr + lane + 2 * LANES,
            row_mask[:, None] & (lane + 2 * LANES < reduced),
        )
        acc3 = _add_square(
            acc3,
            row_ptr + lane + 3 * LANES,
            row_mask[:, None] & (lane + 3 * LANES < reduced),
        )
    return tree_cols(((acc0 + acc1) + acc2) + acc3, WIDTH, LANES)


@triton.jit
def _clamp_min(value):
    """Give ATen ``clamp_min(value, 1e-10)``: NaN stays NaN, else the larger value."""
    return tl.where(value != value, value, tl.maximum(value, 1e-10))


@triton.jit
def _finalize_lane(norm_sums, new_sums, bad_counts, rows, index, mask):
    """Do one accumulator lane of the two ATen sums, and the NorMuon update of it.

    ``rows`` is (mean row, step row, state pointer, 1 - beta2, fp32 R) of the item.
    v = lerp(repair(v), v_mean, 1 - beta2) and step = rsqrt(clamp_min(v)). The sum of
    the norm adds v_mean, the sum of the new norm adds (v_mean·R)·step². When the sum
    has fewer lanes than the CTA has threads, two threads hold each lane. The two read
    v, and only one stores the new v. The barrier makes sure that the second thread
    cannot read the new v and apply the update two times.
    """
    mean_row, step_row, state_ptr, weight, reduced_f32 = rows
    mean = tl.load(mean_row + index, mask=mask, other=0.0, cache_modifier=".cg")
    state = tl.load(state_ptr + index, mask=mask, other=0.0)
    tl.debug_barrier()
    # ── repair_state_(v, counts)
    bad = (tl.abs(state) == float("inf")) | (state != state)
    state = tl.where(bad, 0.0, state)
    # ── v.lerp_(v_mean.to(v.dtype), 1 - beta2)
    state = lerp(state, mean, weight)
    tl.store(state_ptr + index, state, mask=mask)
    # ── step_size = v.clamp_min(1e-10).rsqrt().float()
    step = tl.rsqrt(_clamp_min(state))
    tl.store(step_row + index, step, mask=mask)
    # ── scaled_sq_sum = (v_mean * red_dim_size) * step_size.square()
    reduced = tl.broadcast_to(reduced_f32, mean.shape)
    scaled = (mean * reduced) * (step * step)
    norm_sums = norm_sums + mean
    new_sums = new_sums + tl.where(mask, scaled, 0.0)
    bad_counts += (bad & mask).to(tl.int32)
    return norm_sums, new_sums, bad_counts


@triton.jit
def _finalize(
    mean_row,
    step_row,
    quotient_ptr,
    state_ptr,
    counts_ptr,
    weight,
    kept_length,
    reduced_f32,
    LANES: tl.constexpr,
    STEPS: tl.constexpr,
    TAIL: tl.constexpr,
    VECTORIZED: tl.constexpr,
):
    """Give the two sums over the kept values of one item, and update the state.

    VECTORIZED (128 values or more): thread x of the ATen sum adds the vectors x,
    x + LANES, ... (4 values each) into 4 accumulators, and the TAIL values go to
    accumulator 0 of the first threads. Else thread x adds the value x into
    accumulator 0 and the value x + LANES into accumulator 1. Then ((a0 + a1) + a2) +
    a3 and the halving tree over the LANES threads. Each value goes to one lane call
    only, thus the lane calls touch different elements of the state. The function
    stores q = sqrt(sum·R) / clamp_min(sqrt(new sum)), and adds the repaired state
    values to ``counts[0]``.
    """
    lane = tl.arange(0, LANES)
    norm0 = tl.zeros((LANES,), dtype=tl.float32)
    norm1 = tl.zeros((LANES,), dtype=tl.float32)
    norm2 = tl.zeros((LANES,), dtype=tl.float32)
    norm3 = tl.zeros((LANES,), dtype=tl.float32)
    new0 = tl.zeros((LANES,), dtype=tl.float32)
    new1 = tl.zeros((LANES,), dtype=tl.float32)
    new2 = tl.zeros((LANES,), dtype=tl.float32)
    new3 = tl.zeros((LANES,), dtype=tl.float32)
    bad = tl.zeros((LANES,), dtype=tl.int32)
    rows = (mean_row, step_row, state_ptr, weight, reduced_f32)
    if VECTORIZED:
        for step in range(STEPS):
            index = (lane + LANES * step) * 4
            mask = index + 3 < kept_length
            norm0, new0, bad = _finalize_lane(norm0, new0, bad, rows, index, mask)
            norm1, new1, bad = _finalize_lane(norm1, new1, bad, rows, index + 1, mask)
            norm2, new2, bad = _finalize_lane(norm2, new2, bad, rows, index + 2, mask)
            norm3, new3, bad = _finalize_lane(norm3, new3, bad, rows, index + 3, mask)
        if TAIL > 0:
            index = (kept_length - TAIL) + lane
            norm0, new0, bad = _finalize_lane(
                norm0, new0, bad, rows, index, lane < TAIL
            )
    else:
        mask = lane < kept_length
        norm0, new0, bad = _finalize_lane(norm0, new0, bad, rows, lane, mask)
        mask = lane + LANES < kept_length
        norm1, new1, bad = _finalize_lane(norm1, new1, bad, rows, lane + LANES, mask)
    # ── v_norm = v_mean.sum(...).mul(red_dim_size).sqrt_()
    norm_total = tree_vector(((norm0 + norm1) + norm2) + norm3, LANES)
    v_norm = tl.sqrt_rn(norm_total * tl.broadcast_to(reduced_f32, (1,)))
    # ── v_norm_new = scaled_sq_sum.sum(...).sqrt_()
    v_norm_new = tl.sqrt_rn(tree_vector(((new0 + new1) + new2) + new3, LANES))
    # ── v_norm / v_norm_new.clamp_min(1e-10)
    tl.store(quotient_ptr + tl.arange(0, 1), tl.div_rn(v_norm, _clamp_min(v_norm_new)))
    repaired = tl.sum(bad, axis=0)
    if repaired > 0:
        tl.atomic_add(counts_ptr, repaired.to(tl.int64), sem="relaxed")


@triton.jit
def _reduce_tile(
    tile,
    x_ptr,
    group_ptr,
    scalar_ptr,
    x_table_ptr,
    state_address_ptr,
    beta2_ptr,
    stride_beta2,
    mean_ptr,
    step_ptr,
    quotient_ptr,
    counter_ptr,
    counts_ptr,
    group,
    first_tile,
    ROW_ORDER: tl.constexpr,
    BLOCK_HEIGHT: tl.constexpr,
    STRIDE: tl.constexpr,
    CTAS: tl.constexpr,
    STEPS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_LANES: tl.constexpr,
    ROW_STEPS: tl.constexpr,
    ROW_VECTORIZED: tl.constexpr,
    SUM_LANES: tl.constexpr,
    SUM_STEPS: tl.constexpr,
    SUM_TAIL: tl.constexpr,
    SUM_VECTORIZED: tl.constexpr,
    KEPT_UNIT: tl.constexpr,
    X_UNIT: tl.constexpr,
):
    """Do one reduction tile: the means of squares of WIDTH kept indices of one item.

    The tile stores its means, then adds 1 to the counter of the item (acq_rel). The
    tile that completes the item finalizes it and sets the counter to zero. No tile
    waits: the counter only selects the tile that finalizes. X_UNIT divides each value
    of the x table. KEPT_UNIT divides the kept length, thus the masked loads of the
    strided order are vector loads.
    """
    group_row = group_ptr + group * GROUP_COLUMNS
    item0 = tl.load(group_row + GROUP_ITEM0)
    kept_length = tl.load(group_row + GROUP_KEPT)
    if KEPT_UNIT > 1:
        kept_length = tl.multiple_of(kept_length, KEPT_UNIT)
    reduced = tl.load(group_row + GROUP_REDUCED)
    state_start = tl.load(group_row + GROUP_STATE)
    tiles_per_item = tl.load(group_row + GROUP_REDUCE_TILES)
    local_tile = (tile - first_tile).to(tl.int64)
    item = local_tile // tiles_per_item
    kept_start = (local_tile % tiles_per_item) * WIDTH
    x_row = x_table_ptr + group * X_COLUMNS
    x_offset = tl.load(x_row + X_OFFSET)
    x_stride_batch = tl.load(x_row + X_STRIDE_BATCH)
    x_stride = tl.load(x_row + X_STRIDE)
    if X_UNIT > 1:
        x_offset = tl.multiple_of(x_offset, X_UNIT)
        x_stride_batch = tl.multiple_of(x_stride_batch, X_UNIT)
        x_stride = tl.multiple_of(x_stride, X_UNIT)
    item_ptr = x_ptr + x_offset + item * x_stride_batch
    if ROW_ORDER:
        sums = _row_sums(
            item_ptr,
            kept_start,
            reduced,
            kept_length,
            x_stride,
            WIDTH,
            ROW_LANES,
            ROW_STEPS,
            ROW_VECTORIZED,
        )
    else:
        sums = _strided_sums(
            item_ptr,
            kept_start,
            reduced,
            kept_length,
            x_stride,
            BLOCK_HEIGHT,
            STRIDE,
            CTAS,
            STEPS,
            WIDTH,
        )
    factor = tl.load(scalar_ptr + group * SCALAR_COLUMNS + SCALAR_FACTOR)
    reduced_f32 = tl.load(scalar_ptr + group * SCALAR_COLUMNS + SCALAR_REDUCED)
    row_start = state_start + item * kept_length
    kept = kept_start + tl.arange(0, WIDTH)
    # ── v_mean = ortho_out.float().square().mean(dim=red_dim, keepdim=True)
    tl.store(
        mean_ptr + row_start + kept,
        sums * tl.broadcast_to(factor, (WIDTH,)),
        mask=kept < kept_length,
    )
    tl.debug_barrier()
    wave_item = item0 + item
    done = tl.atomic_add(counter_ptr + wave_item, 1, sem="acq_rel", scope="gpu")
    if done == tiles_per_item - 1:
        tl.debug_barrier()
        state_ptr = tl.load(state_address_ptr + wave_item).to(
            tl.pointer_type(tl.float32)
        )
        beta2 = tl.load(beta2_ptr + wave_item * stride_beta2).to(tl.float64)
        weight = (1.0 - beta2).to(tl.float32)
        _finalize(
            mean_ptr + row_start,
            step_ptr + row_start,
            quotient_ptr + wave_item,
            state_ptr,
            counts_ptr,
            weight,
            kept_length,
            reduced_f32,
            SUM_LANES,
            SUM_STEPS,
            SUM_TAIL,
            SUM_VECTORIZED,
        )
        tl.atomic_xchg(counter_ptr + wave_item, 0, sem="relaxed", scope="gpu")


@triton.jit
def _reduce_dispatch(
    tile,
    tables,
    CLASS_ROW_ORDER: tl.constexpr,
    CLASS_BLOCK_HEIGHT: tl.constexpr,
    CLASS_STRIDE: tl.constexpr,
    CLASS_CTAS: tl.constexpr,
    CLASS_STEPS: tl.constexpr,
    CLASS_WIDTH: tl.constexpr,
    CLASS_ROW_LANES: tl.constexpr,
    CLASS_ROW_STEPS: tl.constexpr,
    CLASS_ROW_VECTORIZED: tl.constexpr,
    CLASS_SUM_LANES: tl.constexpr,
    CLASS_SUM_STEPS: tl.constexpr,
    CLASS_SUM_TAIL: tl.constexpr,
    CLASS_SUM_VECTORIZED: tl.constexpr,
    CLASS_KEPT_UNIT: tl.constexpr,
    NUM_CLASSES: tl.constexpr,
    X_UNIT: tl.constexpr,
):
    """Find the segment, the group and the class of one reduction tile, and do it.

    ``tables`` holds the arguments of :func:`normuon_reduce_kernel` from ``x_ptr`` to
    ``num_groups`` (with no ``queue_ptr`` and ``num_tiles``). O(groups) loads for the
    segment.
    """
    (
        x_ptr,
        group_ptr,
        scalar_ptr,
        x_table_ptr,
        segment_ptr,
        order_ptr,
        state_address_ptr,
        beta2_ptr,
        mean_ptr,
        step_ptr,
        quotient_ptr,
        counter_ptr,
        counts_ptr,
        stride_beta2,
        num_groups,
    ) = tables
    segment = tile * 0
    for candidate in range(1, num_groups):
        segment = tl.where(tile >= tl.load(segment_ptr + candidate), candidate, segment)
    first_tile = tl.load(segment_ptr + segment)
    group = tl.load(order_ptr + segment)
    group_class = tl.load(group_ptr + group * GROUP_COLUMNS + GROUP_CLASS)
    for index in tl.static_range(NUM_CLASSES):
        if group_class == index:
            _reduce_tile(
                tile,
                x_ptr,
                group_ptr,
                scalar_ptr,
                x_table_ptr,
                state_address_ptr,
                beta2_ptr,
                stride_beta2,
                mean_ptr,
                step_ptr,
                quotient_ptr,
                counter_ptr,
                counts_ptr,
                group,
                first_tile,
                CLASS_ROW_ORDER[index],
                CLASS_BLOCK_HEIGHT[index],
                CLASS_STRIDE[index],
                CLASS_CTAS[index],
                CLASS_STEPS[index],
                CLASS_WIDTH[index],
                CLASS_ROW_LANES[index],
                CLASS_ROW_STEPS[index],
                CLASS_ROW_VECTORIZED[index],
                CLASS_SUM_LANES[index],
                CLASS_SUM_STEPS[index],
                CLASS_SUM_TAIL[index],
                CLASS_SUM_VECTORIZED[index],
                CLASS_KEPT_UNIT[index],
                X_UNIT,
            )


@triton.jit(do_not_specialize=["stride_beta2", "num_tiles", "num_groups"])
def normuon_reduce_kernel(
    x_ptr,  # the NS output of the first group: NS dtype, the base of the x table
    group_ptr,  # (groups, GROUP_COLUMNS) int64 group table
    scalar_ptr,  # (groups, SCALAR_COLUMNS) fp32 scalars
    x_table_ptr,  # (groups, X_COLUMNS) int64: the place of each NS output
    segment_ptr,  # (groups + 1,) int64: the first reduction tile of each segment
    order_ptr,  # (groups,) int64: the group of each segment
    state_address_ptr,  # (items,) int64: the address of the fp32 NorMuon state
    beta2_ptr,  # (items,) fp64 or fp32 beta2, with stride_beta2
    mean_ptr,  # (state elements,) fp32 scratch: v_mean of each kept index
    step_ptr,  # (state elements,) fp32 scratch: the step size of each kept index
    quotient_ptr,  # (items,) fp32 scratch: v_norm / clamp_min(v_norm_new)
    counter_ptr,  # (items,) int32 counters, zero before and after the launch
    counts_ptr,  # (2,) int64 input counters: the kernel adds to counts[0]
    queue_ptr,  # (2,) int32 counters of the block queue, zero before the launch
    stride_beta2,  # the element stride of beta2_ptr, 0 for one value
    num_tiles,  # the reduction tiles of all groups
    num_groups,  # the rows of the group table
    CLASS_ROW_ORDER: tl.constexpr,  # for each class: True for the row order
    CLASS_BLOCK_HEIGHT: tl.constexpr,  # for each class: StridedMeanOrder.block_height
    CLASS_STRIDE: tl.constexpr,  # for each class: StridedMeanOrder.stride
    CLASS_CTAS: tl.constexpr,  # for each class: StridedMeanOrder.ctas
    CLASS_STEPS: tl.constexpr,  # for each class: the loop steps of one ATen thread
    CLASS_WIDTH: tl.constexpr,  # for each class: the kept indices of one tile
    CLASS_ROW_LANES: tl.constexpr,  # for each class: RowOrder.lanes of the mean
    CLASS_ROW_STEPS: tl.constexpr,  # for each class: the vector steps of one lane
    CLASS_ROW_VECTORIZED: tl.constexpr,  # for each class: RowOrder.vectorized
    CLASS_SUM_LANES: tl.constexpr,  # for each class: RowOrder.lanes of the sums
    CLASS_SUM_STEPS: tl.constexpr,  # for each class: the vector steps of the sums
    CLASS_SUM_TAIL: tl.constexpr,  # for each class: the tail values of the sums
    CLASS_SUM_VECTORIZED: tl.constexpr,  # for each class: RowOrder.vectorized
    CLASS_KEPT_UNIT: tl.constexpr,  # for each class: divides the kept length
    NUM_CLASSES: tl.constexpr,  # the length of each CLASS_* tuple
    X_UNIT: tl.constexpr,  # divides each value of the x table
    QUEUE: tl.constexpr,  # True: take the next tiles from the block queue
):
    """Do the reduction tiles of all groups of the wave.

    QUEUE False: program pid does the tiles pid, pid + grid, ... QUEUE True: program
    pid starts with tile pid, and claims each next tile from the block queue at the
    start of its current tile. Thus a program that ends a long tile takes the next
    free tile, and the long tiles at the start of the order do not stay together on
    some programs. The tiles of one group are one segment, and the order table gives
    the group of each segment. A group of class k takes the constants CLASS_*[k] as
    compile-time values, thus each tile runs the code of its class only. A tile does
    not depend on its program, thus each grid gives the same bits.
    """
    tables = (
        x_ptr,
        group_ptr,
        scalar_ptr,
        x_table_ptr,
        segment_ptr,
        order_ptr,
        state_address_ptr,
        beta2_ptr,
        mean_ptr,
        step_ptr,
        quotient_ptr,
        counter_ptr,
        counts_ptr,
        stride_beta2,
        num_groups,
    )
    if QUEUE:
        num_programs = tl.num_programs(0)
        tile = tl.program_id(0)
        while tile < num_tiles:
            next_tile = queue_claim(queue_ptr, num_programs, 1)
            _reduce_dispatch(
                tile,
                tables,
                CLASS_ROW_ORDER,
                CLASS_BLOCK_HEIGHT,
                CLASS_STRIDE,
                CLASS_CTAS,
                CLASS_STEPS,
                CLASS_WIDTH,
                CLASS_ROW_LANES,
                CLASS_ROW_STEPS,
                CLASS_ROW_VECTORIZED,
                CLASS_SUM_LANES,
                CLASS_SUM_STEPS,
                CLASS_SUM_TAIL,
                CLASS_SUM_VECTORIZED,
                CLASS_KEPT_UNIT,
                NUM_CLASSES,
                X_UNIT,
            )
            tile = next_tile
        queue_done(queue_ptr, num_programs)
    else:
        for tile in tl.range(tl.program_id(0), num_tiles, tl.num_programs(0)):
            _reduce_dispatch(
                tile,
                tables,
                CLASS_ROW_ORDER,
                CLASS_BLOCK_HEIGHT,
                CLASS_STRIDE,
                CLASS_CTAS,
                CLASS_STEPS,
                CLASS_WIDTH,
                CLASS_ROW_LANES,
                CLASS_ROW_STEPS,
                CLASS_ROW_VECTORIZED,
                CLASS_SUM_LANES,
                CLASS_SUM_STEPS,
                CLASS_SUM_TAIL,
                CLASS_SUM_VECTORIZED,
                CLASS_KEPT_UNIT,
                NUM_CLASSES,
                X_UNIT,
            )


# ── the scale ───────────────────────────────────────────────────────────────


@triton.jit
def _scale_tile(
    tile_row,
    pointers,
    TALL: tl.constexpr,
    KEEP_ROWS: tl.constexpr,
    NORMUON: tl.constexpr,
    BLOCK_DTYPE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    DEST_UNIT: tl.constexpr,
    X_UNIT: tl.constexpr,
    ROWS_UNIT: tl.constexpr,
):
    """Scale one tile of one scatter piece, and write it into its target.

    ``pointers`` holds the pointer arguments of :func:`scale_kernel` after the tile
    table. TALL: the NS output has contiguous rows, else contiguous columns.
    KEEP_ROWS: the NorMuon factor goes with the rows, else with the columns.
    DEST_UNIT divides each target offset and piece width. X_UNIT divides each value of
    the x table and the first row (TALL) or column of each piece. ROWS_UNIT divides
    the rows of each piece of a tall group. Each comment line with ``──`` gives the
    torch operation of :func:`mockingbird.functional.scaled_update`.
    """
    (
        piece_ptr,
        x_ptr,
        group_ptr,
        scalar_ptr,
        x_table_ptr,
        step_ptr,
        quotient_ptr,
        rev_send_ptr,
        local_ptr,
    ) = pointers
    piece = tl.load(tile_row + TILE_PIECE).to(tl.int64)
    tile_rows = tl.load(tile_row + TILE_ROW)
    tile_cols = tl.load(tile_row + TILE_COL)
    record = piece_ptr + piece * PIECE_COLUMNS
    group = tl.load(record + PIECE_GROUP)
    item = tl.load(record + PIECE_ITEM)
    piece_row = tl.load(record + PIECE_ROW).to(tl.int32)
    piece_col = tl.load(record + PIECE_COL).to(tl.int32)
    piece_rows = tl.load(record + PIECE_ROWS).to(tl.int32)
    piece_cols = tl.load(record + PIECE_COLS).to(tl.int32)
    target = tl.load(record + PIECE_TARGET)
    target_offset = tl.load(record + PIECE_OFFSET)
    x_row = x_table_ptr + group * X_COLUMNS
    x_offset = tl.load(x_row + X_OFFSET)
    x_stride_batch = tl.load(x_row + X_STRIDE_BATCH)
    x_stride = tl.load(x_row + X_STRIDE)
    # The tile starts are multiples of the tile shape. The units come from the host,
    # thus the compiler can make vector loads and stores.
    tile_rows = tl.multiple_of(tile_rows, 16)
    tile_cols = tl.multiple_of(tile_cols, 16)
    if DEST_UNIT > 1:
        target_offset = tl.multiple_of(target_offset, DEST_UNIT)
        piece_cols = tl.multiple_of(piece_cols, DEST_UNIT)
    if X_UNIT > 1:
        x_offset = tl.multiple_of(x_offset, X_UNIT)
        x_stride_batch = tl.multiple_of(x_stride_batch, X_UNIT)
        x_stride = tl.multiple_of(x_stride, X_UNIT)
        if TALL:
            piece_row = tl.multiple_of(piece_row, X_UNIT)
        else:
            piece_col = tl.multiple_of(piece_col, X_UNIT)
    if TALL and ROWS_UNIT > 1:
        piece_rows = tl.multiple_of(piece_rows, ROWS_UNIT)

    local_rows = tile_rows + tl.arange(0, BLOCK_ROWS)
    local_cols = tile_cols + tl.arange(0, BLOCK_COLS)
    mask = (local_rows < piece_rows)[:, None] & (local_cols < piece_cols)[None, :]
    rows = piece_row + local_rows
    cols = piece_col + local_cols
    item_ptr = x_ptr + x_offset + item * x_stride_batch
    if TALL:
        offsets = rows[:, None] + cols[None, :].to(tl.int64) * x_stride
    else:
        offsets = rows[:, None].to(tl.int64) * x_stride + cols[None, :]
    # ── ortho_out = the NS output of the item, .to(state_dtype)
    value = round_to(
        tl.load(item_ptr + offsets, mask=mask, other=0.0).to(tl.float32), BLOCK_DTYPE
    )
    group_row = group_ptr + group * GROUP_COLUMNS
    if NORMUON:
        # ── final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
        # ── ortho_out * final_scale.type_as(ortho_out)
        item0 = tl.load(group_row + GROUP_ITEM0)
        kept_length = tl.load(group_row + GROUP_KEPT)
        step_row = step_ptr + tl.load(group_row + GROUP_STATE) + item * kept_length
        quotient = tl.load(quotient_ptr + item0 + item, cache_modifier=".cg")
        if KEEP_ROWS:
            step = tl.load(step_row + rows, mask=local_rows < piece_rows, other=0.0)
            factor = step * tl.broadcast_to(quotient, (BLOCK_ROWS,))
            factor = tl.broadcast_to(factor[:, None], value.shape)
        else:
            step = tl.load(step_row + cols, mask=local_cols < piece_cols, other=0.0)
            factor = step * tl.broadcast_to(quotient, (BLOCK_COLS,))
            factor = tl.broadcast_to(factor[None, :], value.shape)
        value = value * factor
    # ── block * (MUON_SCALE * max(rows, cols) ** 0.5)
    scale = tl.load(scalar_ptr + group * SCALAR_COLUMNS + SCALAR_MUON)
    value = round_to(value * tl.broadcast_to(scale, value.shape), BLOCK_DTYPE)
    # ── the copy of each scatter piece into its target, in the wire dtype
    out = value.to(rev_send_ptr.dtype.element_ty)
    dest = target_offset + local_rows[:, None] * piece_cols + local_cols[None, :]
    if target == 0:
        tl.store(rev_send_ptr + dest, out, mask=mask)
    else:
        tl.store(local_ptr + dest, out, mask=mask)


@triton.jit
def _scale_dispatch(
    tile,
    tile_ptr,
    pointers,
    NORMUON: tl.constexpr,
    BLOCK_DTYPE: tl.constexpr,
    WIDE_ROWS: tl.constexpr,
    WIDE_COLS: tl.constexpr,
    TALL_ROWS: tl.constexpr,
    TALL_COLS: tl.constexpr,
    DEST_UNIT: tl.constexpr,
    X_UNIT: tl.constexpr,
    ROWS_UNIT: tl.constexpr,
):
    """Find the kind of the group of one scale tile, and do the tile.

    The kind selects one of three compiled tile bodies.
    """
    piece_ptr = pointers[0]
    group_ptr = pointers[2]
    tile_row = tile_ptr + tile.to(tl.int64) * TILE_COLUMNS
    piece = tl.load(tile_row + TILE_PIECE).to(tl.int64)
    group = tl.load(piece_ptr + piece * PIECE_COLUMNS + PIECE_GROUP)
    kind = tl.load(group_ptr + group * GROUP_COLUMNS + GROUP_KIND)
    if kind == KIND_TALL:
        _scale_tile(
            tile_row,
            pointers,
            True,
            True,
            NORMUON,
            BLOCK_DTYPE,
            TALL_ROWS,
            TALL_COLS,
            DEST_UNIT,
            X_UNIT,
            ROWS_UNIT,
        )
    elif kind == KIND_SQUARE:
        _scale_tile(
            tile_row,
            pointers,
            False,
            True,
            NORMUON,
            BLOCK_DTYPE,
            WIDE_ROWS,
            WIDE_COLS,
            DEST_UNIT,
            X_UNIT,
            ROWS_UNIT,
        )
    else:
        _scale_tile(
            tile_row,
            pointers,
            False,
            False,
            NORMUON,
            BLOCK_DTYPE,
            WIDE_ROWS,
            WIDE_COLS,
            DEST_UNIT,
            X_UNIT,
            ROWS_UNIT,
        )


@triton.jit(do_not_specialize=["num_tiles"])
def scale_kernel(
    tile_ptr,  # (tiles, TILE_COLUMNS) int32 scale tile table
    piece_ptr,  # (pieces, PIECE_COLUMNS) int64 scatter piece table
    x_ptr,  # the NS output of the first group: NS dtype, the base of the x table
    group_ptr,  # (groups, GROUP_COLUMNS) int64 group table
    scalar_ptr,  # (groups, SCALAR_COLUMNS) fp32 scalars
    x_table_ptr,  # (groups, X_COLUMNS) int64: the place of each NS output
    step_ptr,  # (state elements,) fp32: the step sizes of the reduction kernel
    quotient_ptr,  # (items,) fp32: the norm quotients of the reduction kernel
    rev_send_ptr,  # (rev_send elements,) wire dtype: the reverse all-to-all buffer
    local_ptr,  # (local elements,) wire dtype: the local update buffer
    queue_ptr,  # (2,) int32 counters of the block queue, zero before the launch
    num_tiles,  # the rows of the tile table
    NORMUON: tl.constexpr,  # True: multiply by the NorMuon factor
    BLOCK_DTYPE: tl.constexpr,  # the state dtype: the dtype of ortho_out
    QUEUE: tl.constexpr,  # True: take the next tiles from the block queue
    WIDE_ROWS: tl.constexpr,  # the rows of the tile of a wide or square item
    WIDE_COLS: tl.constexpr,  # the columns of the tile of a wide or square item
    TALL_ROWS: tl.constexpr,  # the rows of the tile of a tall item
    TALL_COLS: tl.constexpr,  # the columns of the tile of a tall item
    DEST_UNIT: tl.constexpr,  # divides each target offset and piece width
    X_UNIT: tl.constexpr,  # divides the x table and the contiguous piece starts
    ROWS_UNIT: tl.constexpr,  # divides the rows of each piece of a tall group
):
    """Scale the tiles of all scatter pieces, and write them into their targets.

    QUEUE False: program pid does the tiles pid, pid + grid, and so on. QUEUE True:
    program pid starts with tile pid, and claims each next tile from the block queue
    at the start of its current tile. A tile does not depend on its program, thus each
    grid gives the same bits.
    """
    pointers = (
        piece_ptr,
        x_ptr,
        group_ptr,
        scalar_ptr,
        x_table_ptr,
        step_ptr,
        quotient_ptr,
        rev_send_ptr,
        local_ptr,
    )
    if QUEUE:
        num_programs = tl.num_programs(0)
        tile = tl.program_id(0)
        while tile < num_tiles:
            next_tile = queue_claim(queue_ptr, num_programs, 1)
            _scale_dispatch(
                tile,
                tile_ptr,
                pointers,
                NORMUON,
                BLOCK_DTYPE,
                WIDE_ROWS,
                WIDE_COLS,
                TALL_ROWS,
                TALL_COLS,
                DEST_UNIT,
                X_UNIT,
                ROWS_UNIT,
            )
            tile = next_tile
        queue_done(queue_ptr, num_programs)
    else:
        for tile in tl.range(tl.program_id(0), num_tiles, tl.num_programs(0)):
            _scale_dispatch(
                tile,
                tile_ptr,
                pointers,
                NORMUON,
                BLOCK_DTYPE,
                WIDE_ROWS,
                WIDE_COLS,
                TALL_ROWS,
                TALL_COLS,
                DEST_UNIT,
                X_UNIT,
                ROWS_UNIT,
            )
