"""The level kernel of the bf16 Newton-Schulz iteration, its tables and its probe.

One launch of :func:`ns_level_kernel` does the tasks of one level of the task
table over all the shape groups of a plan (``newton_schulz`` gives the layout).
PHASE selects the code of the level at compile time:

- PHASE_NORM: one ATen CTA of the norm of one matrix, and the maximum of |G|
- PHASE_FALLBACK: one ATen CTA of the norm of G / amax, only if norm·margin + eps
  of the matrix is not finite
- PHASE_PROLOGUE: one tile of X = bf16(normalized G)
- PHASE_GRAM, PHASE_POLYNOMIAL, PHASE_UPDATE: one tile of A = X Xᵀ, of
  B = c·A A + b·A, or of X = a·X + B X, for one step.

The tables. The group table has one int64 row for each group, with the columns of
``GROUP_FIELDS`` (the ``COL_*`` constants). The input table has one int64 row for
each group, with the columns of ``INPUT_FIELDS`` (``IN_*``). The level table (int32)
holds the first task of each level, and the segment table (int32, levels ×
groups) holds the first task of each group in each level. The stats table (int64,
groups × ``STATS_FIELDS``) is optional.

The tiles. PRO_TILE is (rows, cols) of a prologue tile. PTR_TILES and TMA_TILES
are (syrk block, syrk k block, update m, update n, update k, update group, update
stages) of each GEMM class. The tile sizes never change the bits (``_ns_tiles``).
"""

from __future__ import annotations

import triton
import triton.language as tl

from mockingbird.kernels._aten_norm import norm_tile
from mockingbird.kernels._launch import queue_claim, queue_done
from mockingbird.kernels._ns_tiles import (
    prologue_tile,
    syrk_epilogue,
    syrk_tile_ptr,
    syrk_tile_tma,
    tri_index,
    update_epilogue,
    update_tile_ptr,
    update_tile_tma,
)

__all__ = [
    "GROUP_FIELDS",
    "INPUT_FIELDS",
    "STATS_FIELDS",
    "ns_level_kernel",
    "update_probe_kernel",
]

# The phases of the level kernel.
PHASE_NORM = tl.constexpr(0)
PHASE_FALLBACK = tl.constexpr(1)
PHASE_PROLOGUE = tl.constexpr(2)
PHASE_GRAM = tl.constexpr(3)
PHASE_POLYNOMIAL = tl.constexpr(4)
PHASE_UPDATE = tl.constexpr(5)
# The first GEMM level: the levels 0 to 2 are the norm, the fallback and the prologue.
FIRST_GEMM_LEVEL = tl.constexpr(3)

CLASS_PTR = tl.constexpr(0)
CLASS_TMA = tl.constexpr(1)
# The WS class (``_ns_ws``): the group has no GEMM task in the table of this kernel.
CLASS_WS = tl.constexpr(2)

# The columns of the group table. The "16" columns hold the value divided by 16.
GROUP_FIELDS = (
    "rows",  # m, the short side
    "cols",  # n, the long side
    "rows16",
    "cols16",
    "batch",
    "matrix_base",  # the index of the first matrix of the group in all the groups
    "gemm_class",
    "slot",
    "slot_offset",  # the first matrix of the group in its slot
    "slot_batch",  # the matrices of the slot
    "split",
    "epilogue",
    "prologue_tiles",  # the prologue tiles of one matrix
    "prologue_cols",  # the prologue tiles of one tile row
    "syrk_tiles",  # the tiles of the lower triangle of one m × m matrix
    "update_tiles",  # the a·X + B X tiles of one matrix
    "update_rows",
    "update_cols",
    "x16",  # the element offset of the X buffer of the slot in the arena
    "a16",
    "b16",
    "out16",  # the element offset of the output of the group in the output arena
    "num_vectors",  # the norm geometry (``_aten_norm.NormGeometry``)
    "norm_step",
    "max_steps",
    "ctas",
    "block_width",
    "part_offset",  # the first partial sum of the group in the norm scratch
)
_GROUP_INDEX = {name: index for index, name in enumerate(GROUP_FIELDS)}
GROUP_WIDTH = tl.constexpr(len(GROUP_FIELDS))
COL_ROWS = tl.constexpr(_GROUP_INDEX["rows"])
COL_COLS = tl.constexpr(_GROUP_INDEX["cols"])
COL_ROWS16 = tl.constexpr(_GROUP_INDEX["rows16"])
COL_COLS16 = tl.constexpr(_GROUP_INDEX["cols16"])
COL_MATRIX_BASE = tl.constexpr(_GROUP_INDEX["matrix_base"])
COL_GEMM_CLASS = tl.constexpr(_GROUP_INDEX["gemm_class"])
COL_SLOT = tl.constexpr(_GROUP_INDEX["slot"])
COL_SLOT_OFFSET = tl.constexpr(_GROUP_INDEX["slot_offset"])
COL_SLOT_BATCH = tl.constexpr(_GROUP_INDEX["slot_batch"])
COL_SPLIT = tl.constexpr(_GROUP_INDEX["split"])
COL_EPILOGUE = tl.constexpr(_GROUP_INDEX["epilogue"])
COL_PROLOGUE_TILES = tl.constexpr(_GROUP_INDEX["prologue_tiles"])
COL_PROLOGUE_COLS = tl.constexpr(_GROUP_INDEX["prologue_cols"])
COL_SYRK_TILES = tl.constexpr(_GROUP_INDEX["syrk_tiles"])
COL_UPDATE_TILES = tl.constexpr(_GROUP_INDEX["update_tiles"])
COL_UPDATE_ROWS = tl.constexpr(_GROUP_INDEX["update_rows"])
COL_UPDATE_COLS = tl.constexpr(_GROUP_INDEX["update_cols"])
COL_X16 = tl.constexpr(_GROUP_INDEX["x16"])
COL_A16 = tl.constexpr(_GROUP_INDEX["a16"])
COL_B16 = tl.constexpr(_GROUP_INDEX["b16"])
COL_OUT16 = tl.constexpr(_GROUP_INDEX["out16"])
COL_NUM_VECTORS = tl.constexpr(_GROUP_INDEX["num_vectors"])
COL_NORM_STEP = tl.constexpr(_GROUP_INDEX["norm_step"])
COL_MAX_STEPS = tl.constexpr(_GROUP_INDEX["max_steps"])
COL_CTAS = tl.constexpr(_GROUP_INDEX["ctas"])
COL_BLOCK_WIDTH = tl.constexpr(_GROUP_INDEX["block_width"])
COL_PART_OFFSET = tl.constexpr(_GROUP_INDEX["part_offset"])

# The columns of the input table: the input as the prologue reads it, the
# (batch, m, n) view (transposed for a tall group). The offset is in elements from
# the base input. With G_HINT, the offset, the batch stride and the stride that is
# not 1 hold the value divided by 16.
INPUT_FIELDS = ("offset", "stride_batch", "stride_row", "stride_col", "layout")
_INPUT_INDEX = {name: index for index, name in enumerate(INPUT_FIELDS)}
INPUT_WIDTH = tl.constexpr(len(INPUT_FIELDS))
IN_OFFSET = tl.constexpr(_INPUT_INDEX["offset"])
IN_STRIDE_BATCH = tl.constexpr(_INPUT_INDEX["stride_batch"])
IN_STRIDE_ROW = tl.constexpr(_INPUT_INDEX["stride_row"])
IN_STRIDE_COL = tl.constexpr(_INPUT_INDEX["stride_col"])
IN_LAYOUT = tl.constexpr(_INPUT_INDEX["layout"])
LAYOUT_ROWS = tl.constexpr(0)  # the stride of the n axis is 1
LAYOUT_COLS = tl.constexpr(1)  # the stride of the m axis is 1 (a tall contiguous input)
LAYOUT_ANY = tl.constexpr(2)

# The columns of the stats table. An amax column holds the int32 bit pattern of a
# float that is not negative: the integer maximum is the float maximum, and a NaN
# pattern is larger than each other pattern.
STATS_FIELDS = ("g_amax", "g_fro", "x0_amax", "peak_amax", "o_amax", "n_nonfinite")
STATS_WIDTH = tl.constexpr(len(STATS_FIELDS))
ST_G_AMAX = tl.constexpr(0)
ST_G_FRO = tl.constexpr(1)
ST_X0_AMAX = tl.constexpr(2)
ST_PEAK_AMAX = tl.constexpr(3)
ST_O_AMAX = tl.constexpr(4)
ST_NONFINITE = tl.constexpr(5)


@triton.jit
def _find_group(task, segment_row, NUM_GROUPS: tl.constexpr):
    """Give the group of task ``task`` of one level, and the task index in the group.

    A group with no task in the level has the same first task as the next group,
    thus the scan selects the next group. O(NUM_GROUPS) loads.
    """
    group = 0
    for index in tl.static_range(1, NUM_GROUPS):
        group = tl.where(task >= tl.load(segment_row + index), index, group)
    return group, task - tl.load(segment_row + group)


@triton.jit
def _record_max(stats_row, column, values, mask):
    """Add the maximum of |values| of a tile to one amax column of a stats row."""
    bits = tl.abs(values.to(tl.float32)).to(tl.int32, bitcast=True)
    tile_max = tl.max(tl.max(tl.where(mask, bits, 0), axis=1), axis=0)
    tl.atomic_max(stats_row + column, tile_max.to(tl.int64), sem="relaxed")


@triton.jit
def _norm_task(
    local,
    group_row,
    input_row,
    g0_ptr,
    norm_ptr,
    amax_ptr,
    scaled_norm_ptr,
    part_ptr,
    part_max_ptr,
    count_ptr,
    margin,
    eps,
    tiny,
    SCALED: tl.constexpr,
    G_HINT: tl.constexpr,
):
    """Do one ATen CTA of one matrix: the norm and amax, or the fallback norm (SCALED).

    If norm·margin + eps of the matrix is finite, a fallback tile stops at once.
    All the tiles of one matrix agree, thus the counter protocol of ``norm_tile``
    stays correct.
    """
    ctas = tl.load(group_row + COL_CTAS).to(tl.int32)
    matrix_base = tl.load(group_row + COL_MATRIX_BASE)
    matrix = local // ctas
    cta = local % ctas
    offset = tl.load(input_row + IN_OFFSET)
    if G_HINT:
        offset = offset * 16
    src_ptr = g0_ptr + offset
    part_offset = tl.load(group_row + COL_PART_OFFSET)
    num_vectors = tl.load(group_row + COL_NUM_VECTORS).to(tl.int32)
    norm_step = tl.load(group_row + COL_NORM_STEP).to(tl.int32)
    max_steps = tl.load(group_row + COL_MAX_STEPS).to(tl.int32)
    block_width = tl.load(group_row + COL_BLOCK_WIDTH).to(tl.int32)
    if SCALED:
        norm = tl.load(norm_ptr + matrix_base + matrix)
        denominator = norm * margin + eps
        amax = tl.load(amax_ptr + matrix_base + matrix)
        divisor = tl.where(amax != amax, amax, tl.maximum(amax, tiny))
        overflow = (denominator >= float("inf")) | (denominator != denominator)
        if overflow:
            norm_tile(
                src_ptr,
                matrix,
                cta,
                num_vectors,
                norm_step,
                max_steps,
                ctas,
                block_width,
                part_ptr + part_offset,
                part_max_ptr + part_offset,
                count_ptr + matrix_base,
                scaled_norm_ptr + matrix_base,
                amax_ptr + matrix_base,
                divisor,
                SCALED=True,
                STAGES=3,
                UNROLL=2,
            )
    else:
        norm_tile(
            src_ptr,
            matrix,
            cta,
            num_vectors,
            norm_step,
            max_steps,
            ctas,
            block_width,
            part_ptr + part_offset,
            part_max_ptr + part_offset,
            count_ptr + matrix_base,
            norm_ptr + matrix_base,
            amax_ptr + matrix_base,
            0.0,
            SCALED=False,
            STAGES=3,
            UNROLL=2,
        )


@triton.jit
def _prologue_task(
    local,
    group,
    group_row,
    input_row,
    g0_ptr,
    arena_ptr,
    norm_ptr,
    amax_ptr,
    scaled_norm_ptr,
    stats_ptr,
    rows,
    cols,
    margin,
    eps,
    tiny,
    G_HINT: tl.constexpr,
    PRO_TILE: tl.constexpr,
):
    """Do one prologue tile of one matrix: X = bf16(normalized G), into the half 0 of X.

    The unit stride of the input goes to ``prologue_tile`` as a literal, thus the
    compiler knows the contiguous axis. With G_HINT the offset and the other
    strides are multiples of 16.
    """
    PRO_ROWS: tl.constexpr = PRO_TILE[0]
    PRO_COLS: tl.constexpr = PRO_TILE[1]
    tiles = tl.load(group_row + COL_PROLOGUE_TILES).to(tl.int32)
    tiles_per_row = tl.load(group_row + COL_PROLOGUE_COLS).to(tl.int32)
    matrix = local // tiles
    tile = local % tiles
    tile_row = tile // tiles_per_row
    tile_col = tile % tiles_per_row
    matrix_index = tl.load(group_row + COL_MATRIX_BASE) + matrix
    slot_offset = tl.load(group_row + COL_SLOT_OFFSET)
    x_ptr = arena_ptr + tl.load(group_row + COL_X16) * 16
    x_ptr += (slot_offset + matrix).to(tl.int64) * rows * cols
    offset = tl.load(input_row + IN_OFFSET)
    stride_batch = tl.load(input_row + IN_STRIDE_BATCH)
    stride_row = tl.load(input_row + IN_STRIDE_ROW).to(tl.int32)
    stride_col = tl.load(input_row + IN_STRIDE_COL).to(tl.int32)
    if G_HINT:
        offset = offset * 16
        stride_batch = stride_batch * 16
        stride_row = stride_row * 16
        stride_col = stride_col * 16
    g_ptr = g0_ptr + offset + matrix.to(tl.int64) * stride_batch
    layout = tl.load(input_row + IN_LAYOUT).to(tl.int32)
    norm = tl.load(norm_ptr + matrix_index)
    amax = tl.load(amax_ptr + matrix_index)
    scaled_norm = tl.load(scaled_norm_ptr + matrix_index)
    if layout == LAYOUT_ROWS:
        x_tile, mask = prologue_tile(
            g_ptr,
            x_ptr,
            norm,
            amax,
            scaled_norm,
            margin,
            eps,
            tiny,
            tile_row,
            tile_col,
            rows,
            cols,
            stride_row,
            1,
            PRO_ROWS,
            PRO_COLS,
        )
    elif layout == LAYOUT_COLS:
        x_tile, mask = prologue_tile(
            g_ptr,
            x_ptr,
            norm,
            amax,
            scaled_norm,
            margin,
            eps,
            tiny,
            tile_row,
            tile_col,
            rows,
            cols,
            1,
            stride_col,
            PRO_ROWS,
            PRO_COLS,
        )
    else:
        x_tile, mask = prologue_tile(
            g_ptr,
            x_ptr,
            norm,
            amax,
            scaled_norm,
            margin,
            eps,
            tiny,
            tile_row,
            tile_col,
            rows,
            cols,
            stride_row,
            stride_col,
            PRO_ROWS,
            PRO_COLS,
        )
    if stats_ptr is not None:
        stats_row = stats_ptr + group * STATS_WIDTH
        _record_max(stats_row, ST_X0_AMAX, x_tile, mask)
        _record_max(stats_row, ST_PEAK_AMAX, x_tile, mask)
        if tile == 0:
            amax_bits = amax.to(tl.int32, bitcast=True).to(tl.int64)
            norm_bits = norm.to(tl.int32, bitcast=True).to(tl.int64)
            tl.atomic_max(stats_row + ST_G_AMAX, amax_bits, sem="relaxed")
            tl.atomic_max(stats_row + ST_G_FRO, norm_bits, sem="relaxed")


@triton.jit
def _gemm_task(
    local,
    level,
    group,
    group_row,
    arena_ptr,
    out_ptr,
    coef_ptr,
    stats_ptr,
    rows,
    cols,
    syrk_desc,
    update_b_desc,
    update_x_desc,
    PHASE: tl.constexpr,
    LAST: tl.constexpr,
    EPIS: tl.constexpr,
    IS_TMA: tl.constexpr,
    TILES: tl.constexpr,
):
    """Do one tile of one GEMM phase of one step, with pointer or TMA loads (IS_TMA).

    The gram phase reads X and writes A. The polynomial phase reads A and writes
    B. The update phase reads B and X, and writes the other half of X, or the
    output at the last step (LAST). EPIS is the set of (split, mode) pairs of the
    class as a bit mask, bit 2·split + mode: with one pair the epilogue is a
    compile-time choice, else a runtime one.
    """
    SYRK_BLOCK: tl.constexpr = TILES[0]
    SYRK_K: tl.constexpr = TILES[1]
    UPD_M: tl.constexpr = TILES[2]
    UPD_N: tl.constexpr = TILES[3]
    UPD_K: tl.constexpr = TILES[4]
    UPD_GROUP: tl.constexpr = TILES[5]
    UPD_STAGES: tl.constexpr = TILES[6]
    step = (level - FIRST_GEMM_LEVEL) // 3
    parity = step % 2
    slot_offset = tl.load(group_row + COL_SLOT_OFFSET).to(tl.int32)
    slot_batch = tl.load(group_row + COL_SLOT_BATCH).to(tl.int32)
    matrix_elements = rows.to(tl.int64) * cols
    square_elements = rows.to(tl.int64) * rows
    x_base = arena_ptr + tl.load(group_row + COL_X16) * 16
    a_base = arena_ptr + tl.load(group_row + COL_A16) * 16
    b_base = arena_ptr + tl.load(group_row + COL_B16) * 16
    if PHASE == PHASE_UPDATE:
        per_matrix = tl.load(group_row + COL_UPDATE_TILES).to(tl.int32)
    else:
        per_matrix = tl.load(group_row + COL_SYRK_TILES).to(tl.int32)
    matrix = local // per_matrix
    tile = local % per_matrix
    square_matrix = slot_offset + matrix
    x_matrix = parity * slot_batch + slot_offset + matrix
    x_ptr = x_base + x_matrix.to(tl.int64) * matrix_elements
    a_ptr = a_base + square_matrix.to(tl.int64) * square_elements
    b_ptr = b_base + square_matrix.to(tl.int64) * square_elements
    if PHASE == PHASE_GRAM:
        tile_row, tile_col = tri_index(tile)
        if IS_TMA:
            accumulator = syrk_tile_tma(
                syrk_desc, x_matrix, tile_row, tile_col, cols, SYRK_BLOCK, SYRK_K
            )
        else:
            accumulator = syrk_tile_ptr(
                x_ptr, tile_row, tile_col, rows, cols, SYRK_BLOCK, SYRK_K
            )
        syrk_epilogue(
            accumulator,
            a_ptr,
            a_ptr,
            tile_row,
            tile_col,
            rows,
            1.0,
            0.0,
            False,
            SYRK_BLOCK,
        )
    elif PHASE == PHASE_POLYNOMIAL:
        tile_row, tile_col = tri_index(tile)
        beta = tl.load(coef_ptr + 3 * step + 1)
        alpha = tl.load(coef_ptr + 3 * step + 2)
        if IS_TMA:
            accumulator = syrk_tile_tma(
                syrk_desc, square_matrix, tile_row, tile_col, rows, SYRK_BLOCK, SYRK_K
            )
        else:
            accumulator = syrk_tile_ptr(
                a_ptr, tile_row, tile_col, rows, rows, SYRK_BLOCK, SYRK_K
            )
        syrk_epilogue(
            accumulator,
            a_ptr,
            b_ptr,
            tile_row,
            tile_col,
            rows,
            alpha,
            beta,
            True,
            SYRK_BLOCK,
        )
    else:
        coef_a = tl.load(coef_ptr + 3 * step)
        tiles_m = tl.load(group_row + COL_UPDATE_ROWS).to(tl.int32)
        tiles_n = tl.load(group_row + COL_UPDATE_COLS).to(tl.int32)
        tile_row, tile_col = tl.swizzle2d(
            tile // tiles_n, tile % tiles_n, tiles_m, tiles_n, UPD_GROUP
        )
        if IS_TMA:
            accumulator = update_tile_tma(
                update_b_desc,
                update_x_desc,
                square_matrix,
                x_matrix,
                tile_row,
                tile_col,
                rows,
                UPD_M,
                UPD_N,
                UPD_K,
                UPD_STAGES,
            )
        else:
            accumulator = update_tile_ptr(
                b_ptr, x_ptr, tile_row, tile_col, rows, cols, UPD_M, UPD_N, UPD_K
            )
        if LAST:
            out_tile_ptr = out_ptr + tl.load(group_row + COL_OUT16) * 16
            out_tile_ptr += matrix.to(tl.int64) * matrix_elements
        else:
            next_matrix = (1 - parity) * slot_batch + slot_offset + matrix
            out_tile_ptr = x_base + next_matrix.to(tl.int64) * matrix_elements
        if EPIS == 1:
            split_flag: tl.constexpr = False
            fma_flag: tl.constexpr = True
        elif EPIS == 2:
            split_flag: tl.constexpr = False
            fma_flag: tl.constexpr = False
        elif EPIS == 4:
            split_flag: tl.constexpr = True
            fma_flag: tl.constexpr = True
        elif EPIS == 8:
            split_flag: tl.constexpr = True
            fma_flag: tl.constexpr = False
        else:
            split_flag = tl.load(group_row + COL_SPLIT) != 0
            fma_flag = tl.load(group_row + COL_EPILOGUE) == 0
        output, mask = update_epilogue(
            accumulator,
            x_ptr,
            out_tile_ptr,
            tile_row,
            tile_col,
            rows,
            cols,
            coef_a,
            split_flag,
            fma_flag,
            UPD_M,
            UPD_N,
        )
        if stats_ptr is not None:
            stats_row = stats_ptr + group * STATS_WIDTH
            _record_max(stats_row, ST_PEAK_AMAX, output, mask)
            if LAST:
                _record_max(stats_row, ST_O_AMAX, output, mask)
                as_float = output.to(tl.float32)
                bad = (tl.abs(as_float) == float("inf")) | (as_float != as_float)
                count = tl.sum(tl.sum((bad & mask).to(tl.int64), axis=1), axis=0)
                tl.atomic_add(stats_row + ST_NONFINITE, count, sem="relaxed")


@triton.jit
def _run_task(
    task,
    level,
    group_ptr,
    input_ptr,
    segment_ptr,
    coef_ptr,
    norm_ptr,
    amax_ptr,
    scaled_norm_ptr,
    part_ptr,
    part_max_ptr,
    count_ptr,
    stats_ptr,
    arena_ptr,
    out_ptr,
    g0_ptr,
    syrk0,
    upd_b0,
    upd_x0,
    syrk1,
    upd_b1,
    upd_x1,
    syrk2,
    upd_b2,
    upd_x2,
    syrk3,
    upd_b3,
    upd_x3,
    margin,
    eps,
    tiny,
    NUM_GROUPS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    HAS_PTR: tl.constexpr,
    PHASE: tl.constexpr,
    LAST: tl.constexpr,
    EPI_PTR: tl.constexpr,
    EPI_TMA: tl.constexpr,
    HINTS: tl.constexpr,
    G_HINT: tl.constexpr,
    PRO_TILE: tl.constexpr,
    PTR_TILES: tl.constexpr,
    TMA_TILES: tl.constexpr,
):
    """Find the group, the matrix and the tile of task ``task``, and do the task."""
    group, local = _find_group(task, segment_ptr + level * NUM_GROUPS, NUM_GROUPS)
    group_row = group_ptr + group * GROUP_WIDTH
    input_row = input_ptr + group * INPUT_WIDTH
    if PHASE == PHASE_NORM or PHASE == PHASE_FALLBACK:
        _norm_task(
            local,
            group_row,
            input_row,
            g0_ptr,
            norm_ptr,
            amax_ptr,
            scaled_norm_ptr,
            part_ptr,
            part_max_ptr,
            count_ptr,
            margin,
            eps,
            tiny,
            PHASE == PHASE_FALLBACK,
            G_HINT,
        )
    else:
        if HINTS:
            rows = tl.load(group_row + COL_ROWS16).to(tl.int32) * 16
            cols = tl.load(group_row + COL_COLS16).to(tl.int32) * 16
        else:
            rows = tl.load(group_row + COL_ROWS).to(tl.int32)
            cols = tl.load(group_row + COL_COLS).to(tl.int32)
        if PHASE == PHASE_PROLOGUE:
            _prologue_task(
                local,
                group,
                group_row,
                input_row,
                g0_ptr,
                arena_ptr,
                norm_ptr,
                amax_ptr,
                scaled_norm_ptr,
                stats_ptr,
                rows,
                cols,
                margin,
                eps,
                tiny,
                G_HINT,
                PRO_TILE,
            )
        else:
            gemm_class = tl.load(group_row + COL_GEMM_CLASS).to(tl.int32)
            if HAS_PTR:
                if gemm_class == CLASS_PTR:
                    _gemm_task(
                        local,
                        level,
                        group,
                        group_row,
                        arena_ptr,
                        out_ptr,
                        coef_ptr,
                        stats_ptr,
                        rows,
                        cols,
                        None,
                        None,
                        None,
                        PHASE,
                        LAST,
                        EPI_PTR,
                        False,
                        PTR_TILES,
                    )
            if NUM_SLOTS > 0:
                if gemm_class == CLASS_TMA:
                    slot = tl.load(group_row + COL_SLOT).to(tl.int32)
                    if slot == 0:
                        _gemm_task(
                            local,
                            level,
                            group,
                            group_row,
                            arena_ptr,
                            out_ptr,
                            coef_ptr,
                            stats_ptr,
                            rows,
                            cols,
                            syrk0,
                            upd_b0,
                            upd_x0,
                            PHASE,
                            LAST,
                            EPI_TMA,
                            True,
                            TMA_TILES,
                        )
                    if NUM_SLOTS > 1:
                        if slot == 1:
                            _gemm_task(
                                local,
                                level,
                                group,
                                group_row,
                                arena_ptr,
                                out_ptr,
                                coef_ptr,
                                stats_ptr,
                                rows,
                                cols,
                                syrk1,
                                upd_b1,
                                upd_x1,
                                PHASE,
                                LAST,
                                EPI_TMA,
                                True,
                                TMA_TILES,
                            )
                    if NUM_SLOTS > 2:
                        if slot == 2:
                            _gemm_task(
                                local,
                                level,
                                group,
                                group_row,
                                arena_ptr,
                                out_ptr,
                                coef_ptr,
                                stats_ptr,
                                rows,
                                cols,
                                syrk2,
                                upd_b2,
                                upd_x2,
                                PHASE,
                                LAST,
                                EPI_TMA,
                                True,
                                TMA_TILES,
                            )
                    if NUM_SLOTS > 3:
                        if slot == 3:
                            _gemm_task(
                                local,
                                level,
                                group,
                                group_row,
                                arena_ptr,
                                out_ptr,
                                coef_ptr,
                                stats_ptr,
                                rows,
                                cols,
                                syrk3,
                                upd_b3,
                                upd_x3,
                                PHASE,
                                LAST,
                                EPI_TMA,
                                True,
                                TMA_TILES,
                            )


# The level and the count are runtime values with no specialization: a different
# level or count compiles no different variant.
@triton.jit(do_not_specialize=["level", "num_tasks"])
def ns_level_kernel(
    group_ptr,  # (groups, GROUP_WIDTH) int64 group table
    input_ptr,  # (groups, INPUT_WIDTH) int64 input table
    level_ptr,  # (levels + 1,) int32: the first task of each level
    segment_ptr,  # (levels, groups) int32: the first task of each group in a level
    coef_ptr,  # (3·steps,) fp32: (a, b, c) of each step
    norm_ptr,  # (matrices,) fp32: the norm of each matrix
    amax_ptr,  # (matrices,) fp32: the maximum of |G| of each matrix
    scaled_norm_ptr,  # (matrices,) fp32: the fallback norm of each matrix
    part_ptr,  # (partial sums,) fp32 scratch of the norm levels
    part_max_ptr,  # (partial sums,) int32 scratch of the norm level
    count_ptr,  # (matrices,) int32 counters of the norm levels, zero between levels
    queue_ptr,  # (2,) int32 block queue, zero between launches
    stats_ptr,  # (groups, STATS_WIDTH) int64 stats, or None
    arena_ptr,  # bf16 arena: X, A and B of each slot
    out_ptr,  # output arena (bf16, fp32 or fp16)
    g0_ptr,  # the base input (fp32, bf16 or fp16): the base of the input offsets
    syrk0,  # TMA descriptor of slot 0 for the gram (X) or polynomial (A) phase, or None
    upd_b0,  # TMA descriptor of B of slot 0 for the update phase, or None
    upd_x0,  # TMA descriptor of X of slot 0 for the update phase, or None
    syrk1,
    upd_b1,
    upd_x1,
    syrk2,
    upd_b2,
    upd_x2,
    syrk3,
    upd_b3,
    upd_x3,
    margin,  # fp32 safety margin of the normalization
    eps,  # fp32 epsilon of the normalization
    tiny,  # fp32 smallest normal value of the input dtype
    level,  # int32 level of this launch
    num_tasks,  # int32 tasks of the level
    NUM_GROUPS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    HAS_PTR: tl.constexpr,
    PHASE: tl.constexpr,
    LAST: tl.constexpr,
    EPI_PTR: tl.constexpr,
    EPI_TMA: tl.constexpr,
    HINTS: tl.constexpr,
    G_HINT: tl.constexpr,
    QUEUE_CHUNK: tl.constexpr,
    PRO_TILE: tl.constexpr,
    PTR_TILES: tl.constexpr,
    TMA_TILES: tl.constexpr,
):
    """Do the tasks 0 to num_tasks - 1 of level ``level``.

    QUEUE_CHUNK 0: program pid does the tasks pid, pid + grid, ... QUEUE_CHUNK > 0:
    program pid starts with chunk pid, and claims its next chunk from the block
    queue after the work of the current chunk. The tasks of one level are
    independent, thus each grid and each order give the same bits.
    """
    first = tl.load(level_ptr + level)
    if QUEUE_CHUNK > 0:
        num_programs = tl.num_programs(0)
        start = tl.program_id(0) * QUEUE_CHUNK
        while start < num_tasks:
            for index in range(0, QUEUE_CHUNK):
                if start + index < num_tasks:
                    _run_task(
                        first + start + index,
                        level,
                        group_ptr,
                        input_ptr,
                        segment_ptr,
                        coef_ptr,
                        norm_ptr,
                        amax_ptr,
                        scaled_norm_ptr,
                        part_ptr,
                        part_max_ptr,
                        count_ptr,
                        stats_ptr,
                        arena_ptr,
                        out_ptr,
                        g0_ptr,
                        syrk0,
                        upd_b0,
                        upd_x0,
                        syrk1,
                        upd_b1,
                        upd_x1,
                        syrk2,
                        upd_b2,
                        upd_x2,
                        syrk3,
                        upd_b3,
                        upd_x3,
                        margin,
                        eps,
                        tiny,
                        NUM_GROUPS,
                        NUM_SLOTS,
                        HAS_PTR,
                        PHASE,
                        LAST,
                        EPI_PTR,
                        EPI_TMA,
                        HINTS,
                        G_HINT,
                        PRO_TILE,
                        PTR_TILES,
                        TMA_TILES,
                    )
            start = queue_claim(queue_ptr, num_programs, QUEUE_CHUNK)
        queue_done(queue_ptr, num_programs)
    else:
        for task in tl.range(
            first + tl.program_id(0), first + num_tasks, tl.num_programs(0)
        ):
            _run_task(
                task,
                level,
                group_ptr,
                input_ptr,
                segment_ptr,
                coef_ptr,
                norm_ptr,
                amax_ptr,
                scaled_norm_ptr,
                part_ptr,
                part_max_ptr,
                count_ptr,
                stats_ptr,
                arena_ptr,
                out_ptr,
                g0_ptr,
                syrk0,
                upd_b0,
                upd_x0,
                syrk1,
                upd_b1,
                upd_x1,
                syrk2,
                upd_b2,
                upd_x2,
                syrk3,
                upd_b3,
                upd_x3,
                margin,
                eps,
                tiny,
                NUM_GROUPS,
                NUM_SLOTS,
                HAS_PTR,
                PHASE,
                LAST,
                EPI_PTR,
                EPI_TMA,
                HINTS,
                G_HINT,
                PRO_TILE,
                PTR_TILES,
                TMA_TILES,
            )


@triton.jit
def update_probe_kernel(
    b_ptr,  # (batch, rows, rows) bf16 contiguous
    x_ptr,  # (batch, rows, cols) bf16 contiguous
    out_ptr,  # (batch, rows, cols) bf16 contiguous
    rows,
    cols,
    coef_a,  # fp32 coefficient a
    tiles_m,
    tiles_n,
    SPLIT: tl.constexpr,
    FMA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Store one tile of a·X + B X with one epilogue form, for the probe of a plan."""
    per_matrix = tiles_m * tiles_n
    matrix = (tl.program_id(0) // per_matrix).to(tl.int64)
    tile = tl.program_id(0) % per_matrix
    x_matrix_ptr = x_ptr + matrix * rows * cols
    accumulator = update_tile_ptr(
        b_ptr + matrix * rows * rows,
        x_matrix_ptr,
        tile // tiles_n,
        tile % tiles_n,
        rows,
        cols,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
    )
    update_epilogue(
        accumulator,
        x_matrix_ptr,
        out_ptr + matrix * rows * cols,
        tile // tiles_n,
        tile % tiles_n,
        rows,
        cols,
        coef_a,
        SPLIT,
        FMA,
        BLOCK_M,
        BLOCK_N,
    )
