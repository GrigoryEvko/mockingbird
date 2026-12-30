"""The level kernel of the fp16 Newton-Schulz track and its tables.

One launch of :func:`ns16_level_kernel` does the tasks of one level of the task
table over all the shape groups of a plan (``newton_schulz_fp16`` gives the layout).
ROBUST selects the scaling at compile time: the robust scaling (the S4 norm and the
fp8 split storage of X), or the default scaling (the Frobenius norm, no split).
SPLIT_IN and SPLIT_OUT give the split storage of the step of a level: SPLIT_IN, the
step reads R̂ᵀ and the fp8 chain; SPLIT_OUT, it writes R̂′ (``newton_schulz_fp16``
gives the rule). PHASE selects the code of the level at compile time:

- PHASE_NORM: one chunk of NORM_CHUNK values of one matrix: the chunk maximum and
  the sum of squares, in fixed point (robust, ``_ns16_schedule.chunk_norm``) or in
  fp64 (default, ``_ns16_schedule.default_chunk_norm``)
- PHASE_SCHEDULE: one matrix. Robust: k0, ka1 and the input factors, and its S4 sum
  to 0. Default: the full schedule row (``_ns16_schedule.default_schedule``)
- PHASE_PROLOGUE: one tile of X̂ = fp16(G·2^k0), and of its residual R̂ᵀ (SPLIT_OUT)
- PHASE_GRAM, PHASE_POLYNOMIAL, PHASE_UPDATE: one tile of Â = fp16(α1·X̂ X̂ᵀ), of
  B̂ = fp16(fma(Â Â, α2, fp32(β2·Â))), or of X′ = fma(B̂₈·R̂ + B̂·X̂, α3, fp32(β3·X))
  (SPLIT_IN) or X′ = fma(B̂·X̂, α3, fp32(β3·X̂)), for one step. FIRST_STEP adds the
  S4 code to the two syrk levels of step 1 (robust only).

The tables. The group table has one int64 row for each group, with the columns of
``GROUP_FIELDS`` (the ``COL_*`` constants). The input table holds one int64 value for
each group: the element offset of its contiguous input stack from the base input. The
level table (int32) holds the first task of each level, and the segment table
(int32, levels × groups) the first task of each group in each level. The schedule and
coefficient tables have the layout of ``_ns16_schedule``.

The tiles. PRO_TILE is (rows, cols) of a prologue tile. PTR_TILES and TMA_TILES are
(syrk block, syrk k block, update m, update n, update k, update group, update stages)
of each GEMM class. The tile sizes do not change the bits, if each update tile has
64 rows or more (``_ns16_tiles``).
"""

from __future__ import annotations

import triton
import triton.language as tl

from mockingbird.kernels import _ns16_schedule
from mockingbird.kernels._launch import queue_claim, queue_done
from mockingbird.kernels._ns16_schedule import (
    SC_FIRST_STEP,
    SC_IN,
    SC_OUT,
    ST_ALPHA1,
    ST_ALPHA2,
    ST_ALPHA3,
    ST_BETA2,
    ST_BETA3,
    STEP_WIDTH,
    chunk_norm,
    default_chunk_norm,
    default_schedule,
    norm_bound,
    s4_loads,
    s4_rest,
    s4_step1,
    s4_tile_part,
    schedule_matrix,
)
from mockingbird.kernels._ns16_tiles import (
    prologue_tile,
    syrk_store,
    update_product_ptr,
    update_product_tma,
    update_store,
)
from mockingbird.kernels._ns_kernel import _find_group
from mockingbird.kernels._ns_tiles import syrk_tile_ptr, syrk_tile_tma, tri_index

__all__ = ["GROUP_FIELDS", "ns16_level_kernel"]

# The phases of the level kernel.
PHASE_NORM = tl.constexpr(0)
PHASE_SCHEDULE = tl.constexpr(1)
PHASE_PROLOGUE = tl.constexpr(2)
PHASE_GRAM = tl.constexpr(3)
PHASE_POLYNOMIAL = tl.constexpr(4)
PHASE_UPDATE = tl.constexpr(5)
# The first GEMM level: the levels 0 to 2 are the norm, the schedule and the prologue.
FIRST_GEMM_LEVEL = tl.constexpr(3)

CLASS_PTR = tl.constexpr(0)
CLASS_TMA = tl.constexpr(1)
# A group of the WS class has no GEMM task in this kernel: the Gluon kernels of
# ``_ns_ws`` do its GEMM levels.
CLASS_WS = tl.constexpr(2)

# The values of one norm chunk, and the chunk maxima that one load of the schedule
# level reads.
NORM_CHUNK = tl.constexpr(_ns16_schedule.NORM_CHUNK)
SCHEDULE_BLOCK = tl.constexpr(1024)

# The columns of the group table. The "16" columns hold the value divided by 16.
GROUP_FIELDS = (
    "rows",  # m, the short side
    "cols",  # n, the long side
    "rows16",
    "cols16",
    "batch",
    "matrix_base",  # the index of the first matrix of the group in all the groups
    "transposed",  # 1 if the input is (n, m): X is its transpose
    "gemm_class",
    "slot",
    "slot_offset",  # the first matrix of the group in its buffer set
    "slot_batch",  # the matrices of the buffer set
    "norm_chunks",  # the norm chunks of one matrix
    "part_offset",  # the first chunk of the group in the chunk scratch
    "prologue_tiles",  # the prologue tiles of one matrix
    "prologue_cols",  # the prologue tiles of one tile row
    "syrk_tiles",  # the tiles of the lower triangle of one m × m matrix
    "update_tiles",  # the update tiles of one matrix
    "update_rows",
    "update_cols",
    "x16",  # the element offset of the X̂ buffer of the buffer set in the fp16 arena
    "a16",
    "b16",
    "rt16",  # the element offset of the R̂ᵀ buffer in the fp8 arena
    "b8_16",  # the element offset of the B̂₈ buffer in the fp8 arena (PTR and WS)
    "out16",  # the element offset of the output of the group in the output arena
)
_GROUP_INDEX = {name: index for index, name in enumerate(GROUP_FIELDS)}
GROUP_WIDTH = tl.constexpr(len(GROUP_FIELDS))
COL_ROWS = tl.constexpr(_GROUP_INDEX["rows"])
COL_COLS = tl.constexpr(_GROUP_INDEX["cols"])
COL_ROWS16 = tl.constexpr(_GROUP_INDEX["rows16"])
COL_COLS16 = tl.constexpr(_GROUP_INDEX["cols16"])
COL_MATRIX_BASE = tl.constexpr(_GROUP_INDEX["matrix_base"])
COL_TRANSPOSED = tl.constexpr(_GROUP_INDEX["transposed"])
COL_GEMM_CLASS = tl.constexpr(_GROUP_INDEX["gemm_class"])
COL_SLOT = tl.constexpr(_GROUP_INDEX["slot"])
COL_SLOT_OFFSET = tl.constexpr(_GROUP_INDEX["slot_offset"])
COL_SLOT_BATCH = tl.constexpr(_GROUP_INDEX["slot_batch"])
COL_NORM_CHUNKS = tl.constexpr(_GROUP_INDEX["norm_chunks"])
COL_PART_OFFSET = tl.constexpr(_GROUP_INDEX["part_offset"])
COL_PROLOGUE_TILES = tl.constexpr(_GROUP_INDEX["prologue_tiles"])
COL_PROLOGUE_COLS = tl.constexpr(_GROUP_INDEX["prologue_cols"])
COL_SYRK_TILES = tl.constexpr(_GROUP_INDEX["syrk_tiles"])
COL_UPDATE_TILES = tl.constexpr(_GROUP_INDEX["update_tiles"])
COL_UPDATE_ROWS = tl.constexpr(_GROUP_INDEX["update_rows"])
COL_UPDATE_COLS = tl.constexpr(_GROUP_INDEX["update_cols"])
COL_X16 = tl.constexpr(_GROUP_INDEX["x16"])
COL_A16 = tl.constexpr(_GROUP_INDEX["a16"])
COL_B16 = tl.constexpr(_GROUP_INDEX["b16"])
COL_RT16 = tl.constexpr(_GROUP_INDEX["rt16"])
COL_B8_16 = tl.constexpr(_GROUP_INDEX["b8_16"])
COL_OUT16 = tl.constexpr(_GROUP_INDEX["out16"])

# The TMA descriptors of one buffer set, in the order of the tuple of a slot.
SLOT_DESCRIPTORS = ("gram_x", "update_x", "polynomial_a", "update_b", "update_rt")
DESC_GRAM_X = tl.constexpr(SLOT_DESCRIPTORS.index("gram_x"))
DESC_UPDATE_X = tl.constexpr(SLOT_DESCRIPTORS.index("update_x"))
DESC_POLYNOMIAL_A = tl.constexpr(SLOT_DESCRIPTORS.index("polynomial_a"))
DESC_UPDATE_B = tl.constexpr(SLOT_DESCRIPTORS.index("update_b"))
DESC_UPDATE_RT = tl.constexpr(SLOT_DESCRIPTORS.index("update_rt"))


@triton.jit
def _matrix_sides(group_row, HINTS: tl.constexpr):
    """Give (rows, cols) of the group: with HINTS, from the columns divided by 16."""
    if HINTS:
        rows = tl.load(group_row + COL_ROWS16).to(tl.int32) * 16
        cols = tl.load(group_row + COL_COLS16).to(tl.int32) * 16
    else:
        rows = tl.load(group_row + COL_ROWS).to(tl.int32)
        cols = tl.load(group_row + COL_COLS).to(tl.int32)
    return rows, cols


@triton.jit
def _input_base(input_row, g0_ptr, G_HINT: tl.constexpr):
    """Give the pointer of the contiguous input stack of a group."""
    offset = tl.load(input_row)
    if G_HINT:
        offset = offset * 16
    return g0_ptr + offset


@triton.jit
def _norm_task(
    local,
    group_row,
    input_row,
    g0_ptr,
    part_max_ptr,
    part_sum_ptr,
    HINTS: tl.constexpr,
    G_HINT: tl.constexpr,
    ROBUST: tl.constexpr,
):
    """Do chunk ``local % chunks`` of matrix ``local // chunks``: its maximum and sum.

    The chunk is NORM_CHUNK values of the flat row-major input matrix. The sum is
    int64 fixed point (ROBUST) or fp64. With G_HINT the element count of a matrix is
    a multiple of 16, thus the mask is constant over a vector and the loads are wide.
    """
    chunks = tl.load(group_row + COL_NORM_CHUNKS).to(tl.int32)
    matrix = local // chunks
    chunk = local % chunks
    rows, cols = _matrix_sides(group_row, HINTS)
    numel = rows.to(tl.int64) * cols
    if G_HINT:
        numel = tl.multiple_of(numel, 16)
    src_ptr = _input_base(input_row, g0_ptr, G_HINT) + matrix.to(tl.int64) * numel
    offsets = chunk.to(tl.int64) * NORM_CHUNK + tl.arange(0, NORM_CHUNK)
    values = tl.load(src_ptr + offsets, mask=offsets < numel, other=0.0)
    if ROBUST:
        chunk_max, chunk_sum = chunk_norm(values.to(tl.float32))
    else:
        chunk_max, chunk_sum = default_chunk_norm(values.to(tl.float32))
    part = tl.load(group_row + COL_PART_OFFSET) + matrix.to(tl.int64) * chunks + chunk
    tl.store(part_max_ptr + part, chunk_max)
    tl.store(part_sum_ptr + part, chunk_sum)


@triton.jit
def _schedule_task(
    local,
    group_row,
    part_max_ptr,
    part_sum_ptr,
    schedule_ptr,
    s4_ptr,
    coef_ptr,
    margin,
    eps,
    STEPS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROBUST: tl.constexpr,
):
    """Do matrix ``local`` of the group from its chunk maxima and chunk sums.

    ROBUST: the norm bound, k0, ka1 and its S4 sum to 0. Else: the full schedule row
    of the default scaling.
    """
    chunks = tl.load(group_row + COL_NORM_CHUNKS).to(tl.int32)
    matrix_index = tl.load(group_row + COL_MATRIX_BASE) + local
    part = tl.load(group_row + COL_PART_OFFSET) + local.to(tl.int64) * chunks
    row_ptr = schedule_ptr + matrix_index * WIDTH
    if ROBUST:
        matrix_max, bound = norm_bound(
            part_max_ptr + part, part_sum_ptr + part, chunks, SCHEDULE_BLOCK
        )
        schedule_matrix(row_ptr, s4_ptr + matrix_index, matrix_max, bound)
    else:
        default_schedule(
            row_ptr,
            part_max_ptr + part,
            part_sum_ptr + part,
            chunks,
            coef_ptr,
            margin,
            eps,
            STEPS,
        )


@triton.jit
def _prologue_task(
    local,
    group_row,
    input_row,
    g0_ptr,
    arena_ptr,
    arena8_ptr,
    schedule_ptr,
    rows,
    cols,
    WIDTH: tl.constexpr,
    G_HINT: tl.constexpr,
    PRO_TILE: tl.constexpr,
    SPLIT: tl.constexpr,
):
    """Do one prologue tile of one matrix into the half 0 of X̂, and of R̂ᵀ (SPLIT).

    The unit stride goes to ``prologue_tile`` as a literal, thus the compiler knows
    the contiguous axis: the n axis of a wide input, the m axis of a tall input.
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
    row_ptr = schedule_ptr + matrix_index * WIDTH
    factor1 = tl.load(row_ptr + SC_IN)
    factor2 = tl.load(row_ptr + SC_IN + 1)
    matrix_elements = rows.to(tl.int64) * cols
    buffer_matrix = tl.load(group_row + COL_SLOT_OFFSET) + matrix
    x_ptr = arena_ptr + tl.load(group_row + COL_X16) * 16
    x_ptr += buffer_matrix * matrix_elements
    rt_ptr = arena8_ptr + tl.load(group_row + COL_RT16) * 16
    rt_ptr += buffer_matrix * matrix_elements
    g_ptr = (
        _input_base(input_row, g0_ptr, G_HINT) + matrix.to(tl.int64) * matrix_elements
    )
    if tl.load(group_row + COL_TRANSPOSED) != 0:
        prologue_tile(
            g_ptr,
            x_ptr,
            rt_ptr,
            factor1,
            factor2,
            tile_row,
            tile_col,
            rows,
            cols,
            1,
            rows,
            PRO_ROWS,
            PRO_COLS,
            SPLIT,
        )
    else:
        prologue_tile(
            g_ptr,
            x_ptr,
            rt_ptr,
            factor1,
            factor2,
            tile_row,
            tile_col,
            rows,
            cols,
            cols,
            1,
            PRO_ROWS,
            PRO_COLS,
            SPLIT,
        )


@triton.jit
def _gemm_task(
    local,
    level,
    group_row,
    arena_ptr,
    arena8_ptr,
    out_ptr,
    schedule_ptr,
    s4_ptr,
    coef_ptr,
    rows,
    cols,
    margin,
    eps,
    slot_descriptors,
    PHASE: tl.constexpr,
    LAST: tl.constexpr,
    FIRST_STEP: tl.constexpr,
    IS_TMA: tl.constexpr,
    STEPS: tl.constexpr,
    WIDTH: tl.constexpr,
    TILES: tl.constexpr,
    SPLIT_IN: tl.constexpr,
    SPLIT_OUT: tl.constexpr,
):
    """Do one tile of one GEMM phase of one step, with pointer or TMA loads (IS_TMA).

    The gram phase reads X̂ and writes Â. The polynomial phase reads Â and writes B̂
    (and B̂₈ in the pointer class with SPLIT_IN). The update phase reads B̂, X̂ and with
    SPLIT_IN R̂ᵀ, and writes the other half of X̂ (and of R̂ᵀ with SPLIT_OUT), or the
    output at the last step (LAST). SPLIT_IN and SPLIT_OUT are the residual flags of
    the step (``newton_schulz_fp16``). FIRST_STEP (robust only): the gram tiles add
    their S4 parts with one
    int64 atomic each, and the polynomial tiles read the full sum after the launch
    boundary and compute the step-1 factors. Tile 0 of each matrix also writes the
    schedule of the next steps. ``slot_descriptors`` is the descriptor tuple of the
    slot of the group (``SLOT_DESCRIPTORS``), or None.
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
    if PHASE == PHASE_UPDATE:
        per_matrix = tl.load(group_row + COL_UPDATE_TILES).to(tl.int32)
    else:
        per_matrix = tl.load(group_row + COL_SYRK_TILES).to(tl.int32)
    matrix = local // per_matrix
    tile = local % per_matrix
    matrix_index = tl.load(group_row + COL_MATRIX_BASE) + matrix
    row_ptr = schedule_ptr + matrix_index * WIDTH
    step_ptr = row_ptr + SC_FIRST_STEP + step * STEP_WIDTH
    matrix_elements = rows.to(tl.int64) * cols
    square_elements = rows.to(tl.int64) * rows
    square_matrix = slot_offset + matrix
    x_matrix = parity * slot_batch + slot_offset + matrix
    x_ptr = arena_ptr + tl.load(group_row + COL_X16) * 16
    x_ptr += x_matrix.to(tl.int64) * matrix_elements
    a_ptr = arena_ptr + tl.load(group_row + COL_A16) * 16
    a_ptr += square_matrix.to(tl.int64) * square_elements
    b_ptr = arena_ptr + tl.load(group_row + COL_B16) * 16
    b_ptr += square_matrix.to(tl.int64) * square_elements
    b8_ptr = arena8_ptr + tl.load(group_row + COL_B8_16) * 16
    b8_ptr += square_matrix.to(tl.int64) * square_elements
    if PHASE == PHASE_GRAM:
        tile_row, tile_col = tri_index(tile)
        if IS_TMA:
            accumulator = syrk_tile_tma(
                slot_descriptors[DESC_GRAM_X],
                x_matrix,
                tile_row,
                tile_col,
                cols,
                SYRK_BLOCK,
                SYRK_K,
            )
        else:
            accumulator = syrk_tile_ptr(
                x_ptr, tile_row, tile_col, rows, cols, SYRK_BLOCK, SYRK_K
            )
        alpha = tl.load(step_ptr + ST_ALPHA1)
        syrk_store(
            accumulator,
            a_ptr,
            a_ptr,
            a_ptr,
            tile_row,
            tile_col,
            rows,
            alpha,
            0.0,
            False,
            False,
            SYRK_BLOCK,
        )
        if FIRST_STEP:
            part = s4_tile_part(
                accumulator, tile_row, tile_col, rows, alpha, SYRK_BLOCK
            )
            tl.atomic_add(s4_ptr + matrix_index, part, sem="relaxed")
    elif PHASE == PHASE_POLYNOMIAL:
        tile_row, tile_col = tri_index(tile)
        if FIRST_STEP:
            k0, ka1, total, coef_b, coef_c = s4_loads(
                row_ptr, s4_ptr + matrix_index, coef_ptr
            )
        if IS_TMA:
            accumulator = syrk_tile_tma(
                slot_descriptors[DESC_POLYNOMIAL_A],
                square_matrix,
                tile_row,
                tile_col,
                rows,
                SYRK_BLOCK,
                SYRK_K,
            )
        else:
            accumulator = syrk_tile_ptr(
                a_ptr, tile_row, tile_col, rows, rows, SYRK_BLOCK, SYRK_K
            )
        if FIRST_STEP:
            ka1_int, t, u0, alpha, beta = s4_step1(
                rows, k0, ka1, total, coef_b, coef_c, margin, eps
            )
        else:
            alpha = tl.load(step_ptr + ST_ALPHA2)
            beta = tl.load(step_ptr + ST_BETA2)
        # The TMA class converts B̂ to B̂₈ in its update loop: it stores no B̂₈.
        syrk_store(
            accumulator,
            a_ptr,
            b_ptr,
            b8_ptr,
            tile_row,
            tile_col,
            rows,
            alpha,
            beta,
            True,
            SPLIT_IN and not IS_TMA,
            SYRK_BLOCK,
        )
        if FIRST_STEP:
            if tile == 0:
                s4_rest(row_ptr, coef_ptr, ka1_int, t, u0, STEPS)
    else:
        tiles_m = tl.load(group_row + COL_UPDATE_ROWS).to(tl.int32)
        tiles_n = tl.load(group_row + COL_UPDATE_COLS).to(tl.int32)
        tile_row, tile_col = tl.swizzle2d(
            tile // tiles_n, tile % tiles_n, tiles_m, tiles_n, UPD_GROUP
        )
        alpha = tl.load(step_ptr + ST_ALPHA3)
        beta = tl.load(step_ptr + ST_BETA3)
        rt_base = arena8_ptr + tl.load(group_row + COL_RT16) * 16
        rt_ptr = rt_base + x_matrix.to(tl.int64) * matrix_elements
        next_matrix = (1 - parity) * slot_batch + slot_offset + matrix
        x_next_ptr = arena_ptr + tl.load(group_row + COL_X16) * 16
        x_next_ptr += next_matrix.to(tl.int64) * matrix_elements
        rt_next_ptr = rt_base + next_matrix.to(tl.int64) * matrix_elements
        out_tile_ptr = out_ptr + tl.load(group_row + COL_OUT16) * 16
        out_tile_ptr += matrix.to(tl.int64) * matrix_elements
        if LAST:
            out_factor1 = tl.load(row_ptr + SC_OUT)
            out_factor2 = tl.load(row_ptr + SC_OUT + 1)
        else:
            out_factor1 = 1.0
            out_factor2 = 1.0
        if IS_TMA:
            accumulator = update_product_tma(
                slot_descriptors[DESC_UPDATE_RT],
                slot_descriptors[DESC_UPDATE_B],
                slot_descriptors[DESC_UPDATE_X],
                square_matrix,
                x_matrix,
                tile_row,
                tile_col,
                rows,
                UPD_M,
                UPD_N,
                UPD_K,
                UPD_STAGES,
                SPLIT_IN,
            )
        else:
            accumulator = update_product_ptr(
                b8_ptr,
                rt_ptr,
                b_ptr,
                x_ptr,
                tile_row,
                tile_col,
                rows,
                cols,
                UPD_M,
                UPD_N,
                UPD_K,
                SPLIT_IN,
            )
        update_store(
            accumulator,
            x_ptr,
            rt_ptr,
            x_next_ptr,
            rt_next_ptr,
            out_tile_ptr,
            tile_row,
            tile_col,
            rows,
            cols,
            alpha,
            beta,
            out_factor1,
            out_factor2,
            LAST,
            UPD_M,
            UPD_N,
            SPLIT_IN,
            SPLIT_OUT,
        )


# Out of line: with the task in line, the compiler keeps values of the task in
# registers during the full task loop of the level kernel.
@triton.jit(noinline=True)
def _run_task(
    task,
    level,
    group_ptr,
    input_ptr,
    segment_ptr,
    coef_ptr,
    schedule_ptr,
    s4_ptr,
    part_max_ptr,
    part_sum_ptr,
    arena_ptr,
    arena8_ptr,
    out_ptr,
    g0_ptr,
    descriptors,
    margin,
    eps,
    NUM_GROUPS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    HAS_PTR: tl.constexpr,
    STEPS: tl.constexpr,
    PHASE: tl.constexpr,
    LAST: tl.constexpr,
    FIRST_STEP: tl.constexpr,
    HINTS: tl.constexpr,
    G_HINT: tl.constexpr,
    WIDTH: tl.constexpr,
    PRO_TILE: tl.constexpr,
    PTR_TILES: tl.constexpr,
    TMA_TILES: tl.constexpr,
    ROBUST: tl.constexpr,
    SPLIT_IN: tl.constexpr,
    SPLIT_OUT: tl.constexpr,
):
    """Find the group, the matrix and the tile of task ``task``, and do the task."""
    group, local = _find_group(task, segment_ptr + level * NUM_GROUPS, NUM_GROUPS)
    group_row = group_ptr + group * GROUP_WIDTH
    input_row = input_ptr + group
    if PHASE == PHASE_NORM:
        _norm_task(
            local,
            group_row,
            input_row,
            g0_ptr,
            part_max_ptr,
            part_sum_ptr,
            HINTS,
            G_HINT,
            ROBUST,
        )
    elif PHASE == PHASE_SCHEDULE:
        _schedule_task(
            local,
            group_row,
            part_max_ptr,
            part_sum_ptr,
            schedule_ptr,
            s4_ptr,
            coef_ptr,
            margin,
            eps,
            STEPS,
            WIDTH,
            ROBUST,
        )
    else:
        rows, cols = _matrix_sides(group_row, HINTS)
        if PHASE == PHASE_PROLOGUE:
            _prologue_task(
                local,
                group_row,
                input_row,
                g0_ptr,
                arena_ptr,
                arena8_ptr,
                schedule_ptr,
                rows,
                cols,
                WIDTH,
                G_HINT,
                PRO_TILE,
                SPLIT_OUT,
            )
        else:
            gemm_class = tl.load(group_row + COL_GEMM_CLASS).to(tl.int32)
            if HAS_PTR:
                if gemm_class == CLASS_PTR:
                    _gemm_task(
                        local,
                        level,
                        group_row,
                        arena_ptr,
                        arena8_ptr,
                        out_ptr,
                        schedule_ptr,
                        s4_ptr,
                        coef_ptr,
                        rows,
                        cols,
                        margin,
                        eps,
                        None,
                        PHASE,
                        LAST,
                        FIRST_STEP,
                        False,
                        STEPS,
                        WIDTH,
                        PTR_TILES,
                        SPLIT_IN,
                        SPLIT_OUT,
                    )
            if NUM_SLOTS > 0:
                if gemm_class == CLASS_TMA:
                    slot = tl.load(group_row + COL_SLOT).to(tl.int32)
                    # One copy of the tile code for each slot: the descriptors of a
                    # slot are compile-time members of the tuple.
                    for index in tl.static_range(NUM_SLOTS):
                        if slot == index:
                            _gemm_task(
                                local,
                                level,
                                group_row,
                                arena_ptr,
                                arena8_ptr,
                                out_ptr,
                                schedule_ptr,
                                s4_ptr,
                                coef_ptr,
                                rows,
                                cols,
                                margin,
                                eps,
                                descriptors[index],
                                PHASE,
                                LAST,
                                FIRST_STEP,
                                True,
                                STEPS,
                                WIDTH,
                                TMA_TILES,
                                SPLIT_IN,
                                SPLIT_OUT,
                            )


# The level and the count are runtime values with no specialization: a different
# level or count compiles no different variant.
@triton.jit(do_not_specialize=["level", "num_tasks"])
def ns16_level_kernel(
    group_ptr,  # (groups, GROUP_WIDTH) int64 group table
    input_ptr,  # (groups,) int64: the offset of each input stack from the base input
    level_ptr,  # (levels + 1,) int32: the first task of each level
    segment_ptr,  # (levels, groups) int32: the first task of each group in a level
    coef_ptr,  # (steps, COEF_WIDTH) fp64 coefficient table
    schedule_ptr,  # (matrices, WIDTH) fp32 schedule table
    s4_ptr,  # (matrices,) int64 S4 sums, zero from the schedule level on
    part_max_ptr,  # (chunks,) fp32 chunk maxima of the norm level
    part_sum_ptr,  # (chunks,) chunk sums of the norm level: int64 (ROBUST) or fp64
    queue_ptr,  # (2,) int32 block queue, zero between launches
    arena_ptr,  # fp16 arena: X̂ (two halves), Â and B̂ of each buffer set
    arena8_ptr,  # fp8 e4m3 arena (ROBUST): R̂ᵀ (two halves) and B̂₈ of each buffer set
    out_ptr,  # output arena (fp32, fp16 or bf16)
    g0_ptr,  # the base input (fp32, bf16 or fp16): the base of the input offsets
    descriptors,  # NUM_SLOTS tuples of TMA descriptors (SLOT_DESCRIPTORS)
    margin,  # fp32 margin of the normalization
    eps,  # fp32 epsilon of the normalization
    level,  # int32 level of this launch
    num_tasks,  # int32 tasks of the level
    NUM_GROUPS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    HAS_PTR: tl.constexpr,
    STEPS: tl.constexpr,
    PHASE: tl.constexpr,
    LAST: tl.constexpr,
    FIRST_STEP: tl.constexpr,
    HINTS: tl.constexpr,
    G_HINT: tl.constexpr,
    QUEUE_CHUNK: tl.constexpr,
    WIDTH: tl.constexpr,
    PRO_TILE: tl.constexpr,
    PTR_TILES: tl.constexpr,
    TMA_TILES: tl.constexpr,
    ROBUST: tl.constexpr,
    SPLIT_IN: tl.constexpr,
    SPLIT_OUT: tl.constexpr,
):
    """Do the tasks 0 to num_tasks - 1 of level ``level``.

    ROBUST selects the robust scaling, else the default scaling (the module
    docstring). SPLIT_IN and SPLIT_OUT are the residual flags of the step of the
    level (the prologue: SPLIT_OUT only). QUEUE_CHUNK 0: program pid does the tasks
    pid, pid + grid, ...
    QUEUE_CHUNK > 0:
    program pid starts with chunk pid, and claims its next chunk from the block
    queue after the work of the current chunk. The tasks of one level are
    independent (the S4 parts are integer atomics, which add in any order), thus
    each grid and each order give the same bits.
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
                        schedule_ptr,
                        s4_ptr,
                        part_max_ptr,
                        part_sum_ptr,
                        arena_ptr,
                        arena8_ptr,
                        out_ptr,
                        g0_ptr,
                        descriptors,
                        margin,
                        eps,
                        NUM_GROUPS,
                        NUM_SLOTS,
                        HAS_PTR,
                        STEPS,
                        PHASE,
                        LAST,
                        FIRST_STEP,
                        HINTS,
                        G_HINT,
                        WIDTH,
                        PRO_TILE,
                        PTR_TILES,
                        TMA_TILES,
                        ROBUST,
                        SPLIT_IN,
                        SPLIT_OUT,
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
                schedule_ptr,
                s4_ptr,
                part_max_ptr,
                part_sum_ptr,
                arena_ptr,
                arena8_ptr,
                out_ptr,
                g0_ptr,
                descriptors,
                margin,
                eps,
                NUM_GROUPS,
                NUM_SLOTS,
                HAS_PTR,
                STEPS,
                PHASE,
                LAST,
                FIRST_STEP,
                HINTS,
                G_HINT,
                WIDTH,
                PRO_TILE,
                PTR_TILES,
                TMA_TILES,
                ROBUST,
                SPLIT_IN,
                SPLIT_OUT,
            )
