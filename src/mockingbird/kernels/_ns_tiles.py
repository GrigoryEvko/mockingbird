"""Tile bodies of the bf16 Newton-Schulz kernels: prologue, GEMM loops and epilogues.

Each function does one output tile of one matrix. The level kernel of
``newton_schulz`` calls them. The pointers point at one matrix, and each operand
in the arena is a contiguous row-major bf16 matrix.

The bits of a GEMM tile. Each output element is a sum over k in chunks of 16 (one
tensor-core instruction each), from the first chunk to the last, into one fp32
accumulator that starts at zero. The tile shape, BLOCK_K, the warps, the pipeline
stages, pointer or TMA loads and the grid change the program of an element, not
the sum.
The k loops of :func:`syrk_tile_ptr` and :func:`syrk_tile_tma` give X Xᵀ and the
A A of the polynomial with this sum, thus the two give the same bits for each tile
shape. A masked load (pointer) and the zero fill of TMA give the same zero products
past the end of k.

The rounding points. Each fp32 operation that the bf16 iteration rounds (in ATen,
in cuBLAS or in a GEMM epilogue) is a plain Triton operation (``*``, ``+``,
``tl.fma``, ``tl.div_rn``).
These keep subnormal values. A kernel that calls these tiles sets
``enable_fp_fusion=False``, thus the compiler does not contract a product and an
add into a different FMA.

Public names: :func:`tri_index`, :func:`prologue_tile`, :func:`syrk_tile_ptr`,
:func:`syrk_tile_tma`, :func:`syrk_epilogue`, :func:`update_tile_ptr`,
:func:`update_tile_tma`, :func:`update_epilogue`.
"""

from __future__ import annotations

import triton
import triton.language as tl

from mockingbird.kernels._launch import round_to

__all__ = [
    "prologue_tile",
    "syrk_epilogue",
    "syrk_tile_ptr",
    "syrk_tile_tma",
    "tri_index",
    "update_epilogue",
    "update_tile_ptr",
    "update_tile_tma",
]


@triton.jit
def tri_index(tile):
    """Give (row, col), row >= col, of tile ``tile`` of the row-major lower triangle."""
    row = ((tl.sqrt(8.0 * tile.to(tl.float32) + 1.0) - 1.0) * 0.5).to(tl.int32)
    # The fp32 square root can be wrong by one in each direction.
    row = tl.where((row + 1) * (row + 2) // 2 <= tile, row + 1, row)
    row = tl.where(row * (row + 1) // 2 > tile, row - 1, row)
    return row, tile - row * (row + 1) // 2


# ── Prologue ────────────────────────────────────────────────────────────────


@triton.jit
def prologue_tile(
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
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Store one tile of X = bf16(normalized G) with the torch operations of the scale.

    The operations are those of the Frobenius normalization of the bf16 iteration.
    The tile reads G through (stride_row, stride_col), thus a transposed view costs
    nothing. X is (rows, cols) contiguous. The scalars come from the norm levels:

    - If norm·margin + eps is finite: X = bf16(G · s), with s = 1 / (norm·margin +
      eps). For a bf16 G, s rounds to bf16 first. For an fp16 G, s stays fp32.
    - If not: the fallback for a sum of squares that overflows fp32. S = G / a in
      the dtype of G, with a = max(amax, tiny). f = 1 / (scaled_norm·margin +
      (1 / a)·eps), rounded to bf16 for a bf16 G. X = bf16(S · f), with the product
      in the dtype of G (fp32 for an fp16 G).

    In torch, ``1.0 / t`` and ``1e-7 / t`` are ``t.reciprocal()`` times the scalar,
    thus the reciprocal rounds first. A NaN amax stays NaN (``clamp_min``). Returns
    the bf16 tile and its mask.
    """
    G_DTYPE: tl.constexpr = g_ptr.dtype.element_ty
    # The dtype of the product G · s: fp32 for an fp16 G (type promotion).
    PRODUCT: tl.constexpr = tl.float32 if G_DTYPE == tl.float16 else G_DTYPE
    offs_row = tile_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    offs_col = tile_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = (offs_row[:, None] < rows) & (offs_col[None, :] < cols)
    g_tile = tl.load(
        g_ptr + offs_row[:, None] * stride_row + offs_col[None, :] * stride_col,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    denominator = norm * margin + eps
    if denominator < float("inf"):
        scale = round_to(tl.div_rn(1.0, denominator), PRODUCT)
        normalized = g_tile * scale
    else:
        divisor = tl.where(amax != amax, amax, tl.maximum(amax, tiny))
        floor = tl.div_rn(1.0, divisor) * eps
        fallback = tl.div_rn(1.0, scaled_norm * margin + floor)
        fallback = round_to(fallback, PRODUCT)
        scaled = round_to(
            tl.div_rn(g_tile, tl.broadcast_to(divisor, g_tile.shape)), G_DTYPE
        )
        normalized = scaled * fallback
    # The product rounds to its dtype, then to bf16. For a bf16 product the second
    # rounding changes nothing, thus one cast gives both.
    x_tile = normalized.to(tl.bfloat16)
    tl.store(x_ptr + offs_row[:, None] * cols + offs_col[None, :], x_tile, mask=mask)
    return x_tile, mask


# ── X Xᵀ and the polynomial ─────────────────────────────────────────────────


@triton.jit
def syrk_tile_ptr(
    a_ptr,
    tile_row,
    tile_col,
    rows,
    inner,
    BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Give A Aᵀ of tile (tile_row, tile_col) as an fp32 accumulator, with pointers.

    A is (rows, inner) contiguous. The k loop adds the chunks of BLOCK_K from the
    first to the last. The rows of the tile wrap modulo ``rows``, thus only the k
    axis has a mask. O(BLOCK²·inner).
    """
    offs_row = (tile_row * BLOCK + tl.arange(0, BLOCK)) % rows
    offs_col = (tile_col * BLOCK + tl.arange(0, BLOCK)) % rows
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_row[:, None] * inner + offs_k[None, :])
    at_ptrs = a_ptr + (offs_k[:, None] + offs_col[None, :] * inner)
    accumulator = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k_block in tl.range(0, tl.cdiv(inner, BLOCK_K)):
        remaining = inner - k_block * BLOCK_K
        a_tile = tl.load(a_ptrs, mask=offs_k[None, :] < remaining, other=0.0)
        at_tile = tl.load(at_ptrs, mask=offs_k[:, None] < remaining, other=0.0)
        accumulator = tl.dot(a_tile, at_tile, accumulator)
        a_ptrs += BLOCK_K
        at_ptrs += BLOCK_K
    return accumulator


@triton.jit
def syrk_tile_tma(
    a_desc,
    matrix,
    tile_row,
    tile_col,
    inner,
    BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Give A Aᵀ of tile (tile_row, tile_col) of matrix ``matrix``, with TMA loads.

    ``a_desc`` has the block [1, BLOCK, BLOCK_K] over a (matrices, rows, inner)
    stack, thus a block never crosses into the next matrix. The products and their
    k order are those of :func:`syrk_tile_ptr`. O(BLOCK²·inner).
    """
    accumulator = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k_block in tl.range(0, tl.cdiv(inner, BLOCK_K)):
        k_start = k_block * BLOCK_K
        a_tile = a_desc.load([matrix, tile_row * BLOCK, k_start]).reshape(
            BLOCK, BLOCK_K
        )
        at_tile = a_desc.load([matrix, tile_col * BLOCK, k_start]).reshape(
            BLOCK, BLOCK_K
        )
        accumulator = tl.dot(a_tile, at_tile.T, accumulator)
    return accumulator


@triton.jit
def syrk_epilogue(
    accumulator,
    a_ptr,
    c_ptr,
    tile_row,
    tile_col,
    rows,
    alpha,
    beta,
    WITH_ADD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Store a tile of C = A Aᵀ or of C = alpha·A Aᵀ + beta·A, and its mirror tile.

    The epilogue is C = fma(alpha, acc, rn(beta·a)): one rounding of beta·a, then
    one FMA. The explicit ``tl.fma`` with FP fusion off fixes that form, also where
    the code around the tile can merge the other product. A and C are (rows, rows)
    contiguous. A diagonal tile is symmetric bit for bit, thus a mirror store is not
    necessary.
    """
    offs_row = tile_row * BLOCK + tl.arange(0, BLOCK)
    offs_col = tile_col * BLOCK + tl.arange(0, BLOCK)
    mask = (offs_row[:, None] < rows) & (offs_col[None, :] < rows)
    if WITH_ADD:
        a_add = tl.load(
            a_ptr + offs_row[:, None] * rows + offs_col[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        alpha_tile = tl.broadcast_to(alpha.to(tl.float32), accumulator.shape)
        beta_tile = tl.broadcast_to(beta.to(tl.float32), accumulator.shape)
        accumulator = tl.fma(alpha_tile, accumulator, beta_tile * a_add)
    output = accumulator.to(tl.bfloat16)
    tl.store(c_ptr + offs_row[:, None] * rows + offs_col[None, :], output, mask=mask)
    if tile_row != tile_col:
        mirror_mask = (offs_col[:, None] < rows) & (offs_row[None, :] < rows)
        tl.store(
            c_ptr + offs_col[:, None] * rows + offs_row[None, :],
            output.T,
            mask=mirror_mask,
        )


# ── a·X + B·X ───────────────────────────────────────────────────────────────


@triton.jit
def update_tile_ptr(
    b_ptr,
    x_ptr,
    tile_row,
    tile_col,
    rows,
    cols,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Give B·X of one (BLOCK_M, BLOCK_N) tile as an fp32 accumulator, with pointers.

    B is (rows, rows) and X is (rows, cols), both contiguous. O(BLOCK_M·BLOCK_N·rows).
    """
    offs_row = tile_row * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_col = tile_col * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    b_ptrs = b_ptr + offs_row[:, None] * rows + offs_k[None, :]
    x_ptrs = x_ptr + offs_k[:, None] * cols + offs_col[None, :]
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_block in tl.range(0, tl.cdiv(rows, BLOCK_K)):
        k_index = k_block * BLOCK_K + offs_k
        b_mask = (offs_row[:, None] < rows) & (k_index[None, :] < rows)
        x_mask = (k_index[:, None] < rows) & (offs_col[None, :] < cols)
        b_tile = tl.load(b_ptrs, mask=b_mask, other=0.0)
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
        accumulator = tl.dot(b_tile, x_tile, accumulator)
        b_ptrs += BLOCK_K
        x_ptrs += BLOCK_K * cols
    return accumulator


@triton.jit
def update_tile_tma(
    b_desc,
    x_desc,
    b_matrix,
    x_matrix,
    tile_row,
    tile_col,
    rows,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Give B·X of one tile as an fp32 accumulator, with TMA loads of B and X.

    ``b_desc`` has the block [1, BLOCK_M, BLOCK_K] and ``x_desc`` the block
    [1, BLOCK_K, BLOCK_N]. STAGES is the pipeline depth of the k loop.
    O(BLOCK_M·BLOCK_N·rows).
    """
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_block in tl.range(0, tl.cdiv(rows, BLOCK_K), num_stages=STAGES):
        k_start = k_block * BLOCK_K
        b_tile = b_desc.load([b_matrix, tile_row * BLOCK_M, k_start])
        x_tile = x_desc.load([x_matrix, k_start, tile_col * BLOCK_N])
        accumulator = tl.dot(
            b_tile.reshape(BLOCK_M, BLOCK_K),
            x_tile.reshape(BLOCK_K, BLOCK_N),
            accumulator,
        )
    return accumulator


@triton.jit
def update_epilogue(
    accumulator,
    x_ptr,
    out_ptr,
    tile_row,
    tile_col,
    rows,
    cols,
    coef_a,
    split,
    fma,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Store one tile of a·X + B·X: bf16, then the dtype of ``out_ptr``.

    ``split`` keeps the two roundings of ``bmm`` then ``add_``: B·X rounds to bf16,
    then the add rounds again. Without it, one rounding (``baddbmm``). ``fma``
    selects fma(a, x, acc), one rounding of the add, else acc + rn(a·x). The probe
    of the plan selects the form from the bits of cuBLAS. The two flags are
    compile-time values or runtime booleans. X and the output are (rows, cols)
    contiguous. Returns the bf16 tile and its mask.
    """
    offs_row = tile_row * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_col = tile_col * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_row[:, None] < rows) & (offs_col[None, :] < cols)
    offsets = offs_row[:, None] * cols + offs_col[None, :]
    x_add = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if split:
        accumulator = accumulator.to(tl.bfloat16).to(tl.float32)
    a_tile = tl.broadcast_to(coef_a.to(tl.float32), accumulator.shape)
    if fma:
        value = tl.fma(a_tile, x_add, accumulator)
    else:
        value = accumulator + a_tile * x_add
    output = value.to(tl.bfloat16)
    tl.store(out_ptr + offsets, output.to(out_ptr.dtype.element_ty), mask=mask)
    return output, mask
