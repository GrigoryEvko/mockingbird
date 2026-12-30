"""Tile bodies of the fp16 Newton-Schulz kernels: prologue, update product, epilogues.

Each function does one output tile of one matrix. The level kernel of
``newton_schulz_fp16`` calls them. The pointers point at one matrix. X̂, Â, B̂ and the
output are contiguous row-major matrices. The kernels store the fp8 residual R̂ as
R̂ᵀ (cols, rows), because the fp8 tensor-core instructions read only K-major
operands.

The split storage (SPLIT, the robust scaling). A split step keeps X = X̂ + 2^-6·R̂: X̂
in fp16 and R̂ = fp8(2^6·(value − X̂)) of the fp32 value before its fp16 store. The
product of a split step is one chain from zero into one fp32 accumulator
(:func:`update_product_ptr`, :func:`update_product_tma`): the k32 chunks of B̂₈·R̂ on
the fp8 tensor cores in increasing k, then the k16 chunks of B̂·X̂ in increasing k,
with B̂₈ = fp8(2^-6·B̂). The fp8 part comes first, thus its short accumulator precision
is relative to the small correction, not to B̂·X̂. Without SPLIT (the default scaling,
and the steps of the robust scaling after its residual steps), X is X̂ and the chain
has only the k16 chunks of B̂·X̂. The last split step reads R̂ but writes no R̂′
(:func:`update_store`), unless it is the last step. The bits of a chain of wgmma
instructions depend only on the operands and on the order of the instructions, not
on the tile shape or on pointer or TMA loads. A tile of fewer than 64 rows compiles
to mma.sync, and the fp8 accumulator of mma.sync gives other bits. Thus each update
tile has 64 rows or more.

The rounding points. Each fp32 product by a power of two is exact. Each epilogue with
an add is one explicit FMA, fma(acc, α, fp32(β·Y)). The conversions to fp16 and to fp8
round to nearest (fp8 with saturation). The kernels disable FP fusion.

The residual steps. A robust plan with k residual steps keeps the split storage in
the steps 1 to k only (:func:`split_flags`). The prologue writes R̂ if k >= 1. Step s
reads R̂ if s <= k. It writes R̂′ if s < k, or if k is the number of steps (then the
output also adds R̂′). Thus k = 0 has no fp8 operation, and the full k gives the split
in each step.

Public names: :func:`prologue_tile`, :func:`syrk_store`, :func:`update_product_ptr`,
:func:`update_product_tma`, :func:`update_store`, :func:`split_flags`,
:func:`preset_residual_steps`, :func:`check_residual_steps`.
"""

from __future__ import annotations

from collections.abc import Sequence

import triton
import triton.language as tl

from mockingbird.kernels._ns16_schedule import FP8_DOWN_EXP, RESID_EXP
from mockingbird.schedules import CERT6_ROBUST

__all__ = [
    "PRESET_RESIDUAL_STEPS",
    "check_residual_steps",
    "preset_residual_steps",
    "prologue_tile",
    "split_flags",
    "syrk_store",
    "update_product_ptr",
    "update_product_tma",
    "update_store",
]

# The factors of the split storage: exact fp32 values.
RESID_UP = tl.constexpr(float(2**RESID_EXP))
RESID_DOWN = tl.constexpr(2.0**-RESID_EXP)
B8_DOWN = tl.constexpr(2.0**-FP8_DOWN_EXP)


#: The preset residual steps of CERT6_ROBUST: the fp8 split in the steps 1 to 3.
#: Noise of the fp16 store of X in step s grows by the slopes of the steps after s,
#: thus the split lowers the error in the first steps most. On 450 matrices (rank 1,
#: steep and flat spectra, workload shapes), 3 steps gave the largest error of the
#: split in each step (8.0e-3 against 7.8e-3) and the same tail lift, in 11 % less
#: time. On one steep spectrum (10^-6 over the short side) at 1024 × 4096, the CPU
#: form of the specification gives the error 2.5e-3 against 1.3e-3. The certificate
#: assumes the split in each step, thus this preset is a measurement, not a part of
#: the certificate.
PRESET_RESIDUAL_STEPS = 3


def preset_residual_steps(schedule: Sequence[Sequence[float]]) -> int:
    """Give the residual steps of a robust plan that gets None, for its schedule.

    CERT6_ROBUST gets ``PRESET_RESIDUAL_STEPS``, the schedule of that measurement.
    Each other schedule gets its steps: the split in each step, the configuration of
    the certificate. A steeper schedule lifts the noise of an fp16 store more: on the
    steep spectrum at 1024 × 4096 of the note of ``PRESET_RESIDUAL_STEPS``, CERT7 and
    CERT8 with 3 residual steps have 2.5 and 2.8 times the error of their split in
    each step. O(steps).
    """
    as_tuple = tuple(tuple(float(value) for value in step) for step in schedule)
    return PRESET_RESIDUAL_STEPS if as_tuple == CERT6_ROBUST else len(as_tuple)


def check_residual_steps(residual_steps: object, steps: int, preset: int) -> int:
    """Give the residual steps of a robust plan: None gives ``preset``.

    ``preset`` comes from :func:`preset_residual_steps`, or is ``steps`` for the
    split in each step.

    Raises:
        ValueError: If ``residual_steps`` is not None or an int from 0 to ``steps``
    """
    if residual_steps is None:
        return preset
    if (
        isinstance(residual_steps, bool)
        or not isinstance(residual_steps, int)
        or not 0 <= residual_steps <= steps
    ):
        raise ValueError(
            f"residual_steps must be an int from 0 to {steps} (the steps of the "
            f"schedule), got {residual_steps!r}. Give None for the preset of "
            f"{preset} steps, or {steps} for the split in each step"
        )
    return residual_steps


def split_flags(step: int, steps: int, residual_steps: int) -> tuple[bool, bool]:
    """Give (reads R̂, writes R̂′) of step ``step`` (from 0) of ``steps`` steps.

    The step reads R̂ if step < residual_steps. It writes R̂′ (or adds it to the
    output at the last step) if step + 1 < residual_steps, or if residual_steps is
    ``steps``. The prologue writes R̂ if residual_steps >= 1. O(1).
    """
    split_out = residual_steps == steps or step + 1 < residual_steps
    return step < residual_steps, split_out


@triton.jit
def prologue_tile(
    g_ptr,
    x_ptr,
    rt_ptr,
    factor1,
    factor2,
    tile_row,
    tile_col,
    rows,
    cols,
    stride_row,
    stride_col,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    SPLIT: tl.constexpr,
):
    """Store one tile of X̂ = fp16(G·2^k0), and with SPLIT of its residual R̂ᵀ.

    G·f1·f2 with 2^k0 = f1·f2 is two exact products. The tile reads G through
    (stride_row, stride_col), thus a transposed view costs nothing. X̂ is (rows, cols)
    and R̂ᵀ is (cols, rows), both contiguous. The R̂ tile goes through a transpose, thus
    its store is contiguous.
    """
    offs_row = tile_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    offs_col = tile_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = (offs_row[:, None] < rows) & (offs_col[None, :] < cols)
    g_tile = tl.load(
        g_ptr + offs_row[:, None] * stride_row + offs_col[None, :] * stride_col,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    value = g_tile * factor1 * factor2
    stored = value.to(tl.float16)
    tl.store(x_ptr + offs_row[:, None] * cols + offs_col[None, :], stored, mask=mask)
    if SPLIT:
        residual = ((value - stored.to(tl.float32)) * RESID_UP).to(
            rt_ptr.dtype.element_ty
        )
        tl.store(
            rt_ptr + offs_col[:, None] * rows + offs_row[None, :],
            tl.trans(residual),
            mask=tl.trans(mask),
        )


@triton.jit
def syrk_store(
    accumulator,
    a_ptr,
    c_ptr,
    b8_ptr,
    tile_row,
    tile_col,
    rows,
    alpha,
    beta,
    WITH_ADD: tl.constexpr,
    STORE_B8: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Store a tile of C = fp16(α·acc) or fp16(fma(acc, α, fp32(β·A))), and its mirror.

    A and C are (rows, rows) contiguous. A diagonal tile is symmetric bit for bit,
    thus it has no mirror store. STORE_B8: the tile and its mirror also go to
    B̂₈ = fp8(2^-6·fp32(C)) at ``b8_ptr``, an element-wise function of C, thus the
    mirror converts the transposed tile.
    """
    offs_row = tile_row * BLOCK + tl.arange(0, BLOCK)
    offs_col = tile_col * BLOCK + tl.arange(0, BLOCK)
    mask = (offs_row[:, None] < rows) & (offs_col[None, :] < rows)
    offsets = offs_row[:, None] * rows + offs_col[None, :]
    if WITH_ADD:
        a_add = tl.load(a_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        value = tl.fma(accumulator, alpha, a_add * beta)
    else:
        value = accumulator * alpha
    output = value.to(tl.float16)
    tl.store(c_ptr + offsets, output, mask=mask)
    if STORE_B8:
        b8_tile = (output.to(tl.float32) * B8_DOWN).to(b8_ptr.dtype.element_ty)
        tl.store(b8_ptr + offsets, b8_tile, mask=mask)
    if tile_row != tile_col:
        mirror_mask = (offs_col[:, None] < rows) & (offs_row[None, :] < rows)
        mirror_offsets = offs_col[:, None] * rows + offs_row[None, :]
        mirror = output.T
        tl.store(c_ptr + mirror_offsets, mirror, mask=mirror_mask)
        if STORE_B8:
            b8_mirror = (mirror.to(tl.float32) * B8_DOWN).to(b8_ptr.dtype.element_ty)
            tl.store(b8_ptr + mirror_offsets, b8_mirror, mask=mirror_mask)


@triton.jit
def update_product_ptr(
    b8_ptr,
    rt_ptr,
    b_ptr,
    x_ptr,
    tile_row,
    tile_col,
    rows,
    cols,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr,
):
    """Give B̂₈·R̂ + B̂·X̂ (SPLIT) or B̂·X̂ of one tile as one chain from zero.

    The loads are pointer loads. B̂₈ and B̂ are (rows, rows), X̂ is (rows, cols) and R̂ᵀ
    is (cols, rows), all row-major. Without SPLIT the kernel does not read B̂₈ and R̂ᵀ.
    A k step past ``rows`` loads zeros. O(BLOCK_M·BLOCK_N·rows).
    """
    offs_row = tile_row * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_col = tile_col * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if SPLIT:
        for k_block in tl.range(0, tl.cdiv(rows, BLOCK_K)):
            k_index = k_block * BLOCK_K + offs_k
            b8_tile = tl.load(
                b8_ptr + offs_row[:, None] * rows + k_index[None, :],
                mask=(offs_row[:, None] < rows) & (k_index[None, :] < rows),
                other=0.0,
            )
            r8_tile = tl.load(
                rt_ptr + offs_col[None, :] * rows + k_index[:, None],
                mask=(k_index[:, None] < rows) & (offs_col[None, :] < cols),
                other=0.0,
            )
            accumulator = tl.dot(b8_tile, r8_tile, accumulator)
    b_ptrs = b_ptr + offs_row[:, None] * rows + offs_k[None, :]
    x_ptrs = x_ptr + offs_k[:, None] * cols + offs_col[None, :]
    for k_block in tl.range(0, tl.cdiv(rows, BLOCK_K)):
        k_index = k_block * BLOCK_K + offs_k
        b_tile = tl.load(
            b_ptrs,
            mask=(offs_row[:, None] < rows) & (k_index[None, :] < rows),
            other=0.0,
        )
        x_tile = tl.load(
            x_ptrs,
            mask=(k_index[:, None] < rows) & (offs_col[None, :] < cols),
            other=0.0,
        )
        accumulator = tl.dot(b_tile, x_tile, accumulator)
        b_ptrs += BLOCK_K
        x_ptrs += BLOCK_K * cols
    return accumulator


@triton.jit
def update_product_tma(
    rt_desc,
    b_desc,
    x_desc,
    square_matrix,
    x_matrix,
    tile_row,
    tile_col,
    rows,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr,
    SPLIT: tl.constexpr,
):
    """Give B̂₈·R̂ + B̂·X̂ (SPLIT) or B̂·X̂ of one tile as one chain from zero.

    The loads are TMA loads. ``rt_desc`` has the block [1, BLOCK_N, BLOCK_K] on the
    R̂ᵀ stack, ``b_desc`` [1, BLOCK_M, BLOCK_K] on the B̂ stack and ``x_desc``
    [1, BLOCK_K, BLOCK_N] on the X̂ stack. The fp8 loop converts the B̂ box to B̂₈ in
    registers: the same values as the stored B̂₈ of the pointer class. Without SPLIT
    the kernel does not read ``rt_desc``. TMA fills the k columns past ``rows`` with
    zeros. O(BLOCK_M·BLOCK_N·rows).
    """
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if SPLIT:
        for k_block in tl.range(0, tl.cdiv(rows, BLOCK_K), num_stages=STAGES):
            k_start = k_block * BLOCK_K
            b_tile = b_desc.load([square_matrix, tile_row * BLOCK_M, k_start])
            r8_tile = rt_desc.load([x_matrix, tile_col * BLOCK_N, k_start])
            b8_tile = (b_tile.reshape(BLOCK_M, BLOCK_K).to(tl.float32) * B8_DOWN).to(
                r8_tile.dtype
            )
            accumulator = tl.dot(
                b8_tile, r8_tile.reshape(BLOCK_N, BLOCK_K).T, accumulator
            )
    for k_block in tl.range(0, tl.cdiv(rows, BLOCK_K), num_stages=STAGES):
        k_start = k_block * BLOCK_K
        b_tile = b_desc.load([square_matrix, tile_row * BLOCK_M, k_start])
        x_tile = x_desc.load([x_matrix, k_start, tile_col * BLOCK_N])
        accumulator = tl.dot(
            b_tile.reshape(BLOCK_M, BLOCK_K),
            x_tile.reshape(BLOCK_K, BLOCK_N),
            accumulator,
        )
    return accumulator


@triton.jit
def update_store(
    accumulator,
    x_ptr,
    rt_ptr,
    x_next_ptr,
    rt_next_ptr,
    out_ptr,
    tile_row,
    tile_col,
    rows,
    cols,
    alpha,
    beta,
    out_factor1,
    out_factor2,
    LAST: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_IN: tl.constexpr,
    SPLIT_OUT: tl.constexpr,
):
    """Store one tile of X′ = fma(acc, α3, fp32(β3·X)).

    SPLIT_IN: X = X̂ + 2^-6·R̂, else X = X̂ and the kernel does not read R̂ᵀ. SPLIT_OUT
    (only with SPLIT_IN): not LAST, R̂′ = fp8(2^6·(X′ − X̂′)) goes to the R̂ᵀ at
    ``rt_next_ptr``. LAST, the output is (X̂′ + 2^-6·R̂′)·f1·f2 with 2^-kx = f1·f2.
    Without SPLIT_OUT the kernel does not write R̂ᵀ, and the LAST output is
    fp32(X̂′)·f1·f2. Not LAST, X̂′ = fp16(X′) goes to ``x_next_ptr``. The output has
    the dtype of ``out_ptr``. X̂, X̂′ and the output are (rows, cols), the R̂ᵀ buffers
    (cols, rows), all contiguous.
    """
    offs_row = tile_row * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_col = tile_col * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_row[:, None] < rows) & (offs_col[None, :] < cols)
    offsets = offs_row[:, None] * cols + offs_col[None, :]
    mask_t = (offs_col[:, None] < cols) & (offs_row[None, :] < rows)
    offsets_t = offs_col[:, None] * rows + offs_row[None, :]
    x_value = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if SPLIT_IN:
        residual_t = tl.load(rt_ptr + offsets_t, mask=mask_t, other=0.0)
        x_value = x_value + tl.trans(residual_t).to(tl.float32) * RESID_DOWN
    value = tl.fma(accumulator, alpha, x_value * beta)
    stored = value.to(tl.float16)
    if SPLIT_OUT:
        residual = ((value - stored.to(tl.float32)) * RESID_UP).to(
            rt_ptr.dtype.element_ty
        )
    if LAST:
        # No add without a residual: -0 + 0 is +0, and the output keeps the sign.
        exact = stored.to(tl.float32)
        if SPLIT_OUT:
            exact = exact + residual.to(tl.float32) * RESID_DOWN
        output = exact * out_factor1 * out_factor2
        tl.store(out_ptr + offsets, output.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(x_next_ptr + offsets, stored, mask=mask)
        if SPLIT_OUT:
            tl.store(rt_next_ptr + offsets_t, tl.trans(residual), mask=mask_t)
