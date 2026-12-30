"""The ATen order of the fp32 Frobenius norm: the launch model and the device functions.

The bf16 Newton-Schulz (NS) iteration normalizes G with
``torch.linalg.vector_norm(G, dim=(-2, -1), keepdim=True, dtype=torch.float32)``.
The ATen reduction kernel (``reduce_kernel`` with ``NormTwoOps``, ``Reduce.cuh``)
sets the order of the fp32 sum from its launch configuration. This module copies
that order. Thus a kernel that uses :func:`norm_tile` gives the bits of the ATen
call on the same device.

The order. ``setReduceConfig`` gives a block of 512 threads (block_width ×
block_height) and ``ctas`` CTAs for each matrix (:func:`aten_norm_config`):

1. Thread t = x + block_width·y of CTA c reads the 4-value vectors t + 512·c +
   k·step, for k = 0, 1, ..., with step = 512·ctas. Each lane of a vector has its
   own accumulator, and each value adds as fma(v, v, acc).
2. The thread adds its accumulators as ((a0 + a1) + a2) + a3.
3. The CTA adds the thread sums with a halving tree over x, then over y.
4. The last CTA of a matrix adds the CTA sums. Thread t adds the sums t, t + 512,
   ... in sequence, then one halving tree over the 512 values follows.
5. ``sqrt.rn.f32`` gives the norm.

The SM count. ``ctas`` depends on the SM count and on the maximum threads for each
SM of the device. Thus the bits of the norm depend on the device. The host code
reads the two values from the device properties, as ATen does. A green context
does not change them.

The tiles. A tile is the work of one ATen CTA: the pair (matrix, CTA). The last
tile of a matrix in time adds the partial sums, and an int32 counter for each
matrix selects it. Thus the tiles of one matrix can run in any program and in any
sequence, and the bits do not change. No float atomics occur.

The two passes. The first pass gives the norm and the maximum of |g| of each
matrix. The second pass gives the norm of g / amax, rounded to the dtype of G.
The bf16 NS uses this fallback norm if the sum of squares of a matrix
overflows. The two passes read the matrix in the same order.

The prerequisites. The stack (batch, rows, cols) is contiguous, and it starts on a
boundary of one 4-value vector. The dtype is fp32, bf16 or fp16. For a different
input, :func:`norm_geometry` gives None, and the caller uses the ATen call.

Each fp32 operation is a plain Triton operation: ``tl.fma``, ``+``, ``tl.div_rn``
and ``tl.sqrt_rn``. Each one rounds to nearest and keeps subnormal values. A kernel
that calls :func:`norm_tile` sets ``enable_fp_fusion=False``.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from mockingbird.kernels._aten_reduce import (
    _div_up,
    _last_pow2,
    tree_cols,
    tree_vector,
)

__all__ = [
    "THREADS",
    "NormGeometry",
    "UnsupportedNormShape",
    "aten_norm_config",
    "norm_geometry",
    "norm_tile",
]

# ATen constants (Reduce.cuh): mnt_wrapper<T>::MAX_NUM_THREADS of a real dtype, the
# warp, and the limits of setReduceConfig.
_MAX_NUM_THREADS = 512
_WARP = 32
_MIN_VALUES_PER_THREAD = 16
_MAX_VALUES_PER_THREAD = 256
_INT32_MAX = 2**31 - 1
# input_vec_size of gpu_reduce_kernel (vt0 = 4) for each dtype of the NS input.
_VECTOR = {torch.float32: 4, torch.bfloat16: 4, torch.float16: 4}

# The threads of one ATen CTA (block_width × block_height).
THREADS = tl.constexpr(_MAX_NUM_THREADS)
_VEC = tl.constexpr(4)


class UnsupportedNormShape(ValueError):
    """The ATen configuration of this shape is not one that the kernels copy."""


@dataclass(frozen=True)
class NormGeometry:
    """The ATen reduction configuration of one shape group.

    Attributes:
        block_width: The x dimension of the ATen block (block_width·block_height = 512)
        block_height: The y dimension of the ATen block
        ctas: The ATen CTAs for each matrix
        step: The vector stride of one thread (512·ctas)
        num_vectors: The 4-value vectors of one matrix
        max_steps: The loop steps of thread 0 of CTA 0, the maximum of all threads
        batch: The number of matrices
    """

    block_width: int
    block_height: int
    ctas: int
    step: int
    num_vectors: int
    max_steps: int
    batch: int

    @property
    def tiles(self) -> int:
        """Give the number of tiles (matrix, ATen CTA): batch·ctas."""
        return self.batch * self.ctas


def aten_norm_config(
    rows: int,
    cols: int,
    batch: int,
    dtype: torch.dtype,
    num_sms: int,
    max_threads_per_sm: int,
) -> NormGeometry:
    """Give the configuration of the ATen norm kernel for a contiguous stack.

    This is a copy of ``setReduceConfig`` (``Reduce.cuh`` of torch 2.14 and 2.15)
    for one case: the reduction is along the fastest dimension, TensorIterator
    merges rows and cols into one dimension, and ATen vectorizes the input. O(1).

    Args:
        rows: The rows of one matrix
        cols: The columns of one matrix
        batch: The number of matrices (1 for a 2-D input)
        dtype: torch.float32, torch.bfloat16 or torch.float16
        num_sms: ``multi_processor_count`` of the device
        max_threads_per_sm: ``max_threads_per_multi_processor`` of the device

    Returns:
        The geometry of the ATen launch

    Raises:
        UnsupportedNormShape: If ATen uses a different order for this shape: a
            different dtype, an empty stack, a matrix size that is not a multiple of
            4, a matrix of fewer than 128 values, a block of fewer than 512 threads,
            a different output for each warp row, or a stack that is too large for
            32-bit indexing
    """
    if dtype not in _VECTOR:
        raise UnsupportedNormShape(
            f"the kernels do not copy the norm order of dtype {dtype}"
        )
    vector = _VECTOR[dtype]
    values = rows * cols
    element_size = torch.finfo(dtype).bits // 8
    if batch < 1 or values < 1:
        raise UnsupportedNormShape(f"the stack ({batch}, {rows}, {cols}) is empty")
    if values % vector:
        raise UnsupportedNormShape(
            f"rows·cols = {values} is not a multiple of {vector}: ATen adds a tail"
        )
    # TensorIterator::can_use_32bit_indexing: 1 + the last byte offset fits int32.
    if 1 + (batch * values - 1) * element_size > _INT32_MAX:
        raise UnsupportedNormShape(
            f"the stack has {batch * values * element_size} bytes: ATen divides it"
        )
    if values < 128:
        raise UnsupportedNormShape(f"rows·cols = {values} < 128: no vector loads")
    dim0, dim1 = values // vector, batch
    dim0_pow2 = _last_pow2(dim0) if dim0 < _MAX_NUM_THREADS else _MAX_NUM_THREADS
    dim1_pow2 = _last_pow2(dim1) if dim1 < _MAX_NUM_THREADS else _MAX_NUM_THREADS
    block_width = min(dim0_pow2, _WARP)
    block_height = min(dim1_pow2, _MAX_NUM_THREADS // block_width)
    block_width = min(dim0_pow2, _MAX_NUM_THREADS // block_height)
    if block_width * block_height != _MAX_NUM_THREADS:
        raise UnsupportedNormShape(
            f"the ATen block has {block_width * block_height} threads, not 512"
        )
    # values_per_thread() divides the element count, not the vector count.
    step = block_width
    # Below this limit, ATen gives each warp row its own output (Reduce.cuh). With
    # one warp row the order does not change, thus only block_height > 1 differs.
    split_limit = min(block_height * _MIN_VALUES_PER_THREAD, _MAX_VALUES_PER_THREAD)
    if block_height > 1 and _div_up(values, step) < split_limit:
        raise UnsupportedNormShape("ATen gives each warp a different output")
    step *= block_height
    target_grid = num_sms * (max_threads_per_sm // _MAX_NUM_THREADS)
    ctas = 1
    per_thread = _div_up(values, step)
    if per_thread >= _MAX_VALUES_PER_THREAD and batch <= target_grid:
        ctas_by_grid = _div_up(target_grid, batch)
        ctas_by_min = _div_up(per_thread, _MIN_VALUES_PER_THREAD)
        ctas_by_max = _div_up(per_thread, _MAX_VALUES_PER_THREAD)
        ctas = max(min(ctas_by_grid, ctas_by_min), ctas_by_max)
        step *= ctas
    num_vectors = values // vector
    return NormGeometry(
        block_width=block_width,
        block_height=block_height,
        ctas=ctas,
        step=step,
        num_vectors=num_vectors,
        max_steps=_div_up(num_vectors, step),
        batch=batch,
    )


@functools.lru_cache(maxsize=512)
def _cached_geometry(
    rows: int, cols: int, batch: int, dtype: torch.dtype, device_index: int
) -> NormGeometry | None:
    """Give :func:`aten_norm_config` on a CUDA device, or None if it is not copied."""
    properties = torch.cuda.get_device_properties(device_index)
    try:
        return aten_norm_config(
            rows,
            cols,
            batch,
            dtype,
            properties.multi_processor_count,
            properties.max_threads_per_multi_processor,
        )
    except UnsupportedNormShape:
        return None


def norm_geometry(
    rows: int, cols: int, batch: int, dtype: torch.dtype, device: torch.device
) -> NormGeometry | None:
    """Give the ATen norm configuration of a shape group on ``device``, or None.

    The values come from the device properties, as ATen reads them. The result is
    in a cache with a maximum of 512 entries. O(1).

    Args:
        rows: The rows of one matrix
        cols: The columns of one matrix
        batch: The number of matrices
        dtype: The dtype of the stack
        device: A CUDA device

    Returns:
        The geometry, or None if ATen uses an order that the kernels do not copy
    """
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _cached_geometry(rows, cols, batch, dtype, index)


# ── Halving trees of one ATen CTA ───────────────────────────────────────────


@triton.jit
def _xy_tree(values, HEIGHT: tl.constexpr, WIDTH: tl.constexpr):
    """Give the sum of the 512 thread values v[x + WIDTH·y] in the order of one CTA.

    The halving tree over x comes first (``block_x_reduce``: shared memory, then
    warp shuffles, with an offset that decreases): :func:`tree_cols` of the (HEIGHT,
    WIDTH) block. The halving tree over y follows (``block_y_reduce``):
    :func:`tree_vector` of the HEIGHT row sums. The result is a (1,) tensor.
    """
    block = tl.reshape(values, (HEIGHT, WIDTH))
    return tree_vector(tree_cols(block, HEIGHT, WIDTH), HEIGHT)


@triton.jit
def _cta_tree(values, block_width):
    """Give :func:`_xy_tree` for a runtime block width of 32, 64, 128, 256 or 512."""
    if block_width == 32:
        total = _xy_tree(values, 16, 32)
    elif block_width == 64:
        total = _xy_tree(values, 8, 64)
    elif block_width == 128:
        total = _xy_tree(values, 4, 128)
    elif block_width == 256:
        total = _xy_tree(values, 2, 256)
    else:
        total = _xy_tree(values, 1, 512)
    return total


# ── One ATen CTA ────────────────────────────────────────────────────────────


@triton.jit
def _square_terms(values, divisor, SCALED: tl.constexpr):
    """Give the fp32 terms of the sum of squares: g, or g / divisor in G's dtype.

    The second form is ``G / amax`` of the fallback norm: one division rounded to
    fp32, then the rounding to the dtype of G (bf16 and fp16 only).
    """
    terms = values.to(tl.float32)
    if SCALED:
        terms = tl.div_rn(terms, tl.broadcast_to(divisor, terms.shape))
        if values.dtype != tl.float32:
            terms = terms.to(values.dtype).to(tl.float32)
    return terms


@triton.jit
def _thread_partials(
    src_ptr,
    cta,
    num_vectors,
    step,
    max_steps,
    divisor,
    SCALED: tl.constexpr,
    STAGES: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """Give the sum of each of the 512 threads of ATen CTA ``cta``, and the amax of g.

    ``src_ptr`` points to the first value of the matrix. Thread t reads the vectors
    t + 512·cta + k·step and keeps one accumulator for each lane
    (``fma(v, v, acc)``, as nvcc compiles ``acc + v * v``). The steps where all 512
    vectors are in the matrix load with no mask, in a software pipeline. The maximum
    is a maximum of the int32 bit patterns of |g|: for values that are not negative
    it is the float maximum, and a NaN pattern is larger than each other pattern.
    O(max_steps·2048) loads.
    """
    lanes = tl.arange(0, THREADS)[:, None] * _VEC + tl.arange(0, _VEC)[None, :]
    start = cta * (THREADS * _VEC)
    stride = step * _VEC
    total = num_vectors * _VEC
    sums = tl.zeros((THREADS, _VEC), dtype=tl.float32)
    maxima = tl.zeros((THREADS, _VEC), dtype=tl.int32)
    # Steps where all vectors of the step are in the matrix.
    full_steps = tl.maximum(num_vectors - cta * THREADS - THREADS + step, 0) // step
    full_steps = tl.minimum(full_steps, max_steps)
    # The caller makes sure that the matrix starts on a vector boundary. A pointer
    # from a table gives the compiler no alignment, thus the hint is explicit.
    ALIGN: tl.constexpr = _VEC * src_ptr.dtype.element_ty.primitive_bitwidth // 8
    for loop_step in tl.range(full_steps, num_stages=STAGES, loop_unroll_factor=UNROLL):
        offsets = start + loop_step * stride + lanes
        pointers = tl.max_contiguous(
            tl.multiple_of(src_ptr + offsets, [ALIGN, ALIGN]), [1, _VEC]
        )
        values = tl.load(pointers)
        terms = _square_terms(values, divisor, SCALED)
        sums = tl.fma(terms, terms, sums)
        if not SCALED:
            bits = tl.abs(values.to(tl.float32)).to(tl.int32, bitcast=True)
            maxima = tl.maximum(maxima, bits)
    for loop_step in range(full_steps, max_steps):
        offsets = start + loop_step * stride + lanes
        pointers = tl.max_contiguous(
            tl.multiple_of(src_ptr + offsets, [ALIGN, ALIGN]), [1, _VEC]
        )
        inside = offsets < total
        values = tl.load(pointers, mask=inside, other=0.0)
        # A masked lane adds fma(0, 0, acc) = acc, thus the bits stay.
        terms = tl.where(inside, _square_terms(values, divisor, SCALED), 0.0)
        sums = tl.fma(terms, terms, sums)
        if not SCALED:
            bits = tl.abs(values.to(tl.float32)).to(tl.int32, bitcast=True)
            maxima = tl.maximum(maxima, bits)
    # tl.split takes the last axis of size 2: (512, 2, 2) gives the even lanes
    # (a0, a2) and the odd lanes (a1, a3).
    even, odd = tl.split(tl.reshape(sums, (THREADS, 2, 2)))
    lane0, lane2 = tl.split(even)
    lane1, lane3 = tl.split(odd)
    thread_sums = lane0 + lane1 + lane2 + lane3
    return thread_sums, tl.max(tl.max(maxima, axis=1), axis=0)


@triton.jit
def norm_tile(
    src_ptr,
    matrix,
    cta,
    num_vectors,
    step,
    max_steps,
    ctas,
    block_width,
    part_ptr,
    part_max_ptr,
    count_ptr,
    norm_ptr,
    amax_ptr,
    divisor,
    SCALED: tl.constexpr,
    STAGES: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """Do ATen CTA ``cta`` of matrix ``matrix``, and the norm if this tile is the last.

    Call it one time for each (matrix, cta), in any program and in any sequence. The
    tile stores its partial sum (and its partial maximum) in slot matrix·ctas + cta,
    then adds 1 to the int32 counter of the matrix (acq_rel, GPU scope). The tile
    that sees ctas - 1 adds the partial sums in the ATen order, stores the norm, and
    sets the counter to zero. With ctas = 1 the tile stores the norm directly.

    Args:
        src_ptr: The first value of the stack. Matrix ``matrix`` starts at
            matrix·num_vectors·4, on a 4-value vector boundary
        matrix: The matrix index in the stack
        cta: The ATen CTA index, 0 <= cta < ctas
        num_vectors: The vectors of one matrix (:class:`NormGeometry`)
        step: The vector stride of one thread
        max_steps: The loop steps of thread 0 of CTA 0
        ctas: The ATen CTAs of one matrix
        block_width: The x dimension of the ATen block
        part_ptr: fp32 partial sums, batch·ctas values
        part_max_ptr: int32 partial maxima, batch·ctas values (first pass only)
        count_ptr: int32 counters, batch values, zero before the first tile
        norm_ptr: fp32 output, batch values: the norm of g, or of g / divisor
        amax_ptr: fp32 output, batch values: the maximum of |g| (first pass only)
        divisor: The fp32 divisor of the second pass (the clamped amax)
        SCALED: False for the first pass, True for the second pass
        STAGES: The stages of the software pipeline of the loads
        UNROLL: The loop steps in one iteration of the pipelined loop
    """
    matrix64 = matrix.to(tl.int64)
    thread_sums, thread_max = _thread_partials(
        src_ptr + matrix64 * num_vectors * _VEC,
        cta,
        num_vectors,
        step,
        max_steps,
        divisor,
        SCALED,
        STAGES,
        UNROLL,
    )
    cta_sum = _cta_tree(thread_sums, block_width)
    one = tl.arange(0, 1)
    if ctas == 1:
        # ATen stores the CTA sum directly: 0 + s and a tree over zeros give s.
        tl.store(norm_ptr + matrix64 + one, tl.sqrt_rn(cta_sum))
        if not SCALED:
            tl.store(amax_ptr + matrix64, thread_max.to(tl.float32, bitcast=True))
    else:
        slot = matrix64 * ctas + cta
        tl.store(part_ptr + slot + one, cta_sum)
        if not SCALED:
            tl.store(part_max_ptr + slot, thread_max)
        tl.debug_barrier()
        done = tl.atomic_add(count_ptr + matrix64, 1, sem="acq_rel", scope="gpu")
        if done == ctas - 1:
            tl.debug_barrier()
            thread = tl.arange(0, THREADS)
            totals = tl.zeros((THREADS,), dtype=tl.float32)
            maxima = tl.zeros((THREADS,), dtype=tl.int32)
            for chunk in range(0, tl.cdiv(ctas, THREADS)):
                index = chunk * THREADS + thread
                inside = index < ctas
                partial = tl.load(
                    part_ptr + matrix64 * ctas + index,
                    mask=inside,
                    other=0.0,
                    cache_modifier=".cg",
                )
                totals = totals + partial
                if not SCALED:
                    partial_max = tl.load(
                        part_max_ptr + matrix64 * ctas + index,
                        mask=inside,
                        other=0,
                        cache_modifier=".cg",
                    )
                    maxima = tl.maximum(maxima, partial_max)
            tl.store(norm_ptr + matrix64 + one, tl.sqrt_rn(_xy_tree(totals, 1, 512)))
            if not SCALED:
                amax = tl.max(maxima, axis=0).to(tl.float32, bitcast=True)
                tl.store(amax_ptr + matrix64, amax)
            tl.atomic_xchg(count_ptr + matrix64, 0, sem="relaxed", scope="gpu")
