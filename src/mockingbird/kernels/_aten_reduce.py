"""The order of the ATen fp32 reductions of NorMuon: the launch model and the trees.

The ATen reduction kernel (``reduce_kernel`` in ``Reduce.cuh`` of torch 2.14 and 2.15)
sets the order of its fp32 sums from its launch configuration. ``setReduceConfig``
calculates that configuration from the shape, the vector width, the SM count and the
maximum threads for each SM of the device. The host functions of this module copy it
for the three reductions of NorMuon (:func:`mockingbird.functional.normuon_`):

- :func:`strided_mean_order`: the ``mean`` of a new (reduced, kept) fp32 tensor along
  the reduced dimension, when the kept dimension has the stride 1. This is the mean of
  squares of an item that is not square.
- :func:`row_order`: the ``mean`` of each row of a new contiguous (rows, length) fp32
  tensor. This is the mean of squares of a square item, which reduces each row.
- :func:`sum_order`: the ``sum`` of ``length`` contiguous fp32 values. These are the
  two sums over the NorMuon state of one item.

Inside a CTA, ATen adds the values of its threads with halving trees: the values x and
x + n / 2 add at each level, from n = the thread count down to n = 2. The device
functions give these trees:

- :func:`tree_vector`: over a vector (``block_x_reduce`` of one thread row).
- :func:`tree_rows`: over the rows of an (n, width) tile, with ``width`` independent
  outputs (``block_y_reduce``).
- :func:`tree_cols`: over the columns of an (height, n) tile, with ``height``
  independent outputs (``block_x_reduce`` of each thread row).

Each level adds two values, thus ``tl.sum`` over an axis of size 2 has one order. A
plain Triton add keeps subnormal values, as ATen does.

Public names: :class:`StridedMeanOrder`, :class:`RowOrder`, :func:`strided_mean_order`,
:func:`row_order`, :func:`sum_order`, :func:`tree_vector`, :func:`tree_rows`,
:func:`tree_cols`.
"""

from __future__ import annotations

from typing import NamedTuple

import triton
import triton.language as tl

__all__ = [
    "MAX_ROW_LANES",
    "RowOrder",
    "StridedMeanOrder",
    "row_order",
    "strided_mean_order",
    "sum_order",
    "tree_cols",
    "tree_rows",
    "tree_vector",
]

# ATen constants (Reduce.cuh): mnt_wrapper<float>::MAX_NUM_THREADS, the warp, the
# limits of setReduceConfig, and the vector width of the input (vt0 = 4).
_MAX_NUM_THREADS = 512
_WARP = 32
_MIN_VALUES_PER_THREAD = 16
_MAX_VALUES_PER_THREAD = 256
_VECTOR = 4
# The NorMuon row reduction copies at most one warp of lanes for each row.
MAX_ROW_LANES = 32


class StridedMeanOrder(NamedTuple):
    """The ATen order of a mean along a strided dimension, for each kept index.

    Thread y of CTA c adds the reduced indices y + c·block_height + i·stride +
    4·stride·k into its accumulator i (k increasing). Then each thread adds
    ((a0 + a1) + a2) + a3, a halving tree over the block_height threads follows,
    and with ctas > 1 the last CTA adds the CTA results.

    Attributes:
        block_height: The threads that divide the reduced indices of one output, a
            power of two of at most 128 (1 if the threads do not divide them)
        stride: The step of one accumulator in reduced indices (block_height·ctas)
        ctas: The CTAs of one output (1 if the CTAs do not divide the indices)
    """

    block_height: int
    stride: int
    ctas: int


class RowOrder(NamedTuple):
    """The ATen order of a reduction of each contiguous row.

    Attributes:
        lanes: The threads (block_width) that divide one row
        vectorized: True if ATen loads 4-value vectors (a row of 128 values or more)
    """

    lanes: int
    vectorized: bool


def _last_pow2(value: int) -> int:
    """Give the largest power of two that is not more than ``value`` (c10 last_pow2)."""
    return 1 << (value.bit_length() - 1)


def _div_up(numerator: int, denominator: int) -> int:
    """Give ceil(numerator / denominator) for numerator >= 0 and denominator > 0."""
    return -(-numerator // denominator)


def strided_mean_order(
    reduced: int, kept: int, num_sms: int, max_threads_per_sm: int
) -> StridedMeanOrder:
    """Give the ATen order of an fp32 mean that does not reduce the fastest dimension.

    This is ``setReduceConfig`` for a new (reduced, kept) tensor with the kept
    dimension at the stride 1, and a start on a 16-byte boundary (the output of
    ``square``). ATen loads 4, 2 or 1 kept values together ("vectorize along output").
    O(1).

    Args:
        reduced: The values of one output
        kept: The outputs, at the stride 1
        num_sms: ``multi_processor_count`` of the device
        max_threads_per_sm: ``max_threads_per_multi_processor`` of the device

    Returns:
        The order of each output
    """
    vector = 4 if kept % 4 == 0 else (2 if kept % 2 == 0 else 1)
    dim0, dim1 = kept // vector, reduced
    max_threads = _MAX_NUM_THREADS // vector
    dim0_pow2 = _last_pow2(dim0) if dim0 < max_threads else max_threads
    dim1_pow2 = _last_pow2(dim1) if dim1 < max_threads else max_threads
    block_width = min(dim0_pow2, _WARP)
    block_height = min(dim1_pow2, max_threads // block_width)
    block_width = min(dim0_pow2, max_threads // block_height)
    step_input, step_output = 1, block_width
    split = reduced >= min(
        block_height * _MIN_VALUES_PER_THREAD, _MAX_VALUES_PER_THREAD
    )
    if split:
        step_input = block_height
    else:
        step_output *= block_height
    grid = _div_up(kept // vector, step_output)
    target = num_sms * (max_threads_per_sm // (block_width * block_height))
    per_thread = _div_up(reduced, step_input)
    ctas = 1
    if split and per_thread >= _MAX_VALUES_PER_THREAD and grid <= target:
        by_grid = _div_up(target, grid)
        by_min = _div_up(per_thread, _MIN_VALUES_PER_THREAD)
        by_max = _div_up(per_thread, _MAX_VALUES_PER_THREAD)
        # std::clamp(by_grid, by_max, by_min), with by_max <= by_min
        ctas = min(max(by_grid, by_max), by_min)
        if ctas > 1:
            step_input = block_height * ctas
    return StridedMeanOrder(block_height if split else 1, step_input, ctas)


def row_order(length: int, rows: int) -> RowOrder:
    """Give the ATen order of an fp32 reduction of each row of a contiguous tensor.

    This is ``setReduceConfig`` for ``rows`` rows of ``length`` values, reduced along
    the fastest dimension. The lanes divide the values of one row, and each thread row
    takes its own output. The order of one row:

    - length >= 128 (``input_vectorized_thread_reduce_impl``): if the row starts s
      values after a 16-byte boundary (s > 0), lane x in [s, 4) first adds the value
      x - s into accumulator 0. Then lane x adds the aligned 4-value vectors x,
      x + lanes, ... (value i of a vector into accumulator i), and lane t adds value t
      of the tail of (length - h) mod 4 values into accumulator 0, with h = (4 - s)
      mod 4.
    - length < 128 (``thread_reduce_impl``): lane x adds the values x + i·lanes +
      4·lanes·k into accumulator i, k increasing.

    Then each lane adds ((a0 + a1) + a2) + a3, and a halving tree over the lanes
    gives the sum. O(1).

    Args:
        length: The values of one row
        rows: The rows (the outputs)

    Returns:
        The order of each row

    Raises:
        ValueError: If a size is less than 1, if ATen divides a row across the warps
            of a block or across CTAs (for example a row of more than 8160 values with
            16 rows or more), or if the lanes are more than one warp with more than
            one output. The kernels do not copy these orders
    """
    if length < 1 or rows < 1:
        raise ValueError(
            f"a reduction of {rows} rows of {length} values: each size must be 1 or "
            "more. Remove the empty group."
        )
    vectorized = length >= 128
    dim0 = length // _VECTOR if vectorized else length
    dim0_pow2 = _last_pow2(dim0) if dim0 < _MAX_NUM_THREADS else _MAX_NUM_THREADS
    dim1_pow2 = _last_pow2(rows) if rows < _MAX_NUM_THREADS else _MAX_NUM_THREADS
    lanes = min(dim0_pow2, _WARP)
    thread_rows = min(dim1_pow2, _MAX_NUM_THREADS // lanes)
    lanes = min(dim0_pow2, _MAX_NUM_THREADS // thread_rows)
    # values_per_thread() divides the element count, not the vector count.
    values = _div_up(length, lanes)
    if values >= min(thread_rows * _MIN_VALUES_PER_THREAD, _MAX_VALUES_PER_THREAD):
        # With one thread row the division across warp rows changes nothing.
        if thread_rows > 1:
            raise ValueError(
                f"ATen divides each of {rows} rows of {length} values across the warps "
                "of a block. The kernels do not copy this order: keep the torch path "
                "for this group."
            )
        if values >= _MAX_VALUES_PER_THREAD:
            raise ValueError(
                f"ATen divides a reduction of {length} values across CTAs. The kernels "
                "do not copy this order: keep the torch path for this group."
            )
    if rows > 1 and lanes > MAX_ROW_LANES:
        raise ValueError(
            f"ATen gives {lanes} lanes to each of {rows} rows of {length} values. The "
            "kernels copy at most one warp of lanes for each row: keep the torch path "
            "for this group."
        )
    return RowOrder(lanes, vectorized)


def sum_order(length: int) -> RowOrder:
    """Give the ATen order of an fp32 sum of ``length`` contiguous values.

    This is :func:`row_order` with one output. The lanes are the threads of the one
    block (at most 512). Below 128 values, ATen does not load vectors: thread x adds
    the values x and x + lanes into its accumulators 0 and 1. O(1).

    Raises:
        ValueError: As :func:`row_order`
    """
    return row_order(length, 1)


# ── device: the halving trees of one CTA ────────────────────────────────────


@triton.jit
def _halve_vector(values, LENGTH: tl.constexpr):
    """Add the values x and x + LENGTH / 2 of a vector."""
    return tl.sum(tl.reshape(values, (2, LENGTH // 2)), axis=0)


@triton.jit
def _halve_cols(values, HEIGHT: tl.constexpr, WIDTH: tl.constexpr):
    """Add the columns x and x + WIDTH / 2 of a (HEIGHT, WIDTH) tile."""
    return tl.sum(tl.reshape(values, (HEIGHT, 2, WIDTH // 2)), axis=1)


@triton.jit
def _halve_rows(values, HEIGHT: tl.constexpr, WIDTH: tl.constexpr):
    """Add the rows y and y + HEIGHT / 2 of a (HEIGHT, WIDTH) tile."""
    return tl.sum(tl.reshape(values, (2, HEIGHT // 2, WIDTH)), axis=0)


@triton.jit
def tree_vector(values, LENGTH: tl.constexpr):
    """Give the halving tree over a vector of LENGTH values, at most 512.

    The result is a (1,) tensor, not a scalar.
    """
    if LENGTH >= 512:
        values = _halve_vector(values, 512)
    if LENGTH >= 256:
        values = _halve_vector(values, 256)
    if LENGTH >= 128:
        values = _halve_vector(values, 128)
    if LENGTH >= 64:
        values = _halve_vector(values, 64)
    if LENGTH >= 32:
        values = _halve_vector(values, 32)
    if LENGTH >= 16:
        values = _halve_vector(values, 16)
    if LENGTH >= 8:
        values = _halve_vector(values, 8)
    if LENGTH >= 4:
        values = _halve_vector(values, 4)
    if LENGTH >= 2:
        values = _halve_vector(values, 2)
    return tl.reshape(values, (1,))


@triton.jit
def tree_rows(values, HEIGHT: tl.constexpr, WIDTH: tl.constexpr):
    """Give the halving tree over the HEIGHT rows of a (HEIGHT, WIDTH) tile.

    HEIGHT is a power of two of at most 128. The result has the shape (WIDTH,).
    """
    if HEIGHT >= 128:
        values = _halve_rows(values, 128, WIDTH)
    if HEIGHT >= 64:
        values = _halve_rows(values, 64, WIDTH)
    if HEIGHT >= 32:
        values = _halve_rows(values, 32, WIDTH)
    if HEIGHT >= 16:
        values = _halve_rows(values, 16, WIDTH)
    if HEIGHT >= 8:
        values = _halve_rows(values, 8, WIDTH)
    if HEIGHT >= 4:
        values = _halve_rows(values, 4, WIDTH)
    if HEIGHT >= 2:
        values = _halve_rows(values, 2, WIDTH)
    return tl.reshape(values, (WIDTH,))


@triton.jit
def tree_cols(values, HEIGHT: tl.constexpr, LANES: tl.constexpr):
    """Give the halving tree over the LANES columns of a (HEIGHT, LANES) tile.

    LANES is a power of two of at most 512. The result has the shape (HEIGHT,): the
    sum of each row in the order of the ATen lanes.
    """
    if LANES >= 512:
        values = _halve_cols(values, HEIGHT, 512)
    if LANES >= 256:
        values = _halve_cols(values, HEIGHT, 256)
    if LANES >= 128:
        values = _halve_cols(values, HEIGHT, 128)
    if LANES >= 64:
        values = _halve_cols(values, HEIGHT, 64)
    if LANES >= 32:
        values = _halve_cols(values, HEIGHT, 32)
    if LANES >= 16:
        values = _halve_cols(values, HEIGHT, 16)
    if LANES >= 8:
        values = _halve_cols(values, HEIGHT, 8)
    if LANES >= 4:
        values = _halve_cols(values, HEIGHT, 4)
    if LANES >= 2:
        values = _halve_cols(values, HEIGHT, 2)
    return tl.reshape(values, (HEIGHT,))
