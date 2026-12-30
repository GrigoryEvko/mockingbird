"""The checks and the helpers that the tests of ``mockingbird.kernels`` share.

- :func:`assert_same_bits` and :func:`assert_same_layout_bits` compare a result with
  its expected value bit for bit. A NaN equals each other NaN, thus the NaN payloads
  can be different.
- :func:`cuts` gives random cuts of a range, for the synthetic routing tables.
- :func:`record_grids` records the grid of each Triton launch in a block.
- :func:`probe_kernel` and :func:`mark_kernel` are the kernels of the free-SM
  tests: a probe CTA that can start only on an SM with no other CTA, and a mark of
  the device timer.

The two kernels need Triton, thus a test file imports this module after
``pytest.importorskip("triton")``.
"""

from __future__ import annotations

import contextlib
import random
from collections.abc import Iterator

import torch
import triton
import triton.language as tl
from triton.language.extra import cuda as tl_cuda
from triton.runtime.jit import JITFunction

__all__ = [
    "FLOATS",
    "INT_VIEWS",
    "NCCL_REGISTERS",
    "PROBE_CTAS",
    "PROBE_VALUES",
    "PROBE_WARPS",
    "SENTINEL",
    "assert_same_bits",
    "assert_same_layout_bits",
    "cuts",
    "int_view",
    "mark_kernel",
    "probe_kernel",
    "record_grids",
]

# The floating-point dtypes of the stage plans.
FLOATS = (torch.float32, torch.bfloat16, torch.float16)
# The integer dtype of each element size, for the bit views.
INT_VIEWS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
# The value of the buffer elements that no piece writes.
SENTINEL = -12345.0

# The probe CTA: 1024 threads and 64 registers for each thread, thus all the registers
# and all the threads that a CTA can have. 256 live values for each thread are more
# than these 64 registers, on Triton 3.8 and 3.9. One NCCL SendRecv CTA has 640
# threads of 96 registers (NCCL_REGISTERS).
PROBE_CTAS = 16
PROBE_WARPS = 32
PROBE_VALUES = 32 * PROBE_WARPS * 256
NCCL_REGISTERS = 640 * 96


# ── bits ────────────────────────────────────────────────────────────────────


def int_view(tensor: torch.Tensor) -> torch.Tensor:
    """Give the bits of a float tensor as an integer tensor of the same shape."""
    return tensor.view(INT_VIEWS[tensor.element_size()])


def assert_same_bits(
    actual: torch.Tensor, expected: torch.Tensor, what: str = ""
) -> None:
    """Assert the same dtype, shape and bits. A NaN equals each other NaN.

    Args:
        actual: The result of the kernel
        expected: The expected result
        what: The name of the values in the messages, or "" for no name

    Complexity: O(elements) on the device of the tensors.
    """
    prefix = f"{what}: " if what else ""
    assert actual.dtype == expected.dtype, f"{prefix}{actual.dtype} != {expected.dtype}"
    assert actual.shape == expected.shape, f"{prefix}{actual.shape} != {expected.shape}"
    nan = actual.isnan()
    assert torch.equal(nan, expected.isnan()), f"{prefix}the NaN positions differ"
    same = int_view(actual) == int_view(expected)
    mismatches = int((~(same | nan)).sum())
    assert mismatches == 0, (
        f"{prefix}{mismatches} of {actual.numel()} elements have different bits"
    )


def assert_same_layout_bits(
    actual: torch.Tensor, expected: torch.Tensor, what: str = ""
) -> None:
    """Assert the same strides, and the same dtype, shape and bits.

    The bits are those of :func:`assert_same_bits`. The Newton-Schulz tests use
    this check, because the layout of an output is part of their contract.
    """
    prefix = f"{what}: " if what else ""
    assert actual.stride() == expected.stride(), (
        f"{prefix}the strides {actual.stride()} != {expected.stride()}"
    )
    assert_same_bits(actual, expected, what)


# ── layouts ─────────────────────────────────────────────────────────────────


def cuts(
    size: int, count: int, rng: random.Random, multiple: int = 1
) -> list[tuple[int, int]]:
    """Give ``count`` or fewer half-open ranges that cover range(size) in sequence.

    Each inner cut is a multiple of ``multiple``. O(size / multiple).
    """
    candidates = range(multiple, size, multiple)
    points = sorted(rng.sample(candidates, k=min(max(count - 1, 0), len(candidates))))
    edges = [0, *points, size]
    return list(zip(edges[:-1], edges[1:], strict=True))


# ── launches ────────────────────────────────────────────────────────────────


@contextlib.contextmanager
def record_grids() -> Iterator[dict[str, list[int]]]:
    """Record the grid of each launch of each Triton kernel in the block.

    The dict has the name of each kernel that launched, and its grids in sequence.
    A warmup is not a launch.
    """
    original = JITFunction.run
    grids: dict[str, list[int]] = {}

    def run(
        self: JITFunction, *args: object, grid: object, warmup: bool, **kwargs: object
    ) -> object:
        """Call the original method, and record the grid of a launch."""
        if not warmup:
            grids.setdefault(self.fn.__name__, []).append(int(tuple(grid)[0]))
        return original(self, *args, grid=grid, warmup=warmup, **kwargs)

    JITFunction.run = run
    try:
        yield grids
    finally:
        JITFunction.run = original


# ── the free-SM probe ───────────────────────────────────────────────────────


@triton.jit
def probe_kernel(out_ptr, spin, CTAS: tl.constexpr, VALUES: tl.constexpr):
    """Write the start time of each CTA, then hold the registers of the SM.

    VALUES live fp32 values make the compiler use all the registers that a thread can
    have. The spin keeps the CTA on its SM for a short time.
    """
    start = tl_cuda.globaltimer()
    values = tl.arange(0, VALUES).to(tl.float32)
    for step in range(spin):
        values = values * 1.0000001 + step
    tl.store(out_ptr + tl.program_id(0), start)
    tl.store(out_ptr + CTAS + tl.program_id(0), tl.sum(values, 0).to(tl.int64))


@triton.jit
def mark_kernel(out_ptr):
    """Write the time of the device timer."""
    tl.store(out_ptr, tl_cuda.globaltimer())
