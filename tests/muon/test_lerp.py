"""The ATen ``lerp`` of the NorMuon kernels against ``torch.lerp``, bit for bit.

ATen on CUDA keeps subnormal values and rounds each operation to nearest. The plain
Triton operations of ``_resident_kernel.lerp`` must do the same.
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from mockingbird.kernels._resident_kernel import lerp  # noqa: E402
from tests.common.muon_checks import assert_same_bits  # noqa: E402

pytestmark = pytest.mark.gpu

_BLOCK = 1024
_COUNT = 1 << 20


@triton.jit
def _apply_kernel(
    a_ptr,  # (n,) fp32
    b_ptr,  # (n,) fp32
    c_ptr,  # (n,) fp32
    out_ptr,  # (n,) fp32
    weight,  # fp32 scalar weight of the scalar lerp
    n,
    OPERATION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Apply ``lerp`` to a block, with the scalar weight or with ``c`` (OPERATION)."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    c = tl.load(c_ptr + offsets, mask=mask)
    if OPERATION == "lerp_scalar":
        result = lerp(a, b, weight)
    else:
        result = lerp(a, b, c)
    tl.store(out_ptr + offsets, result, mask=mask)


def _apply(
    operation: str,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor | None = None,
    weight: float = 0.0,
) -> torch.Tensor:
    """Run ``_apply_kernel`` for one operation on fp32 CUDA tensors of one shape."""
    c = torch.zeros_like(a) if c is None else c
    out = torch.empty_like(a)
    grid = (triton.cdiv(a.numel(), _BLOCK),)
    _apply_kernel[grid](
        a, b, c, out, weight, a.numel(), OPERATION=operation, BLOCK=_BLOCK
    )
    return out


@pytest.mark.parametrize("weight", [0.05, 0.4999, 0.5, 0.95])
def test_lerp_with_a_scalar_weight_gives_the_bits_of_aten(weight: float) -> None:
    """Do a test of ``lerp`` against ``torch.lerp`` with a scalar weight."""
    generator = torch.Generator().manual_seed(5)
    start = torch.randn(_COUNT, generator=generator).cuda()
    end = torch.randn(_COUNT, generator=generator).cuda()
    actual = _apply("lerp_scalar", start, end, weight=weight)
    assert_same_bits(actual, torch.lerp(start, end, weight))


def test_lerp_with_a_tensor_weight_gives_the_bits_of_aten() -> None:
    """Do a test of ``lerp`` against ``torch.lerp`` with a weight for each element."""
    generator = torch.Generator().manual_seed(6)
    start = torch.randn(_COUNT, generator=generator).cuda()
    end = torch.randn(_COUNT, generator=generator).cuda()
    weight = (torch.rand(_COUNT, generator=generator) * 1.2 - 0.1).cuda()
    actual = _apply("lerp_tensor", start, end, weight)
    assert_same_bits(actual, torch.lerp(start, end, weight))
