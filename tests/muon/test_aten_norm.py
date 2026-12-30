"""The ATen-order norm of the Newton-Schulz kernels against ATen, bit for bit.

``norm_tile`` must give the bits of ``torch.linalg.vector_norm(G, dim=(-2, -1),
dtype=torch.float32)`` on the same device, the bits of ``G.abs().amax(...)``, and
in its second pass the bits of the norm of ``G / amax`` in the dtype of G. The
order of the ATen sum depends on the SM count of the device, thus the tests run on
each device with its own geometry, and one test proves that a different SM count
gives different bits.
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from mockingbird.kernels._aten_norm import (  # noqa: E402
    NormGeometry,
    UnsupportedNormShape,
    aten_norm_config,
    norm_geometry,
    norm_tile,
)
from tests.common.muon_checks import assert_same_bits  # noqa: E402

# The workload groups at their batches, square groups, and matrices of one warp
# row of 512 lanes with fewer than 16 values for each thread.
CASES = [
    (1408, 2048, 8),
    (1408, 2048, 128),
    (2048, 1408, 32),
    (2816, 2048, 1),
    (2816, 2048, 2),
    (10944, 2048, 1),
    (192, 2048, 16),
    (192, 2048, 256),
    (2048, 192, 16),
    (128, 512, 16),
    (128, 512, 256),
    (192, 512, 64),
    (512, 512, 4),
    (64, 112, 1),
    (32, 64, 1),
    (60, 128, 1),
]
DTYPES = [torch.float32, torch.bfloat16, torch.float16]
KINDS = ["momentum", "spiky", "tiny", "large"]


@triton.jit
def _norm_kernel(
    src_ptr,  # (batch, rows, cols) contiguous stack, fp32, bf16 or fp16
    part_ptr,  # (batch·ctas,) fp32 scratch
    part_max_ptr,  # (batch·ctas,) int32 scratch
    count_ptr,  # (batch,) int32 counters, zero
    norm_ptr,  # (batch,) fp32 output
    amax_ptr,  # (batch,) fp32 output of the first pass
    divisor_ptr,  # (batch,) fp32 divisors of the second pass
    num_vectors,
    step,
    max_steps,
    ctas,
    block_width,
    tiles,
    SCALED: tl.constexpr,
):
    """Do the tiles pid, pid + grid, ... of the norm of a stack with ``norm_tile``."""
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        matrix = tile // ctas
        if SCALED:
            divisor = tl.load(divisor_ptr + matrix)
        else:
            divisor = 0.0
        norm_tile(
            src_ptr,
            matrix,
            tile % ctas,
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
            SCALED,
            3,
            2,
        )


def run_norm(
    G: torch.Tensor,
    geometry: NormGeometry,
    grid: int | None = None,
    divisor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Give (norm, amax) of a contiguous stack with a given geometry and grid."""
    batch = geometry.batch
    device = G.device
    part = torch.empty(geometry.tiles, dtype=torch.float32, device=device)
    part_max = torch.empty(geometry.tiles, dtype=torch.int32, device=device)
    count = torch.zeros(batch, dtype=torch.int32, device=device)
    norm = torch.empty(batch, dtype=torch.float32, device=device)
    amax = torch.empty(batch, dtype=torch.float32, device=device)
    divisors = norm if divisor is None else divisor
    _norm_kernel[(grid or geometry.tiles,)](
        G,
        part,
        part_max,
        count,
        norm,
        amax,
        divisors,
        geometry.num_vectors,
        geometry.step,
        geometry.max_steps,
        geometry.ctas,
        geometry.block_width,
        geometry.tiles,
        SCALED=divisor is not None,
        num_warps=4,
        enable_fp_fusion=False,
    )
    assert torch.equal(count.cpu(), torch.zeros(batch, dtype=torch.int32))
    return norm, amax


def make_stack(
    rows: int, cols: int, batch: int, kind: str, dtype: torch.dtype, seed: int = 0
) -> torch.Tensor:
    """Give a test stack of one value kind.

    "momentum": Gaussian values near 1e-3. "spiky": values near 1e-4 and 0.1 % of
    values 1: the sum depends strongly on the order of the adds. "tiny": values
    near 1e-21 (subnormal squares) and subnormal entries. "large": values near
    3e15 in fp32 and bf16 (squares near 1e31), the fp16 maximum in fp16.
    """
    generator = torch.Generator("cuda").manual_seed(seed)
    stack = torch.randn(batch, rows, cols, device="cuda", generator=generator) * 1e-3
    if kind == "spiky":
        stack = stack * 0.1
        flat = stack.view(-1)
        count = max(1, flat.numel() // 1000)
        flat[
            torch.randint(0, flat.numel(), (count,), device="cuda", generator=generator)
        ] = 1.0
    elif kind == "tiny":
        stack = stack * (1e-18 if dtype != torch.float16 else 1e-2)
        stack.view(-1)[::97] = {torch.float32: 1e-40, torch.bfloat16: 1e-39}.get(
            dtype, 1e-7
        )
    elif kind == "large":
        stack = stack * (3e18 if dtype != torch.float16 else 1e7)
    return stack.to(dtype)


def aten_norm(G: torch.Tensor) -> torch.Tensor:
    """Give the fp32 ATen norm of each matrix of a stack, flat."""
    return torch.linalg.vector_norm(G, dim=(-2, -1), dtype=torch.float32).view(-1)


# ── CPU: the configuration model ────────────────────────────────────────────


def test_config_of_a_workload_group_on_an_h200() -> None:
    """Do a test of the geometry of 1408 × 2048 × 8 on 132 SMs of 2048 threads."""
    geometry = aten_norm_config(1408, 2048, 8, torch.float32, 132, 2048)
    assert geometry == NormGeometry(
        block_width=64,
        block_height=8,
        ctas=66,
        step=33792,
        num_vectors=720896,
        max_steps=22,
        batch=8,
    )
    assert geometry.tiles == 528


@pytest.mark.parametrize(
    ("rows", "cols", "batch", "dtype", "message"),
    [
        (64, 64, 2, torch.float64, "dtype"),
        (7, 9, 2, torch.float32, "multiple of 4"),
        (4, 16, 2, torch.float32, "< 128"),
        (8, 16, 1, torch.float32, "not 512"),
        (32, 64, 64, torch.float32, "different output"),
        (65536, 32768, 1, torch.bfloat16, "divides it"),
    ],
)
def test_unsupported_shapes_raise(
    rows: int, cols: int, batch: int, dtype: torch.dtype, message: str
) -> None:
    """Do a test of each shape that ATen reduces in a different order."""
    with pytest.raises(UnsupportedNormShape, match=message):
        aten_norm_config(rows, cols, batch, dtype, 132, 2048)


# ── GPU: the bits ───────────────────────────────────────────────────────────


@pytest.mark.gpu
@pytest.mark.parametrize("case", CASES, ids=lambda case: "x".join(map(str, case)))
def test_norm_and_amax_give_the_aten_bits(case: tuple[int, int, int]) -> None:
    """Do a test of the first pass for each case, dtype and value kind."""
    rows, cols, batch = case
    device = torch.device("cuda")
    for dtype in DTYPES:
        geometry = norm_geometry(rows, cols, batch, dtype, device)
        assert geometry is not None, (case, dtype)
        for kind in KINDS:
            G = make_stack(rows, cols, batch, kind, dtype)
            norm, amax = run_norm(G, geometry)
            expected = aten_norm(G)
            assert torch.isfinite(expected).all(), (kind, dtype)
            assert_same_bits(norm, expected)
            assert_same_bits(amax, G.abs().amax(dim=(-2, -1)).float().view(-1))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16", "fp16"])
def test_scaled_pass_gives_the_aten_bits(dtype: torch.dtype) -> None:
    """Do a test of the second pass: the norm of G / max(amax, tiny) in G's dtype."""
    device = torch.device("cuda")
    for rows, cols, batch in [(192, 512, 8), (2048, 1408, 4), (64, 112, 1)]:
        G = make_stack(rows, cols, batch, "spiky", dtype, seed=3)
        if dtype != torch.float16:
            G[0] = G[0] * 1e30
        amax = (
            G.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(torch.finfo(dtype).tiny)
        )
        expected = aten_norm(G / amax)
        geometry = norm_geometry(rows, cols, batch, dtype, device)
        norm, _ = run_norm(G, geometry, divisor=amax.float().view(-1))
        assert_same_bits(norm, expected)


@pytest.mark.gpu
def test_grid_and_repeat_do_not_change_the_bits() -> None:
    """Do a test of smaller grids (each program does more tiles) and repeated calls."""
    device = torch.device("cuda")
    for rows, cols, batch in [(2048, 1408, 8), (192, 2048, 32), (128, 512, 64)]:
        G = make_stack(rows, cols, batch, "spiky", torch.float32, seed=4)
        expected = aten_norm(G)
        geometry = norm_geometry(rows, cols, batch, torch.float32, device)
        for grid in (None, 1, 7, 64, None):
            assert_same_bits(run_norm(G, geometry, grid)[0], expected)


@pytest.mark.gpu
def test_non_finite_values_give_the_aten_bits() -> None:
    """Do a test of NaN, inf and an overflow of the sum."""
    device = torch.device("cuda")
    G = make_stack(1408, 2048, 8, "momentum", torch.float32)
    G[1, 5, 7] = float("nan")
    G[2, 100, 3] = float("inf")
    G[3, 0, 0] = float("-inf")
    G[4] *= 1e22
    G[5, 9, 9] = float("nan")
    G[5, 10, 10] = float("inf")
    for stack in (G, G.bfloat16()):
        geometry = norm_geometry(1408, 2048, 8, stack.dtype, device)
        norm, amax = run_norm(stack, geometry)
        assert_same_bits(norm, aten_norm(stack))
        assert_same_bits(amax, stack.abs().amax(dim=(-2, -1)).float().view(-1))


@pytest.mark.gpu
def test_the_bits_depend_on_the_sm_count() -> None:
    """Do a test of the geometry of a different SM count: it gives different bits.

    This proves that the bit tests can fail, and that the kernels must read the SM
    count of the device.
    """
    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    G = make_stack(192, 2048, 32, "spiky", torch.float32, seed=5)
    expected = aten_norm(G)
    geometry = norm_geometry(192, 2048, 32, torch.float32, device)
    assert_same_bits(run_norm(G, geometry)[0], expected)
    other = aten_norm_config(
        192,
        2048,
        32,
        torch.float32,
        properties.multi_processor_count + 64,
        properties.max_threads_per_multi_processor,
    )
    assert other.ctas != geometry.ctas
    norm = run_norm(G, other)[0]
    assert not torch.equal(norm.view(torch.int32), expected.view(torch.int32))


@pytest.mark.gpu
def test_unsupported_shapes_give_no_geometry() -> None:
    """Do a test of ``norm_geometry`` for a shape that ATen reduces differently."""
    device = torch.device("cuda")
    assert norm_geometry(7, 9, 2, torch.float32, device) is None
    assert norm_geometry(32, 64, 64, torch.float32, device) is None
    assert norm_geometry(64, 64, 2, torch.float64, device) is None
