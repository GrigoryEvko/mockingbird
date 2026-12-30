"""Our specification of the bf16 Newton-Schulz kernels: the bit oracle of their output.

The module gives the result that ``mockingbird.kernels.newton_schulz`` must
calculate: ``orthogonalize`` and ``GroupedNewtonSchulz``. Plain torch gives each
rounding point. ATen gives the norms and the prologue, cuBLAS gives a·X + B X, and
:func:`tests.common.ns_fp16_spec.fma32` gives the fp32 FMA of the polynomial. Only
the accumulators of X Xᵀ and A Aᵀ come from a short Triton kernel (:func:`gram_chain`).

One stack G of (batch, rows, cols), or one matrix (rows, cols). X has the sides
m <= n: it is the transpose of a tall G. Each item acts on the whole stack:

1. The norm. N = ``torch.linalg.vector_norm(G, dim=(-2, -1), dtype=torch.float32)``
   of G as the caller gives it, before the transpose.
2. The fallback norm, on the transposed view of a tall G. a = max(amax |G|, tiny) in
   the dtype of G, with tiny the smallest normal value of that dtype. A NaN amax
   stays NaN. S = G / a in the dtype of G, and Nₐ is the fp32 vector norm of S.
3. The prologue. d = N·margin + eps in fp32. If d is finite, X0 = bf16(G·s) with
   s = 1 / d. If not, X0 = bf16(S·f) with f = 1 / (Nₐ·margin + eps / a). For an fp32
   or a bf16 G, s and f round to the dtype of G, and the product has that dtype. For
   an fp16 G, s and f stay fp32, and the product is fp32.
4. Each step (a, b, c) of :func:`schedule`, with the reduced-precision reductions of
   cuBLAS off::

       A = bf16(X Xᵀ)
       B = bf16(fma(A Aᵀ, c, fp32(b·A)))
       X = a·X + B X

   The last line is ``baddbmm(X, B, X, beta=a)``, or ``bmm(B, X)`` then
   ``add_(X, alpha=a)`` with ``split``. A 2-D G takes ``addmm`` and ``mm``.
5. The output is X of the last step in bf16. For a tall G, it is the transposed view
   of a contiguous (batch, m, n) tensor.

The constants margin = 1.0125 and eps = 1e-7 act as fp32 values, as in each ATen
operation with a Python scalar. A scalar divided by a tensor is the reciprocal of
the tensor times the scalar (``Tensor.__rtruediv__``). Thus 1 / d rounds one time,
and eps / a rounds two times.

The GEMM accumulators. A tensor-core accumulator is not a plain fp32 sum, thus no
element-wise emulation gives its bits. A cuBLAS kernel can also split k. Thus each
accumulator of X Xᵀ and A Aᵀ is one chain of tensor-core instructions from zero: the
k16 chunks of the bf16 products, in increasing k. The kernels add the products in
the same order for each tile shape and each GEMM class. The elements (i, j) and
(j, i) of a chain add the same products in the same order. Thus the full square has
the bits of the mirrored lower triangle that the kernels store, and A is symmetric.

The batch. The ATen norm of item 1 and the cuBLAS kernel of item 4 depend on the
batch and on the layout of G. Thus the bits of one matrix depend on the other
matrices of its stack, as in the preset mode of the kernels. The call on the stack
G[i : i + 1] gives the bits of matrix i in the mode ``batch_invariant=True``.

The stats. With a dict ``stats``, a call puts six 0-d tensors into it: the fp32
values g_amax (max |G|), g_fro (the largest N of the stack), x0_amax (max |X0|),
peak_amax (the maximum of x0_amax and of max |X| after each step) and o_amax
(max |output|), and the int64 value n_nonfinite (the non-finite output elements). A
NaN goes into each maximum.

The kernels take only a CUDA tensor, thus this specification takes only a CUDA
tensor too.

Public names: :data:`BASE_STEPS`, :data:`POLISH_STEP`, :data:`SPLIT_SIDE`,
:func:`schedule`, :func:`normalize`, :func:`gram_chain`, :func:`ns_bf16`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch
import triton
import triton.language as tl

from tests.common.ns_fp16_spec import fma32

__all__ = [
    "BASE_STEPS",
    "POLISH_STEP",
    "SPLIT_SIDE",
    "gram_chain",
    "normalize",
    "ns_bf16",
    "schedule",
]

# The five base steps (a, b, c) of the bf16 iteration, each with its own coefficients.
BASE_STEPS = (
    (3.7735, -8.3649, 4.7397),
    (4.1015, -10.5015, 6.8262),
    (3.4766, -8.7202, 5.8348),
    (2.7722, -7.0218, 5.7043),
    (3.2507, -6.2916, 5.2491),
)
# The polish step after the base steps: the quintic Newton-Schulz step
# (15x - 10x³ + 3x⁵) / 8, whose fixed point is the polar factor.
POLISH_STEP = (1.875, -1.25, 0.375)
MIN_STEPS = 5
MAX_STEPS = 8
ORTHO_MARGIN = 1.0125
ORTHO_EPS = 1e-7
# The preset split rule: a·X + B X as bmm then add_ for a long side of more than 1024.
SPLIT_SIDE = 1024
INPUT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
# The most elements of the m × m matrices of one part of a stack. The bound limits
# the temporary memory of the fp32 accumulators and of the fp64 FMA emulation: 85
# bytes for each element (measured), thus 170 MiB.
PART_ELEMENTS = 2**21
_CHAIN_BLOCK = 64


def _fp32(value: float) -> float:
    """Give the fp32 rounding of ``value`` as a Python float."""
    return float(torch.tensor(value, dtype=torch.float32))


def schedule(num_iters: int) -> tuple[tuple[float, float, float], ...]:
    """Give the steps of an iteration: the five base steps, then the polish steps.

    Args:
        num_iters: The number of steps, an int from 5 to 8

    Returns:
        One (a, b, c) tuple for each step

    Raises:
        ValueError: If num_iters is not an int from 5 to 8
    """
    if type(num_iters) is not int or not MIN_STEPS <= num_iters <= MAX_STEPS:
        raise ValueError(
            f"num_iters must be an int from {MIN_STEPS} to {MAX_STEPS}, got "
            f"{num_iters!r}"
        )
    return BASE_STEPS + (POLISH_STEP,) * (num_iters - MIN_STEPS)


@contextlib.contextmanager
def _fp32_reductions() -> Iterator[None]:
    """Turn off the reduced-precision reductions of cuBLAS, then restore the flags.

    With the flags on, cuBLAS can add the split-k parts of a half-precision GEMM in
    that precision. The flags are global to the process.
    """
    backend = torch.backends.cuda.matmul
    previous = (
        backend.allow_fp16_reduced_precision_reduction,
        backend.allow_bf16_reduced_precision_reduction,
    )
    backend.allow_fp16_reduced_precision_reduction = False
    backend.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        backend.allow_fp16_reduced_precision_reduction = previous[0]
        backend.allow_bf16_reduced_precision_reduction = previous[1]


# ── The GEMM accumulators ───────────────────────────────────────────────────


@triton.jit
def _gram_chain_kernel(
    x_ptr,  # (batch, rows, inner) bf16 contiguous
    out_ptr,  # (batch, rows, rows) fp32 contiguous
    rows,
    inner,
    col_tiles,
    BLOCK: tl.constexpr,
):
    """Give one BLOCK × BLOCK tile of X Xᵀ for one matrix of the stack.

    Each k step is one tl.dot into the same fp32 accumulator, from zero, in
    increasing k. A load past the last row or the last k gives zero.
    """
    matrix = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(0)
    offs_row = (tile // col_tiles) * BLOCK + tl.arange(0, BLOCK)
    offs_col = (tile % col_tiles) * BLOCK + tl.arange(0, BLOCK)
    offs_k = tl.arange(0, BLOCK)
    x_ptr += matrix * rows * inner
    out_ptr += matrix * rows * rows
    accumulator = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k_start in range(0, inner, BLOCK):
        k_index = k_start + offs_k
        left = tl.load(
            x_ptr + offs_row[:, None] * inner + k_index[None, :],
            mask=(offs_row[:, None] < rows) & (k_index[None, :] < inner),
            other=0.0,
        )
        right = tl.load(
            x_ptr + offs_col[None, :] * inner + k_index[:, None],
            mask=(offs_col[None, :] < rows) & (k_index[:, None] < inner),
            other=0.0,
        )
        accumulator = tl.dot(left, right, accumulator)
    mask = (offs_row[:, None] < rows) & (offs_col[None, :] < rows)
    tl.store(
        out_ptr + offs_row[:, None] * rows + offs_col[None, :], accumulator, mask=mask
    )


def gram_chain(x: torch.Tensor) -> torch.Tensor:
    """Give the fp32 accumulator of X Xᵀ of each matrix: one chain from zero.

    The module docstring gives the chain. O(batch·rows²·inner).

    Args:
        x: A contiguous (batch, rows, inner) bf16 stack on a CUDA device. Each
            matrix has fewer than 2^31 elements

    Returns:
        A contiguous (batch, rows, rows) fp32 tensor
    """
    batch, rows, inner = x.shape
    out = torch.empty(batch, rows, rows, dtype=torch.float32, device=x.device)
    tiles = triton.cdiv(rows, _CHAIN_BLOCK)
    with torch.cuda.device(x.device):
        _gram_chain_kernel[(tiles * tiles, batch)](
            x,
            out,
            rows,
            inner,
            tiles,
            BLOCK=_CHAIN_BLOCK,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


# ── The iteration ───────────────────────────────────────────────────────────


def _check_input(G: object) -> None:
    """Check that G is a CUDA stack or matrix of an input dtype of the kernels.

    Raises:
        ValueError: If G is not a CUDA tensor of 2 or 3 dimensions in fp32, bf16 or
            fp16
    """
    if not isinstance(G, torch.Tensor):
        raise ValueError(f"G must be a torch.Tensor, got {type(G).__name__}")
    if G.device.type != "cuda":
        raise ValueError(
            f"G is on {G.device}, but the specification takes only a CUDA tensor, as "
            "the kernels do. Move G to a CUDA device"
        )
    if G.ndim not in (2, 3) or G.dtype not in INPUT_DTYPES:
        raise ValueError(
            f"G must be (rows, cols) or (batch, rows, cols) in fp32, bf16 or fp16, "
            f"got the shape {tuple(G.shape)} in {G.dtype}"
        )


def normalize(G: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Give X0 and the norm N of items 1 to 3 (module docstring).

    The two candidates of X0 hold two copies of G at most: the fallback works in
    place. No host synchronization. O(numel).

    Args:
        G: (rows, cols) or (batch, rows, cols), fp32, bf16 or fp16, with any strides

    Returns:
        X0 in bf16 and contiguous, (m, n) for each matrix: the transpose of a tall
        G. N in fp32, with the dims of G (keepdim)
    """
    dims = (-2, -1)
    norm = torch.linalg.vector_norm(G, dim=dims, keepdim=True, dtype=torch.float32)
    view = G.mT if G.size(-2) > G.size(-1) else G
    denominator = norm * ORTHO_MARGIN + ORTHO_EPS
    scale = 1.0 / denominator
    if view.dtype != torch.float16:
        scale = scale.to(view.dtype)
    normalized = view * scale
    amax = view.abs().amax(dim=dims, keepdim=True)
    amax = amax.clamp_min(torch.finfo(view.dtype).tiny)
    scaled = view / amax
    scaled_norm = torch.linalg.vector_norm(
        scaled, dim=dims, keepdim=True, dtype=torch.float32
    )
    fallback = 1.0 / (scaled_norm * ORTHO_MARGIN + ORTHO_EPS / amax.float())
    if view.dtype == torch.float16:
        scaled = scaled.float()
    else:
        fallback = fallback.to(view.dtype)
    scaled.mul_(fallback)
    torch.where(torch.isfinite(denominator), normalized, scaled, out=normalized)
    del scaled
    return normalized.to(torch.bfloat16).contiguous(), norm


def _parts(batch: int, rows: int) -> Iterator[slice]:
    """Give the parts of a stack of ``batch`` m × m matrices: PART_ELEMENTS at most.

    A part has one matrix at least. O(parts).
    """
    size = max(1, PART_ELEMENTS // (rows * rows))
    for first in range(0, batch, size):
        yield slice(first, min(first + size, batch))


def _gram(x_stack: torch.Tensor) -> torch.Tensor:
    """Give A = bf16(X Xᵀ) for a contiguous bf16 stack X, one part at a time.

    O(batch·m²·n).
    """
    batch, rows, _ = x_stack.shape
    out = torch.empty(batch, rows, rows, dtype=torch.bfloat16, device=x_stack.device)
    for part in _parts(batch, rows):
        out[part] = gram_chain(x_stack[part]).to(torch.bfloat16)
    return out


def _polynomial(matrix_a: torch.Tensor, coef_b: float, coef_c: float) -> torch.Tensor:
    """Give B = bf16(fma(A Aᵀ, c, fp32(b·A))) for a bf16 stack A, one part at a time.

    The FMA is the fp64 emulation of ``ns_fp16_spec.fma32``. O(batch·m³).
    """
    out = torch.empty_like(matrix_a)
    beta, alpha = _fp32(coef_b), _fp32(coef_c)
    for part in _parts(matrix_a.shape[0], matrix_a.shape[1]):
        addend = matrix_a[part].float() * beta
        product = gram_chain(matrix_a[part])
        out[part] = fma32(product, alpha, addend).to(torch.bfloat16)
    return out


def _update(
    x_stack: torch.Tensor,
    matrix_b: torch.Tensor,
    coef_a: float,
    split: bool,
    two_d: bool,
) -> torch.Tensor:
    """Give a·X + B X of item 4 with the cuBLAS calls. O(batch·m²·n).

    Args:
        x_stack: X, (batch, m, n) bf16 contiguous
        matrix_b: B, (batch, m, m) bf16 contiguous
        coef_a: The coefficient a of the step
        split: True for bmm then add_, False for one baddbmm
        two_d: True for the 2-D calls (batch 1): cuBLAS can select another kernel
    """
    if two_d:
        x_stack, matrix_b = x_stack[0], matrix_b[0]
    if split:
        out = (torch.mm if two_d else torch.bmm)(matrix_b, x_stack)
        out.add_(x_stack, alpha=coef_a)
    else:
        out = (torch.addmm if two_d else torch.baddbmm)(
            x_stack, matrix_b, x_stack, beta=coef_a
        )
    return out.unsqueeze(0) if two_d else out


def _amax(tensor: torch.Tensor) -> torch.Tensor:
    """Give the fp32 maximum of |tensor| as a 0-d tensor: NaN if a value is NaN."""
    return tensor.abs().amax().float()


def ns_bf16(
    G: torch.Tensor,
    *,
    split: bool | None = None,
    num_iters: int = 5,
    stats: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Give the bf16 Newton-Schulz iteration of a stack or a matrix (module docstring).

    Args:
        G: (rows, cols) or (batch, rows, cols), fp32, bf16 or fp16, on a CUDA device,
            with any strides
        split: True for a·X + B X as bmm then add_, False for one baddbmm. None gives
            the preset rule: max(rows, cols) > SPLIT_SIDE
        num_iters: The steps, from 5 to 8 (:func:`schedule`)
        stats: If a dict, it gets the six stats of the module docstring

    Returns:
        A bf16 tensor with the shape of G. For rows > cols, the transposed view of a
        contiguous tensor

    Raises:
        ValueError: If G is not a CUDA matrix or stack of an input dtype, or if
            num_iters is not valid

    No host synchronization. O(num_iters·batch·m²·n) with m = min(rows, cols).
    """
    steps = schedule(num_iters)
    _check_input(G)
    rows, cols = G.shape[-2:]
    split = max(rows, cols) > SPLIT_SIDE if split is None else bool(split)
    two_d = G.ndim == 2
    with _fp32_reductions():
        X, norm = normalize(G)
        X = X.unsqueeze(0) if two_d else X
        if stats is not None:
            stats["g_amax"] = _amax(G)
            stats["g_fro"] = norm.flatten().max().float()
            stats["x0_amax"] = _amax(X)
            peak = stats["x0_amax"]
        for coef_a, coef_b, coef_c in steps:
            matrix_a = _gram(X)
            matrix_b = _polynomial(matrix_a, coef_b, coef_c)
            X = _update(X, matrix_b, coef_a, split, two_d)
            if stats is not None:
                peak = torch.maximum(peak, _amax(X))
    X = X[0] if two_d else X
    if stats is not None:
        stats["peak_amax"] = peak
        stats["o_amax"] = _amax(X)
        stats["n_nonfinite"] = (~torch.isfinite(X)).sum()
    return X.mT if rows > cols else X
