"""The cuBLAS calls of a·X + B X in the bf16 NS, and the probe of their epilogue.

The bf16 NS gives a·X + B X of each Newton-Schulz step the bits of cuBLAS:
``baddbmm`` (one rounding), or ``bmm`` then ``add_`` if ``split_baddbmm``. The
epilogue of cuBLAS changes with the kernel that cuBLAS selects: c + rn(a·x) for
some shapes, fma(a, x, c) for others. :func:`probe_mode` finds the form that gives
the bits of cuBLAS for one shape group, from a comparison on three operand sets.
If neither form agrees, the plan calls cuBLAS (:func:`cublas_update`) for that
level of that group.

The probe synchronizes the host, and its result depends on the cuBLAS version.
Thus a plan runs it one time, at plan build.
"""

from __future__ import annotations

import contextlib
from collections import OrderedDict
from collections.abc import Iterator

import torch
import triton

from mockingbird.kernels._ns_kernel import update_probe_kernel

__all__ = [
    "EPI_CUBLAS",
    "EPI_FMA",
    "EPI_SEPARATE",
    "MODE_NAMES",
    "cublas_update",
    "fp32_accumulation",
    "probe_mode",
]

EPI_FMA = 0  # fma(a, x, acc): one rounding
EPI_SEPARATE = 1  # acc + rn(a·x): two roundings
EPI_CUBLAS = 2  # the cuBLAS calls of cublas_update
MODE_NAMES = {EPI_FMA: "fma", EPI_SEPARATE: "separate", EPI_CUBLAS: "cublas"}

# The tile of the probe kernel (pointer loads). No tile changes the bits.
_PROBE_TILE = {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}

# The most probe results in the cache. Each plan build reads one result for each
# group, thus the limit removes only results that no recent plan used.
MAX_MODES = 1024
# (rows, cols, batch, split, 2-D, coefficient, device index) -> the epilogue mode,
# in the sequence of the last use.
_MODES: OrderedDict[tuple[int, int, int, bool, bool, float, int], int] = OrderedDict()


@contextlib.contextmanager
def fp32_accumulation() -> Iterator[None]:
    """Turn off the reduced-precision reductions of cuBLAS for the duration.

    The bf16 NS sets the two flags to False during its iteration, thus each cuBLAS
    GEMM accumulates in fp32. The flags are global to the process, thus the
    optimizer must call this from one thread.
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


def cublas_update(
    matrix_b: torch.Tensor,
    x_stack: torch.Tensor,
    out: torch.Tensor,
    coef_a: float,
    split: bool,
    two_d: bool,
) -> None:
    """Give out = a·X + B X with the cuBLAS calls of the bf16 NS.

    3-D: ``bmm`` then ``add_`` (split), or ``baddbmm``. 2-D (``two_d``, batch 1):
    ``mm`` then ``add_``, or ``addmm``. cuBLAS can select a different kernel for a
    2-D call than for a 3-D call of batch 1. O(batch·m²·n).

    Args:
        matrix_b: (batch, m, m) bf16
        x_stack: (batch, m, n) bf16
        out: (batch, m, n) bf16, not X
        coef_a: The coefficient a of the step
        split: The ``split_baddbmm`` flag: True for the product, then ``add_``
        two_d: True for the 2-D calls of a 2-D input
    """
    if two_d:
        matrix_b, x_stack, out = matrix_b[0], x_stack[0], out[0]
    with fp32_accumulation():
        if split:
            (torch.mm if two_d else torch.bmm)(matrix_b, x_stack, out=out)
            out.add_(x_stack, alpha=coef_a)
        elif two_d:
            torch.addmm(x_stack, matrix_b, x_stack, beta=coef_a, out=out)
        else:
            torch.baddbmm(x_stack, matrix_b, x_stack, beta=coef_a, out=out)


def probe_operands(
    batch: int, rows: int, cols: int, coef_a: float, device: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Give X and B for the probe: B near -a·I, thus B X cancels most of a·X.

    The two epilogue forms differ only in the fp32 rounding of a·x. That changes a
    bf16 output only near a bf16 rounding boundary: approximately 1 element in
    65000 for random data. With the cancellation the result is small, and the two
    forms give different bits on many elements. cuBLAS selects its kernel from the
    sizes, the dtypes and the alignment, not from the values. O(batch·m·(m + n)).
    """
    generator = torch.Generator(device).manual_seed(seed)
    a_bf16 = float(torch.tensor(coef_a, dtype=torch.bfloat16))
    # 0.05·X and 1e-3·noise - a·I in place, thus one fp32 buffer at a time.
    x_values = torch.randn(batch, rows, cols, device=device, generator=generator)
    x_stack = x_values.mul_(0.05).bfloat16()
    del x_values
    matrix_b = torch.randn(batch, rows, rows, device=device, generator=generator)
    matrix_b.mul_(1e-3).diagonal(dim1=1, dim2=2).sub_(a_bf16)
    return x_stack, matrix_b.bfloat16()


def probe_update(
    matrix_b: torch.Tensor,
    x_stack: torch.Tensor,
    out: torch.Tensor,
    coef_a: float,
    split: bool,
    fma: bool,
) -> None:
    """Run the a·X + B X tile body with one epilogue form, one program for each tile.

    The tile body is the one of the PTR class of the level kernel. The k order and
    thus the bits do not depend on the class. O(batch·m²·n).
    """
    batch, rows, cols = x_stack.shape
    tiles_m = triton.cdiv(rows, _PROBE_TILE["BLOCK_M"])
    tiles_n = triton.cdiv(cols, _PROBE_TILE["BLOCK_N"])
    update_probe_kernel[(batch * tiles_m * tiles_n,)](
        matrix_b,
        x_stack,
        out,
        rows,
        cols,
        coef_a,
        tiles_m,
        tiles_n,
        SPLIT=split,
        FMA=fma,
        num_warps=4,
        enable_fp_fusion=False,
        **_PROBE_TILE,
    )


def probe_mode(
    rows: int,
    cols: int,
    batch: int,
    split: bool,
    two_d: bool,
    coef_a: float,
    device: torch.device,
) -> int:
    """Give the epilogue mode of a·X + B X that agrees with cuBLAS, or EPI_CUBLAS.

    The probe compares the two forms with the cuBLAS calls of :func:`cublas_update`
    on three operand sets. It accepts a form only if the form agrees on all three
    sets, and only if the two forms disagree on at least one set. cuBLAS can select
    a different kernel for a different batch, thus the key holds the batch. The
    result is in a cache.

    This function synchronizes the host (``torch.equal``), and its result depends
    on the cuBLAS version. O(3·batch·m²·n) device work on the first call for a key.
    Its temporary memory is at most 10·batch·m·n + 6·batch·m² bytes: one operand set
    at a time, the cuBLAS output and the two candidate outputs.

    Args:
        rows: m, the short side
        cols: n, the long side
        batch: The matrices of the group
        split: The ``split_baddbmm`` flag: True for the product, then ``add_``
        two_d: True for a 2-D input
        coef_a: A coefficient a of the schedule
        device: The CUDA device, with its index

    Returns:
        EPI_FMA, EPI_SEPARATE or EPI_CUBLAS
    """
    key = (rows, cols, batch, split, two_d, coef_a, device.index)
    mode = _MODES.get(key)
    if mode is not None:
        _MODES.move_to_end(key)
        return mode
    matches = {EPI_FMA: True, EPI_SEPARATE: True}
    told_apart = False
    with torch.cuda.device(device):
        outputs = {
            candidate: torch.empty(
                batch, rows, cols, device=device, dtype=torch.bfloat16
            )
            for candidate in (EPI_FMA, EPI_SEPARATE)
        }
        bits = {candidate: out.view(torch.int16) for candidate, out in outputs.items()}
        for seed in range(3):
            x_stack, matrix_b = probe_operands(batch, rows, cols, coef_a, device, seed)
            expected = torch.empty_like(x_stack)
            cublas_update(matrix_b, x_stack, expected, coef_a, split, two_d)
            for candidate, out in outputs.items():
                fma = candidate == EPI_FMA
                probe_update(matrix_b, x_stack, out, coef_a, split, fma)
                agrees = torch.equal(bits[candidate], expected.view(torch.int16))
                matches[candidate] = matches[candidate] and agrees
            told_apart |= not torch.equal(bits[EPI_FMA], bits[EPI_SEPARATE])
            # Free this set before the next set: one operand set at a time.
            del x_stack, matrix_b, expected
    good = [candidate for candidate, agrees in matches.items() if agrees]
    mode = good[0] if told_apart and len(good) == 1 else EPI_CUBLAS
    _MODES[key] = mode
    while len(_MODES) > MAX_MODES:
        _MODES.popitem(last=False)
    return mode
