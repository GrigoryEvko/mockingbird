"""The torch form of one Mockingbird step: the naive representation of the kernels.

Each function holds the arithmetic of one stage in plain torch operations. The
optimizer runs these functions on the CPU, and on a CUDA device that the kernels do
not take (an architecture before sm_90, or no Triton 3.8). The module imports no
Triton.

The stages of the matrix step, for one matrix W of (rows, cols):

1. :func:`finite_gradient_`: a non-finite momentum value becomes 0, and a non-finite
   gradient value becomes the momentum value (the input policy "repair").
2. :func:`momentum_`: M ← β·M + (1 − β)·G, then N = (1 − β)·G + β·M (Nesterov).
3. :func:`newton_schulz`: F = NS(N) with the robust normalization
   X0 = N / (S4·1.0125 + 1e-7), S4 = ‖N Nᵀ‖_F^½, and a certified schedule of
   ``mockingbird.schedules`` (CERT6_ROBUST, the preset, CERT7_ROBUST or
   CERT8_ROBUST).
4. :func:`scaled_update`: NorMuon (:func:`normuon_`), then U = 0.2·sqrt(max(rows,
   cols))·NorMuon(F).
5. :func:`apply_update_`: count and zero the non-finite values of U, the decay, then
   W ← W − lr·U.

The relation to the kernels. Stages 1, 2, 4 and 5 fix the operation sequence of the
kernels of ``mockingbird.kernels``. On a CUDA device, the kernels give the bits of
these functions for fp32 tensors. The module docstring of each kernel gives its
rounding points for the other dtypes: for example, the apply kernel gives a
contiguous bf16 param the cautious decay with one fp32 rounding. Stage 3 is the
exact polynomial in IEEE fp32. The fp16 kernel with the fp8 split storage has no bit
relation to it: its contract is a relative Frobenius error of less than 1.5e-3
against the fp64 iteration with the same schedule and normalization.

The vector step: :func:`adamw_`, the single-tensor AdamW of torch.

Public names: :func:`finite_gradient_`, :func:`momentum_`, :func:`newton_schulz`,
:func:`repair_state_`, :func:`normuon_`, :func:`scaled_update`,
:func:`apply_update_`, :func:`adamw_`, :func:`normuon_shape`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch

from mockingbird.schedules import (
    CERT6_ROBUST,
    MUON_SCALE,
    NORMUON_FLOOR,
    ORTHO_EPS,
    ORTHO_MARGIN,
    Schedule,
)

__all__ = [
    "adamw_",
    "apply_update_",
    "finite_gradient_",
    "momentum_",
    "newton_schulz",
    "normuon_",
    "normuon_shape",
    "repair_state_",
    "scaled_update",
]


def normuon_shape(rows: int, cols: int) -> tuple[int, int]:
    """Give the shape of the NorMuon state of a (rows, cols) matrix.

    The state holds one value for each index of the long side: (rows, 1) for
    rows >= cols, else (1, cols).
    """
    return (rows, 1) if rows >= cols else (1, cols)


def repair_state_(value: torch.Tensor, counts: torch.Tensor) -> None:
    """Set each non-finite value of a state tensor to 0, and add the count to counts[0].

    O(numel), no host synchronization.
    """
    bad = ~torch.isfinite(value)
    counts[0].add_(bad.sum())
    value.masked_fill_(bad, 0.0)


def finite_gradient_(
    grad: torch.Tensor, momentum: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """Give the repaired gradient in the dtype of the momentum (the policy "repair").

    The momentum changes in place: each non-finite value becomes 0, and counts[0] gets
    their count. Each non-finite gradient value becomes the repaired momentum value, and
    counts[1] gets their count. O(numel), no host synchronization.

    Args:
        grad: The gradient, of the shape of ``momentum``
        momentum: The momentum, fp32
        counts: Two int64 counters on the device of the tensors

    Returns:
        A new tensor: the gradient with the repairs, in the dtype of ``momentum``
    """
    repair_state_(momentum, counts)
    finite = torch.isfinite(grad)
    counts[1].add_((~finite).sum())
    out = torch.empty_like(momentum)
    torch.where(finite, grad, momentum, out=out)
    return out


def momentum_(grad: torch.Tensor, momentum: torch.Tensor, beta: float) -> torch.Tensor:
    """Update the momentum in place, and give the Nesterov combine.

    M ← β·M + (1 − β)·G, then N = (1 − β)·G + β·M. The function writes N into
    ``grad`` and gives it. O(numel).

    Args:
        grad: The repaired gradient (:func:`finite_gradient_`), of the momentum dtype.
            The function writes over it
        momentum: The momentum
        beta: The β of the momentum, in [0, 1)

    Returns:
        ``grad``, which holds the Nesterov combine
    """
    momentum.mul_(beta).add_(grad, alpha=1 - beta)
    return grad.mul_(1 - beta).add_(momentum, alpha=beta)


@contextlib.contextmanager
def _ieee_fp32() -> Iterator[None]:
    """Turn off TF32 in the CUDA matmuls for the duration, then restore the setting."""
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_tf32
    matmul.allow_tf32 = False
    try:
        yield
    finally:
        matmul.allow_tf32 = previous


def newton_schulz(
    G: torch.Tensor,
    schedule: Schedule = CERT6_ROBUST,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Give the Newton-Schulz iteration of a matrix or a stack, with the robust norm.

    X0 = G / (S4·1.0125 + 1e-7), with S4 = ‖G Gᵀ‖_F^½ from the smaller Gram matrix, on
    the transpose of a tall input. Each step (a, b, c) does A = X Xᵀ, B = b·A + c·A A
    and X ← a·X + B X. A zero matrix gives a zero result. The matmuls are IEEE: TF32 is
    off. O(steps·batch·m²·n) with m = min(rows, cols).

    Args:
        G: (rows, cols) or (batch, rows, cols), of a floating dtype
        schedule: The (a, b, c) of each step
        dtype: The dtype of the arithmetic, fp32 or fp64

    Returns:
        A tensor of ``dtype`` with the shape of G

    Raises:
        ValueError: If G is not 2-D or 3-D, or the schedule is empty
    """
    if G.ndim not in (2, 3):
        raise ValueError(
            f"newton_schulz takes a 2-D matrix or a 3-D stack, got shape "
            f"{tuple(G.shape)}. Reshape the input to (rows, cols) or "
            "(batch, rows, cols)"
        )
    if not schedule:
        raise ValueError("the schedule is empty: give one (a, b, c) step or more")
    with _ieee_fp32():
        X = G.to(dtype)
        transposed = X.size(-2) > X.size(-1)
        if transposed:
            X = X.mT
        gram = X @ X.mT
        s4 = torch.linalg.vector_norm(gram, dim=(-2, -1), keepdim=True).sqrt()
        denominator = s4 * ORTHO_MARGIN + ORTHO_EPS
        X = X * torch.where(
            denominator > 0, 1.0 / denominator, torch.zeros_like(denominator)
        )
        for a, b, c in schedule:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    return X.mT if transposed else X


def normuon_(
    ortho_out: torch.Tensor, v: torch.Tensor, beta2: float, counts: torch.Tensor
) -> torch.Tensor:
    """Give the NorMuon form of one NS output: an RMS normalization that keeps the norm.

    Each index of the long side gets the scale rsqrt(v), with v the running mean of the
    squares along the short side, and the result keeps the Frobenius norm of the input.
    The state ``v`` changes in place: its non-finite values become 0 (counts[0]), then
    v ← lerp(v, mean of squares, 1 − β2). O(numel).

    Args:
        ortho_out: The NS output of one matrix, (rows, cols)
        v: The NorMuon state, fp32, of :func:`normuon_shape`
        beta2: The β2 of the state
        counts: Two int64 counters

    Returns:
        A new tensor of the dtype of ``ortho_out``
    """
    red_dim = -1 if ortho_out.shape[-2] >= ortho_out.shape[-1] else -2
    red_dim_size = ortho_out.size(red_dim)

    v_mean = ortho_out.float().square().mean(dim=red_dim, keepdim=True)
    v_norm = v_mean.sum(dim=(-2, -1), keepdim=True).mul(red_dim_size).sqrt_()

    repair_state_(v, counts)
    v.lerp_(v_mean.to(v.dtype), 1 - beta2)
    step_size = v.clamp_min(NORMUON_FLOOR).rsqrt().float()

    scaled_sq_sum = (v_mean * red_dim_size) * step_size.square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt_()

    final_scale = step_size * (v_norm / v_norm_new.clamp_min(NORMUON_FLOOR))
    return ortho_out * final_scale.type_as(ortho_out)


def scaled_update(
    ortho_out: torch.Tensor,
    v: torch.Tensor | None,
    beta2: float,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Give the update U = 0.2·sqrt(max(rows, cols))·NorMuon(F) of one matrix.

    The scale gives U the RMS of an AdamW update, thus the learning rate has the scale
    of AdamW. O(numel).

    Args:
        ortho_out: The NS output F, (rows, cols)
        v: The NorMuon state, or None for no NorMuon
        beta2: The β2 of the NorMuon state
        counts: Two int64 counters

    Returns:
        A new tensor of the dtype of ``ortho_out``
    """
    rows, cols = ortho_out.shape
    block = ortho_out if v is None else normuon_(ortho_out, v, beta2, counts)
    return block * (MUON_SCALE * max(rows, cols) ** 0.5)


def apply_update_(
    param: torch.Tensor,
    update: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
    cautious: bool,
    counters: torch.Tensor,
    row: int = 0,
) -> None:
    """Apply one update to a param in place, after the decay. O(numel).

    The non-finite values of the update add to ``counters[row]`` and become 0. Then
    W ← W·(1 − wd) and W ← W − lr·U. With ``cautious``, the decay acts only where
    W·U >= 0: W ← W − where(W·U >= 0, wd·W, 0) − lr·U.

    Args:
        param: The param, of the shape of ``update``
        update: The update U
        lr: The learning rate
        weight_decay: The effective weight decay wd: the weight decay of the param
            group times lr
        cautious: True for the decay only where W·U >= 0
        counters: The int64 counters of the non-finite update values
        row: The row of ``counters``
    """
    counters[row] += (~torch.isfinite(update)).sum()
    update = torch.nan_to_num(update, nan=0.0, posinf=0.0, neginf=0.0)
    if weight_decay != 0 and cautious:
        decay = torch.where(
            param * update >= 0, weight_decay * param, torch.zeros_like(param)
        )
        param.sub_(decay).sub_(update, alpha=lr)
        return
    if weight_decay != 0:
        param.mul_(1 - weight_decay)
    param.add_(update, alpha=-lr)


def adamw_(
    param: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    step: torch.Tensor,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> None:
    """Do one AdamW step of one param in place: the single-tensor AdamW of torch.

    The decay is decoupled: W ← W·(1 − lr·wd). The step count ``step`` (a 0-d tensor)
    increases by 1. The bias corrections read it on the host, as torch does with a
    CPU step tensor. O(numel).

    Args:
        param: The param
        grad: Its gradient
        exp_avg: The first moment, of the shape of ``param``
        exp_avg_sq: The second moment, of the shape of ``param``
        step: The step count, a 0-d tensor
        lr: The learning rate
        beta1: The β1 of the first moment
        beta2: The β2 of the second moment
        eps: The ε of the denominator
        weight_decay: The decoupled weight decay (times lr)
    """
    step += 1
    if weight_decay != 0:
        param.mul_(1 - lr * weight_decay)
    exp_avg.lerp_(grad, 1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    count = float(step)
    bias_correction1 = 1 - beta1**count
    bias_correction2 = 1 - beta2**count
    step_size = lr / bias_correction1
    bias_correction2_sqrt = bias_correction2**0.5
    denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)
    param.addcdiv_(exp_avg, denom, value=-step_size)
