"""The Mockingbird optimizer: one ``torch.optim.Optimizer`` for matrices and vectors.

Use it as a drop-in replacement of Muon, with no separate AdamW::

    optimizer = Mockingbird(model.parameters(), lr=2e-3)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

The rule of each parameter. A parameter of 2 or more dimensions is a matrix: it gets
the matrix step below, on the view (shape[0], numel / shape[0]). A parameter of 0 or 1
dimensions is a vector: it gets AdamW. A param group can set ``use_muon`` True or False
to choose the rule of its parameters, for example ``use_muon=False`` for the
embedding and the head.

The matrix step, for each matrix W of (m, n), with the options of its param group:

1. The repair of the inputs: a non-finite momentum value becomes 0, and a non-finite
   gradient value becomes the momentum value.
2. M ← β·M + (1 − β)·G, then the Nesterov combine N = (1 − β)·G + β·M.
3. F = NS(N): the Newton-Schulz iteration with the robust scaling of Mockingbird: the
   S4 normalization and a certified schedule of ``mockingbird.schedules``
   (``ns_schedule``: CERT6_ROBUST, 6 steps, the preset, CERT7_ROBUST, 7 steps, or
   CERT8_ROBUST, 8 steps).
4. NorMuon: each index of the long side gets the scale rsqrt(v), with v the running
   mean (β2) of the squares along the short side, and the update keeps the norm of F.
5. U = 0.2·sqrt(max(m, n))·NorMuon(F). The scale gives U the RMS of an AdamW update,
   thus ``lr`` has the scale of an AdamW learning rate.
6. The non-finite values of U become 0, then W ← W·(1 − lr·wd) (with ``cautious``, only
   where W·U >= 0), and W ← W − lr·U.

The vector step: AdamW at ``lr·adamw_lr_ratio``, with ``adamw_betas``, ``adamw_eps``
and the decoupled decay ``adamw_weight_decay``. A learning rate scheduler changes
``lr`` of a group, thus the two rates follow it.

The defaults are the best settings of the tuning runs of Mockingbird: the matrix step
above with no matrix decay, and for the vectors AdamW at the rate of the matrices
with β (0.9, 0.95), ε 1e-20 and the decay 2.2e-5. The evidence, as the change of the
eval loss of one switch against these defaults:

- On a synthetic catalog task of a small transformer (10 000 steps, batch 4 096):
  NorMuon off +0.10, Nesterov off +0.047, the Frobenius NS input +0.018, β 0.98 +0.30
  (β 0.85 to 0.95 flat), and a cautious matrix decay of 5e-5 −0.007 (noise). At 2 000
  steps, AdamW on the embedding in place of the matrix step gives +0.105.
- On SmolLM-135M with DCLM text (2.7 B tokens, batch 131 k tokens, a cosine schedule
  to 0.1 of the peak): lr 1e-3, 2e-3 and 4e-3 give 3.2341, 3.2296 and 3.2309, and these
  defaults need 1.46 to 1.88 times fewer tokens than AdamW at 2e-3 to each val loss
  from 4.0 to 3.3.

These runs are older than CERT6_ROBUST. The catalog runs had a 5-step Polar Express
schedule or an earlier certified 6-step schedule, and the DCLM runs had that earlier
6-step schedule. Each run had the fp16 body with the fp8 split in each step.
CERT6_ROBUST lifts the tail more: each normalized singular value of 1.18e-3 or more
gets 0.99 or more, against 3.54e-3 before. No training run compares the two
schedules.

The NS options. ``ns_schedule`` "cert6" (the preset) gives CERT6_ROBUST, "cert7"
gives CERT7_ROBUST and "cert8" gives CERT8_ROBUST. The longer schedules lift the tail
more (the edges 5.02e-4 and 2.43e-4), at 1.16 and 1.32 times the NS time: on 1 024
rows of DeepSeek-V3 gradients at a short side of 7168, the first-order loss of the
step falls from 0.83 % to 0.13 % and 0.04 %. No training run measures CERT7 or CERT8.
``ns_residual_steps`` is the number of first steps of the kernel NS with the fp8
split storage of X. None (the preset) gives the split in each step, the configuration
of the certificate. Fewer steps take less time, with measured errors only: on a steep
spectrum at 1024 × 4096, the CPU form of the kernel specification gives 1.9 (CERT6),
2.5 (CERT7) and 2.8 (CERT8) times the error of the split in each step with 3 residual
steps. The torch path ignores it.

The two paths of the matrix step (``backend``):

- "kernels": the kernels of ``mockingbird.kernels`` for all the matrices of one device
  and one dtype pair: one launch of the momentum pack, one of the gather, the levels of
  the fp16 NS (Triton levels, and the Gluon WS levels where they apply, with the fp8
  split storage of X), two launches of the NorMuon epilogue and one of the apply. It
  needs a CUDA device of sm_90 or a subsequent architecture and Triton 3.8 or a
  subsequent version, fp32 or bf16 params, and fp32, bf16 or fp16 gradients.
- "torch": the functions of ``mockingbird.functional`` on any device. The NS is the
  exact polynomial in IEEE fp32.
- "auto" (the preset): "kernels" where the device and the dtypes permit it, else
  "torch". A plan that the kernels refuse (a shape that a kernel does not take)
  also gives "torch", with one warning.

The state of each matrix is ``momentum_buffer`` (fp32, the shape of the param) and
``normuon_v`` (fp32, (m, 1) for m >= n, else (1, n)). The state of each vector is the
state of the torch AdamW: ``step``, ``exp_avg`` and ``exp_avg_sq``.
:meth:`Mockingbird.load_state_dict` keeps the matrix state in fp32 (torch casts each
floating state to the dtype of its param).

The limits: dense gradients only. The kernel plans hold the param storages: after
``param.data = ...`` the next step builds new plans. A model with DTensor params
(FSDP2) is not supported. DDP is supported: each rank steps its full params.

Public names: :class:`Mockingbird`, :data:`BACKENDS`.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch

import mockingbird.functional as functional
from mockingbird.schedules import CERTIFIED, Schedule

__all__ = ["BACKENDS", "Mockingbird"]

#: The values of the argument ``backend``.
BACKENDS = ("auto", "kernels", "torch")
# The state keys of a matrix: fp32 by design (load_state_dict keeps them).
_MATRIX_STATE = ("momentum_buffer", "normuon_v")
# The dtypes of the kernel path: the params of ApplyPlan, the gradients of MomentumPack.
_KERNEL_PARAM_DTYPES = (torch.float32, torch.bfloat16)
_KERNEL_GRAD_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
# The oldest Triton of the kernels.
_MIN_TRITON = (3, 8)

ParamsT = Iterable[torch.Tensor] | Iterable[dict[str, Any]]


# ── Helpers ─────────────────────────────────────────────────────────────────


def _matrix_shape(param: torch.Tensor) -> tuple[int, int]:
    """Give (rows, cols) of the matrix view of a param: (shape[0], numel / shape[0])."""
    rows = int(param.shape[0])
    return rows, param.numel() // rows


def _triton_ok() -> bool:
    """Give True if Triton 3.8 or a subsequent version can be imported."""
    try:
        import triton
    except ImportError:
        return False
    parts = triton.__version__.split(".")[:2]
    try:
        version = tuple(int(part) for part in parts)
    except ValueError:
        return False
    return version >= _MIN_TRITON


def _kernels_take(
    device: torch.device, param_dtype: torch.dtype, grad_dtype: torch.dtype
) -> str | None:
    """Give None if the kernel path can run a bucket, else the reason why not."""
    if device.type != "cuda":
        return f"the params are on {device}, and the kernels need a CUDA device"
    major, minor = torch.cuda.get_device_capability(device)
    if major < 9:
        return (
            f"{device} is sm_{major}{minor}, and the kernels need sm_90 or a "
            "subsequent architecture"
        )
    if not _triton_ok():
        return "the kernels need Triton 3.8 or a subsequent version"
    if param_dtype not in _KERNEL_PARAM_DTYPES:
        return f"the kernels take fp32 or bf16 params, got {param_dtype}"
    if grad_dtype not in _KERNEL_GRAD_DTYPES:
        return f"the kernels take fp32, bf16 or fp16 gradients, got {grad_dtype}"
    return None


def _check_unit_interval(name: str, value: float) -> float:
    """Give ``value`` as a float if it is in [0, 1).

    Raises:
        ValueError: If ``value`` is not a finite number in [0, 1)
    """
    value = float(value)
    if not (math.isfinite(value) and 0.0 <= value < 1.0):
        raise ValueError(f"{name} must be in [0, 1), got {value}")
    return value


def _check_non_negative(name: str, value: float) -> float:
    """Give ``value`` as a float if it is finite and 0 or more.

    Raises:
        ValueError: If ``value`` is negative or not finite
    """
    value = float(value)
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f"{name} must be finite and 0 or more, got {value}")
    return value


def _check_group(group: dict[str, Any]) -> None:
    """Do a check of the options of one param group (the defaults included).

    Raises:
        ValueError: If an option is not valid (the message names it)
    """
    _check_non_negative("lr", group["lr"])
    _check_unit_interval("momentum", group["momentum"])
    _check_unit_interval("beta2", group["beta2"])
    _check_non_negative("weight_decay", group["weight_decay"])
    _check_non_negative("adamw_lr_ratio", group["adamw_lr_ratio"])
    _check_non_negative("adamw_eps", group["adamw_eps"])
    _check_non_negative("adamw_weight_decay", group["adamw_weight_decay"])
    betas = group["adamw_betas"]
    if not (isinstance(betas, (tuple, list)) and len(betas) == 2):
        raise ValueError(f"adamw_betas must be a pair (beta1, beta2), got {betas!r}")
    for index, beta in enumerate(betas):
        _check_unit_interval(f"adamw_betas[{index}]", beta)
    if not isinstance(group["cautious"], bool):
        raise ValueError(f"cautious must be True or False, got {group['cautious']!r}")
    if group["use_muon"] not in (None, True, False):
        raise ValueError(
            f"use_muon must be None (by the dimensions), True or False, got "
            f"{group['use_muon']!r}"
        )


# ── The kernel plans of one bucket ──────────────────────────────────────────


class _KernelStep:
    """The kernel plans of the matrix step of one fixed list of params on one device.

    The params of one shape are one shape group, in the order of the list. The
    momentum pack writes the Nesterov combine of param i into ``arena`` at
    ``offsets[i]``, the gather copies each one into the stack of its group, the fp16
    NS orthogonalizes each group, the epilogue writes U of param i into ``update`` at
    ``offsets[i]``, and the apply steps the params. The fp32 wire keeps the Nesterov
    combine and U with no rounding.

    The plans bind the gradients, the momenta and the NorMuon states by address at each
    call, thus new tensors need no new plan. The apply plan holds the param views.

    Raises:
        ValueError: If a kernel plan refuses the layout (a shape that it does not take)
    """

    def __init__(
        self,
        params: Sequence[torch.Tensor],
        device: torch.device,
        grad_dtype: torch.dtype,
        use_normuon: bool,
        sm_budget: int | None,
        schedule: Schedule,
        residual_steps: int,
    ) -> None:
        """Build the five plans and the three buffers. O(params) host work.

        ``schedule`` and ``residual_steps`` go to the fp16 NS plan
        (``GroupedNewtonSchulzFp16``).
        """
        from mockingbird.kernels import (
            ApplyPiece,
            ApplyPlan,
            GatherPiece,
            GroupedNewtonSchulzFp16,
            MomentumPack,
            NSGroupSpec,
            PackPiece,
            ResidentGroup,
            ResidentPlan,
            ScatterPiece,
        )
        from mockingbird.kernels._launch import device_sms

        f32 = torch.float32
        self.shapes = [_matrix_shape(p) for p in params]
        self.offsets = list(
            itertools.accumulate((r * c for r, c in self.shapes), initial=0)
        )
        total = self.offsets[-1]
        by_shape: dict[tuple[int, int], list[int]] = {}
        for index, shape in enumerate(self.shapes):
            by_shape.setdefault(shape, []).append(index)
        # The order of the NorMuon states and their beta2: the groups, then their items.
        self.item_order = [i for members in by_shape.values() for i in members]
        gather, scatter = [], []
        for group, ((rows, cols), members) in enumerate(by_shape.items()):
            for item, index in enumerate(members):
                ranges = ((0, rows), (0, cols))
                gather.append(
                    GatherPiece(group, item, ranges, "arena", self.offsets[index])
                )
                scatter.append(
                    ScatterPiece(group, item, ranges, "local", self.offsets[index])
                )
        budget = device_sms(device) if sm_budget is None else int(sm_budget)
        self.use_normuon = use_normuon
        self.pack = MomentumPack(
            self.shapes,
            [
                PackPiece(i, 0, (r, c), (c, 1), self.offsets[i])
                for i, (r, c) in enumerate(self.shapes)
            ],
            max(total, 1),
            device=device,
            grad_dtype=grad_dtype,
            state_dtype=f32,
            wire_dtype=f32,
            sm_budget=budget,
        )
        self.resident = ResidentPlan(
            [ResidentGroup(r, c, len(m)) for (r, c), m in by_shape.items()],
            gather,
            scatter,
            device=device,
            state_dtype=f32,
            wire_dtype=f32,
            ns_dtype=f32,
            use_normuon=use_normuon,
            sm_budget=budget,
        )
        self.ns = GroupedNewtonSchulzFp16(
            [NSGroupSpec(r, c, len(m)) for (r, c), m in by_shape.items()],
            g_dtype=f32,
            out_dtype=f32,
            scaling="robust",
            sm_budget=budget,
            device=device,
            residual_steps=residual_steps,
            schedule=schedule,
        )
        self.apply = ApplyPlan(
            [
                ApplyPiece(p.view(r, c), self.offsets[i], 0, i)
                for i, (p, (r, c)) in enumerate(zip(params, self.shapes, strict=True))
            ],
            sm_budget=budget,
        )
        self.arena = torch.empty(max(total, 1), dtype=f32, device=device)
        self.stack = torch.empty(
            max(self.resident.stack_numel, 1), dtype=f32, device=device
        )
        self.update = torch.empty(max(total, 1), dtype=f32, device=device)

    def __call__(
        self,
        params: Sequence[torch.Tensor],
        states: Sequence[dict],
        groups: Sequence[dict],
        counts: torch.Tensor,
        tripwire: torch.Tensor,
    ) -> None:
        """Do the matrix step of the params of the plan. No host synchronization.

        O(params) host work, and the device work of the six stages.
        """
        grads = [
            p.grad.view(r, c)
            if p.grad.is_contiguous()
            else p.grad.contiguous().view(r, c)
            for p, (r, c) in zip(params, self.shapes, strict=True)
        ]
        momenta = [
            s["momentum_buffer"].view(r, c)
            for s, (r, c) in zip(states, self.shapes, strict=True)
        ]
        betas = [float(g["momentum"]) for g in groups]
        self.pack(grads, momenta, betas, self.arena, counts, substitute_momentum=True)
        stacks = self.resident.gather(None, self.arena, self.stack)
        outputs = self.ns(stacks)
        if self.use_normuon:
            self.resident.epilogue(
                outputs,
                self.update,
                self.update,
                states=[states[i]["normuon_v"] for i in self.item_order],
                beta2=[float(groups[i]["beta2"]) for i in self.item_order],
                counts=counts,
            )
        else:
            self.resident.epilogue(outputs, self.update, self.update)
        lrs = [float(g["lr"]) for g in groups]
        self.apply(
            self.update,
            tripwire,
            lr=lrs,
            weight_decay=[
                lr * float(g["weight_decay"]) for lr, g in zip(lrs, groups, strict=True)
            ],
            cautious=[bool(g["cautious"]) for g in groups],
        )


# ── The optimizer ───────────────────────────────────────────────────────────


class Mockingbird(torch.optim.Optimizer):
    """Muon with NorMuon and the certified fp16 NS for matrices, AdamW for vectors.

    The module docstring gives the step and the evidence of the defaults. Each option
    except ``normuon``, ``ns_schedule``, ``ns_residual_steps``, ``backend`` and
    ``sm_budget`` is also an option of a param group.

    Args:
        params: The params, or the param groups (dicts with ``params`` and options)
        lr: The learning rate of the matrices, on the scale of an AdamW rate
        momentum: The β of the momentum of the matrices
        weight_decay: The decoupled weight decay of the matrices (times ``lr``)
        cautious: True for the decay of the matrices only where W·U >= 0
        beta2: The β2 of the NorMuon state
        adamw_lr_ratio: The rate of the vectors over ``lr``: the AdamW rate is
            ``lr·adamw_lr_ratio``
        adamw_betas: (β1, β2) of AdamW
        adamw_eps: The ε of AdamW
        adamw_weight_decay: The decoupled weight decay of the vectors (times their
            rate)
        use_muon: None (the preset): the matrix step for each param of 2 or more
            dimensions and AdamW for the others. True or False: the rule of each param
            of the group
        normuon: True (the preset) for NorMuon, False for the plain update
            0.2·sqrt(max(m, n))·F
        ns_schedule: The NS schedule, a key of ``mockingbird.schedules.CERTIFIED``:
            "cert6" (the preset), "cert7" or "cert8"
        ns_residual_steps: The first steps of the kernel NS with the fp8 split
            storage of X, from 0 to the steps of the schedule. None (the preset)
            gives the split in each step, the configuration of the certificate
        backend: One of :data:`BACKENDS` (the module docstring)
        sm_budget: The SMs that the kernels can use. None (the preset) gives all the
            SMs of the device. A run that overlaps the step with NCCL can give fewer

    Raises:
        ValueError: If an option is not valid (the message names it)
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 2e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        cautious: bool = False,
        beta2: float = 0.95,
        adamw_lr_ratio: float = 1.0,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-20,
        adamw_weight_decay: float = 2.2e-5,
        *,
        use_muon: bool | None = None,
        normuon: bool = True,
        ns_schedule: str = "cert6",
        ns_residual_steps: int | None = None,
        backend: str = "auto",
        sm_budget: int | None = None,
    ) -> None:
        """Do a check of the options and make the param groups."""
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        if not isinstance(normuon, bool):
            raise ValueError(f"normuon must be True or False, got {normuon!r}")
        if not isinstance(ns_schedule, str) or ns_schedule not in CERTIFIED:
            raise ValueError(
                f"ns_schedule must be one of {tuple(CERTIFIED)}, got {ns_schedule!r}"
            )
        steps = len(CERTIFIED[ns_schedule])
        if ns_residual_steps is not None and (
            isinstance(ns_residual_steps, bool)
            or not isinstance(ns_residual_steps, int)
            or not 0 <= ns_residual_steps <= steps
        ):
            raise ValueError(
                f"ns_residual_steps must be None or an int from 0 to {steps} (the "
                f"steps of {ns_schedule}), got {ns_residual_steps!r}. Give None for "
                "the split in each step"
            )
        if sm_budget is not None and (
            isinstance(sm_budget, bool) or int(sm_budget) < 1
        ):
            raise ValueError(f"sm_budget must be None or 1 or more, got {sm_budget!r}")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            cautious=cautious,
            beta2=beta2,
            adamw_lr_ratio=adamw_lr_ratio,
            adamw_betas=tuple(adamw_betas),
            adamw_eps=adamw_eps,
            adamw_weight_decay=adamw_weight_decay,
            use_muon=use_muon,
        )
        _check_group(defaults)
        super().__init__(params, defaults)
        self.normuon = normuon
        self.ns_schedule = ns_schedule
        self.schedule: Schedule = CERTIFIED[ns_schedule]
        # The kernel steps with the fp8 split: None gives each step.
        self.ns_residual_steps: int = (
            steps if ns_residual_steps is None else ns_residual_steps
        )
        self.backend = backend
        self.sm_budget = None if sm_budget is None else int(sm_budget)
        # (device, param dtype, grad dtype) -> (the key of the param list, its plans).
        self._plans: dict[tuple, tuple[tuple, _KernelStep]] = {}
        # The keys of the param lists that the kernels refused.
        self._refused: set[tuple] = set()
        # device -> the two input counters, and the counter of non-finite update values.
        self._counts: dict[torch.device, torch.Tensor] = {}
        self._tripwire: dict[torch.device, torch.Tensor] = {}

    # ── The rule of a param ──

    @staticmethod
    def _is_matrix(param: torch.Tensor, group: dict[str, Any]) -> bool:
        """Give True if ``param`` gets the matrix step (the module docstring).

        Raises:
            ValueError: If the group sets use_muon=True for a param of fewer than 2
                dimensions
        """
        use_muon = group["use_muon"]
        if use_muon is None:
            return param.ndim >= 2
        if use_muon and param.ndim < 2:
            raise ValueError(
                f"use_muon=True needs params of 2 or more dimensions, got a param of "
                f"shape {tuple(param.shape)}. Put it in a group with use_muon=False"
            )
        return bool(use_muon)

    def _counters(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Give the input and update counters of a device, made at the first use."""
        if device not in self._counts:
            self._counts[device] = torch.zeros(2, dtype=torch.int64, device=device)
            self._tripwire[device] = torch.zeros(1, dtype=torch.int64, device=device)
        return self._counts[device], self._tripwire[device]

    def nonfinite_counts(self) -> dict[str, int]:
        """Give the non-finite values that the steps repaired, summed over the devices.

        "momentum_and_state" counts the momentum and NorMuon state values set to 0 (one
        counter), "gradient" the gradient values replaced by the momentum, and "update"
        the update values set to 0. It synchronizes the host.
        """
        state = sum(int(c[0]) for c in self._counts.values())
        gradient = sum(int(c[1]) for c in self._counts.values())
        update = sum(int(t[0]) for t in self._tripwire.values())
        return {"momentum_and_state": state, "gradient": gradient, "update": update}

    # ── The step ──

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        """Do one step of each param that has a gradient.

        Args:
            closure: A function that computes the loss again and gives it, or None

        Returns:
            The loss of ``closure``, or None

        Raises:
            ValueError: If a gradient is sparse, or backend="kernels" and a bucket of
                matrices cannot run on the kernels (the message gives the reason)
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        buckets: dict[tuple, list[tuple[torch.Tensor, dict]]] = {}
        vectors: list[tuple[torch.Tensor, dict]] = []
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None or param.numel() == 0:
                    continue
                if param.grad.is_sparse:
                    raise ValueError(
                        "Mockingbird takes dense gradients only, got a sparse gradient "
                        f"for a param of shape {tuple(param.shape)}"
                    )
                if self._is_matrix(param, group):
                    key = (param.device, param.dtype, param.grad.dtype)
                    buckets.setdefault(key, []).append((param, group))
                else:
                    vectors.append((param, group))
        for (device, param_dtype, grad_dtype), items in buckets.items():
            if self._uses_kernels(device, param_dtype, grad_dtype):
                if self._kernel_step(device, param_dtype, grad_dtype, items):
                    continue
            self._torch_step(device, items)
        for param, group in vectors:
            self._adamw_step(param, group)
        return loss

    def _uses_kernels(
        self, device: torch.device, param_dtype: torch.dtype, grad_dtype: torch.dtype
    ) -> bool:
        """Give True if a bucket of matrices goes to the kernels.

        Raises:
            ValueError: If backend="kernels" and the kernels cannot take the bucket
        """
        if self.backend == "torch":
            return False
        reason = _kernels_take(device, param_dtype, grad_dtype)
        if reason is not None and self.backend == "kernels":
            raise ValueError(
                f"backend='kernels' cannot run this step: {reason}. Use "
                "backend='auto' or 'torch'"
            )
        return reason is None

    def _matrix_state(self, param: torch.Tensor) -> dict[str, torch.Tensor]:
        """Give the state of a matrix, with zero fp32 tensors at the first step."""
        state = self.state[param]
        if "momentum_buffer" not in state:
            rows, cols = _matrix_shape(param)
            state["momentum_buffer"] = torch.zeros(
                param.shape, dtype=torch.float32, device=param.device
            )
            state["normuon_v"] = torch.zeros(
                functional.normuon_shape(rows, cols),
                dtype=torch.float32,
                device=param.device,
            )
        return state

    def _kernel_step(
        self,
        device: torch.device,
        param_dtype: torch.dtype,
        grad_dtype: torch.dtype,
        items: Sequence[tuple[torch.Tensor, dict]],
    ) -> bool:
        """Do the matrix step of one bucket on the kernels, or give False on a refusal.

        A new param list (another set of params with gradients, or a new storage)
        builds new plans, O(params) host work and the compile of new variants.
        """
        params = [p for p, _ in items]
        groups = [g for _, g in items]
        list_key = (self.normuon,) + tuple(
            (id(p), p.data_ptr(), tuple(p.shape)) for p in params
        )
        if list_key in self._refused:
            return False
        bucket = (device, param_dtype, grad_dtype)
        cached = self._plans.get(bucket)
        if cached is None or cached[0] != list_key:
            if not all(p.is_contiguous() for p in params):
                return self._refuse(list_key, "a param is not contiguous")
            try:
                plans = _KernelStep(
                    params,
                    device,
                    grad_dtype,
                    self.normuon,
                    self.sm_budget,
                    self.schedule,
                    self.ns_residual_steps,
                )
            except ValueError as exc:
                return self._refuse(list_key, str(exc))
            self._plans[bucket] = (list_key, plans)
        plans = self._plans[bucket][1]
        states = [self._matrix_state(p) for p in params]
        counts, tripwire = self._counters(device)
        plans(params, states, groups, counts, tripwire)
        return True

    def _refuse(self, list_key: tuple, reason: str) -> bool:
        """Keep a param list for the torch path, with one warning. Give False."""
        self._refused.add(list_key)
        warnings.warn(
            f"Mockingbird runs a bucket of matrices on the torch path: {reason}",
            RuntimeWarning,
            stacklevel=4,
        )
        return False

    def _torch_step(
        self, device: torch.device, items: Sequence[tuple[torch.Tensor, dict]]
    ) -> None:
        """Do the matrix step of one bucket with ``mockingbird.functional``.

        The momentum of each param first, then the NS of each shape group as one stack,
        then the update and the apply of each param, the order of the kernel path.
        O(params) launches, and the NS of each group.

        Raises:
            ValueError: If a param is not contiguous (its matrix view needs it)
        """
        counts, tripwire = self._counters(device)
        nesterov: list[torch.Tensor] = []
        for param, group in items:
            if not param.is_contiguous():
                raise ValueError(
                    f"the matrix step needs contiguous params, got a param of shape "
                    f"{tuple(param.shape)} with strides {param.stride()}. Make it "
                    "contiguous before the optimizer gets it"
                )
            rows, cols = _matrix_shape(param)
            state = self._matrix_state(param)
            momentum = state["momentum_buffer"].view(rows, cols)
            grad = functional.finite_gradient_(
                param.grad.reshape(rows, cols), momentum, counts
            )
            nesterov.append(
                functional.momentum_(grad, momentum, float(group["momentum"]))
            )
        by_shape: dict[tuple[int, int], list[int]] = {}
        for index, (param, _) in enumerate(items):
            by_shape.setdefault(_matrix_shape(param), []).append(index)
        outputs: list[torch.Tensor | None] = [None] * len(items)
        for members in by_shape.values():
            stack = functional.newton_schulz(
                torch.stack([nesterov[i] for i in members]), self.schedule
            )
            for slot, index in enumerate(members):
                outputs[index] = stack[slot]
        for (param, group), ortho in zip(items, outputs, strict=True):
            state = self.state[param]
            v = state["normuon_v"] if self.normuon else None
            update = functional.scaled_update(ortho, v, float(group["beta2"]), counts)
            lr = float(group["lr"])
            functional.apply_update_(
                param.view(update.shape),
                update,
                lr=lr,
                weight_decay=lr * float(group["weight_decay"]),
                cautious=bool(group["cautious"]),
                counters=tripwire,
            )

    def _adamw_step(self, param: torch.Tensor, group: dict[str, Any]) -> None:
        """Do the AdamW step of one vector, with the state of torch AdamW. O(numel)."""
        state = self.state[param]
        if "step" not in state:
            state["step"] = torch.tensor(0.0, dtype=torch.float32)
            state["exp_avg"] = torch.zeros_like(
                param, memory_format=torch.preserve_format
            )
            state["exp_avg_sq"] = torch.zeros_like(
                param, memory_format=torch.preserve_format
            )
        beta1, beta2 = group["adamw_betas"]
        functional.adamw_(
            param,
            param.grad,
            state["exp_avg"],
            state["exp_avg_sq"],
            state["step"],
            lr=float(group["lr"]) * float(group["adamw_lr_ratio"]),
            beta1=float(beta1),
            beta2=float(beta2),
            eps=float(group["adamw_eps"]),
            weight_decay=float(group["adamw_weight_decay"]),
        )

    # ── The state ──

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Add a param group, with a check of its options (``torch.optim.Optimizer``).

        The constructor of ``torch.optim.Optimizer`` adds each group with this method,
        thus each group gets the check.

        Raises:
            ValueError: If an option of the group is not valid
        """
        super().add_param_group(param_group)
        _check_group(self.param_groups[-1])

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load a state of :meth:`state_dict`, and keep the matrix state in fp32.

        Torch casts each floating state tensor to the dtype of its param. The momentum
        and the NorMuon state of a matrix stay fp32, with the saved values. The kernel
        plans bind the new tensors at the next step. O(state).
        """
        saved = {
            param_id: {key: state[key] for key in _MATRIX_STATE if key in state}
            for param_id, state in state_dict["state"].items()
        }
        super().load_state_dict(state_dict)
        saved_ids = itertools.chain.from_iterable(
            group["params"] for group in state_dict["param_groups"]
        )
        params = itertools.chain.from_iterable(
            group["params"] for group in self.param_groups
        )
        for param_id, param in zip(saved_ids, params, strict=True):
            for key, value in saved.get(param_id, {}).items():
                self.state[param][key] = value.to(
                    device=param.device, dtype=torch.float32, copy=True
                )
