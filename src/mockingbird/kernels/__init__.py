"""Muon optimizer kernels: the Newton-Schulz iteration and the stages around it.

Muon replaces the momentum of each weight matrix with an orthogonal matrix near
it. The Newton-Schulz (NS) iteration gives this matrix. The kernels of this
package do the stages of the routed Muon step:

- The momentum, Nesterov and the pack into the send buffer
- The gather of each shape group, NS, and the NorMuon epilogue
- The apply: the non-finite count, the weight decay and the update.

The bit contract. The module docstring of each kernel gives its contract: the
torch operations whose bits it gives, and their rounding points.
``mockingbird.functional`` holds the torch form of the momentum, the NorMuon
epilogue and the apply. The tests compare each kernel with a torch specification
in ``tests/common/``: the routed step, the bf16 NS iteration and the fp16 NS
iteration. The fp16 NS has a different contract for each of its two scalings,
"default" and "robust": the bits of its own specification, and a bound on its
error against an fp64 iteration.

The requirements:

- Triton 3.8 or a subsequent version, and a CUDA device. A tensor that is not on
  a CUDA device gives a ``ValueError``. The caller keeps its torch path for the
  CPU.
- sm_90 for the kernels that use the Tensor Memory Accelerator (TMA) or Gluon.

The SM budget. Each launcher takes ``sm_budget``: the number of SMs that the
caller can count on as free. None gives the preset ``DEFAULT_SM_BUDGET`` (116 of
the 132 SMs of an H200). It leaves 16 SMs for the communication kernels. A budget
of the SM count of the device or more gives all the SMs. The budget never changes
the bits.

The stream. NCCL needs SMs with no other CTA. Thus each stage plan launches in
``mockingbird.sm_partition.partition_scope``: on a partition of ``sm_budget`` SMs, and
the other SMs stay empty. With ``partition=False`` the plan launches on the current
stream, and its CTAs spread over all the SMs. The stream never changes the bits.

The streams. A plan holds counters in device memory. Do not launch one plan on
two streams at the same time.

The memory. Each plan gives ``device_bytes``: the device memory of its tables,
scratch and counters. The docstring of each plan tells which buffers the caller
gives, and their sizes. The two NS plans take ``workspace="caller"``: each call
then gets its arenas in an ``NSWorkspace``, and the plan keeps no reference to
them. ``ApplyPlan`` keeps its targets. If a param gets a new storage, the caller
builds a new plan.
"""

from __future__ import annotations

from mockingbird.kernels import newton_schulz as _newton_schulz
from mockingbird.kernels import newton_schulz_fp16 as _newton_schulz_fp16
from mockingbird.kernels._launch import DEFAULT_SM_BUDGET
from mockingbird.kernels.apply import ApplyPiece, ApplyPlan
from mockingbird.kernels.momentum import MomentumPack, PackPiece
from mockingbird.kernels.newton_schulz import (
    GroupedNewtonSchulz,
    NSGroupSpec,
    NSWorkspace,
    ns_coefficients,
    orthogonalize,
    warmup_orthogonalize,
)
from mockingbird.kernels.newton_schulz_fp16 import (
    GroupedNewtonSchulzFp16,
    orthogonalize_fp16,
)
from mockingbird.kernels.resident import (
    GatherPiece,
    ResidentGroup,
    ResidentPlan,
    ScatterPiece,
)

__all__: list[str] = [
    "DEFAULT_SM_BUDGET",
    "ApplyPiece",
    "ApplyPlan",
    "GatherPiece",
    "GroupedNewtonSchulz",
    "GroupedNewtonSchulzFp16",
    "MomentumPack",
    "NSGroupSpec",
    "NSWorkspace",
    "PackPiece",
    "ResidentGroup",
    "ResidentPlan",
    "ScatterPiece",
    "freeze_plans",
    "ns_coefficients",
    "orthogonalize",
    "orthogonalize_fp16",
    "warmup_orthogonalize",
]


def freeze_plans(frozen: bool = True) -> None:
    """Set the freeze of the plan caches of the two NS functions.

    Each NS module has one cache: :func:`orthogonalize` and
    :func:`orthogonalize_fp16`. The freeze applies to the two caches, thus a call of
    one function cannot make a new plan inside a training step. O(plans).

    Args:
        frozen: True to refuse a new plan and a new compiled variant, False to let
            them occur
    """
    _newton_schulz.freeze_plans(frozen)
    _newton_schulz_fp16.freeze_plans(frozen)
