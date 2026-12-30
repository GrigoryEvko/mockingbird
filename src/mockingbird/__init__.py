"""Mockingbird: Muon with NorMuon and a certified fp16 Newton-Schulz.

``mockingbird.Mockingbird`` (``mockingbird.optimizer``) is the optimizer: Muon with
NorMuon and the certified fp16 Newton-Schulz for the matrices, and AdamW for the
vectors, in one ``torch.optim.Optimizer``.

The other modules:

``mockingbird.functional``
    The torch form of each stage of the step: the path of the optimizer on the CPU
    and on each device that the kernels do not take.

``mockingbird.schedules``
    The certified Newton-Schulz schedules (CERT6_ROBUST, CERT7_ROBUST,
    CERT8_ROBUST) and the constants of the step.

``mockingbird.kernels``
    The Triton and Gluon kernels of one Muon step: the momentum with Nesterov, the
    Newton-Schulz (NS) iteration in bf16 and in fp16, the NorMuon epilogue and the
    apply. They need Triton 3.8 or a subsequent version and a CUDA device.

``mockingbird.sm_partition``
    The green-context partitions that keep SMs free for the communication kernels.

The names load at their first use (PEP 562): ``import mockingbird`` imports no
Triton and compiles nothing.
"""

from __future__ import annotations

import importlib
import typing as tp

__version__ = "0.1.0"

# The module of each public name.
_LAZY: dict[str, str] = {"Mockingbird": "mockingbird.optimizer"}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> tp.Any:
    """Import the module of the public name ``name`` at its first use.

    Raises:
        AttributeError: If ``name`` is not a public name of the package
    """
    try:
        module_name = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """The names of the package, with the public names that did not load yet."""
    return sorted({*globals(), *_LAZY})
