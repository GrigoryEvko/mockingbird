"""Shared fixtures and GPU gating.

GPU tests are skipped at *runtime* based on ``torch.cuda.is_available()``, not
deselected via ``-m 'not gpu'``.  A plain ``pytest`` run therefore executes
everything the host can execute and reports the rest as visibly skipped.

This is a deliberate correction of the configuration these kernels came from,
which set ``addopts = "-m 'not gpu'"`` while marking its tests ``requires_gpu``.
Those never matched: ``not gpu`` was true for every test, so the GPU tests were
selected and then failed on CPU-only hosts.  ``--strict-markers`` in
pyproject.toml is the root-cause fix -- an unregistered marker is now a hard
collection error instead of a silent no-op.
"""

from __future__ import annotations

import pytest


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


CUDA_AVAILABLE = _cuda_available()


def _below_sm90() -> bool:
    """Give True if the CUDA device is older than sm_90."""
    if not CUDA_AVAILABLE:
        return False
    import torch

    return torch.cuda.get_device_capability() < (9, 0)


BELOW_SM90 = _below_sm90()
# The refusal of the fp16 NS kernels on a device older than sm_90
# (``mockingbird.kernels.newton_schulz_fp16._check_device``).
_SM90_REFUSAL = "the fp16 kernels use the wgmma instructions of sm_90"


def pytest_collection_modifyitems(config, items):
    if CUDA_AVAILABLE:
        return
    skip_gpu = pytest.mark.skip(reason="no CUDA device available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Report the sm_90 refusal of the fp16 kernels as a skip on an older device.

    The fp16 NS kernels refuse each device before sm_90 by design, with no fallback.
    Their GPU tests are spread over many parametrizations, thus this hook replaces a
    marker on each case: on a device older than sm_90, a test whose error holds the
    refusal is a skip. On an sm_90 device each such error stays a failure.
    """
    outcome = yield
    report = outcome.get_result()
    if (
        BELOW_SM90
        and report.failed
        and report.when in ("setup", "call")
        and call.excinfo is not None
        and _SM90_REFUSAL in str(call.excinfo.value)
    ):
        report.outcome = "skipped"
        report.longrepr = (
            str(item.path),
            item.location[1] or 0,
            "Skipped: the fp16 kernels need sm_90 or a subsequent architecture",
        )


@pytest.fixture(scope="session")
def device():
    import torch

    return torch.device("cuda")


@pytest.fixture(scope="session", autouse=True)
def _seed_everything():
    """Seed once per session.

    Per-test seeding would be stricter, but several tests here seed explicitly
    where the input distribution matters; a session-level default plus explicit
    local seeds is what the original suite did, and changing it would change
    which inputs the tolerances were calibrated against.
    """
    import random

    try:
        import numpy as np
        import torch
    except ImportError:
        return

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if CUDA_AVAILABLE:
        torch.cuda.manual_seed_all(42)
