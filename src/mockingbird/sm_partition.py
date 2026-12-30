"""A CUDA stream whose kernels run on a fixed number of SMs (an SM partition).

Why
---
During training, NCCL kernels run at the same time as the compute kernels. An NCCL
``SendRecv`` CTA of an H200 uses 640 threads, 96 registers for each thread (94 % of
the register file of an SM) and 116 KB of shared memory. Thus it can start only on
an SM that holds no other CTA. A grid limit (the ``sm_budget`` of the kernels) does
not keep SMs empty: the block scheduler puts the CTAs of a grid on all the SMs.

A green context of the CUDA driver keeps the kernels of its streams on a set of SMs.
The kernels of a partition stream of N SMs thus leave the other SMs of the device
empty for NCCL, which runs in the primary context. torch operations and cuBLAS calls
on the stream also stay on the N SMs.

How
---
:func:`sm_partition` makes the green context with
``cuDevSmResourceSplitByCount`` and the flag
``CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING`` (the ``cuda.bindings`` package).
With that flag the driver does not round the count up to its SM group (8 SMs on an
H200). It can still round an odd count up to an even count. If ``cuda.bindings`` or
that split is not available, the function uses ``torch.cuda.green_contexts``, which
rounds the count up to the SM group (116 becomes 120 on an H200). In the two cases,
the function reads back the SM count that the driver gave: :attr:`SmPartition.sm_count`.

The partitions stay for the life of the process, one for each device and requested
count, because a stream of a destroyed green context is not valid. Thus the cache
holds one entry for each distinct request.

Use
---
A kernel launches inside :func:`partition_scope`, and takes its grid from the count
that the scope gives. The scope orders the partition stream against the stream of
the caller, with no host synchronization::

    with partition_scope(sm_budget, device) as sm_count:
        kernel[(grid_from(sm_count),)](...)

:func:`sm_partition` gives the stream directly, for a caller that keeps its compute
on one partition stream. Such a caller must order that stream against its other
streams, as for each torch stream (``wait_stream``, ``record_stream``). A scope on
that stream does not change the stream.

The ``cuda.bindings`` package and ``torch.cuda.green_contexts`` load at the first
partition, not at the import of this module. The torch wheel for Linux requires
``cuda-bindings``.

Public names: :data:`DEFAULT_SM_BUDGET`, :class:`SmPartition`, :func:`sm_partition`,
:func:`partition_scope`, :func:`on_green_context`.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import torch

__all__ = [
    "DEFAULT_SM_BUDGET",
    "SmPartition",
    "on_green_context",
    "partition_scope",
    "sm_partition",
]

# The SMs of a kernel with sm_budget=None. An H200 has 132 SMs, thus 16 SMs stay
# empty for the NCCL kernels that run at the same time.
DEFAULT_SM_BUDGET = 116

# (device index, requested SMs) -> partition. One entry for each distinct request.
_PARTITIONS: dict[tuple[int, int], SmPartition] = {}
# (device index, stream handle) -> SM count, for the stream of each partition.
_STREAM_SMS: dict[tuple[int, int], int] = {}
_LOCK = threading.Lock()


@dataclass(frozen=True, eq=False)
class SmPartition:
    """A stream whose kernels run on ``sm_count`` SMs of ``device``.

    Attributes:
        stream: The stream of the partition. Its kernels use only the SMs of the
            partition
        device: The CUDA device
        requested: The SM count of the request
        sm_count: The SM count that the driver gave: ``requested`` or more
        device_sms: The SM count of the device
        method: "exact" (the driver split with no SM-group rounding), "torch" (the
            torch green context, rounded up to the SM group) or "full" (a request
            of all the SMs: a plain stream)
    """

    stream: torch.cuda.Stream
    device: torch.device
    requested: int
    sm_count: int
    device_sms: int
    method: str
    _handles: tuple[Any, ...] = field(default=(), repr=False)

    @property
    def free_sms(self) -> int:
        """Give the SMs of the device that the kernels of the partition never use."""
        return self.device_sms - self.sm_count


def _check_driver(result: Any, what: str) -> list[Any]:
    """Give the values of a ``cuda.bindings`` result after the check of its error.

    Raises:
        RuntimeError: If the call gave an error
    """
    from cuda.bindings import driver

    error, *values = result if isinstance(result, tuple) else (result,)
    if error != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            f"{what} gave {error!r}. An SM partition needs a CUDA driver of version "
            "12.4 or a subsequent version."
        )
    return values


def _driver_sm_count(context: Any) -> int:
    """Give the SM count of a green context of the driver.

    Raises:
        RuntimeError: If the driver call gives an error
    """
    from cuda.bindings import driver

    (resource,) = _check_driver(
        driver.cuGreenCtxGetDevResource(
            context, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        ),
        "cuGreenCtxGetDevResource",
    )
    return int(resource.sm.smCount)


def _split_flags(driver: Any) -> Any:
    """Give the flags enum of ``cuDevSmResourceSplitByCount``.

    cuda.bindings 12 names it ``CUdevSmResourceSplitByCount_flags``, and cuda.bindings
    13 names it ``CUdevSmResourceSplit_flags``. The two have the member
    ``CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING``.

    Raises:
        RuntimeError: If the module has neither name. Then :func:`_make_partition`
            uses the torch green context
    """
    for name in ("CUdevSmResourceSplit_flags", "CUdevSmResourceSplitByCount_flags"):
        flags = getattr(driver, name, None)
        if flags is not None:
            return flags
    raise RuntimeError(
        "cuda.bindings gives no flags enum of cuDevSmResourceSplitByCount (neither "
        "CUdevSmResourceSplit_flags nor CUdevSmResourceSplitByCount_flags)"
    )


def _exact_partition(num_sms: int, device: torch.device) -> tuple[Any, ...]:
    """Make a green context of ``num_sms`` SMs with no SM-group rounding.

    Returns:
        (the green context, the raw stream, the torch stream, the SMs that the
        driver gave)

    Raises:
        ImportError: If ``cuda.bindings`` is not installed
        RuntimeError: If a driver call gives an error, or the split gives more than
            one group
    """
    from cuda.bindings import driver

    sm_type = driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
    _check_driver(driver.cuInit(0), "cuInit")
    (handle,) = _check_driver(driver.cuDeviceGet(device.index), "cuDeviceGet")
    (resource,) = _check_driver(
        driver.cuDeviceGetDevResource(handle, sm_type), "cuDeviceGetDevResource"
    )
    flags = _split_flags(driver)
    groups, count, _ = _check_driver(
        driver.cuDevSmResourceSplitByCount(
            1,
            resource,
            int(flags.CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING),
            num_sms,
        ),
        "cuDevSmResourceSplitByCount",
    )
    if count != 1:
        raise RuntimeError(
            f"the driver made {count} SM groups for a request of {num_sms} SMs, not 1"
        )
    (description,) = _check_driver(
        driver.cuDevResourceGenerateDesc([groups[0]], 1), "cuDevResourceGenerateDesc"
    )
    (context,) = _check_driver(
        driver.cuGreenCtxCreate(
            description,
            handle,
            driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM,
        ),
        "cuGreenCtxCreate",
    )
    (raw,) = _check_driver(
        driver.cuGreenCtxStreamCreate(
            context, int(driver.CUstream_flags.CU_STREAM_NON_BLOCKING), 0
        ),
        "cuGreenCtxStreamCreate",
    )
    stream = torch.cuda.ExternalStream(int(raw), device=device)
    return context, raw, stream, _driver_sm_count(context)


def _torch_partition(num_sms: int, device: torch.device) -> tuple[Any, ...]:
    """Make a torch green context of ``num_sms`` SMs, rounded up to the SM group.

    Returns:
        (the green context, the torch stream, the SMs that the driver gave)

    Raises:
        RuntimeError: If torch cannot make the context, or nothing can read its SM
            count (torch before 2.15 needs ``cuda.bindings`` for that)
    """
    from torch.cuda.green_contexts import GreenContext

    context = GreenContext.create(num_sms=num_sms, device_id=device.index)
    count = getattr(context, "sm_count", None)
    if count is None:
        try:
            count = _driver_sm_count(context._green_ctx)
        except (AttributeError, ImportError) as error:
            raise RuntimeError(
                "torch made a green context, but this torch version does not give its "
                "SM count. Install the cuda.bindings package (pip install "
                "cuda-bindings) to read it."
            ) from error
    return context, context.Stream(), int(count)


def _cuda_device(device: torch.device | str | int | None) -> torch.device:
    """Give the CUDA device with its index, from ``device`` or the current device.

    Raises:
        ValueError: If ``device`` is not a CUDA device
    """
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"an SM partition needs a CUDA device, got {device}")
    if device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def sm_partition(
    num_sms: int, device: torch.device | str | int | None = None
) -> SmPartition:
    """Give a stream whose kernels run on ``num_sms`` SMs of ``device``, or more.

    The first call for a device and a count makes the green context. Each next call
    gives the same partition. O(1) after the first call.

    Args:
        num_sms: The SMs of the compute, at least 1. The other SMs of the device stay
            empty for NCCL. A count of the device SMs or more gives a plain stream
        device: The CUDA device, or None for the current device

    Returns:
        The partition. Its ``sm_count`` is the count that the driver gave: give it
        as the ``sm_budget`` of each kernel that runs on the stream

    Raises:
        ValueError: If ``num_sms`` is not a positive int, or ``device`` is not a CUDA
            device
        RuntimeError: If neither the driver split nor torch can make the partition
    """
    if isinstance(num_sms, bool) or not isinstance(num_sms, int) or num_sms < 1:
        raise ValueError(f"num_sms must be a positive int, got {num_sms!r}")
    device = _cuda_device(device)
    key = (device.index, num_sms)
    with _LOCK:
        partition = _PARTITIONS.get(key)
        if partition is None:
            partition = _PARTITIONS[key] = _make_partition(num_sms, device)
            stream_key = (device.index, partition.stream.cuda_stream)
            _STREAM_SMS[stream_key] = partition.sm_count
    return partition


@contextlib.contextmanager
def partition_scope(
    sm_budget: int | None = None,
    device: torch.device | str | int | None = None,
    partition: bool = True,
) -> Iterator[int]:
    """Run the kernels of a ``with`` block on a partition of ``sm_budget`` SMs.

    The block gets the SM count for its grids. The stream of the block is:

    - The current stream, if ``partition`` is False. The count is
      min(``sm_budget``, the device SMs), and the kernels spread over all the SMs.
    - The current stream, if it is the stream of an :func:`sm_partition`. The count
      is the count of that partition.
    - The current stream, if ``sm_budget`` is the device SMs or more. The count is
      the device SMs.
    - The current stream, during the capture of a CUDA graph. The count is
      min(``sm_budget``, the device SMs). A capture cannot change its stream. Thus
      the caller must capture on a partition stream to keep the SMs free, and must
      replay on that stream too.
    - If not, the stream of ``sm_partition(sm_budget, device)``. That stream waits
      for the current stream at the start. The current stream waits for that stream
      at the end, also after an exception. The scope does not synchronize the host.

    The allocation rule. Allocate each tensor that the caller will hold on the stream
    of the caller, before the scope. The caching allocator gives each block to the
    stream that allocated it. If the block allocates a tensor, and the caller then
    frees it while its own stream still reads it, the partition stream can use that
    memory again at the same time.

    Args:
        sm_budget: The SMs of the kernels, at least 1, or None for
            :data:`DEFAULT_SM_BUDGET`
        device: The CUDA device, or None for the current device
        partition: True (the preset) for a partition stream, False for the current
            stream

    Yields:
        The SM count for the grids of the block

    Raises:
        ValueError: If ``sm_budget`` is not a positive int, or ``device`` is not a
            CUDA device
        RuntimeError: If neither the driver split nor torch can make the partition.
            The message gives the two errors and the fix
    """
    device = _cuda_device(device)
    budget = DEFAULT_SM_BUDGET if sm_budget is None else sm_budget
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError(f"sm_budget must be a positive int or None, got {sm_budget!r}")
    device_sms = torch.cuda.get_device_properties(device).multi_processor_count
    count = min(budget, device_sms)
    if not partition:
        yield count
        return
    current = torch.cuda.current_stream(device)
    known = _STREAM_SMS.get((device.index, current.cuda_stream))
    if known is not None:
        yield known
        return
    if budget >= device_sms or torch.cuda.is_current_stream_capturing():
        yield count
        return
    target = sm_partition(budget, device).stream
    target.wait_stream(current)
    try:
        with torch.cuda.stream(target):
            yield _STREAM_SMS[(device.index, target.cuda_stream)]
    finally:
        current.wait_stream(target)


def on_green_context(stream: torch.cuda.Stream) -> bool:
    """Tell if the kernels of ``stream`` run in a green context, on a part of the SMs.

    The driver gives the answer (``cuStreamGetGreenCtx``), also for a green context
    that this module did not make. A stream of the primary context, for example the
    default stream, gives False. If ``cuda.bindings`` is not installed or the driver
    call fails, the function gives True. Thus a caller that must run on the full device
    changes to a stream of the primary context, which is always correct. O(1).
    """
    try:
        from cuda.bindings import driver
    except ImportError:
        return True
    error, context = driver.cuStreamGetGreenCtx(driver.CUstream(stream.cuda_stream))
    return error != driver.CUresult.CUDA_SUCCESS or int(context) != 0


def _make_partition(num_sms: int, device: torch.device) -> SmPartition:
    """Make the partition of one request: exact first, then torch.

    Raises:
        RuntimeError: If the two methods fail. The message gives the two errors
    """
    device_sms = torch.cuda.get_device_properties(device).multi_processor_count
    if num_sms >= device_sms:
        return SmPartition(
            torch.cuda.Stream(device=device),
            device,
            num_sms,
            device_sms,
            device_sms,
            "full",
        )
    # The primary context must exist before a green context of the device.
    torch.empty(1, device=device)
    torch.cuda.synchronize(device)
    try:
        context, raw, stream, count = _exact_partition(num_sms, device)
        return SmPartition(
            stream, device, num_sms, count, device_sms, "exact", (context, raw)
        )
    except (ImportError, RuntimeError) as exact_error:
        try:
            context, stream, count = _torch_partition(num_sms, device)
        except RuntimeError as torch_error:
            raise RuntimeError(
                f"no SM partition of {num_sms} SMs on {device}: the driver split gave "
                f"'{exact_error}', and torch gave '{torch_error}'. To correct this, "
                "use a CUDA driver of version 12.4 or a subsequent version with the "
                "cuda-bindings package, or give partition=False to run the kernels on "
                "the current stream. Then NCCL does not get empty SMs."
            ) from torch_error
        return SmPartition(
            stream, device, num_sms, count, device_sms, "torch", (context,)
        )
