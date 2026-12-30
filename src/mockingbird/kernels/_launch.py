"""Launch helpers of the Muon kernels: the SM budget, the grid and the block queue.

The SM budget. Each launcher takes ``sm_budget``: the number of SMs that the
caller can count on as free. During training, the communication kernels hold
some SMs. None gives the preset :data:`DEFAULT_SM_BUDGET` (116 of the 132 SMs of
an H200, :func:`resolve_sm_budget`). A budget of the SM count of the device or
more gives all the SMs. A grid of one program for each tile does not obey a
budget, because the block scheduler puts its CTAs on all the SMs. Thus on a plain
stream a launcher gives a kernel a grid of not more than ``sm_budget`` times the
CTAs that one SM holds (:func:`stream_grid`). Each program then does the tiles pid,
pid + grid, pid + 2·grid and so on. The result of a tile does not depend on its
program, thus the budget never changes the bits.

The full budget. When the budget includes all the SMs of the device
(:func:`full_budget`), a launcher can use one program for each tile and no block
queue. The block scheduler then starts the tiles in order. The grid of each kernel
comes from the timing below: for some kernels the grid of :func:`stream_grid` is
faster also at the full budget.

The block queue. A kernel with a tile loop can take its tiles from a counter in
device memory (:func:`queue_claim`). Each program claims the next chunk of
tiles when it is ready, thus the programs stay in the order of the tiles. The
queue is two int32 counters, zero before the launch. The last program sets them
to zero again (:func:`queue_done`), thus the next launch and the replay of a
CUDA graph start at zero. Two launches that share one queue must not run at the
same time.

No kernel of this package waits for a different CTA. Thus no kernel can stop
when a collective holds some of the SMs.

The stream of a stage kernel. An NCCL kernel can start only on an SM that holds no
other CTA: its CTA uses almost all the registers of an SM. The budget alone does not
keep an SM empty, because the block scheduler puts the CTAs of a grid on all the SMs.
Thus each stage plan takes ``partition``:

- True (the preset): the plan launches in ``mockingbird.sm_partition.partition_scope``.
  The kernels run on a partition of ``sm_budget`` SMs, and the other SMs stay empty.
- False: the plan launches on the current stream, with a grid of not more than
  ``sm_budget`` times the CTAs that one SM holds (:func:`stream_grid`). Then each SM
  gets CTAs, and NCCL waits for them. A CTA can start late while NCCL holds SMs.

The grid and the queue of a stage kernel come from a timing of each choice on an H200 at
116 SMs, in ms for one call:

| kernel | plain: queue, static | partition: queue, static, one program for each tile |
|---|---|---|
| momentum pack | 0.125, 0.117 | 0.125, 0.118, 0.117 |
| gather | 0.106, 0.111 | 0.107, 0.113, 0.105 |
| NorMuon reduction | 0.155, 0.153 | 0.152, 0.155, 0.148 |
| scale | 0.155, 0.154 | 0.155, 0.155, 0.154 |

On a partition, no CTA waits for NCCL, thus a kernel has one program for each tile and
no queue (:func:`tile_grid_stream`). On a plain stream, a CTA can start late while NCCL
holds SMs. Thus a kernel keeps the queue if the queue costs no time. The momentum pack
and the apply have a static split, because a queue costs 7 % and 3 %.

The tables. A grouped kernel reads sizes, offsets and pointers from an int64
table in device memory. The compiler does not know the alignment of such a
value, thus it does not vectorize the loads and the stores. A table holds each
offset divided by 16, and the kernel multiplies it by 16. :func:`carve` puts each
buffer of an arena on a boundary that keeps this rule. A tile table can have a
smaller unit: :func:`table_unit` gives the largest of 8, 4 and 2 that divides its
values. :func:`owner_index` gives the owner of each tile of a table.
:func:`upload` copies a table to the device with no host synchronization.

The checks. :func:`check_device` and :func:`check_dtype` do the device check and
the dtype checks of a stage plan.

The rounding. :func:`round_to` rounds an fp32 value in a kernel to a narrower
dtype, and gives it as fp32 again.

The borrowed buffers. A plan can keep host objects that refer to a buffer of the
caller from call to call, for example TMA descriptors. :func:`borrow` gives a
tensor at the address of the buffer that holds no reference to its storage. Thus
the caller can release the buffer, and the caching allocator can give its memory
to a different tensor.

Public names: :data:`DEFAULT_SM_BUDGET`, :func:`resolve_sm_budget`,
:func:`tile_grid_stream`, :func:`stage_grid`,
:func:`device_sms`, :func:`full_budget`, :func:`ctas_per_sm`,
:func:`kernel_occupancy`, :func:`stream_grid`, :func:`block_queue`,
:func:`queue_claim`, :func:`queue_done`, :data:`ARENA_ALIGN`, :func:`carve`,
:data:`TABLE_UNITS`, :data:`INT32_LIMIT`, :func:`table_unit`, :func:`owner_index`,
:func:`tensor_key`, :func:`upload`, :data:`TRITON_DTYPES`, :data:`SCALAR_DTYPES`,
:func:`check_device`, :func:`check_dtype`, :func:`round_to`, :func:`borrow`.
"""

from __future__ import annotations

import ctypes
import functools
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import torch
import triton
import triton.language as tl

from mockingbird.sm_partition import DEFAULT_SM_BUDGET, sm_partition

__all__ = [
    "ARENA_ALIGN",
    "DEFAULT_SM_BUDGET",
    "INT32_LIMIT",
    "SCALAR_DTYPES",
    "TABLE_UNITS",
    "TRITON_DTYPES",
    "block_queue",
    "borrow",
    "carve",
    "check_device",
    "check_dtype",
    "ctas_per_sm",
    "device_sms",
    "full_budget",
    "kernel_occupancy",
    "owner_index",
    "queue_claim",
    "queue_done",
    "resolve_sm_budget",
    "round_to",
    "stage_grid",
    "stream_grid",
    "table_unit",
    "tile_grid_stream",
    "tensor_key",
    "upload",
]

# Each buffer of an arena starts on a boundary of this number of elements
# (256 bytes in bf16). A multiple of 16 keeps the table rule of the module.
ARENA_ALIGN = 128

# The units of a tile table, the largest first (:func:`table_unit`).
TABLE_UNITS = (8, 4, 2)

# An offset that is less than this value fits in int32.
INT32_LIMIT = 2**31

# The floating-point dtypes of the stage plans, and their Triton dtypes.
TRITON_DTYPES = {
    torch.float32: tl.float32,
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
}

# The dtypes of a device tensor of scalars, for example lr or beta2.
SCALAR_DTYPES = (torch.float32, torch.float64)

# (id of the kernel, compile key) -> CTAs that one SM holds. One entry for each
# compiled variant, thus the size of the dict is the number of variants.
_OCCUPANCY: dict[tuple[int, Hashable], int] = {}


# ── SM budget ───────────────────────────────────────────────────────────────


def device_sms(device: torch.device | str | int) -> int:
    """Give the SM count of a CUDA device, from its properties. O(1)."""
    return torch.cuda.get_device_properties(torch.device(device)).multi_processor_count


def resolve_sm_budget(sm_budget: int | None) -> int:
    """Give the SM budget of a launch: ``sm_budget``, or the preset if it is None.

    Args:
        sm_budget: The SMs that the caller can count on as free, or None for
            :data:`DEFAULT_SM_BUDGET`

    Returns:
        The budget, at least 1. A budget larger than the device stays as it is.

    Raises:
        ValueError: If ``sm_budget`` is less than 1
    """
    if sm_budget is None:
        return DEFAULT_SM_BUDGET
    if sm_budget < 1:
        raise ValueError(
            "sm_budget must be at least 1, or None for the preset "
            f"{DEFAULT_SM_BUDGET}, got {sm_budget}"
        )
    return sm_budget


def full_budget(sm_budget: int, device: torch.device) -> bool:
    """Give True if ``sm_budget`` includes all the SMs of ``device``. O(1).

    Then a launcher can use one program for each tile and no block queue.
    """
    return sm_budget >= device_sms(device)


# ── Occupancy and grid ──────────────────────────────────────────────────────


@functools.cache
def _libcuda() -> ctypes.CDLL:
    """Give the CUDA driver library. Each CUDA installation has it."""
    return ctypes.CDLL("libcuda.so.1")


def ctas_per_sm(compiled: Any) -> int:
    """Give the CTAs of a compiled kernel that one SM holds at the same time.

    ``compiled`` is a compiled Triton or Gluon kernel, for example the result of
    ``JITFunction.warmup``. The function loads it (``_init_handles``) if necessary.
    The value comes from the occupancy calculator of the CUDA driver, which is the
    exact limit. The driver gets the warps of all the partitions of a
    warp-specialized kernel. In Triton 3.8 and 3.9, ``num_warps`` of the metadata
    holds that total. A metadata with a ``total_num_warps`` field gives the total
    from that field.

    Returns:
        The occupancy, at least 1

    Raises:
        RuntimeError: If the driver call fails
    """
    compiled._init_handles()
    metadata = compiled.metadata
    warps = getattr(metadata, "total_num_warps", None) or metadata.num_warps
    count = ctypes.c_int()
    result = _libcuda().cuOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(count),
        ctypes.c_void_p(compiled.function),
        ctypes.c_int(32 * int(warps)),
        ctypes.c_size_t(metadata.shared),
    )
    if result != 0:
        raise RuntimeError(
            "cuOccupancyMaxActiveBlocksPerMultiprocessor failed with CUresult "
            f"{result}. Make sure that the CUDA driver matches the toolkit of Triton."
        )
    return max(1, count.value)


def _compile_key(args: Sequence[object], kwargs: Mapping[str, object]) -> tuple:
    """Give a key of the compiled variant of a launch. O(arguments).

    Triton compiles one variant for each set of constexpr values and argument
    specializations. The key holds the keywords, and for each argument its dtype,
    its 16-byte alignment, or its value 1. A key that misses a specialization can
    give the occupancy of a different variant: that changes only the speed.
    """
    parts: list[object] = []
    for argument in args:
        # A TensorDescriptor holds its tensor in ``base``.
        descriptor_base = getattr(argument, "base", None)
        if isinstance(argument, torch.Tensor):
            aligned = argument.data_ptr() % 16 == 0
            parts.append((argument.dtype, argument.device.index, aligned))
        elif isinstance(descriptor_base, torch.Tensor):
            block_shape = tuple(getattr(argument, "block_shape", ()))
            parts.append(("descriptor", descriptor_base.dtype, block_shape))
        elif isinstance(argument, bool) or argument is None:
            parts.append(argument)
        elif isinstance(argument, int):
            parts.append(("int", argument == 1, argument % 16 == 0))
        else:
            parts.append(type(argument).__name__)
    keywords = tuple(
        sorted(
            (name, value if isinstance(value, Hashable) else repr(value))
            for name, value in kwargs.items()
        )
    )
    return tuple(parts), keywords


def kernel_occupancy(
    kernel: Any, args: Sequence[object], kwargs: Mapping[str, object]
) -> int:
    """Give the CTAs that one SM holds for the variant that these arguments compile.

    The first call for a key compiles the variant with ``kernel.warmup``. That
    call does not launch the kernel, thus it is safe during the capture of a
    CUDA graph. The result is in a cache.

    Args:
        kernel: A ``@triton.jit`` function
        args: The positional arguments of the launch
        kwargs: The constexpr and launch keywords of the launch

    Returns:
        The occupancy, at least 1
    """
    cache_key = (id(kernel), _compile_key(args, kwargs))
    occupancy = _OCCUPANCY.get(cache_key)
    if occupancy is None:
        compiled = kernel.warmup(*args, grid=(1,), **kwargs)
        occupancy = _OCCUPANCY[cache_key] = ctas_per_sm(compiled)
    return occupancy


def stream_grid(tiles: int, sm_budget: int, occupancy: int) -> int:
    """Give the grid of a kernel with a tile loop: min(tiles, budget × occupancy).

    The kernel must loop over its tiles (pid, pid + grid, ...). O(1).

    Args:
        tiles: The number of tiles of the launch
        sm_budget: The SM budget, at least 1
        occupancy: The CTAs that one SM holds (:func:`kernel_occupancy`)

    Returns:
        The grid, at least 1

    Raises:
        ValueError: If ``sm_budget`` is less than 1
    """
    if sm_budget < 1:
        raise ValueError(f"sm_budget must be at least 1, got {sm_budget}")
    return max(1, min(int(tiles), sm_budget * occupancy))


def tile_grid_stream(sm_budget: int, device: torch.device, partition: bool) -> bool:
    """Give True if a stage kernel has one program for each tile on this stream.

    True for a budget of all the SMs, and for a partition (the module docstring). A plan
    calls this function at its build. For a partition the function makes the partition,
    thus no call of the plan does the host synchronization of the first partition. O(1)
    after that.

    Raises:
        RuntimeError: If the partition is not possible. The message gives the fix
    """
    if full_budget(sm_budget, device):
        return True
    if not partition:
        return False
    sm_partition(sm_budget, device)
    return True


def stage_grid(
    tile_grid: bool,
    kernel: Any,
    args: Sequence[object],
    kwargs: Mapping[str, object],
    tiles: int,
    sm_count: int,
) -> int:
    """Give the grid of a launch: the tiles, or :func:`stream_grid`. O(1)."""
    if tile_grid:
        return tiles
    return stream_grid(tiles, sm_count, kernel_occupancy(kernel, args, kwargs))


# ── Block queue ─────────────────────────────────────────────────────────────


def block_queue(device: torch.device) -> torch.Tensor:
    """Give the two counters of a block queue: int32 zeros on ``device``.

    A plan holds one queue for each kernel that claims from it. The kernel sets
    the counters to zero at its end, thus the plan makes them one time.
    """
    return torch.zeros(2, dtype=torch.int32, device=device)


@triton.jit
def queue_claim(queue_ptr, num_programs, CHUNK: tl.constexpr):
    """Give the first tile of the next free chunk of the block queue.

    Program pid starts at chunk pid, thus the claims start at chunk
    ``num_programs``. One thread does the atomic, and the CTA gets the value
    after a barrier. A streaming kernel calls it after the loads of its current
    chunk, thus the atomic and the loads are in flight at the same time.
    """
    claimed = tl.atomic_add(queue_ptr, 1, sem="relaxed", scope="gpu")
    return (num_programs + claimed) * CHUNK


@triton.jit
def queue_done(queue_ptr, num_programs):
    """Count the end of this program. The last program sets the counters to zero.

    Each program calls it one time, after its last claim. Thus the last program
    to count knows that no claim follows in this launch.
    """
    tl.debug_barrier()
    done = tl.atomic_add(queue_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if done == num_programs - 1:
        tl.atomic_xchg(queue_ptr, 0, sem="relaxed", scope="gpu")
        tl.atomic_xchg(queue_ptr + 1, 0, sem="relaxed", scope="gpu")


# ── Rounding ────────────────────────────────────────────────────────────────


@triton.jit
def round_to(value, DTYPE: tl.constexpr):
    """Give an fp32 value after a rounding to DTYPE, to nearest even.

    The result is fp32 again. For DTYPE fp32 the value does not change. This is the
    rounding of an ATen op that stores its result in a tensor of DTYPE.
    """
    if DTYPE != tl.float32:
        value = value.to(DTYPE).to(tl.float32)
    return value


# ── Tables ──────────────────────────────────────────────────────────────────


def upload(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Copy a CPU table to the CUDA ``device`` with no host synchronization.

    The copy comes from pinned memory. The caching host allocator of PyTorch
    keeps the pinned source until the copy is complete. O(elements).

    Raises:
        ValueError: If ``host`` is not on the CPU
    """
    if host.device.type != "cpu":
        raise ValueError(
            f"upload copies a CPU table, got a tensor on {host.device}. "
            "Make the table on the CPU."
        )
    return host.contiguous().pin_memory().to(device, non_blocking=True)


def tensor_key(tensor: object) -> tuple | None:
    """Give the key of a bound tensor: its storage, address, dtype, shape and strides.

    A plan that caches a table of pointers builds the table again when this key
    changes. The plan must also keep a weak reference to each storage of its key
    (``torch.multiprocessing.reductions.StorageWeakRef``). That reference keeps the
    storage object, thus a different storage cannot get the same identity while the
    key exists. A value that is not a tensor gives None. O(dimensions).
    """
    if not isinstance(tensor, torch.Tensor):
        return None
    return (
        tensor.untyped_storage()._cdata,
        tensor.data_ptr(),
        tensor.dtype,
        tensor.shape,
        tensor.stride(),
    )


def carve(sizes: Sequence[int]) -> tuple[list[int], int]:
    """Give the offsets of buffers that each start on ``ARENA_ALIGN``, and the total.

    The total is at least ``ARENA_ALIGN``, thus an arena of no buffers is still a
    valid allocation. O(len(sizes)).

    Args:
        sizes: The element count of each buffer, in sequence

    Returns:
        (the element offset of each buffer, the element count of the arena)
    """
    offsets: list[int] = []
    position = 0
    for size in sizes:
        offsets.append(position)
        position += -(-size // ARENA_ALIGN) * ARENA_ALIGN
    return offsets, max(position, ARENA_ALIGN)


def table_unit(values: torch.Tensor) -> int:
    """Give the largest of :data:`TABLE_UNITS` that divides each value, or 1.

    ``values`` is an int64 CPU tensor. A table holds its values divided by the
    unit, and the kernel multiplies them by the unit as a constexpr. Thus the
    compiler knows that they are multiples of the unit. O(len(values)).
    """
    return next(
        (unit for unit in TABLE_UNITS if bool((values % unit == 0).all())),
        1,
    )


def owner_index(counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Give the owner of each of sum(counts) items, and the index of the item there.

    ``counts`` is a 1-D int64 CPU tensor: the item count of each owner. The items of
    an owner come one after the other. O(sum(counts)).
    """
    owner = torch.repeat_interleave(torch.arange(counts.numel()), counts)
    first = torch.cumsum(counts, 0) - counts
    return owner, torch.arange(owner.numel()) - first[owner]


# ── Checks ──────────────────────────────────────────────────────────────────


def check_device(device: torch.device | str | int, what: str) -> torch.device:
    """Give the CUDA device of a plan, with its index.

    Args:
        device: The device of the plan
        what: The subject and the verb of the error message, for example
            "the momentum pack runs"

    Raises:
        ValueError: If ``device`` is not a CUDA device
    """
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(
            f"{what} on a CUDA device, got {device}. Keep the torch code for the "
            "other devices."
        )
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def check_dtype(name: str, dtype: object) -> torch.dtype:
    """Give a floating-point dtype of a plan: a key of :data:`TRITON_DTYPES`.

    Raises:
        ValueError: If ``dtype`` is not torch.float32, torch.bfloat16 or torch.float16
    """
    if dtype not in tuple(TRITON_DTYPES):
        raise ValueError(
            f"{name} must be torch.float32, torch.bfloat16 or torch.float16, got "
            f"{dtype!r}. The torch code of the caller supports the other dtypes."
        )
    return dtype


# ── Borrowed buffers ────────────────────────────────────────────────────────


class _DeviceBytes:
    """The CUDA Array Interface (version 2) of a range of device memory, in bytes."""

    def __init__(self, address: int, nbytes: int) -> None:
        """Give ``nbytes`` bytes at ``address`` the interface of a 1-D uint8 array."""
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (address, False),
            "version": 2,
        }


def borrow(tensor: torch.Tensor) -> torch.Tensor:
    """Give a tensor at the address of ``tensor`` with no reference to its storage.

    The result has the device, the dtype and the elements of ``tensor``. It comes
    from the CUDA Array Interface (``torch.as_tensor``), thus it holds only a small
    host object, and the caching allocator can give the memory to a different
    tensor. A kernel can use the result only while the memory belongs to a buffer
    of the call. Torch reads the interface with numpy, thus numpy is necessary.
    O(1) host work and no device work.

    Raises:
        ValueError: If ``tensor`` is not a contiguous 1-D CUDA tensor with elements
        RuntimeError: If torch has no numpy, or gives a tensor at a different
            address or device
    """
    if (
        tensor.device.type != "cuda"
        or tensor.dim() != 1
        or tensor.stride(0) != 1
        or tensor.numel() == 0
    ):
        raise ValueError(
            "borrow takes a contiguous 1-D CUDA tensor with elements, got shape "
            f"{tuple(tensor.shape)}, strides {tensor.stride()} on {tensor.device}"
        )
    interface = _DeviceBytes(tensor.data_ptr(), tensor.numel() * tensor.element_size())
    try:
        raw = torch.as_tensor(interface, device=tensor.device)
    except RuntimeError as error:
        raise RuntimeError(
            "borrow reads the CUDA Array Interface with torch.as_tensor, and torch "
            f"needs numpy for it ({error}). Install numpy, for example with "
            "pip install .[muon]"
        ) from error
    borrowed = raw.view(tensor.dtype)
    if borrowed.data_ptr() != tensor.data_ptr() or borrowed.device != tensor.device:
        raise RuntimeError(
            f"torch.as_tensor gave a tensor at {borrowed.data_ptr():#x} on "
            f"{borrowed.device} for the memory at {tensor.data_ptr():#x} on "
            f"{tensor.device}. Make sure that the CUDA Array Interface of this torch "
            "version keeps the address"
        )
    return borrowed
