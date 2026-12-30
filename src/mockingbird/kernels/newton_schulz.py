"""The bf16 Newton-Schulz iteration of Muon: one shape group, or all groups of a step.

What the kernels calculate
--------------------------
:func:`orthogonalize` gives the Newton-Schulz iteration with math dtype bf16 for a
(batch, rows, cols) stack or for one (rows, cols) matrix. :class:`GroupedNewtonSchulz`
gives the same result for each shape group of an optimizer step, with one launch for
each level over all the groups. A tall input (rows > cols) gives the transposed view
of a contiguous (batch, cols, rows) result.

The iteration has these levels, with m the short side and n the long side:

1. The norm: the fp32 Frobenius norm and the maximum of |G| of each matrix.
2. The fallback norm: the norm of G / amax, only if norm·margin + eps of the
   matrix is not finite. The other tiles of the level stop at once.
3. The prologue: X = bf16(normalized G), with the transpose of a tall input.
4. For each step (5 to 8, :func:`ns_coefficients`): A = X Xᵀ, B = c·A A + b·A,
   and X = a·X + B X. The last step writes the output.

The bit contract
----------------
The output has the bits of the bf16 specification ``tests/common/ns_bf16_spec.py``,
math dtype bf16, for an fp32, bf16 or fp16 input. Three parts of the iteration set
the bits:

- The norm. Its fp32 sum has the order of the ATen reduction kernel
  (``torch.linalg.vector_norm``), which depends on the SM count of the device. The
  norm levels copy that order from the device properties (``_aten_norm``). For an
  input that the copy does not cover, the plan calls the ATen functions before the
  kernel.
- The GEMMs. X Xᵀ and the A A of the polynomial add the products of each element
  in chunks of 16 along k, from the first chunk to the last, into one fp32
  accumulator. The tiles add them in that k order for each tile shape
  (``_ns_tiles``).
- a·X + B X. The bits are those of cuBLAS (``baddbmm``, or ``bmm`` and ``add_`` if
  ``split_baddbmm``). The epilogue of cuBLAS changes with the kernel that cuBLAS
  selects. A probe at plan build compares the two epilogue forms with cuBLAS on
  three operand sets. If no form agrees, the plan calls cuBLAS for that level of
  that group.

The batch. The ATen norm order of a stack depends on its batch: the CTA tree and
the CTAs for each matrix (``_aten_norm``). The probe also keys the epilogue by the
batch, because cuBLAS can select a different kernel for a different batch. Thus
the preset bits of a matrix depend on the other matrices of its stack, as they do
in torch. In the routed Muon step, that batch comes from the routing, the world
size and the waves. With ``batch_invariant=True``, each matrix gets the norm order
and the epilogue of a stack of batch 1: the bits of the specification on that
matrix alone. A group with no epilogue form for batch 1 then raises ValueError,
because the cuBLAS path depends on the batch.

The device. The norm order reads the SM count and the threads for each SM of the
device, as ATen does. Thus the bits are those of torch on the same device type:
for example, an H100 PCIe (114 SMs) gives different bits than an H200 (132 SMs).
The budget, the grid and a green context do not change them.

The rounding points are the torch operations of the specification: the scale of
the normalization, the division by amax, the bf16 casts, the epilogue of the
polynomial and the epilogue of a·X + B X. Each one is a plain Triton operation
(``*``, ``+``, ``tl.fma``, ``tl.div_rn``, ``tl.sqrt_rn``), and each level compiles
with FP fusion off. Thus each operation rounds to nearest one time, subnormal
values stay, and the compiler merges no product with an add. The polynomial
epilogue is one explicit ``tl.fma``: B = fma(c, A A, rn(b·A)).

The work layout
---------------
A task is one tile of one level of one matrix. The task table is level-major: all
the tasks of the norm level, then all the tasks of the next level, and so on. In
a level, the tasks of the first group come first. Each level is one launch of
``ns_level_kernel`` (``_ns_kernel``), which compiles only the code of its phase.
The launch order orders the levels, thus no CTA waits for a different CTA.

Three GEMM classes share a level:

- WS: only with ``GroupedNewtonSchulz(gemm="ws")`` or ``gemm="auto"`` on sm_90.
  Groups with m a multiple of 64 and n a multiple of 8, at most 8 different (m, n).
  The Gluon kernels of ``_ns_ws`` do their GEMM levels: one more launch for each
  GEMM level. These groups have no GEMM task in the task table.
- TMA: groups with m >= 512, m and n multiples of 8, on sm_90 or a subsequent
  architecture. The groups of one (m, n) share one buffer set (a slot, at most 4),
  thus one set of TMA descriptors serves them. 128-wide tiles.
- PTR: the other groups, with pointer loads and 64-wide tiles.

The buffers of a slot are views of one bf16 arena: X is (2·S, m, n), A and B are
(S, m, m), for S matrices in the slot. Step s reads the half s % 2 of X and writes
the other half. The tables give each arena offset divided by 16, and the kernel
multiplies it by 16, thus the compiler knows the alignment (``_launch``). The
group, input, level and segment tables have the layout of ``_ns_kernel``.

The input prerequisites
-----------------------
A CUDA tensor of 2 or 3 dimensions, fp32, bf16 or fp16, with fewer than 2^31
elements in one matrix, and strides that int32 offsets can address in one matrix.
For the norm levels, the stack must be contiguous and start on a boundary of 4
values. For a different layout the ATen functions give the norm.

The workspace
-------------
The bf16 arena and the output arena of a call are the workspace of the plan.
``GroupedNewtonSchulz(workspace="plan")``, the preset value, allocates them one
time. With ``workspace="caller"``, each call gets an :class:`NSWorkspace`, and the
outputs are views of its output arena. Thus the caller can release the workspace
of a wave after the wave, and the training step can use that memory again.

A TMA descriptor holds the address of its buffer. The plan keeps the descriptors
for the arena address of the last workspace, on a borrowed view
(``_launch.borrow``) that holds no reference to the storage. For the same
address, the plan only compares it. A new address makes new descriptors, O(slots)
host work.
Each call does a check of each buffer: the device, the dtype, the elements, the
layout and a 16-byte aligned start. A larger buffer is permitted.

The SM budget
-------------
``sm_budget`` is the number of SMs that are free for the kernels. None gives the
preset ``DEFAULT_SM_BUDGET`` (116). With a budget less than the SM count, a level has
min(tasks, budget × the CTAs that one SM holds) programs, and each program loops over
its tasks (``_launch``). The streaming levels (the norms and the prologue) then take
their tasks from a block queue. With the full budget, the grid comes from a timing of
the workload shapes on the H200: a GEMM level of a plan with no TMA slot loops over
its tasks on the same grid, and each other level has one program for each task. A WS
level has min(tasks, min(budget, SMs)) programs, one on each SM, which claim their
tasks.

Free SMs for the communication. With ``partition=True`` (the preset), a plan call and
:func:`orthogonalize` launch inside ``mockingbird.sm_partition.partition_scope``: the
kernels run on a stream of a green context of ``sm_budget`` SMs. Thus the other SMs
of the device stay empty, and an NCCL CTA (640 threads, 96 registers each, 116 KB of
shared memory) starts there at once. The partition stream waits for the stream of
the caller at the start. The stream of the caller waits for the partition stream at
the end. The host does not synchronize. The plan takes its grid from the SM count of
the partition at build. The scope does not change the stream on a stream of
``sm_partition``, with a budget of the device SMs or more, or in a CUDA graph capture.
To keep the SMs free with a graph, capture and replay on a stream of ``sm_partition``.

Each tensor that the caller holds (the arenas, the outputs and the stats) comes from
the stream of the caller, before the scope. The measured cost of the partition on an
H200, with a budget of 116 and against ``partition=False``, is -1.6 % to -0.5 % of the
device time. One plan call also takes 0.13 ms more host time, and one call of
:func:`orthogonalize` takes 0.08 ms more.

With ``partition=False``, the kernels launch on the stream of the caller with the
grid of ``sm_budget``. That grid leaves the CTA capacity of the free SMs, not whole
SMs: the block scheduler puts the CTAs on all the SMs, thus an NCCL CTA waits for the
end of a level.

The ATen norm calls (an input that is not contiguous or not 4-value aligned, or a
shape that ``_aten_norm`` does not copy) run inside the scope. Thus they stay on the
partition with ``partition=True``. With ``partition=False`` they ignore the budget and
use all the SMs.

The cuBLAS calls are different. The probe uses cuBLAS. A group whose probe keeps
cuBLAS (for example 300 × 700, which is not a multiple of 8) also does its update
steps with cuBLAS (``_ns_probe.cublas_update``). cuBLAS 13.4 (torch 2.15.0+cu134)
selects its kernel from the SM count of the context. On a partition of 116 SMs it
gives other bits than on the full device for such shapes: up to 39 % of the elements
differ. cuBLAS 13.0 (torch 2.14.1+cu130) gives the same bits.

Thus the probe and these cuBLAS calls, with their ATen stats, run on a stream of the
primary context (:func:`_on_primary_context`). This is true for the two values of
``partition``, and also on a stream of ``sm_partition``. If the current stream is a
stream of the primary context, they run on it. Thus their temporary tensors come from
the memory pool of the caller, and the other streams of the caller can use that memory
again. If not, the primary stream waits for the current stream with an event, and the
current stream waits for the primary stream after the step. The host does not
synchronize, and a CUDA graph capture on a partition stream includes the two waits.

The cost: these calls use all the SMs, thus no SM is free for NCCL during the cuBLAS
step of such a group. But their bits do not depend on the budget. With cuBLAS 13.0 and
13.4, no shape group of ``benchmarks/bench_muon.py`` takes the cuBLAS mode, for the
batches 1, 2, 4 and up to the full batch, 2-D at batch 1, and for the two values of
``split_baddbmm``.

For the users of a partition: a cuBLAS call on a stream of a green context can select
a different kernel. cuBLAS 13.4 does this for these shapes, and cuBLAS 13.0 does not.
Thus torch code that calls cuBLAS inside a partition can get different bits.

The plan build runs the probe, which synchronizes the host. Thus build each plan
before the training steps: :func:`warmup_orthogonalize` for :func:`orthogonalize`,
the constructor of :class:`GroupedNewtonSchulz`. After the plan build, a call does
not synchronize the host.

The compile. The first call of a variant compiles it for some seconds, and the
other ranks of a training step wait. ``GroupedNewtonSchulz.warmup(freeze=True)``
and :func:`freeze_plans` make a later new variant or a new plan raise ValueError.
The cache of :func:`orthogonalize` keeps at most ``MAX_SINGLE_PLANS`` plans. In a
CUDA graph capture, a call that needs a new input table or a compile raises
ValueError.

Public names: :func:`orthogonalize`, :func:`warmup_orthogonalize`,
:func:`freeze_plans`, :class:`GroupedNewtonSchulz`, :class:`NSGroupSpec`,
:class:`NSWorkspace`, :func:`ns_coefficients`, :data:`MAX_SINGLE_PLANS`.
"""

from __future__ import annotations

import contextlib
import itertools
import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, NamedTuple

import torch
import triton

from mockingbird.kernels import _ns_kernel, _ns_probe
from mockingbird.kernels._aten_norm import NormGeometry, norm_geometry
from mockingbird.kernels._launch import (
    block_queue,
    borrow,
    carve,
    full_budget,
    kernel_occupancy,
    resolve_sm_budget,
    stream_grid,
    upload,
)
from mockingbird.kernels._ns_kernel import (
    GROUP_FIELDS,
    INPUT_FIELDS,
    STATS_FIELDS,
    ns_level_kernel,
)
from mockingbird.kernels._ns_probe import EPI_CUBLAS, MODE_NAMES, cublas_update
from mockingbird.sm_partition import on_green_context, partition_scope

__all__ = [
    "MAX_SINGLE_PLANS",
    "GroupedNewtonSchulz",
    "NSGroupSpec",
    "NSWorkspace",
    "freeze_plans",
    "ns_coefficients",
    "orthogonalize",
    "warmup_orthogonalize",
]

# ── Constants ───────────────────────────────────────────────────────────────

# The 5-step schedule of the default scaling. ns_coefficients adds the polish steps.
STABLE_EXPRESS_COEFFS = (
    (3.7735, -8.3649, 4.7397),
    (4.1015, -10.5015, 6.8262),
    (3.4766, -8.7202, 5.8348),
    (2.7722, -7.0218, 5.7043),
    (3.2507, -6.2916, 5.2491),
)
_POLISH_COEFFS = (1.875, -1.25, 0.375)
# The coefficient a of the probe operands. The kernel that cuBLAS selects does not
# depend on the values, thus one coefficient serves each step.
_PROBE_COEF = STABLE_EXPRESS_COEFFS[0][0]
MIN_STEPS = 5
MAX_STEPS = 8

# The scalars of the normalization as the fp32 values that ATen uses: a CUDA
# binary operation casts a Python scalar to its fp32 opmath type.
_MARGIN = float(torch.tensor(1.0125, dtype=torch.float32))
_EPS = float(torch.tensor(1e-7, dtype=torch.float32))
_INPUT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_OUTPUT_DTYPES = (torch.bfloat16, torch.float32, torch.float16)

# Integer copies of the constants of the level kernel, for the host code.
CLASS_PTR = int(_ns_kernel.CLASS_PTR)
CLASS_TMA = int(_ns_kernel.CLASS_TMA)
CLASS_WS = int(_ns_kernel.CLASS_WS)
CLASS_NAMES = {CLASS_PTR: "ptr", CLASS_TMA: "tma", CLASS_WS: "ws"}
LAYOUT_ROWS = int(_ns_kernel.LAYOUT_ROWS)
LAYOUT_COLS = int(_ns_kernel.LAYOUT_COLS)
LAYOUT_ANY = int(_ns_kernel.LAYOUT_ANY)
PHASE_NORM = int(_ns_kernel.PHASE_NORM)
PHASE_FALLBACK = int(_ns_kernel.PHASE_FALLBACK)
PHASE_PROLOGUE = int(_ns_kernel.PHASE_PROLOGUE)
PHASE_GRAM = int(_ns_kernel.PHASE_GRAM)
PHASE_POLYNOMIAL = int(_ns_kernel.PHASE_POLYNOMIAL)
PHASE_UPDATE = int(_ns_kernel.PHASE_UPDATE)
FIRST_GEMM_LEVEL = int(_ns_kernel.FIRST_GEMM_LEVEL)

# The levels of the task table: the norm, the fallback, the prologue, then three
# levels for each step. The tables hold MAX_STEPS steps, thus one plan serves
# each num_iters.
LEVEL_NORM = 0
LEVEL_PROLOGUE = 2
LEVELS = FIRST_GEMM_LEVEL + 3 * MAX_STEPS
MAX_SLOTS = 4
# The GEMM classes that a plan can ask for (``GroupedNewtonSchulz``).
GEMM_CHOICES = ("triton", "ws", "auto")
# The owners of the work and output arenas of a plan: the plan, or the caller of
# each call (``NSWorkspace``).
WORKSPACE_CHOICES = ("plan", "caller")

# The tiles. No tile, warp or stage count changes the bits. PTR_TILES and
# TMA_TILES: (syrk block, syrk k block, update m, update n, update k, update
# group, update stages). The pointer loops use the stages of the kernel.
_PRO_TILE = (64, 64)
_PTR_TILES = (64, 64, 64, 128, 64, 8, 0)
_TMA_TILES = (128, 64, 128, 256, 64, 8, 3)
_NUM_WARPS = 8
_NUM_STAGES = 3
# The register limit of the polynomial phase. Its tile body needs more than 128
# registers with no limit, and then one SM holds one CTA of 256 threads, not two:
# the occupancy halves. The limit keeps two CTAs on each SM. It changes no bits.
_POLYNOMIAL_MAX_REGISTERS = 128
# The streaming phases take one task for each claim of the block queue.
_STREAMING_PHASES = (PHASE_NORM, PHASE_FALLBACK, PHASE_PROLOGUE)
_QUEUE_CHUNK = 1
# The grid at the full budget, from a timing of the workload shapes on the H200.
# A GEMM level of a plan with no TMA slot loops over its tiles on the grid of
# ``stream_grid``. The other levels have one program for each task.
_STREAMING_TILE_LOOP = False
_PTR_GEMM_TILE_LOOP = True
# The int32 offsets inside one matrix limit its elements.
MAX_MATRIX_ELEMENTS = 2**31 - 1


def ns_coefficients(num_iters: int) -> tuple[tuple[float, float, float], ...]:
    """Give the schedule of the bf16 iteration: five base steps, then the polish steps.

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
            f"{num_iters!r}. Give a value in that range"
        )
    return STABLE_EXPRESS_COEFFS + (_POLISH_COEFFS,) * (num_iters - MIN_STEPS)


# One stream of the primary context for each device index (_on_primary_context).
_PRIMARY_STREAMS: dict[int, torch.cuda.Stream] = {}
_PRIMARY_LOCK = threading.Lock()


@contextlib.contextmanager
def _on_primary_context(device: torch.device) -> Iterator[None]:
    """Run the cuBLAS calls of a ``with`` block on a stream of the primary context.

    cuBLAS 13.4 selects a different kernel on a stream of a green context for some
    shapes, thus such a stream gives other bits than cuBLAS on the full device.
    If the current stream is a stream of the primary context, the block runs on it.
    If not, the block runs on one primary stream of the device. That stream waits for
    the current stream at the start. The current stream waits for that stream at the
    end, also after an exception. No host synchronization. In a CUDA graph capture, the
    two waits put the block stream into the capture. Allocate each tensor that the
    caller holds before the block: a temporary tensor of the block stays in the memory
    pool of the primary stream.

    Args:
        device: The CUDA device, with its index
    """
    current = torch.cuda.current_stream(device)
    if not on_green_context(current):
        yield
        return
    with _PRIMARY_LOCK:
        stream = _PRIMARY_STREAMS.get(device.index)
        if stream is None:
            stream = _PRIMARY_STREAMS[device.index] = torch.cuda.Stream(device)
    stream.wait_stream(current)
    try:
        with torch.cuda.stream(stream):
            yield
    finally:
        current.wait_stream(stream)


# ── Checks ──────────────────────────────────────────────────────────────────


def _check_variant(math_dtype: torch.dtype, variant: str) -> None:
    """Check that the call asks for the path of these kernels.

    Raises:
        ValueError: If variant is not "default" or math_dtype is not bf16
    """
    if variant != "default" or math_dtype != torch.bfloat16:
        raise ValueError(
            "the Newton-Schulz kernels of mockingbird give only variant='default' with "
            f"math_dtype=torch.bfloat16, got variant={variant!r}, math_dtype="
            f"{math_dtype}. Use the torch path for this call"
        )


def _check_matrix(rows: int, cols: int) -> None:
    """Check that one matrix is not empty and that int32 offsets address it.

    Raises:
        ValueError: If a side is less than 1, or if the matrix has 2^31 elements or more
    """
    if rows < 1 or cols < 1:
        raise ValueError(
            f"each matrix must have at least one row and one column, got {rows} x "
            f"{cols}. Remove the empty group"
        )
    if rows * cols > MAX_MATRIX_ELEMENTS:
        raise ValueError(
            f"a {rows} x {cols} matrix has {rows * cols} elements, but the tiles "
            f"address one matrix with int32 offsets (at most {MAX_MATRIX_ELEMENTS}). "
            "Divide the weight into smaller matrices"
        )


def _check_extent(tensor: torch.Tensor) -> None:
    """Check that int32 offsets address the strides of one matrix of a stack.

    Raises:
        ValueError: If the largest offset inside one matrix is 2^31 or more
    """
    rows, cols = tensor.shape[-2:]
    extent = (rows - 1) * abs(tensor.stride(-2)) + (cols - 1) * abs(tensor.stride(-1))
    if extent > MAX_MATRIX_ELEMENTS:
        raise ValueError(
            f"one matrix of the input spans {extent} elements with the strides "
            f"{tuple(tensor.stride())}, but the prologue uses int32 offsets inside "
            "a matrix. Give a contiguous copy of the input"
        )


def _check_input(G: object) -> None:
    """Check the input of :func:`orthogonalize` before an allocation.

    Raises:
        ValueError: If G is not a CUDA tensor of 2 or 3 dimensions, fp32, bf16 or
            fp16, if it is empty, or if one matrix is too large
    """
    if not isinstance(G, torch.Tensor):
        raise ValueError(f"G must be a torch.Tensor, got {type(G).__name__}")
    if G.device.type != "cuda":
        raise ValueError(
            f"G is on {G.device}, but the kernels take only a CUDA tensor. Use the "
            "torch path for a tensor on a different device"
        )
    if G.ndim not in (2, 3):
        raise ValueError(
            f"G must have 2 or 3 dimensions, got shape {tuple(G.shape)}. Give one "
            "matrix (rows, cols) or one stack (batch, rows, cols)"
        )
    if G.dtype not in _INPUT_DTYPES:
        raise ValueError(
            f"G must be fp32, bf16 or fp16, got {G.dtype}. Convert G to one of them"
        )
    if G.ndim == 3 and G.shape[0] < 1:
        raise ValueError(f"G has a batch of {G.shape[0]}. Give at least one matrix")
    _check_matrix(G.shape[-2], G.shape[-1])
    _check_extent(G)


@dataclass(frozen=True)
class NSGroupSpec:
    """One shape group of an optimizer step: ``batch`` matrices of (rows, cols).

    Attributes:
        rows: The rows of each matrix, as the caller holds it
        cols: The columns of each matrix
        batch: The number of matrices
        split: The ``split_baddbmm`` flag: True for a·X + B X as ``bmm`` then
            ``add_``. None gives the rule max(rows, cols) > 1024
        two_d: True if the caller gives a 2-D tensor (batch 1). The iteration then
            has the bits of the 2-D cuBLAS functions, which can select a different
            kernel
    """

    rows: int
    cols: int
    batch: int
    split: bool | None = None
    two_d: bool = False


def _check_specs(specs: Sequence[NSGroupSpec]) -> None:
    """Check the shape groups of a plan.

    Raises:
        ValueError: If there is no group, or a group has a bad size or flag
    """
    if not specs:
        raise ValueError(
            "a Newton-Schulz plan must have at least one shape group. Give one spec"
        )
    for spec in specs:
        if not isinstance(spec, NSGroupSpec):
            raise ValueError(f"each group must be an NSGroupSpec, got {spec!r}")
        if spec.batch < 1:
            raise ValueError(
                f"a shape group must have a batch of 1 or more, got {spec}"
            )
        if spec.two_d and spec.batch != 1:
            raise ValueError(f"a 2-D group has a batch of 1, got {spec}")
        _check_matrix(spec.rows, spec.cols)


class NSWorkspace(NamedTuple):
    """The device buffers of one call of an NS plan with ``workspace="caller"``.

    ``plan.new_workspace()`` gives one. A buffer from a different source must be a
    contiguous 1-D tensor on the device of the plan, with the dtype of its field, at
    least the elements of ``plan.workspace_numels`` and a start on a 16-byte
    boundary. A larger buffer is permitted. Thus one buffer of the maximum size for
    each field is sufficient for the plans of all waves, if the plans have the same
    dtypes.

    Attributes:
        arena: The work arena of X, A and B: bf16 (``GroupedNewtonSchulz``) or fp16
            (``GroupedNewtonSchulzFp16``)
        out_arena: The output arena, in the out_dtype of the plan. The outputs of a
            call are views of it
        arena8: The fp8 e4m3 arena of an fp16 plan (R̂ᵀ and B̂₈ of the robust
            scaling, a placeholder for the default scaling). None for a bf16 plan
    """

    arena: torch.Tensor
    out_arena: torch.Tensor
    arena8: torch.Tensor | None = None


def _check_workspace_choice(workspace: object) -> str:
    """Give the workspace mode of a plan after its check.

    Raises:
        ValueError: If ``workspace`` is not "plan" or "caller"
    """
    if not isinstance(workspace, str) or workspace not in WORKSPACE_CHOICES:
        raise ValueError(
            f"workspace must be one of {WORKSPACE_CHOICES}, got {workspace!r}. Give "
            "'plan' for buffers that the plan keeps, or 'caller' for buffers that "
            "each call gets"
        )
    return workspace


def _check_call_workspace(mode: str, workspace: object) -> NSWorkspace | None:
    """Do a check of the workspace of a call against the workspace mode of the plan.

    Returns:
        The workspace for a plan with workspace="caller", or None for "plan"

    Raises:
        ValueError: If a "caller" plan gets no NSWorkspace, or a "plan" plan gets a
            workspace
    """
    if mode == "plan":
        if workspace is not None:
            raise ValueError(
                "the plan has workspace='plan' and keeps its own buffers, but the call "
                f"got a workspace ({type(workspace).__name__}). Give no workspace, or "
                "build the plan with workspace='caller'"
            )
        return None
    if not isinstance(workspace, NSWorkspace):
        raise ValueError(
            "the plan has workspace='caller', thus each call must get "
            "workspace=NSWorkspace(...) (plan.new_workspace() gives one), got "
            f"{type(workspace).__name__}"
        )
    return workspace


def _check_workspace_buffers(
    buffers: Sequence[tuple[str, object, int, torch.dtype]], device: torch.device
) -> list[torch.Tensor]:
    """Do a check of the buffers of an NSWorkspace, and give them.

    ``buffers`` holds (field name, buffer, necessary elements, dtype) for each
    buffer. The kernels address a buffer with offsets from its start, and a compiled
    level expects a 16-byte aligned start, as the caching allocator gives.
    O(buffers²).

    Raises:
        ValueError: If a buffer is not a contiguous 1-D tensor of its dtype on
            ``device`` with its necessary elements or more and a 16-byte aligned
            start, or if the necessary ranges of two buffers overlap
    """
    tensors = []
    ranges = []
    for name, buffer, numel, dtype in buffers:
        if not isinstance(buffer, torch.Tensor):
            raise ValueError(
                f"workspace.{name} must be a tensor, got {type(buffer).__name__}"
            )
        if buffer.device != device or buffer.dtype != dtype:
            raise ValueError(
                f"workspace.{name} must be {dtype} on {device}, got {buffer.dtype} on "
                f"{buffer.device}. Give the buffer of plan.new_workspace()"
            )
        if buffer.dim() != 1 or buffer.stride(0) != 1:
            raise ValueError(
                f"workspace.{name} must be a contiguous 1-D tensor, got the shape "
                f"{tuple(buffer.shape)} and the strides {buffer.stride()}"
            )
        if buffer.numel() < numel:
            raise ValueError(
                f"workspace.{name} must have {numel} elements or more "
                f"(plan.workspace_numels), got {buffer.numel()}"
            )
        start = buffer.data_ptr()
        if start % 16:
            raise ValueError(
                f"workspace.{name} must start on a 16-byte boundary, got the address "
                f"{start:#x}. Give a buffer of the caching allocator, or a slice that "
                "starts on a multiple of 16 bytes"
            )
        tensors.append(buffer)
        ranges.append((start, start + numel * buffer.element_size(), name))
    for first, second in itertools.combinations(ranges, 2):
        if first[0] < second[1] and second[0] < first[1]:
            raise ValueError(
                f"workspace.{first[2]} and workspace.{second[2]} overlap in the "
                "elements that the plan uses. Give each field its own memory"
            )
    return tensors


def _refuse_in_capture(reason: str) -> None:
    """Raise if the current stream captures a CUDA graph: ``reason`` allocates.

    A capture must not allocate, compile or upload a table. Make one call with the
    same inputs before the capture. O(1).

    Raises:
        ValueError: If the current CUDA stream captures a graph
    """
    if torch.cuda.is_current_stream_capturing():
        raise ValueError(
            f"a CUDA graph capture is in progress, but {reason}. Make one call with "
            "the same inputs before the capture"
        )


# ── The plan ────────────────────────────────────────────────────────────────


@dataclass
class _Group:
    """The host record of one group: shape, epilogue and place in the buffers."""

    index: int
    spec: NSGroupSpec
    rows: int
    cols: int
    transposed: bool
    split: bool
    mode: int
    geometry: NormGeometry | None
    gemm_class: int = CLASS_PTR
    slot: int = -1
    slot_offset: int = 0
    matrix_base: int = 0

    @property
    def slot_key(self) -> tuple[int, int]:
        """Give the key of the buffer set: (TMA or WS, slot) or (PTR, spec index)."""
        if self.gemm_class in (CLASS_TMA, CLASS_WS):
            return (self.gemm_class, self.slot)
        return (CLASS_PTR, self.index)


def _output_layout(
    group: Any, offset: int
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Give the size, the strides and the arena offset of the output of a group.

    The output is a contiguous (batch, m, n) stack at ``offset`` of the output
    arena. A tall group (``group.transposed``) gives its transposed view, and a 2-D
    group (``group.spec.two_d``) gives one matrix. ``group`` is the host record of
    a bf16 or an fp16 plan.
    """
    m, n = group.rows, group.cols
    size, stride = ((n, m), (1, n)) if group.transposed else ((m, n), (n, 1))
    if not group.spec.two_d:
        size, stride = (group.spec.batch, *size), (m * n, *stride)
    return size, stride, offset


@dataclass(frozen=True)
class _Descriptors:
    """The TMA descriptors of one arena: of the TMA slots and of the WS slots.

    ``tma`` has one dict for each TMA slot (:meth:`_LevelPlan.descriptors`), and
    ``ws`` holds the descriptors of the WS slots (``_ns_ws.WSLevels.descriptors``),
    or None for a plan with no WS group.
    """

    tma: list[dict]
    ws: dict[str, tuple] | None


def _ws_module(gemm: str, device: torch.device) -> ModuleType | None:
    """Give the module of the WS levels for gemm "ws" or "auto", or None.

    The module imports Gluon, thus this function imports it only for a plan that
    asks for it. For "auto", a device that is not sm_90 or a Triton with no Gluon
    gives None: the plan then keeps the Triton levels.

    Raises:
        ValueError: If gemm is "ws" and the import fails or the device is not sm_90
    """
    if gemm == "triton":
        return None
    reason = None
    try:
        from mockingbird.kernels import _ns_ws
    except (ImportError, AttributeError) as error:
        reason = (
            "the WS kernels need the Gluon API of Triton 3.8 or a subsequent version "
            f"(triton.experimental.gluon), and its import failed: {error}"
        )
    else:
        major, minor = torch.cuda.get_device_capability(device)
        if major != 9:
            reason = f"the WS kernels need an sm_90 device, got sm_{major}{minor}"
    if reason is None:
        return _ns_ws
    if gemm == "ws":
        raise ValueError(
            f"gemm='ws' is not available: {reason}. Use gemm='triton', or "
            "gemm='auto' (it keeps the Triton levels here)"
        )
    return None


@dataclass(frozen=True)
class _Launch:
    """One launch of the level kernel: its level, phase, tasks and grid.

    ``compiled`` is the compiled variant of the launch, and ``constexprs`` are its
    compile-time arguments in the order of the kernel signature (None for a level
    with no task).
    """

    level: int
    phase: int
    num_tasks: int
    grid: int
    compiled: Any
    constexprs: tuple


class _LevelPlan:
    """The tables, the scratch and the launch lists of one set of shape groups.

    The plan holds no arena: the caller gives the bf16 arena and the output arena
    of each call. :class:`GroupedNewtonSchulz` keeps them (``workspace="plan"``) or
    gets them from each call (``workspace="caller"``), and :func:`orthogonalize`
    allocates them for each call. The scratch (norms, counters, block queue)
    belongs to the plan, thus two calls of one plan must not run at the same time
    on two streams.
    """

    def __init__(
        self,
        specs: Sequence[NSGroupSpec],
        g_dtype: torch.dtype,
        out_dtype: torch.dtype,
        sm_budget: int,
        device: torch.device,
        gemm: str = "triton",
        batch_invariant: bool = False,
        partition: bool = True,
    ) -> None:
        """Probe the mode of each group, assign the classes and build the tables.

        ``gemm`` is a value of GEMM_CHOICES (``GroupedNewtonSchulz``). With
        ``batch_invariant``, each matrix gets the norm geometry and the probe mode
        of a stack of batch 1. ``sm_budget`` and ``partition`` go to the scope of
        each call, and the grids come from the SM count of that scope. This
        synchronizes the host (the probe of each shape group that is not in the
        cache of the probe). O(groups·levels) host work, and O(tasks of one step)
        for the WS records.
        """
        ws_module = _ws_module(gemm, device)
        self.gemm = gemm
        self.batch_invariant = batch_invariant
        self.device = device
        self.g_dtype = g_dtype
        self.out_dtype = out_dtype
        self.scope_budget = sm_budget
        self.partition = partition
        with partition_scope(sm_budget, device, partition) as sm_count:
            self.sm_budget = sm_count
        self.full = full_budget(self.sm_budget, device)
        self.groups: list[_Group] = []
        for index, spec in enumerate(specs):
            transposed = spec.rows > spec.cols
            rows, cols = (
                (spec.cols, spec.rows) if transposed else (spec.rows, spec.cols)
            )
            split = (
                max(spec.rows, spec.cols) > 1024 if spec.split is None else spec.split
            )
            # The order of the sums and the epilogue come from this batch.
            order_batch = 1 if batch_invariant else spec.batch
            # The probe compares with cuBLAS on the full device.
            with _on_primary_context(device):
                mode = _ns_probe.probe_mode(
                    rows,
                    cols,
                    order_batch,
                    bool(split),
                    spec.two_d,
                    _PROBE_COEF,
                    device,
                )
            if batch_invariant and mode == EPI_CUBLAS:
                raise ValueError(
                    f"the {spec.rows} x {spec.cols} group has no epilogue form that "
                    "gives the bits of cuBLAS for a stack of batch 1, and the cuBLAS "
                    "path depends on the batch. Use batch_invariant=False for this "
                    "group"
                )
            geometry = norm_geometry(spec.rows, spec.cols, order_batch, g_dtype, device)
            self.groups.append(
                _Group(index, spec, rows, cols, transposed, bool(split), mode, geometry)
            )
        self._assign_slots(ws_module)
        self._carve()
        self._build_tables()
        self.ws = self._build_ws(ws_module, self.sm_budget)
        self.input_table: torch.Tensor | None = None
        self._input_key: tuple | None = None
        self._g_hint = False
        self._knorm = False
        self._launches: dict[tuple, list[_Launch]] = {}
        # After a freeze, a call that needs a new compiled variant raises.
        self.frozen = False

    # ── Layout ──

    def _assign_slots(self, ws_module: ModuleType | None) -> None:
        """Put each group into the WS, TMA or PTR class, with a slot for each (m, n).

        With ``ws_module``, each group that the WS kernels accept goes into the WS
        class first (``_ns_ws.eligible``). For "auto", only if
        ``_ns_ws.auto_uses_ws`` gives True for the plan. The groups go in the order
        WS and TMA first, then larger m and n: the long tiles come first in each
        level, and the short tiles fill its end. O(groups).
        """
        tma_ok = torch.cuda.get_device_capability(self.device) >= (9, 0)
        uses_ws = ws_module is not None and (
            self.gemm == "ws"
            or ws_module.auto_uses_ws(
                [(group.rows, group.cols, group.spec.batch) for group in self.groups]
            )
        )
        slots: dict[tuple[int, int], int] = {}
        ws_slots: dict[tuple[int, int], int] = {}
        for group in self.groups:
            shape = (group.rows, group.cols)
            if (
                uses_ws
                and ws_module.eligible(group.rows, group.cols)
                and (shape in ws_slots or len(ws_slots) < ws_module.MAX_WS_SLOTS)
            ):
                group.gemm_class = CLASS_WS
                group.slot = ws_slots.setdefault(shape, len(ws_slots))
                continue
            eligible = (
                tma_ok
                and group.rows >= 512
                and group.rows % 8 == 0
                and group.cols % 8 == 0
                and (shape in slots or len(slots) < MAX_SLOTS)
            )
            if eligible:
                group.gemm_class = CLASS_TMA
                group.slot = slots.setdefault(shape, len(slots))
        self.num_slots = len(slots)
        self.num_ws_slots = len(ws_slots)
        self.groups.sort(
            key=lambda group: (group.gemm_class == CLASS_PTR, -group.rows, -group.cols)
        )
        matrices = 0
        for group in self.groups:
            group.matrix_base = matrices
            matrices += group.spec.batch
        self.num_matrices = matrices
        self.cublas_groups = [
            group for group in self.groups if group.mode == EPI_CUBLAS
        ]

    def _carve(self) -> None:
        """Give each slot its X, A and B buffers, and each group its output offset.

        O(groups).
        """
        members: dict[tuple[int, int], list[_Group]] = {}
        for group in self.groups:
            members.setdefault(group.slot_key, []).append(group)
        sizes: list[int] = []
        self._slot_batch: dict[tuple[int, int], int] = {}
        keys = list(members)
        for key in keys:
            rows, cols = members[key][0].rows, members[key][0].cols
            count = 0
            for group in members[key]:
                group.slot_offset = count
                count += group.spec.batch
            self._slot_batch[key] = count
            sizes += [2 * count * rows * cols, count * rows * rows, count * rows * rows]
        offsets, self.arena_size = carve(sizes)
        self._buffer_offsets = {
            key: tuple(offsets[3 * position : 3 * position + 3])
            for position, key in enumerate(keys)
        }
        self.by_index = sorted(self.groups, key=lambda group: group.index)
        out_sizes = [
            group.spec.batch * group.rows * group.cols for group in self.by_index
        ]
        out_offsets, self.out_size = carve(out_sizes)
        pairs = list(zip(self.by_index, out_offsets, strict=True))
        self._out_offsets = {group.index: offset for group, offset in pairs}
        self._out_layouts = [_output_layout(group, offset) for group, offset in pairs]

    def _group_row(
        self, group: _Group, part_offset: int
    ) -> tuple[list[int], list[int]]:
        """Give the table row of a group and its tasks in each level. O(levels).

        A group of the WS class has no GEMM task in this table: the WS kernels do
        its GEMM levels.
        """
        is_tma = group.gemm_class != CLASS_PTR
        tiles = _TMA_TILES if is_tma else _PTR_TILES
        blocks = triton.cdiv(group.rows, tiles[0])
        syrk_tiles = blocks * (blocks + 1) // 2
        update_rows = triton.cdiv(group.rows, tiles[2])
        update_cols = triton.cdiv(group.cols, tiles[3])
        prologue_cols = triton.cdiv(group.cols, _PRO_TILE[1])
        prologue_tiles = triton.cdiv(group.rows, _PRO_TILE[0]) * prologue_cols
        x_offset, a_offset, b_offset = self._buffer_offsets[group.slot_key]
        geometry = group.geometry
        values = {
            "rows": group.rows,
            "cols": group.cols,
            "rows16": group.rows // 16,
            "cols16": group.cols // 16,
            "batch": group.spec.batch,
            "matrix_base": group.matrix_base,
            "gemm_class": group.gemm_class,
            "slot": max(group.slot, 0),
            "slot_offset": group.slot_offset,
            "slot_batch": self._slot_batch[group.slot_key],
            "split": int(group.split),
            "epilogue": group.mode,
            "prologue_tiles": prologue_tiles,
            "prologue_cols": prologue_cols,
            "syrk_tiles": syrk_tiles,
            "update_tiles": update_rows * update_cols,
            "update_rows": update_rows,
            "update_cols": update_cols,
            "x16": x_offset // 16,
            "a16": a_offset // 16,
            "b16": b_offset // 16,
            "out16": self._out_offsets[group.index] // 16,
            "num_vectors": geometry.num_vectors if geometry else 0,
            "norm_step": geometry.step if geometry else 1,
            "max_steps": geometry.max_steps if geometry else 0,
            "ctas": geometry.ctas if geometry else 1,
            "block_width": geometry.block_width if geometry else 512,
            "part_offset": part_offset,
        }
        norm_tiles = geometry.ctas if geometry else 0
        update_tiles = 0 if group.mode == EPI_CUBLAS else update_rows * update_cols
        per_matrix = [norm_tiles, norm_tiles, prologue_tiles]
        if group.gemm_class == CLASS_WS:
            per_matrix += [0, 0, 0] * MAX_STEPS
        else:
            per_matrix += [syrk_tiles, syrk_tiles, update_tiles] * MAX_STEPS
        tasks = [group.spec.batch * count for count in per_matrix]
        return [values[name] for name in GROUP_FIELDS], tasks

    def _build_tables(self) -> None:
        """Build and upload the group, level and segment tables, and make the scratch.

        O(groups·levels) host work and one copy of each table to the device.
        """
        rows_table = []
        tasks_by_level = []
        part_offset = 0
        for group in self.groups:
            row, tasks = self._group_row(group, part_offset)
            rows_table.append(row)
            tasks_by_level.append(tasks)
            part_offset += tasks[LEVEL_NORM]
        level_first = [0] * (LEVELS + 1)
        segments = [[0] * len(self.groups) for _ in range(LEVELS)]
        position = 0
        for level in range(LEVELS):
            level_first[level] = position
            for column, tasks in enumerate(tasks_by_level):
                segments[level][column] = position
                position += tasks[level]
        level_first[LEVELS] = position
        if position >= 2**31:
            raise ValueError(
                f"the plan has {position} tasks, more than the int32 range of the "
                "kernel. Divide the groups between two plans"
            )
        self._level_first = level_first
        self.norm_ready = all(group.geometry is not None for group in self.groups)
        device = self.device
        self.group_table = upload(torch.tensor(rows_table, dtype=torch.int64), device)
        self.level_table = upload(torch.tensor(level_first, dtype=torch.int32), device)
        self.segment_table = upload(torch.tensor(segments, dtype=torch.int32), device)
        all_steps = ns_coefficients(MAX_STEPS)
        coefficients = [value for step in all_steps for value in step]
        self.coef = upload(torch.tensor(coefficients, dtype=torch.float32), device)
        matrices = max(self.num_matrices, 1)
        partials = max(part_offset, 1)
        self.norm = torch.empty(matrices, dtype=torch.float32, device=device)
        self.amax = torch.empty(matrices, dtype=torch.float32, device=device)
        self.scaled_norm = torch.empty(matrices, dtype=torch.float32, device=device)
        self.part = torch.empty(partials, dtype=torch.float32, device=device)
        self.part_max = torch.empty(partials, dtype=torch.int32, device=device)
        self.count = torch.zeros(matrices, dtype=torch.int32, device=device)
        self.queue = block_queue(device)
        self.tiny = float(torch.finfo(self.g_dtype).tiny)
        self.epi_masks = {}
        for gemm_class in (CLASS_PTR, CLASS_TMA):
            pairs = {
                1 << (2 * int(group.split) + group.mode)
                for group in self.groups
                if group.gemm_class == gemm_class and group.mode != EPI_CUBLAS
            }
            self.epi_masks[gemm_class] = sum(pairs)
        self.hints = all(
            group.rows % 16 == 0 and group.cols % 16 == 0 for group in self.groups
        )

    def _build_ws(self, ws_module: ModuleType | None, sm_budget: int) -> Any:
        """Give the WS levels of the groups of the WS class, or None if it is empty.

        Each WS group gets its row in the group table, its place in its slot, and
        no update task if cuBLAS gives its a·X + B X. O(tasks of one step).
        """
        if ws_module is None or not self.num_ws_slots:
            return None
        groups = [
            ws_module.WSGroup(
                row=position,
                rows=group.rows,
                cols=group.cols,
                batch=group.spec.batch,
                slot=group.slot,
                slot_offset=group.slot_offset,
                slot_batch=self._slot_batch[group.slot_key],
                split=group.split,
                update=group.mode != EPI_CUBLAS,
            )
            for position, group in enumerate(self.groups)
            if group.gemm_class == CLASS_WS
        ]
        return ws_module.WSLevels(groups, sm_budget, self.device)

    def device_tensors(self) -> list[torch.Tensor]:
        """Give the device tensors that the plan keeps: tables, scratch, WS records.

        The input table is in the list after the first call. O(1).
        """
        tensors = [
            self.group_table,
            self.level_table,
            self.segment_table,
            self.coef,
            self.norm,
            self.amax,
            self.scaled_norm,
            self.part,
            self.part_max,
            self.count,
            self.queue,
        ]
        if self.input_table is not None:
            tensors.append(self.input_table)
        if self.ws is not None:
            tensors += self.ws.device_tensors()
        return tensors

    def device_bytes(self) -> int:
        """Give the bytes of :meth:`device_tensors` after the first call. O(1)."""
        held = sum(tensor.nbytes for tensor in self.device_tensors())
        if self.input_table is None:
            held += len(self.groups) * len(INPUT_FIELDS) * 8
        return held

    def slot_views(
        self, arena: torch.Tensor, group: _Group
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Give the X, A and B buffers of the slot of ``group``: views of ``arena``."""
        slot_batch = self._slot_batch[group.slot_key]
        x_offset, a_offset, b_offset = self._buffer_offsets[group.slot_key]
        rows, cols = group.rows, group.cols
        x_size, square_size = 2 * slot_batch * rows * cols, slot_batch * rows * rows
        return (
            arena[x_offset : x_offset + x_size].view(2 * slot_batch, rows, cols),
            arena[a_offset : a_offset + square_size].view(slot_batch, rows, rows),
            arena[b_offset : b_offset + square_size].view(slot_batch, rows, rows),
        )

    def descriptors(self, arena: torch.Tensor) -> _Descriptors:
        """Give the TMA descriptors of the TMA slots and of the WS slots of ``arena``.

        Each TMA slot has four: "gram" (X) and "polynomial" (A) have the block of the
        syrk tiles, "update_b" and "update_x" the blocks of the update tiles. The WS
        slots have the descriptors of ``_ns_ws.WSLevels.descriptors``. A descriptor
        holds the address of its buffer, thus a different arena must have its own
        descriptors. O(slots).
        """
        ws_descriptors = None
        if self.ws is not None:
            buffers = [
                self.slot_views(arena, self._first_in_slot(CLASS_WS, slot))
                for slot in range(self.num_ws_slots)
            ]
            ws_descriptors = self.ws.descriptors(buffers)
        return _Descriptors(self._tma_descriptors(arena), ws_descriptors)

    def _first_in_slot(self, gemm_class: int, slot: int) -> _Group:
        """Give the first group of slot ``slot`` of a class. O(groups)."""
        return next(
            member
            for member in self.groups
            if member.gemm_class == gemm_class and member.slot == slot
        )

    def _tma_descriptors(self, arena: torch.Tensor) -> list[dict]:
        """Give the four TMA descriptors of each TMA slot of ``arena``. O(slots)."""
        if not self.num_slots:
            return []
        from triton.tools.tensor_descriptor import TensorDescriptor

        syrk_block = [1, _TMA_TILES[0], _TMA_TILES[1]]
        b_block = [1, _TMA_TILES[2], _TMA_TILES[4]]
        x_block = [1, _TMA_TILES[4], _TMA_TILES[3]]
        per_slot = []
        for slot in range(self.num_slots):
            group = self._first_in_slot(CLASS_TMA, slot)
            x_buffer, a_buffer, b_buffer = self.slot_views(arena, group)
            per_slot.append(
                {
                    "gram": TensorDescriptor.from_tensor(x_buffer, syrk_block),
                    "polynomial": TensorDescriptor.from_tensor(a_buffer, syrk_block),
                    "update_b": TensorDescriptor.from_tensor(b_buffer, b_block),
                    "update_x": TensorDescriptor.from_tensor(x_buffer, x_block),
                }
            )
        return per_slot

    @staticmethod
    def _phase_descriptors(per_slot: list[dict], phase: int) -> list:
        """Give the 12 descriptor arguments of a phase: None where it reads none."""
        arguments: list = []
        for slot in range(MAX_SLOTS):
            if slot >= len(per_slot) or phase < PHASE_GRAM:
                arguments += [None, None, None]
            elif phase == PHASE_UPDATE:
                descriptors = per_slot[slot]
                arguments += [None, descriptors["update_b"], descriptors["update_x"]]
            else:
                name = "gram" if phase == PHASE_GRAM else "polynomial"
                arguments += [per_slot[slot][name], None, None]
        return arguments

    def outputs(self, out_arena: torch.Tensor) -> list[torch.Tensor]:
        """Give the output of each group, in spec order.

        A tall group gives the transposed view of a contiguous (batch, m, n) tensor,
        and a 2-D group gives a 2-D view (``_output_layout``). Each output is one
        ``as_strided`` view of ``out_arena``. O(groups).
        """
        start = out_arena.storage_offset()
        return [
            out_arena.as_strided(size, stride, start + offset)
            for size, stride, offset in self._out_layouts
        ]

    # ── Inputs ──

    def _set_inputs(self, inputs: Sequence[torch.Tensor]) -> torch.Tensor:
        """Upload the input table if the inputs changed, and give the base input.

        The table holds the offset of each input from the input of the first group
        in table order, and its strides. Its content depends only on these values,
        and the key holds all of them, thus an address that comes back after a free
        gives a correct table. The method also sets the alignment hint and the norm
        path. O(groups).
        """
        base = inputs[self.groups[0].index]
        base_address = base.data_ptr()
        size = base.element_size()
        rows = []
        hint = True
        knorm = self.norm_ready
        for group in self.groups:
            tensor = inputs[group.index]
            aligned = tensor.data_ptr() % (4 * size) == 0
            knorm = knorm and tensor.is_contiguous() and aligned
            stack = tensor.unsqueeze(0) if group.spec.two_d else tensor
            view = stack.mT if group.transposed else stack
            stride_batch, stride_row, stride_col = view.stride()
            if group.spec.batch == 1:
                stride_batch = 0
            if stride_col == 1:
                layout = LAYOUT_ROWS
            elif stride_row == 1:
                layout = LAYOUT_COLS
            else:
                layout = LAYOUT_ANY
            offset = (view.data_ptr() - base_address) // size
            other = stride_row if layout == LAYOUT_ROWS else stride_col
            hint = (
                hint
                and layout != LAYOUT_ANY
                and offset % 16 == 0
                and stride_batch % 16 == 0
                and other % 16 == 0
            )
            rows.append([offset, stride_batch, stride_row, stride_col, layout])
        key = (tuple(map(tuple, rows)), hint, knorm)
        if key != self._input_key:
            _refuse_in_capture(
                "the inputs have different addresses or strides than in the last "
                "call, thus the plan must upload a new input table"
            )
            if hint:
                for row in rows:
                    other_column = 2 if row[4] == LAYOUT_ROWS else 3
                    for column in (0, 1, other_column):
                        row[column] //= 16
            table = torch.tensor(rows, dtype=torch.int64)
            self.input_table = upload(table, self.device)
            self._input_key = key
            self._g_hint = hint
            self._knorm = knorm
        return base

    def _aten_norms(self, inputs: Sequence[torch.Tensor]) -> None:
        """Give the norm, amax and fallback norm of each matrix with ATen calls.

        The calls are ``torch.linalg.vector_norm`` with fp32 accumulation, ``amax``,
        and the norm of G / ``amax.clamp_min(tiny)``.

        For an input that the norm levels do not cover. O(elements) device work and
        one copy of each stack in its dtype.
        """
        dims = (-2, -1)
        for group in self.groups:
            tensor = inputs[group.index]
            first, last = group.matrix_base, group.matrix_base + group.spec.batch
            if self.batch_invariant and not group.spec.two_d:
                # One call for each matrix gives the order of a stack of batch 1.
                for matrix in range(group.spec.batch):
                    self._aten_norm(tensor[matrix], group, first + matrix)
                continue
            shape = (1, 1) if group.spec.two_d else (group.spec.batch, 1, 1)
            torch.linalg.vector_norm(
                tensor,
                dim=dims,
                keepdim=True,
                dtype=torch.float32,
                out=self.norm[first:last].view(shape),
            )
            view = tensor.mT if group.transposed else tensor
            amax = view.abs().amax(dim=dims, keepdim=True)
            self.amax[first:last].view(shape).copy_(amax)
            scaled = view / amax.clamp_min(self.tiny)
            torch.linalg.vector_norm(
                scaled,
                dim=dims,
                keepdim=True,
                dtype=torch.float32,
                out=self.scaled_norm[first:last].view(shape),
            )

    def _aten_norm(self, matrix: torch.Tensor, group: _Group, index: int) -> None:
        """Give the norm, amax and fallback norm of one 2-D matrix with ATen calls.

        A 2-D call has the reduction order of a stack of batch 1. O(elements).
        """
        dims = (-2, -1)
        torch.linalg.vector_norm(
            matrix,
            dim=dims,
            keepdim=True,
            dtype=torch.float32,
            out=self.norm[index : index + 1].view(1, 1),
        )
        view = matrix.mT if group.transposed else matrix
        amax = view.abs().amax(dim=dims, keepdim=True)
        self.amax[index : index + 1].view(1, 1).copy_(amax)
        scaled = view / amax.clamp_min(self.tiny)
        torch.linalg.vector_norm(
            scaled,
            dim=dims,
            keepdim=True,
            dtype=torch.float32,
            out=self.scaled_norm[index : index + 1].view(1, 1),
        )

    # ── Launches ──

    def _meta(self, phase: int, last: bool, queue_chunk: int) -> dict:
        """Give the compile-time parameters of one level launch."""
        limits = (
            {"maxnreg": _POLYNOMIAL_MAX_REGISTERS} if phase == PHASE_POLYNOMIAL else {}
        )
        return dict(
            **limits,
            NUM_GROUPS=len(self.groups),
            NUM_SLOTS=self.num_slots,
            HAS_PTR=any(group.gemm_class == CLASS_PTR for group in self.groups),
            PHASE=phase,
            LAST=int(last),
            EPI_PTR=self.epi_masks[CLASS_PTR],
            EPI_TMA=self.epi_masks[CLASS_TMA],
            HINTS=self.hints,
            G_HINT=self._g_hint,
            QUEUE_CHUNK=queue_chunk,
            PRO_TILE=_PRO_TILE,
            PTR_TILES=_PTR_TILES,
            TMA_TILES=_TMA_TILES,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
            enable_fp_fusion=False,
        )

    def _args(
        self,
        level: int,
        num_tasks: int,
        base: torch.Tensor,
        arena: torch.Tensor,
        out_arena: torch.Tensor,
        descriptors: list,
        stats: torch.Tensor | None,
    ) -> tuple:
        """Give the runtime arguments of one level launch."""
        return (
            self.group_table,
            self.input_table,
            self.level_table,
            self.segment_table,
            self.coef,
            self.norm,
            self.amax,
            self.scaled_norm,
            self.part,
            self.part_max,
            self.count,
            self.queue,
            stats,
            arena,
            out_arena,
            base,
            *descriptors,
            _MARGIN,
            _EPS,
            self.tiny,
            level,
            num_tasks,
        )

    def _launch_list(
        self,
        steps: int,
        base: torch.Tensor,
        arena: torch.Tensor,
        out_arena: torch.Tensor,
        per_slot: list[dict],
        stats: torch.Tensor | None,
    ) -> list[_Launch]:
        """Give the Triton launches of one call, cached by the variant parts of a call.

        The first call for a key compiles the variant of each level. The key holds
        each property of the arguments that Triton specializes (the alignment of the
        base input, the None stats, the constexprs), and the other arguments keep
        their properties: the plan tensors and the arenas come from the caching
        allocator, and the counts are not specialized. Thus a call launches the
        cached variant directly, with no argument binding. O(levels).
        """
        aligned = base.data_ptr() % 16 == 0
        key = (steps, self._knorm, self._g_hint, aligned, stats is None)
        launches = self._launches.get(key)
        if launches is not None:
            return launches
        reason = (
            f"the call needs a new compiled variant (steps {steps}, norm levels "
            f"{self._knorm}, input hint {self._g_hint}, aligned {aligned}, stats "
            f"{stats is not None}). Give inputs with the contiguity and the 16-byte "
            "alignment of the warmup"
        )
        if self.frozen:
            raise ValueError(f"the plan is frozen after its warmup, but {reason}")
        _refuse_in_capture(reason)
        launches = []
        first_level = LEVEL_NORM if self._knorm else LEVEL_PROLOGUE
        end_level = FIRST_GEMM_LEVEL + 3 * steps
        for level in range(first_level, end_level):
            num_tasks = self._level_first[level + 1] - self._level_first[level]
            if level < FIRST_GEMM_LEVEL:
                phase = level
            else:
                phase = PHASE_GRAM + (level - FIRST_GEMM_LEVEL) % 3
            if phase in _STREAMING_PHASES:
                tile_loop = not self.full or _STREAMING_TILE_LOOP
            else:
                ptr_only = self.num_slots == 0
                tile_loop = not self.full or (ptr_only and _PTR_GEMM_TILE_LOOP)
            streaming = phase in _STREAMING_PHASES and tile_loop
            chunk = _QUEUE_CHUNK if streaming else 0
            meta = self._meta(phase, level == end_level - 1, chunk)
            grid, compiled, constexprs = num_tasks, None, ()
            if num_tasks:
                descriptors = self._phase_descriptors(per_slot, phase)
                args = self._args(
                    level, num_tasks, base, arena, out_arena, descriptors, stats
                )
                compiled = ns_level_kernel.warmup(*args, grid=(1,), **meta)
                names = ns_level_kernel.arg_names[len(args) :]
                constexprs = tuple(meta[name] for name in names)
                if tile_loop:
                    occupancy = kernel_occupancy(ns_level_kernel, args, meta)
                    units = triton.cdiv(num_tasks, chunk) if chunk else num_tasks
                    grid = stream_grid(units, self.sm_budget, occupancy)
            launches.append(
                _Launch(level, phase, num_tasks, grid, compiled, constexprs)
            )
        self._launches[key] = launches
        return launches

    def run(
        self,
        inputs: Sequence[torch.Tensor],
        arena: torch.Tensor,
        out_arena: torch.Tensor,
        descriptors: _Descriptors,
        steps: int,
        stats: torch.Tensor | None = None,
    ) -> None:
        """Orthogonalize each group into ``out_arena``: one launch for each level.

        ``descriptors`` holds the descriptors of ``arena`` (:meth:`descriptors`). A
        GEMM level has one more launch for the tasks of the WS class. With ``stats``
        (an int64 (groups, 6) tensor of zeros), the kernels add the stats of each
        group to the row of its position in ``groups``. No host synchronization.
        O(steps·Σ batch·m²·n) device work.

        Raises:
            ValueError: If ``stats`` comes with a plan that has a WS group
        """
        if stats is not None and self.ws is not None:
            raise ValueError(
                "the WS levels do not record the stats. Build the plan with "
                "gemm='triton' for a call with stats"
            )
        coefficients = ns_coefficients(steps)
        # Triton launches and compiles on the current device.
        with torch.cuda.device(self.device):
            base = self._set_inputs(inputs)
            if not self._knorm:
                _refuse_in_capture(
                    "an input is not contiguous or not aligned, thus the ATen norm "
                    "calls (which allocate) give the norm"
                )
            launches = self._launch_list(
                steps, base, arena, out_arena, descriptors.tma, stats
            )
            with partition_scope(self.scope_budget, self.device, self.partition):
                if not self._knorm:
                    self._aten_norms(inputs)
                for launch in launches:
                    self._run_level(
                        launch,
                        base,
                        arena,
                        out_arena,
                        descriptors,
                        steps,
                        coefficients,
                        stats,
                    )

    def _run_level(
        self,
        launch: _Launch,
        base: torch.Tensor,
        arena: torch.Tensor,
        out_arena: torch.Tensor,
        descriptors: _Descriptors,
        steps: int,
        coefficients: Sequence[tuple[float, float, float]],
        stats: torch.Tensor | None,
    ) -> None:
        """Launch one level on the current stream: WS, Triton, then the cuBLAS groups.

        O(1) launches, and one cuBLAS call for each cuBLAS group at an update level.
        """
        step = (launch.level - FIRST_GEMM_LEVEL) // 3
        if self.ws is not None and launch.phase >= PHASE_GRAM:
            self.ws.launch(
                launch.phase,
                step,
                step == steps - 1,
                descriptors.ws,
                self.group_table,
                arena,
                out_arena,
                self.coef,
            )
        if launch.num_tasks:
            phase_descriptors = self._phase_descriptors(descriptors.tma, launch.phase)
            args = self._args(
                launch.level,
                launch.num_tasks,
                base,
                arena,
                out_arena,
                phase_descriptors,
                stats,
            )
            launcher = launch.compiled[(launch.grid, 1, 1)]
            launcher(*args, *launch.constexprs)
        if launch.phase == PHASE_UPDATE and self.cublas_groups:
            if stats is not None:
                _refuse_in_capture(
                    "the stats of a cuBLAS group come from ATen calls, which allocate"
                )
            # On a green context, cuBLAS can select a different kernel.
            with _on_primary_context(self.device):
                self._cublas_step(arena, out_arena, step, steps, coefficients, stats)

    def _cublas_step(
        self,
        arena: torch.Tensor,
        out_arena: torch.Tensor,
        step: int,
        steps: int,
        coefficients: Sequence[tuple[float, float, float]],
        stats: torch.Tensor | None,
    ) -> None:
        """Give a·X + B X of step ``step`` with cuBLAS for each EPI_CUBLAS group.

        The stats of such a group come from ATen reductions of the same values.
        O(batch·m²·n) for each group.
        """
        last = step == steps - 1
        outputs = self.outputs(out_arena)
        parity = step % 2
        for group in self.cublas_groups:
            x_buffer, _, b_buffer = self.slot_views(arena, group)
            batch = group.spec.batch
            slot_batch = x_buffer.shape[0] // 2
            current_first = parity * slot_batch + group.slot_offset
            next_first = (1 - parity) * slot_batch + group.slot_offset
            current = x_buffer[current_first : current_first + batch]
            target = x_buffer[next_first : next_first + batch]
            matrix_b = b_buffer[group.slot_offset : group.slot_offset + batch]
            coef_a = coefficients[step][0]
            cublas_update(
                matrix_b, current, target, coef_a, group.split, group.spec.two_d
            )
            if last:
                result = outputs[group.index]
                result = result.unsqueeze(0) if group.spec.two_d else result
                (result.mT if group.transposed else result).copy_(target)
            if stats is not None:
                row = stats[self.groups.index(group)]
                amax = target.abs().amax().float().view(1)
                bits = amax.view(torch.int32).to(torch.int64)
                row[3:4].copy_(torch.maximum(row[3:4], bits))
                if last:
                    row[4:5].copy_(bits)
                    row[5:6].copy_((~torch.isfinite(target)).sum().view(1))


# ── Public API ──────────────────────────────────────────────────────────────


class GroupedNewtonSchulz:
    """The bf16 Newton-Schulz iteration of all shape groups of an optimizer step.

    Build one plan for the shape groups of one wave of the optimizer step. A call
    takes one input stack for each group, and launches one kernel for each level
    over all the groups: 3 + 3·num_iters launches with the norm levels. With WS
    groups, a GEMM level that also has Triton tasks has one more launch. If the
    probe of a group found no epilogue form, cuBLAS gives a·X + B X of that group at
    each step.

    The workspace is the bf16 arena (X, A and B of each slot) and the output arena,
    with the elements of ``workspace_numels`` and ``workspace_bytes`` in total:

    - ``workspace="plan"`` (the preset value): the plan allocates the workspace one
      time and keeps it. The outputs are views of its output arena, thus a call
      writes over the outputs of the call before it.
    - ``workspace="caller"``: each call gets an :class:`NSWorkspace`
      (:meth:`new_workspace`), and the outputs are views of its output arena. The
      outputs are correct only while the caller keeps the workspace and gives it to
      no other call.

    With ``workspace="caller"``, the plan keeps the TMA descriptors for the arena
    address of the last workspace. They refer to a borrowed view of the arena
    (``_launch.borrow``), thus the plan keeps no reference to a buffer of the
    caller. A new address makes new descriptors, O(slots) host work. For the same
    address, the plan only compares it. A CUDA graph of a call holds the addresses
    of its workspace: keep that workspace for each replay.

    The plan also keeps ``device_bytes`` of tables, scratch and counters. Two plans
    (two waves of a step) have their own counters, thus they can exist at the same
    time and run one after the other on one stream. Two such plans can also share
    one caller workspace: the second call then writes over the outputs of the first.
    Do not call one plan on two streams at the same time: the plan holds counters in
    device memory.
    """

    def __init__(
        self,
        specs: Sequence[NSGroupSpec],
        *,
        g_dtype: torch.dtype = torch.float32,
        out_dtype: torch.dtype = torch.bfloat16,
        num_iters: int = 5,
        sm_budget: int | None = None,
        device: torch.device | str | int = "cuda",
        gemm: str = "triton",
        workspace: str = "plan",
        batch_invariant: bool = False,
        partition: bool = True,
    ) -> None:
        """Probe the epilogue of each group, carve the buffers and build the tables.

        Args:
            specs: The shape groups, in the order of the inputs of a call
            g_dtype: The dtype of each input stack (fp32, bf16 or fp16)
            out_dtype: The dtype of the outputs. bf16 is the output of the
                iteration. fp32 and fp16 give that output after ``.to(out_dtype)``
            num_iters: The steps of the schedule, from 5 to 8 (:func:`ns_coefficients`)
            sm_budget: The number of SMs that are free for the kernels. None gives
                the preset ``DEFAULT_SM_BUDGET`` (116)
            device: The CUDA device
            gemm: The GEMM levels. "triton": the Triton level kernel for each group.
                "ws": the Gluon kernels of ``_ns_ws`` for each group that they accept
                (sm_90 and Gluon necessary). "auto": "ws" if one group that they
                accept has a GEMM work batch·m²·n of 2^31 or more
                (``_ns_ws.auto_uses_ws``), else "triton". "auto" also gives "triton"
                on a device or a Triton with no WS kernels
            workspace: "plan" (the preset value): the plan keeps its workspace.
                "caller": each call gets an NSWorkspace
            batch_invariant: False (the preset value): the result of the iteration
                on the stack of each group, which depends on the batch. True: the
                result of the iteration on each matrix as a stack of batch 1, thus
                the batch and the other matrices of a group do not change the result
                of a matrix
            partition: True (the preset value): each call launches on a partition
                stream of sm_budget SMs (``sm_partition.partition_scope``), thus
                the other SMs stay empty for NCCL. False: each call launches on the
                stream of the caller with the grid of sm_budget

        Raises:
            ValueError: If a spec, a dtype, num_iters, the budget, the device, gemm or
                workspace is not valid, if gemm is "ws" with no sm_90 device or no
                Gluon, or if batch_invariant is True and a group has no epilogue form
                for a stack of batch 1
            RuntimeError: If partition is True and no partition is possible

        This synchronizes the host (the probe of each shape group that is not in
        the cache of the probe). O(groups·levels) host work, and O(tasks of one
        step) for the records of the WS levels.
        """
        _check_specs(specs)
        if g_dtype not in _INPUT_DTYPES:
            raise ValueError(f"g_dtype must be fp32, bf16 or fp16, got {g_dtype}")
        if out_dtype not in _OUTPUT_DTYPES:
            raise ValueError(f"out_dtype must be bf16, fp32 or fp16, got {out_dtype}")
        if gemm not in GEMM_CHOICES:
            raise ValueError(
                f"gemm must be one of {GEMM_CHOICES}, got {gemm!r}. Use 'triton' for "
                "the Triton levels"
            )
        self.workspace = _check_workspace_choice(workspace)
        self.batch_invariant = bool(batch_invariant)
        self.partition = bool(partition)
        ns_coefficients(num_iters)
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(
                f"the kernels need a CUDA device, got {device}. Use the torch path "
                "for a different device"
            )
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.specs = list(specs)
        self.g_dtype = g_dtype
        self.out_dtype = out_dtype
        self.num_iters = num_iters
        self.gemm = gemm
        self._plan = _LevelPlan(
            self.specs,
            g_dtype,
            out_dtype,
            resolve_sm_budget(sm_budget),
            device,
            gemm,
            self.batch_invariant,
            self.partition,
        )
        # The SM count of the partition, or the budget on the stream of the caller.
        self.sm_budget = self._plan.sm_budget
        # The arenas, descriptors and outputs of workspace="plan", else None. A
        # caller workspace sets the descriptors and their arena address at a call.
        self.arena: torch.Tensor | None = None
        self.out_arena: torch.Tensor | None = None
        self._descriptors: _Descriptors | None = None
        self._descriptor_key: int | None = None
        self._outputs: list[torch.Tensor] | None = None
        if self.workspace == "plan":
            owned = self.new_workspace()
            self.arena, self.out_arena = owned.arena, owned.out_arena
            self._descriptors = self._plan.descriptors(self.arena)
            self._descriptor_key = self.arena.data_ptr()
            self._outputs = self._plan.outputs(self.out_arena)

    @property
    def workspace_numels(self) -> dict[str, int]:
        """Give the elements of each buffer of a workspace, by NSWorkspace field.

        "arena" is bf16 and "out_arena" has the out_dtype of the plan. A buffer with
        the maximum of a field over some plans is sufficient for each of them.
        """
        return {"arena": self._plan.arena_size, "out_arena": self._plan.out_size}

    @property
    def workspace_bytes(self) -> int:
        """Give the device bytes of one workspace: the arena and the output arena."""
        out_size = self.out_dtype.itemsize
        return 2 * self._plan.arena_size + out_size * self._plan.out_size

    @property
    def device_bytes(self) -> int:
        """Give the device bytes that the plan keeps for as long as it exists.

        The bytes of the tables, the scratch, the counters and the WS records, with
        the input table that the first call makes. With workspace="plan", the
        workspace (``workspace_bytes``) also. The caching allocator can hold more: it
        rounds each tensor up to a multiple of 512 bytes, and it can give a tensor of
        1 MiB or more a cached block that is larger by less than 1 MiB. O(1).
        """
        workspace = self.workspace_bytes if self.workspace == "plan" else 0
        return self._plan.device_bytes() + workspace

    def new_workspace(self) -> NSWorkspace:
        """Give a new workspace of the plan: ``torch.empty`` buffers on its device."""
        return NSWorkspace(
            arena=torch.empty(
                self._plan.arena_size, dtype=torch.bfloat16, device=self.device
            ),
            out_arena=torch.empty(
                self._plan.out_size, dtype=self.out_dtype, device=self.device
            ),
        )

    @property
    def modes(self) -> dict[int, str]:
        """Give the epilogue mode of each group: "fma", "separate" or "cublas"."""
        return {group.index: MODE_NAMES[group.mode] for group in self._plan.by_index}

    @property
    def classes(self) -> dict[int, str]:
        """Give the GEMM class of each group: "ws", "tma" or "ptr"."""
        return {
            group.index: CLASS_NAMES[group.gemm_class] for group in self._plan.by_index
        }

    def warmup(self, *, freeze: bool = False) -> None:
        """Compile each level with contiguous inputs of zeros, and wait for the device.

        Call it before the first training step. It synchronizes the host. With
        workspace="caller", the call gets a temporary workspace. With ``freeze``, the
        plan then refuses a call that needs a new compiled variant (:meth:`freeze`).
        """
        inputs = []
        for spec in self.specs:
            if spec.two_d:
                shape: tuple[int, ...] = (spec.rows, spec.cols)
            else:
                shape = (spec.batch, spec.rows, spec.cols)
            inputs.append(torch.zeros(shape, dtype=self.g_dtype, device=self.device))
        workspace = self.new_workspace() if self.workspace == "caller" else None
        self(inputs, workspace=workspace)
        torch.cuda.synchronize(self.device)
        if freeze:
            self.freeze()

    def freeze(self) -> None:
        """Make each later call that needs a new compiled variant raise ValueError.

        A new variant compiles for some seconds, and different ranks compile at
        different times. Inside the collectives of a training step, that can cause
        an NCCL timeout. Thus freeze each plan after its warmup. O(1).
        """
        self._plan.frozen = True

    def _check_workspace(self, workspace: NSWorkspace) -> tuple[torch.Tensor, ...]:
        """Do a check of a caller workspace, and give its arena and output arena.

        Raises:
            ValueError: If workspace.arena8 is not None, or if a buffer does not
                agree with the plan (``_check_workspace_buffers``)
        """
        if workspace.arena8 is not None:
            raise ValueError(
                "a bf16 plan has no fp8 arena: give workspace.arena8=None, got "
                f"{type(workspace.arena8).__name__}"
            )
        return tuple(
            _check_workspace_buffers(
                [
                    ("arena", workspace.arena, self._plan.arena_size, torch.bfloat16),
                    (
                        "out_arena",
                        workspace.out_arena,
                        self._plan.out_size,
                        self.out_dtype,
                    ),
                ],
                self.device,
            )
        )

    def _descriptors_of(self, arena: torch.Tensor) -> _Descriptors:
        """Give the TMA descriptors of an arena, and keep them for its address.

        An arena at the address of the last arena gets the descriptors of the last
        arena. A new address gets descriptors of a borrowed view of the arena
        (``_launch.borrow``). O(1) host work for the same address, O(slots) else.
        """
        address = arena.data_ptr()
        if address != self._descriptor_key:
            borrowed = borrow(arena[: self._plan.arena_size])
            self._descriptors = self._plan.descriptors(borrowed)
            self._descriptor_key = address
        return self._descriptors

    def _check_inputs(self, inputs: Sequence[torch.Tensor]) -> None:
        """Check the inputs of a call against the specs.

        Raises:
            ValueError: If the count, a shape, a dtype, the device or the strides of
                an input do not match
        """
        if len(inputs) != len(self.specs):
            raise ValueError(
                f"the plan has {len(self.specs)} shape groups, got {len(inputs)} "
                "inputs. Give one input for each group, in the order of the specs"
            )
        for spec, tensor in zip(self.specs, inputs, strict=True):
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(
                    f"each input must be a torch.Tensor, got {type(tensor).__name__}"
                )
            if spec.two_d:
                expected: tuple[int, ...] = (spec.rows, spec.cols)
            else:
                expected = (spec.batch, spec.rows, spec.cols)
            if (
                tuple(tensor.shape) != expected
                or tensor.dtype != self.g_dtype
                or tensor.device != self.device
            ):
                raise ValueError(
                    f"an input of shape {tuple(tensor.shape)}, {tensor.dtype} on "
                    f"{tensor.device} does not match {spec} ({self.g_dtype} on "
                    f"{self.device}). Give the input of the spec"
                )
            _check_extent(tensor)

    def __call__(
        self,
        inputs: Sequence[torch.Tensor],
        *,
        workspace: NSWorkspace | None = None,
    ) -> list[torch.Tensor]:
        """Orthogonalize each group, and give the outputs (a tall group is transposed).

        Args:
            inputs: One stack for each spec, in spec order
            workspace: The buffers of the call for a plan with workspace="caller".
                None for a plan with workspace="plan"

        Returns:
            The output of each group, as views of the output arena of the plan or
            of ``workspace.out_arena``

        Raises:
            ValueError: If the inputs do not match the specs, if the workspace does
                not agree with the workspace mode of the plan, or if a buffer of the
                workspace is not valid

        No host synchronization. O(num_iters·Σ batch·m²·n) device work. A caller
        workspace adds O(groups) host work for the output views.
        """
        caller = _check_call_workspace(self.workspace, workspace)
        self._check_inputs(inputs)
        if caller is None:
            arena, out_arena, outputs = self.arena, self.out_arena, self._outputs
        else:
            arena, out_arena = self._check_workspace(caller)
            outputs = self._plan.outputs(out_arena)
        descriptors = self._descriptors_of(arena)
        self._plan.run(inputs, arena, out_arena, descriptors, self.num_iters)
        return list(outputs)


# The most plans in the cache of :func:`orthogonalize`. A new plan over the limit
# removes the plan that a call used last the longest time ago.
MAX_SINGLE_PLANS = 64
# (rows, cols, batch, dtype, split, 2-D, device index, budget, partition, batch
# invariance) -> the plan of one group, in the sequence of the last use.
_SINGLE_PLANS: OrderedDict[tuple, _LevelPlan] = OrderedDict()
# True after freeze_plans(): a new key of the cache raises.
_FROZEN_CACHE = False


def freeze_plans(frozen: bool = True) -> None:
    """Set the freeze of the plan cache of :func:`orthogonalize`.

    With ``frozen``, a call of :func:`orthogonalize` whose plan is not in the cache
    raises ValueError, and each cached plan refuses a new compiled variant. A new
    plan runs the probe (a host synchronization) and compiles, thus it must not
    occur inside the collectives of a training step. Call it after
    :func:`warmup_orthogonalize`. O(plans).
    """
    global _FROZEN_CACHE
    _FROZEN_CACHE = bool(frozen)
    for plan in _SINGLE_PLANS.values():
        plan.frozen = _FROZEN_CACHE


def _single_plan(
    G: torch.Tensor,
    split: bool,
    sm_budget: int,
    partition: bool = True,
    batch_invariant: bool = False,
) -> _LevelPlan:
    """Give the cached plan of the shape group of G. A new key runs the probe.

    Raises:
        ValueError: If the key is new and :func:`freeze_plans` froze the cache
    """
    two_d = G.ndim == 2
    batch = 1 if two_d else G.shape[0]
    rows, cols = G.shape[-2:]
    key = (rows, cols, batch, G.dtype, split, two_d, G.device.index, sm_budget)
    key += (partition, batch_invariant)
    plan = _SINGLE_PLANS.get(key)
    if plan is not None:
        _SINGLE_PLANS.move_to_end(key)
        return plan
    if _FROZEN_CACHE:
        raise ValueError(
            f"the plan cache of orthogonalize is frozen, but the call needs a new plan "
            f"for the key {key}. Give this shape to warmup_orthogonalize before the "
            "freeze"
        )
    spec = NSGroupSpec(rows, cols, batch, split=split, two_d=two_d)
    plan = _LevelPlan(
        [spec],
        G.dtype,
        torch.bfloat16,
        sm_budget,
        G.device,
        batch_invariant=batch_invariant,
        partition=partition,
    )
    _SINGLE_PLANS[key] = plan
    while len(_SINGLE_PLANS) > MAX_SINGLE_PLANS:
        _SINGLE_PLANS.popitem(last=False)
    return plan


def orthogonalize(
    G: torch.Tensor,
    math_dtype: torch.dtype = torch.bfloat16,
    split_baddbmm: bool = False,
    stats: dict[str, torch.Tensor] | None = None,
    num_iters: int = 5,
    variant: str = "default",
    *,
    sm_budget: int | None = None,
    batch_invariant: bool = False,
    partition: bool = True,
) -> torch.Tensor:
    """Give the bf16 Newton-Schulz iteration of G, with math_dtype bf16.

    The first call for a shape group (or :func:`warmup_orthogonalize`) builds its
    plan: the probe of a·X + B X synchronizes the host. The plan is in a cache.
    After that, a call does not synchronize the host. Each call allocates its
    buffers and its output from the caching allocator.

    All the calls of one shape group share the plan in the cache, and a call writes
    the device tables of that plan. Thus a CUDA graph that captures this function
    reads the tables of the last call before each replay. For a graph, build a
    :class:`GroupedNewtonSchulz` and keep it for the graph only.

    Args:
        G: (rows, cols) or (batch, rows, cols), fp32, bf16 or fp16, CUDA, any strides
        math_dtype: Only torch.bfloat16
        split_baddbmm: True for a·X + B X as ``bmm`` then ``add_``, False for
            ``baddbmm``. The preset rule of NSGroupSpec is max(rows, cols) > 1024
        stats: If a dict, the function fills it with the six stats of the
            iteration: the fp32 0-d tensors g_amax, g_fro, x0_amax, peak_amax and
            o_amax, and the int64 0-d tensor n_nonfinite. A NaN value can have a
            different NaN payload
        num_iters: The steps, from 5 to 8
        variant: Only "default"
        sm_budget: The number of SMs that are free for the kernels. None gives the
            preset ``DEFAULT_SM_BUDGET`` (116)
        batch_invariant: True gives the result of the iteration on each matrix as a
            stack of batch 1 (``GroupedNewtonSchulz``)
        partition: True (the preset) launches on a partition stream of sm_budget SMs,
            False on the stream of the caller (``GroupedNewtonSchulz``)

    Returns:
        The bf16 result with the shape of G. For rows > cols it is the transposed
        view of a contiguous tensor, else it is contiguous

    Raises:
        ValueError: If variant or math_dtype asks for a different path, if G is not
            a valid CUDA input, if num_iters, stats or sm_budget is not valid, or if
            the plan cache is frozen and the plan is new. In a CUDA graph capture,
            the buffers of a call come from the pool of the graph

    O(num_iters·batch·m²·n) device work, with m = min(rows, cols).
    """
    _check_variant(math_dtype, variant)
    ns_coefficients(num_iters)
    _check_input(G)
    if stats is not None and not isinstance(stats, dict):
        raise ValueError(f"stats must be a dict or None, got {type(stats).__name__}")
    budget = resolve_sm_budget(sm_budget)
    plan = _single_plan(
        G, bool(split_baddbmm), budget, bool(partition), bool(batch_invariant)
    )
    arena = torch.empty(plan.arena_size, dtype=torch.bfloat16, device=G.device)
    out_arena = torch.empty(plan.out_size, dtype=torch.bfloat16, device=G.device)
    table = None
    if stats is not None:
        table = torch.zeros(1, len(STATS_FIELDS), dtype=torch.int64, device=G.device)
    plan.run([G], arena, out_arena, plan.descriptors(arena), num_iters, table)
    if table is not None:
        amax_columns = table[0, :5].to(torch.int32).view(torch.float32)
        for column, name in enumerate(STATS_FIELDS[:5]):
            stats[name] = amax_columns[column]
        stats["n_nonfinite"] = table[0, 5]
    return plan.outputs(out_arena)[0]


def warmup_orthogonalize(
    shapes: Sequence[tuple[int, ...]],
    *,
    dtype: torch.dtype = torch.float32,
    split_baddbmm: bool | None = None,
    num_iters: int = 5,
    sm_budget: int | None = None,
    device: torch.device | str | int = "cuda",
    batch_invariant: bool = False,
    partition: bool = True,
) -> dict[tuple[int, ...], str]:
    """Build the plan of each shape and compile its kernels before the first step.

    Args:
        shapes: (rows, cols) or (batch, rows, cols) of each input of
            :func:`orthogonalize`
        dtype: The dtype of the inputs
        split_baddbmm: The flag of the calls. None gives the rule
            max(rows, cols) > 1024
        num_iters: The steps of the calls
        sm_budget: The SM budget of the calls
        device: The CUDA device
        batch_invariant: The batch invariance of the calls
        partition: The partition flag of the calls

    Returns:
        The epilogue mode of each shape: "fma", "separate" or "cublas"

    Raises:
        ValueError: As :func:`orthogonalize`

    It synchronizes the host. O(shapes) plan builds.
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    modes = {}
    for shape in shapes:
        G = torch.zeros(shape, dtype=dtype, device=device)
        split = max(shape[-2:]) > 1024 if split_baddbmm is None else split_baddbmm
        orthogonalize(
            G,
            split_baddbmm=split,
            num_iters=num_iters,
            sm_budget=sm_budget,
            batch_invariant=batch_invariant,
            partition=partition,
        )
        budget = resolve_sm_budget(sm_budget)
        plan = _single_plan(
            G, bool(split), budget, bool(partition), bool(batch_invariant)
        )
        modes[tuple(shape)] = MODE_NAMES[plan.groups[0].mode]
    torch.cuda.synchronize(device)
    return modes
