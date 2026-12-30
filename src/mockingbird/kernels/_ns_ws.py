"""The warp-specialized (WS) GEMM levels of the Newton-Schulz iterations (Gluon).

What the kernels calculate
--------------------------
A plan with ``gemm="ws"`` puts each group that :func:`eligible` accepts into the WS
class. For the groups of that class, one launch of a kernel of this module does all
the tasks of one GEMM level of one step. Two policies (:data:`POLICIES`) share the
loader and the MMA partitions.

The "bf16" policy, for ``GroupedNewtonSchulz`` (``newton_schulz``):

- :func:`_syrk_kernel` without the add: A = X Xᵀ
- :func:`_syrk_kernel` with the add: B = c·A A + b·A
- :func:`_update_kernel`: X = a·X + B X, into the other half of X, or into the
  output at the last step.

The "fp16" policy, for ``GroupedNewtonSchulzFp16`` (``newton_schulz_fp16``), with
the α and β values of the schedule row of each matrix. The robust scaling of that
plan has the S4 code of step 1 and the split storage of X (SPLIT). The default
scaling has neither: each step reads its α and β from the row, and X is X̂. With
residual steps k less than the steps, the steps after k have no split, and step k
reads R̂ but writes none (``_ns16_tiles.split_flags``: SPLIT_IN and SPLIT_OUT of the
update).

- :func:`_syrk16_kernel` without the add: Â = fp16(α1·X̂ X̂ᵀ). In step 1 of the
  robust scaling, each tile also adds its S4 part to the S4 sum of its matrix with
  one int64 atomic.
- :func:`_syrk16_kernel` with the add: B̂ = fp16(fma(Â Â, α2, fp32(β2·Â))), and with
  SPLIT B̂₈ = fp8(2^-6·B̂). In step 1 of the robust scaling, each task calculates α2
  and β2 from the S4 sum, and tile (0, 0) of each matrix writes the schedule of the
  next steps.
- :func:`_update16_kernel`: X′ = fma(B̂₈·R̂ + B̂·X̂, α3, fp32(β3·(X̂ + 2^-6·R̂))). It
  stores X̂′ = fp16(X′) and R̂′ = fp8(2^6·(X′ − X̂′)) into the other half of X̂ and
  R̂ᵀ, or (X̂′ + 2^-6·R̂′)·2^-kx into the output at the last step. Without SPLIT:
  X′ = fma(B̂·X̂, α3, fp32(β3·X̂)), and X̂′ or fp32(X̂′)·2^-kx.

The other levels of these groups (the norms, the schedule and the prologue) stay in
the Triton level kernel of the plan. The GEMM levels of the other groups also stay
there. A bf16 group whose probe keeps cuBLAS for a·X + B X has no task in the update
kernel.

The bit contract
----------------
The bf16 policy gives the bits of the Triton levels (``_ns_tiles``):

- Each wgmma of a [128, 64] x [64, 128] tile is four instructions of k = 16, in
  increasing k, into one fp32 accumulator that starts at zero. The first k step
  adds the zero accumulator, as the k loops of ``_ns_tiles`` do (their compiled
  wgmma has no ``use_acc`` flag). Thus the sign of a zero sum is also the same. The
  tile shape, the task order and the grid do not change the sum of an element.
- TMA fills a box outside the tensor with zeros, as the masked loads do.
- The epilogues are those of ``syrk_epilogue`` and ``update_epilogue``: fma(c, p,
  rn(b·a)) for B, and fma(a, x, p) or p + rn(a·x) for a·X + B X, with p the
  product. For a group with ``split_baddbmm``, p rounds to bf16 first.

The rounding points are those of the Triton levels. Each kernel of this module
compiles with FP fusion off, thus each fp32 product, add and ``gl.fma`` of an
epilogue rounds one time, to nearest, and keeps subnormal values.

The fp16 policy gives the bits of the fp16 Triton levels (``_ns16_tiles``):

- The product of an update tile is one chain from zero: the k32 wgmma instructions
  of B̂₈·R̂ from the first k to the last (SPLIT), then the k16 instructions of B̂·X̂. The
  bits of a wgmma chain depend only on the operands and on the order of the
  instructions, not on the tile shape. Each tile has 128 rows on two warpgroups,
  and ``warpgroup_mma`` is always wgmma, thus the fp8 product never compiles to
  mma.sync. The fp8 instructions use the preset of Triton for the accumulation,
  as the Triton levels do: the sm_90 fp8 tensor cores add the chain with less
  precision than fp32 (the exception of ``newton_schulz_fp16``).
- B̂₈ = fp8(2^-6·B̂) is a function of each element of B̂. Thus the B̂₈ that the
  polynomial epilogue stores has the values that the Triton TMA tiles calculate in
  registers.
- The epilogues do the operations of ``syrk_store``, ``s4_tile_part`` and
  ``update_store`` in the same sequence. Each fp32 product, add and FMA is a plain
  Triton operation with FP fusion off, thus it rounds to nearest and keeps subnormal
  values. The conversions to fp16 and to fp8 round to nearest
  (fp8 with saturation). The S4 sum adds integer terms, thus a sum in row slices
  gives the sum of the Triton tiles.
- The fp64 scalars of step 1 come from the functions of ``_ns16_schedule``: a Gluon
  kernel can call a ``triton.jit`` function of scalars. Each fp16 kernel compiles
  with FP fusion off, thus the compiler does not contract that fp64 arithmetic.

The work layout
---------------
One CTA has three partitions:

- The loader (one warp) claims each task, puts it into a ring of TASK_DEPTH slots
  in shared memory, and starts the TMA loads of its k tiles into a ring of stages.
- The MMA partition (two warpgroups) gets each task from the task ring, starts the
  wgmma of one 128 x 128 output tile over increasing k, and stores the product in
  shared memory.
- The epilogue (EPILOGUE_WARPS warps) gets each task from the task ring, reads the
  product in row slices and stores the result, while the MMA partition calculates
  the next tile.

With SPLIT, the fp16 update puts the fp8 stages of a task into the same k ring,
before its fp16 stages. An fp8 stage holds a B̂₈ box [128, 128] and an R̂ᵀ box
[128, 128] in the bytes of one fp16 stage, thus it has two k steps. A task with an
odd number of k steps ends its fp8 chain with one stage of half the size. The MMA
partition starts the fp8 chain, then the fp16 chain into the same accumulator.

The mbarriers order only the partitions of one CTA. Each stage of the k ring, each
slot of the task ring and the product buffer have a "ready" barrier and an "empty"
barrier. The k ring lets the TMA loads of the next stages run during the wgmma of
the current stage, and the product buffer lets the epilogue of one tile run during
the wgmma of the next tile. Each arrive comes from one thread. Before the arrive of
a partition of more than one warp, Triton puts a barrier of the partition, thus
each warp completes its accesses to the stage first. A task of -1 in the task ring
tells the two consumers that the CTA has no more tasks.

The tasks. At plan build, the host makes one record of RECORD_WIDTH int32 values for
each task of a level (``RECORD_FIELDS``), longest task first. The loader claims the
next record with one atomic add on a claim counter, CLAIM_AHEAD TMA loads before the
last load of its current task, thus the atomic completes during these loads. A CTA
that starts late claims fewer tasks, and the other CTAs do its share. The last CTA
to finish its claims (a done counter) sets the two counters to zero again, thus each
launch and each replay of a CUDA graph start at zero. No CTA waits for a different
CTA.

The buffers. The kernels of a policy read the group table of its plan
(``_ns_kernel`` or ``_ns16_kernel``). They read the X, A and B buffers of a slot
(and the R̂ᵀ and B̂₈ buffers of an fp16 slot) through 2-D views (matrices × rows,
columns), with one TMA descriptor for each operand and slot. m is a multiple of the
64-wide k step, thus a k box never holds two matrices. A row box at the end of a
matrix (m = 192: rows 128 to 255, or the last 128 rows of R̂ᵀ for n = 10944) holds
rows of the next matrix. These rows give only output rows and columns at m (or n)
or more, which the epilogue masks: each stored element is a sum over its own row of
the left operand and its own column of the right operand.

The input prerequisites
-----------------------
An sm_90 device and the Gluon API of Triton 3.8 or a subsequent version. For each
group, m is a multiple of 64, n is a multiple of 8 (16-byte TMA rows), and m·n is
less than 2^31 (int32 offsets inside a matrix). Thus the fp8 rows of R̂ᵀ and B̂₈ (m
bytes) are also 16-byte TMA rows. A plan has at most MAX_WS_SLOTS different (m, n),
and each record value fits int32. The fp16 plan gives the buffers of the
specification layout: X̂ (2·S, m, n), Â and B̂ (S, m, m) fp16, and with SPLIT R̂ᵀ
(2·S, n, m) and B̂₈ (S, m, m) fp8 e4m3.

The SM budget
-------------
The rings and the product buffer fill most of the shared memory of an SM, thus one
SM holds one CTA. The grid is min(tasks, min(sm_budget, SMs) × the CTAs that one SM
holds), thus the kernels use at most ``sm_budget`` SMs. The budget changes only the
CTA that does a task, not the bits.

Public names: :data:`AUTO_MIN_WORK`, :data:`AUTO_MIN_WORK_FP16`,
:data:`MAX_WS_SLOTS`, :data:`POLICIES`, :data:`RECORD_FIELDS`, :class:`Fp16Tables`,
:class:`WSGroup`, :func:`auto_uses_ws`, :func:`eligible`, :func:`task_records`,
:class:`WSLevels`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from mockingbird.kernels import _ns_kernel
from mockingbird.kernels._launch import (
    INT32_LIMIT,
    ctas_per_sm,
    device_sms,
    stream_grid,
    upload,
)
from mockingbird.kernels._ns16_kernel import COL_A16 as G16_A16
from mockingbird.kernels._ns16_kernel import COL_B8_16 as G16_B8_16
from mockingbird.kernels._ns16_kernel import COL_B16 as G16_B16
from mockingbird.kernels._ns16_kernel import COL_COLS as G16_COLS
from mockingbird.kernels._ns16_kernel import COL_COLS16 as G16_COLS16
from mockingbird.kernels._ns16_kernel import COL_MATRIX_BASE as G16_MATRIX_BASE
from mockingbird.kernels._ns16_kernel import COL_OUT16 as G16_OUT16
from mockingbird.kernels._ns16_kernel import COL_ROWS as G16_ROWS
from mockingbird.kernels._ns16_kernel import COL_ROWS16 as G16_ROWS16
from mockingbird.kernels._ns16_kernel import COL_RT16 as G16_RT16
from mockingbird.kernels._ns16_kernel import COL_SLOT_BATCH as G16_SLOT_BATCH
from mockingbird.kernels._ns16_kernel import COL_SLOT_OFFSET as G16_SLOT_OFFSET
from mockingbird.kernels._ns16_kernel import COL_X16 as G16_X16
from mockingbird.kernels._ns16_kernel import GROUP_WIDTH as G16_WIDTH
from mockingbird.kernels._ns16_schedule import (
    D_S4_LIMIT,
    D_S4_SCALE,
    MAX_STEPS,
    MIN_STEPS,
    SC_FIRST_STEP,
    SC_OUT,
    ST_ALPHA1,
    ST_ALPHA2,
    ST_ALPHA3,
    ST_BETA2,
    ST_BETA3,
    STEP_WIDTH,
    s4_loads,
    s4_rest,
    s4_step1,
    schedule_width,
)
from mockingbird.kernels._ns16_tiles import (
    B8_DOWN,
    RESID_DOWN,
    RESID_UP,
    check_residual_steps,
    split_flags,
)
from mockingbird.kernels._ns_kernel import (
    COL_A16,
    COL_B16,
    COL_COLS,
    COL_COLS16,
    COL_EPILOGUE,
    COL_OUT16,
    COL_ROWS,
    COL_ROWS16,
    COL_SLOT_BATCH,
    COL_SLOT_OFFSET,
    COL_SPLIT,
    COL_X16,
    GROUP_WIDTH,
)

__all__ = [
    "AUTO_MIN_WORK",
    "AUTO_MIN_WORK_FP16",
    "MAX_WS_SLOTS",
    "POLICIES",
    "RECORD_FIELDS",
    "Fp16Tables",
    "WSGroup",
    "WSLevels",
    "auto_uses_ws",
    "eligible",
    "task_records",
]

# ── Constants ───────────────────────────────────────────────────────────────

PHASE_GRAM = int(_ns_kernel.PHASE_GRAM)
PHASE_POLYNOMIAL = int(_ns_kernel.PHASE_POLYNOMIAL)
PHASE_UPDATE = int(_ns_kernel.PHASE_UPDATE)

# The tiles. No tile, stage or slice size changes the bits. The k step of the two
# kernels is 64: m must be a multiple of it (the module docstring tells why).
SYRK_BLOCK = 128
SYRK_BLOCK_K = 64
UPDATE_BLOCK_M = 128
UPDATE_BLOCK_N = 128
UPDATE_BLOCK_K = 64
# The rows of a group of update tiles in the task order (the order of tl.swizzle2d).
UPDATE_GROUP_M = 8
# The stages of the k ring. The update product stays fp32 in shared memory when a
# group of the class has no split_baddbmm, and that buffer uses the memory of one
# stage.
_SYRK_STAGES = 4
_UPDATE_STAGES_BF16 = 5
_UPDATE_STAGES_FP32 = 4
# The rows of one epilogue slice. Without the alignment hints the update epilogue
# spills with slices of 64 rows, thus it uses 32.
_SYRK_SLICE = 32
_UPDATE_SLICE = 64
_UPDATE_SLICE_NO_HINTS = 32
# The warps of the MMA partition (two warpgroups), and the register limit of a
# thread. The loader needs few registers, and the epilogue warps get the registers
# that it releases, thus the epilogue slices do not spill.
_MMA_WARPS = 8
_MAX_REGISTERS = 128
_LOADER_REGISTERS = gl.constexpr(24)
_SYRK_EPILOGUE_REGISTERS = gl.constexpr(152)
_UPDATE_EPILOGUE_REGISTERS = gl.constexpr(160)
# The fp16 update epilogue also reads R̂ᵀ and stores R̂′ through layout conversions:
# it uses more registers, and the MMA warps keep 144.
_UPDATE16_EPILOGUE_REGISTERS = gl.constexpr(216)
# The stages of the k ring of the fp16 update: the fp32 product uses the memory of
# one stage, and each layout conversion of the epilogue uses scratch memory.
_UPDATE16_STAGES = 4
EPILOGUE_WARPS = gl.constexpr(4)
# The slots of the task ring: the loader can be this many tasks before the slower
# consumer.
TASK_DEPTH = gl.constexpr(3)
# The loader claims its next task this many TMA loads before the last load of its
# current task.
CLAIM_AHEAD = gl.constexpr(2)
# The different (m, n) of the WS class of one plan: one descriptor set for each.
MAX_WS_SLOTS = 8
# The GEMM work batch·m²·n of one group from which gemm="auto" uses the WS class
# (``auto_uses_ws``): the limit of a timing of each workload group on the H200,
# at the full budget and at 116 SMs. The fp16 limit is higher: below it, the fp16
# WS levels of the groups with m <= 192 are not faster than the Triton levels, and
# a single small group keeps the Triton levels.
AUTO_MIN_WORK = 2**31
AUTO_MIN_WORK_FP16 = 2**33
# The epilogue policies: the operands and the epilogues of the plan of each.
POLICIES = ("bf16", "fp16")
# Triton 3.9 calls the method that views shared memory as a different dtype
# ``reinterpret``, and Triton 3.8 ``_reinterpret``.
_PUBLIC_REINTERPRET = gl.constexpr(hasattr(gl.shared_memory_descriptor, "reinterpret"))

# The fields of a task record (int32): the row of the group in the group table,
# the matrix in its group, the tile, the k steps, the slot, and the first rows of
# the TMA boxes in the 2-D views. Syrk: the rows of the tiles tile_row and tile_col
# of the operand. Update: the rows of the B tile (also of the B̂₈ tile), the first X
# row of the matrix, and for the fp16 policy the rows of the R̂ᵀ tile (else 0).
RECORD_FIELDS = (
    "group",
    "matrix",
    "tile_row",
    "tile_col",
    "k_steps",
    "slot",
    "row_a",
    "row_b",
    "row_c",
)
RECORD_WIDTH = gl.constexpr(len(RECORD_FIELDS))
R_GROUP = gl.constexpr(0)
R_MATRIX = gl.constexpr(1)
R_TILE_ROW = gl.constexpr(2)
R_TILE_COL = gl.constexpr(3)
R_K_STEPS = gl.constexpr(4)
R_SLOT = gl.constexpr(5)
R_ROW_A = gl.constexpr(6)
R_ROW_B = gl.constexpr(7)
R_ROW_C = gl.constexpr(8)
# The epilogue mode of fma(a, x, p) in the group table (``_ns_probe.EPI_FMA``).
_EPI_FMA = gl.constexpr(0)


# ── Checks ──────────────────────────────────────────────────────────────────


def eligible(rows: int, cols: int) -> bool:
    """Give True if the WS kernels accept a group of (m, n) matrices, m <= n.

    m must be a multiple of the 64-wide k step, n a multiple of 8 (16-byte TMA
    rows), and m·n less than 2^31 (int32 offsets inside a matrix). O(1).
    """
    return (
        rows % SYRK_BLOCK_K == 0
        and rows % UPDATE_BLOCK_K == 0
        and cols % 8 == 0
        and rows * cols < INT32_LIMIT
    )


def auto_uses_ws(groups: Sequence[tuple[int, int, int]], policy: str = "bf16") -> bool:
    """Give True if gemm="auto" puts the eligible groups of a plan into the WS class.

    The rule: one eligible group has a GEMM work batch·m²·n of AUTO_MIN_WORK (bf16)
    or AUTO_MIN_WORK_FP16 (fp16) or more. A WS level has a larger fixed cost than a
    Triton level, thus a plan of small groups only keeps the Triton levels. With a
    large group in the plan, all the eligible groups go into the WS class: a plan
    that mixes the classes has one more launch for each GEMM level. O(groups).

    Args:
        groups: (m, n, batch) of each group of the plan, m <= n
        policy: "bf16" or "fp16", the plan of the groups

    Returns:
        True if the plan uses the WS class

    Raises:
        ValueError: If the policy is not one of POLICIES
    """
    _check_policy(policy)
    limit = AUTO_MIN_WORK_FP16 if policy == "fp16" else AUTO_MIN_WORK
    return any(
        eligible(rows, cols) and batch * rows * rows * cols >= limit
        for rows, cols, batch in groups
    )


def _check_policy(policy: str) -> None:
    """Do a check of the epilogue policy.

    Raises:
        ValueError: If the policy is not one of POLICIES
    """
    if policy not in POLICIES:
        raise ValueError(
            f"the WS policy must be one of {POLICIES}, got {policy!r}. Use 'bf16' "
            "for GroupedNewtonSchulz and 'fp16' for GroupedNewtonSchulzFp16"
        )


def _check_groups(groups: Sequence[WSGroup]) -> None:
    """Check the groups of the WS class of one plan.

    Raises:
        ValueError: If there is no group, if a group shape is not eligible, or if
            the slots are not 0 to MAX_WS_SLOTS - 1 with one (m, n) each
    """
    if not groups:
        raise ValueError(
            "the WS levels need at least one group. Do not build them for a plan "
            "with no group of the WS class"
        )
    shapes: dict[int, tuple[int, int]] = {}
    for group in groups:
        if not eligible(group.rows, group.cols):
            raise ValueError(
                f"the WS kernels do not accept a {group.rows} x {group.cols} group: m "
                "must be a multiple of 64, n a multiple of 8, and m·n less than 2^31. "
                "Put the group into the Triton class"
            )
        if not 0 <= group.slot < MAX_WS_SLOTS:
            raise ValueError(
                f"a WS slot must be from 0 to {MAX_WS_SLOTS - 1}, got {group.slot}. "
                "Put the other shapes into the Triton class"
            )
        shape = shapes.setdefault(group.slot, (group.rows, group.cols))
        if shape != (group.rows, group.cols):
            raise ValueError(
                f"WS slot {group.slot} holds {shape} and {(group.rows, group.cols)}. "
                "Give each (m, n) its own slot"
            )
    if sorted(shapes) != list(range(len(shapes))):
        raise ValueError(
            f"the WS slots must be 0 to {len(shapes) - 1}, got {sorted(shapes)}. "
            "Give the slots the values 0, 1, 2 and so on"
        )


def _check_records(records: torch.Tensor) -> None:
    """Check that each task has a k step and that each record value fits int32.

    The MMA partition releases the last stage of each task to the loader. A task
    with no k step thus gives one arrive too many, and the k ring goes out of phase.

    Raises:
        ValueError: If a task has no k step, or if a value is 2^31 or more
    """
    if not records.numel():
        return
    if int(records[:, int(R_K_STEPS)].min()) < 1:
        raise ValueError(
            "a WS task has no k step, but each task needs one or more: the MMA "
            "partition releases the last stage of each task to the loader. Remove "
            "the empty group"
        )
    if int(records.max()) >= INT32_LIMIT:
        raise ValueError(
            f"a WS task record holds {int(records.max())}, but the records are int32. "
            "Divide the groups between two plans"
        )


# ── Task records ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class WSGroup:
    """One group of the WS class, as the task records need it.

    Attributes:
        row: The row of the group in the group table of the plan
        rows: m, the rows of each matrix (m <= n)
        cols: n, the columns of each matrix
        batch: The number of matrices
        slot: The WS slot of the group (its buffer set and descriptors)
        slot_offset: The first matrix of the group in the buffers of the slot
        slot_batch: The matrices of the slot (the second half of X starts there)
        split: The ``split_baddbmm`` flag of the group
        update: False if cuBLAS gives a·X + B X of the group (no update task)
    """

    row: int
    rows: int
    cols: int
    batch: int
    slot: int
    slot_offset: int
    slot_batch: int
    split: bool
    update: bool


def _swizzle2d(
    row: int, col: int, size_rows: int, size_cols: int, size_group: int
) -> tuple[int, int]:
    """Give tile (row, col) in the order of ``tl.swizzle2d`` with groups of rows."""
    index = row * size_cols + col
    group_size = size_group * size_cols
    first_row = (index // group_size) * size_group
    rows_here = min(size_rows - first_row, size_group)
    index %= group_size
    return first_row + index % rows_here, index // rows_here


def _matrix_tiles(group: WSGroup, phase: int) -> list[tuple[int, int]]:
    """Give the (tile_row, tile_col) of each task of one matrix in one phase.

    Syrk: the row-major lower triangle. Update: the order of ``tl.swizzle2d``.
    O(tiles of one matrix).
    """
    if phase == PHASE_UPDATE:
        tiles_m = triton.cdiv(group.rows, UPDATE_BLOCK_M)
        tiles_n = triton.cdiv(group.cols, UPDATE_BLOCK_N)
        return [
            _swizzle2d(
                tile // tiles_n, tile % tiles_n, tiles_m, tiles_n, UPDATE_GROUP_M
            )
            for tile in range(tiles_m * tiles_n)
        ]
    blocks = triton.cdiv(group.rows, SYRK_BLOCK)
    return [(row, col) for row in range(blocks) for col in range(row + 1)]


def task_records(
    groups: Sequence[WSGroup], phase: int, parity: int, residual: bool = False
) -> torch.Tensor:
    """Give the task records of one GEMM level, longest task first.

    Args:
        groups: The groups of the WS class, in the order of the group table
        phase: PHASE_GRAM, PHASE_POLYNOMIAL or PHASE_UPDATE of ``_ns_kernel``
        parity: The half of X that the step reads (step % 2)
        residual: True for the fp16 policy: an update record gets the first row of
            its R̂ᵀ tile in the 2-D view (2·S·n, m), x_matrix·n + tile_col·128

    Returns:
        A CPU int32 tensor (tasks, RECORD_WIDTH) with the fields ``RECORD_FIELDS``.
        Tasks with the same k steps keep the order of the group table

    Raises:
        ValueError: If a task has no k step, or if a value does not fit int32

    O(tasks) host work.
    """
    parts = []
    for group in groups:
        if phase == PHASE_UPDATE and not group.update:
            continue
        tiles = torch.tensor(_matrix_tiles(group, phase), dtype=torch.int64)
        per_matrix = tiles.shape[0]
        matrix = torch.arange(group.batch, dtype=torch.int64)
        matrix = matrix.repeat_interleave(per_matrix)
        tile_row = tiles[:, 0].repeat(group.batch)
        tile_col = tiles[:, 1].repeat(group.batch)
        square = group.slot_offset + matrix
        x_matrix = parity * group.slot_batch + square
        row_c = torch.zeros_like(matrix)
        if phase == PHASE_GRAM:
            row_a = x_matrix * group.rows + tile_row * SYRK_BLOCK
            row_b = x_matrix * group.rows + tile_col * SYRK_BLOCK
            k_steps = triton.cdiv(group.cols, SYRK_BLOCK_K)
        elif phase == PHASE_POLYNOMIAL:
            row_a = square * group.rows + tile_row * SYRK_BLOCK
            row_b = square * group.rows + tile_col * SYRK_BLOCK
            k_steps = triton.cdiv(group.rows, SYRK_BLOCK_K)
        else:
            row_a = square * group.rows + tile_row * UPDATE_BLOCK_M
            row_b = x_matrix * group.rows
            k_steps = triton.cdiv(group.rows, UPDATE_BLOCK_K)
            if residual:
                row_c = x_matrix * group.cols + tile_col * UPDATE_BLOCK_N
        constant = torch.ones_like(matrix)
        parts.append(
            torch.stack(
                [
                    constant * group.row,
                    matrix,
                    tile_row,
                    tile_col,
                    constant * k_steps,
                    constant * group.slot,
                    row_a,
                    row_b,
                    row_c,
                ],
                dim=1,
            )
        )
    if not parts:
        return torch.zeros((0, int(RECORD_WIDTH)), dtype=torch.int32)
    records = torch.cat(parts)
    _check_records(records)
    order = torch.sort(-records[:, int(R_K_STEPS)], stable=True).indices
    return records[order].to(torch.int32)


# ── Device helpers ──────────────────────────────────────────────────────────


@gluon.constexpr_function
def _accumulator_layout(
    block_m: int, block_n: int, num_warps: int, instr_k: int = 16
) -> Any:
    """Give the wgmma accumulator layout that Triton selects for a tile.

    The warps go along M first. ``instr_k`` is the k of one instruction: 16 for
    fp16 and bf16 operands, 32 for fp8. The layout changes which thread holds an
    element, not the sum of the element. The registers of an accumulator do not
    depend on ``instr_k``, thus a conversion between the two layouts moves no data.
    """
    warps = [4, 1]
    while warps[0] * warps[1] != num_warps:
        if block_m > 16 * warps[0]:
            warps[0] *= 2
        else:
            warps[1] *= 2
    width = 256
    max_width = max(block_n // -(-num_warps // -(-block_m // 16)), 8)
    while width > max_width or block_n % width != 0:
        width -= 8
    return gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=warps, instr_shape=[16, width, instr_k]
    )


@gluon.jit
def _advance(stage, phase, NUM_STAGES: gl.constexpr):
    """Give the next stage of a ring and its mbarrier phase.

    The phase changes when the stage goes to 0 again.
    """
    next_stage = stage + 1
    wraps = next_stage == NUM_STAGES
    return gl.where(wraps, 0, next_stage), gl.where(wraps, phase ^ 1, phase)


@gluon.jit
def _previous_stage(stage, NUM_STAGES: gl.constexpr):
    """Give the stage of a ring before ``stage``.

    The callers calculate it from the stage. A copy of the stage in a variable of
    the k loop is not loop-carried in Triton 3.8: the first trace sees one value.
    """
    return gl.where(stage == 0, NUM_STAGES - 1, stage - 1)


@gluon.jit
def _claim_issue(counter_ptr):
    """Add 1 to the claim counter, and give the claim: the next task of this CTA."""
    return gl.atomic_add(counter_ptr, 1, sem="relaxed", scope="gpu")


@gluon.jit
def _release_counters(counter_ptr):
    """Count the end of this CTA. The last CTA sets the two counters to zero.

    Each CTA waits for the value of its last claim before its count (release, from
    the same thread). The last CTA reads all the counts (acquire), thus its reset
    comes after each claim of the launch.
    """
    done = gl.atomic_add(counter_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if done == gl.num_programs(0) - 1:
        gl.atomic_xchg(counter_ptr, 0, sem="relaxed", scope="gpu")
        gl.atomic_xchg(counter_ptr + 1, 0, sem="relaxed", scope="gpu")


@gluon.jit
def _task_put(ring, ready, empty, slot, phase, task, k_steps):
    """Put (task, its k steps) into slot ``slot`` of the task ring (the loader warp)."""
    layout: gl.constexpr = gl.BlockedLayout([2], [32], [1], [0])
    mbarrier.wait(empty.index(slot), phase)
    index = gl.arange(0, 2, layout=layout)
    ring.index(slot).store(gl.where(index == 0, task, k_steps))
    # All the lanes store before the one arrive of the slot.
    gl.barrier()
    mbarrier.arrive(ready.index(slot))


@gluon.jit
def _task_get(ring, ready, empty, slot, phase, NUM_WARPS: gl.constexpr):
    """Give (task, its k steps) from slot ``slot`` of the task ring (one consumer)."""
    layout: gl.constexpr = gl.BlockedLayout([2], [32], [NUM_WARPS], [0])
    mbarrier.wait(ready.index(slot), phase)
    values = ring.index(slot).load(layout)
    index = gl.arange(0, 2, layout=layout)
    task = gl.sum(gl.where(index == 0, values, 0), axis=0)
    k_steps = gl.sum(gl.where(index == 1, values, 0), axis=0)
    # All the lanes read before the one arrive of this consumer on the slot.
    gl.barrier()
    mbarrier.arrive(empty.index(slot))
    return task, k_steps


@gluon.jit
def _dims(group_row, HINTS: gl.constexpr):
    """Give (m, n) of a group. With HINTS the table values are multiples of 16."""
    if HINTS:
        rows = gl.load(group_row + COL_ROWS16).to(gl.int32) * 16
        cols = gl.load(group_row + COL_COLS16).to(gl.int32) * 16
    else:
        rows = gl.load(group_row + COL_ROWS).to(gl.int32)
        cols = gl.load(group_row + COL_COLS).to(gl.int32)
    return rows, cols


@gluon.jit
def _dims16(group_row, HINTS: gl.constexpr):
    """Give (m, n) of a group of the fp16 group table (``_ns16_kernel``).

    With HINTS the table values are multiples of 16.
    """
    if HINTS:
        rows = gl.load(group_row + G16_ROWS16).to(gl.int32) * 16
        cols = gl.load(group_row + G16_COLS16).to(gl.int32) * 16
    else:
        rows = gl.load(group_row + G16_ROWS).to(gl.int32)
        cols = gl.load(group_row + G16_COLS).to(gl.int32)
    return rows, cols


@gluon.jit
def _load_pair(
    descriptors_a,
    descriptors_b,
    slot,
    row_a,
    col_a,
    row_b,
    col_b,
    barrier,
    buffer_a,
    buffer_b,
    NUM_SLOTS: gl.constexpr,
):
    """Issue two TMA loads with the descriptors of slot ``slot`` on one mbarrier."""
    for index in gl.static_range(NUM_SLOTS):
        if slot == index:
            tma.async_load(descriptors_a[index], [row_a, col_a], barrier, buffer_a)
            tma.async_load(descriptors_b[index], [row_b, col_b], barrier, buffer_b)


@gluon.jit
def _init_rings(
    empty_bars,
    ready_bars,
    product_empty,
    product_ready,
    task_ready,
    task_empty,
    NUM_STAGES: gl.constexpr,
):
    """Initialize the mbarriers of the k ring, of the product and of the task ring.

    A task slot is free again when its two consumers read it (count 2).
    """
    for stage in gl.static_range(NUM_STAGES):
        mbarrier.init(empty_bars.index(stage), count=1)
        mbarrier.init(ready_bars.index(stage), count=1)
    for slot in gl.static_range(TASK_DEPTH):
        mbarrier.init(task_ready.index(slot), count=1)
        mbarrier.init(task_empty.index(slot), count=2)
    mbarrier.init(product_empty.index(0), count=1)
    mbarrier.init(product_ready.index(0), count=1)


@gluon.aggregate
class _Shared:
    """The state that the three partitions of a WS kernel share.

    Each partition gets its descriptors and its scalars as separate arguments.
    """

    group_ptr: gl.tensor
    records_ptr: gl.tensor
    counter_ptr: gl.tensor
    arena_ptr: gl.tensor
    a_bufs: gl.shared_memory_descriptor
    b_bufs: gl.shared_memory_descriptor
    product: gl.shared_memory_descriptor
    empty_bars: gl.shared_memory_descriptor
    ready_bars: gl.shared_memory_descriptor
    product_empty: gl.shared_memory_descriptor
    product_ready: gl.shared_memory_descriptor
    task_ring: gl.shared_memory_descriptor
    task_ready: gl.shared_memory_descriptor
    task_empty: gl.shared_memory_descriptor
    num_tasks: gl.tensor
    NUM_SLOTS: gl.constexpr
    HINTS: gl.constexpr
    SLICE: gl.constexpr


@gluon.aggregate
class _Fp8Ring:
    """The fp8 views of the k ring of the fp16 update (the split product).

    ``full_b8`` and ``full_r8`` view each stage as a B̂₈ box [BLOCK_M, 2·BLOCK_K] and
    an R̂ᵀ box [BLOCK_N, 2·BLOCK_K]: the bytes of an fp16 stage. ``half_b8`` and
    ``half_r8`` view the first half of stage s as the boxes [BLOCK_M, BLOCK_K] and
    [BLOCK_N, BLOCK_K], at index 2·s.
    """

    full_b8: gl.shared_memory_descriptor
    full_r8: gl.shared_memory_descriptor
    half_b8: gl.shared_memory_descriptor
    half_r8: gl.shared_memory_descriptor


# ── The partitions that the levels share ────────────────────────────────────


@gluon.jit
def _load_fp8_stages(
    shared, fp8_ring, fp8_descriptors, slot, row_b8, row_r8, k_steps, stage, phase
):
    """Load the fp8 stages of one update task, first k first, and give the stage.

    k_steps // 2 stages of two k steps, then one stage of one k step for an odd
    count: the B̂₈ box at (row_b8, k) and the R̂ᵀ box at (row_r8, k).
    ``fp8_descriptors`` holds (full B̂₈, half B̂₈, full R̂ᵀ, half R̂ᵀ), NUM_SLOTS
    descriptors each. Returns (stage, phase).
    """
    NUM_STAGES: gl.constexpr = shared.a_bufs.type.shape[0]
    BLOCK_M: gl.constexpr = fp8_ring.full_b8.type.shape[1]
    BLOCK_N: gl.constexpr = fp8_ring.full_r8.type.shape[1]
    HALF_K: gl.constexpr = fp8_ring.half_b8.type.shape[2]
    FULL_BYTES: gl.constexpr = (BLOCK_M + BLOCK_N) * 2 * HALF_K
    HALF_BYTES: gl.constexpr = (BLOCK_M + BLOCK_N) * HALF_K
    for pair in range(k_steps // 2):
        mbarrier.wait(shared.empty_bars.index(stage), phase)
        barrier = shared.ready_bars.index(stage)
        mbarrier.expect(barrier, FULL_BYTES)
        _load_pair(
            fp8_descriptors[0],
            fp8_descriptors[2],
            slot,
            row_b8,
            pair * 2 * HALF_K,
            row_r8,
            pair * 2 * HALF_K,
            barrier,
            fp8_ring.full_b8.index(stage),
            fp8_ring.full_r8.index(stage),
            shared.NUM_SLOTS,
        )
        stage, phase = _advance(stage, phase, NUM_STAGES)
    if k_steps % 2 == 1:
        mbarrier.wait(shared.empty_bars.index(stage), phase)
        barrier = shared.ready_bars.index(stage)
        mbarrier.expect(barrier, HALF_BYTES)
        _load_pair(
            fp8_descriptors[1],
            fp8_descriptors[3],
            slot,
            row_b8,
            (k_steps - 1) * HALF_K,
            row_r8,
            (k_steps - 1) * HALF_K,
            barrier,
            fp8_ring.half_b8.index(2 * stage),
            fp8_ring.half_r8.index(2 * stage),
            shared.NUM_SLOTS,
        )
        stage, phase = _advance(stage, phase, NUM_STAGES)
    return stage, phase


@gluon.jit
def _load_partition(
    shared,
    descriptors_a,
    descriptors_b,
    IS_UPDATE: gl.constexpr,
    SPLIT: gl.constexpr = False,
    fp8_ring=None,
    fp8_descriptors=None,
):
    """Claim each task, put it into the task ring, and load its k tiles with TMA.

    Syrk: the boxes [BLOCK, BLOCK_K] at the rows row_a and row_b of the operand, at
    column k·BLOCK_K. Update: the B box [BLOCK_M, BLOCK_K] at (row_a, k·BLOCK_K) and
    the X box [BLOCK_K, BLOCK_N] at (row_b + k·BLOCK_K, tile_col·BLOCK_N). SPLIT (the
    fp16 update): the fp8 stages of the task come first (:func:`_load_fp8_stages`,
    the B̂₈ rows row_a and the R̂ᵀ rows row_c), in the order of the MMA partition.
    """
    NUM_STAGES: gl.constexpr = shared.a_bufs.type.shape[0]
    BLOCK_M: gl.constexpr = shared.a_bufs.type.shape[1]
    BLOCK_K: gl.constexpr = shared.a_bufs.type.shape[2]
    if IS_UPDATE:
        BLOCK_N: gl.constexpr = shared.b_bufs.type.shape[2]
        STAGE_BYTES: gl.constexpr = (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * 2
    else:
        BLOCK_N: gl.constexpr = BLOCK_M
        STAGE_BYTES: gl.constexpr = 2 * BLOCK_M * BLOCK_K * 2
    stage = gl.to_tensor(0)
    # The first wait on an "empty" barrier completes immediately: each stage is free.
    phase = gl.to_tensor(1)
    task_slot = gl.to_tensor(0)
    task_phase = gl.to_tensor(1)
    task = _claim_issue(shared.counter_ptr)
    while task < shared.num_tasks:
        record = shared.records_ptr + task * RECORD_WIDTH
        k_steps = gl.load(record + R_K_STEPS)
        slot = gl.load(record + R_SLOT)
        row_a = gl.load(record + R_ROW_A)
        row_b = gl.load(record + R_ROW_B)
        tile_col = gl.load(record + R_TILE_COL)
        _task_put(
            shared.task_ring,
            shared.task_ready,
            shared.task_empty,
            task_slot,
            task_phase,
            task,
            k_steps,
        )
        task_slot, task_phase = _advance(task_slot, task_phase, TASK_DEPTH)
        if SPLIT:
            row_c = gl.load(record + R_ROW_C)
            stage, phase = _load_fp8_stages(
                shared,
                fp8_ring,
                fp8_descriptors,
                slot,
                row_a,
                row_c,
                k_steps,
                stage,
                phase,
            )
        # A claim that goes out earlier holds a task that no CTA works on, and the
        # CTAs then work on tiles farther apart (less reuse in L2).
        claim_step = gl.maximum(k_steps - CLAIM_AHEAD, 0)
        pending = gl.to_tensor(0)
        for k_step in range(k_steps):
            if k_step == claim_step:
                pending = _claim_issue(shared.counter_ptr)
            mbarrier.wait(shared.empty_bars.index(stage), phase)
            barrier = shared.ready_bars.index(stage)
            mbarrier.expect(barrier, STAGE_BYTES)
            if IS_UPDATE:
                _load_pair(
                    descriptors_a,
                    descriptors_b,
                    slot,
                    row_a,
                    k_step * BLOCK_K,
                    row_b + k_step * BLOCK_K,
                    tile_col * BLOCK_N,
                    barrier,
                    shared.a_bufs.index(stage),
                    shared.b_bufs.index(stage),
                    shared.NUM_SLOTS,
                )
            else:
                _load_pair(
                    descriptors_a,
                    descriptors_a,
                    slot,
                    row_a,
                    k_step * BLOCK_K,
                    row_b,
                    k_step * BLOCK_K,
                    barrier,
                    shared.a_bufs.index(stage),
                    shared.b_bufs.index(stage),
                    shared.NUM_SLOTS,
                )
            stage, phase = _advance(stage, phase, NUM_STAGES)
        task = pending
    _task_put(
        shared.task_ring,
        shared.task_ready,
        shared.task_empty,
        task_slot,
        task_phase,
        -1,
        0,
    )
    _release_counters(shared.counter_ptr)


@gluon.jit
def _mma_loop(shared, stage, phase, k_steps, accumulator, TRANS_B: gl.constexpr):
    """Give the accumulator of the k_steps k tiles of a task, over increasing k.

    With TRANS_B the right operand is the transpose of its box. One wgmma group
    stays in flight. The wgmma reads shared memory asynchronously, thus the MMA
    partition releases a stage to the loader only after the wait that completes its
    group: the stage of step k - 1 after the wait of step k, and the last stage
    after the last wait.
    Each step adds the accumulator, also the first step on the zero start. Returns
    (accumulator, stage, phase).
    """
    NUM_STAGES: gl.constexpr = shared.a_bufs.type.shape[0]
    for k_step in range(k_steps):
        mbarrier.wait(shared.ready_bars.index(stage), phase)
        a_tile = shared.a_bufs.index(stage)
        if TRANS_B:
            b_tile = shared.b_bufs.index(stage).permute((1, 0))
        else:
            b_tile = shared.b_bufs.index(stage)
        accumulator = warpgroup_mma(a_tile, b_tile, accumulator, is_async=True)
        accumulator = warpgroup_mma_wait(1, (accumulator,))
        previous = _previous_stage(stage, NUM_STAGES)
        mbarrier.arrive(shared.empty_bars.index(previous), pred=k_step > 0)
        stage, phase = _advance(stage, phase, NUM_STAGES)
    accumulator = warpgroup_mma_wait(0, (accumulator,))
    mbarrier.arrive(shared.empty_bars.index(_previous_stage(stage, NUM_STAGES)))
    return accumulator, stage, phase


@gluon.jit
def _mma_chain8(shared, fp8_ring, stage, phase, k_steps, accumulator):
    """Give the accumulator of the fp8 stages of an update task: B̂₈ R̂ over k.

    The stages are those of :func:`_load_fp8_stages`: k_steps // 2 stages of two k
    steps, then one stage of one k step for an odd count. Thus the chain has the
    k32 instructions of k_steps k steps, first k first. One wgmma group stays in
    flight, and each stage goes back to the loader as in :func:`_mma_loop`.
    Returns (accumulator, stage, phase).
    """
    NUM_STAGES: gl.constexpr = shared.a_bufs.type.shape[0]
    for pair in range(k_steps // 2):
        mbarrier.wait(shared.ready_bars.index(stage), phase)
        accumulator = warpgroup_mma(
            fp8_ring.full_b8.index(stage),
            fp8_ring.full_r8.index(stage).permute((1, 0)),
            accumulator,
            is_async=True,
        )
        accumulator = warpgroup_mma_wait(1, (accumulator,))
        previous = _previous_stage(stage, NUM_STAGES)
        mbarrier.arrive(shared.empty_bars.index(previous), pred=pair > 0)
        stage, phase = _advance(stage, phase, NUM_STAGES)
    if k_steps % 2 == 1:
        mbarrier.wait(shared.ready_bars.index(stage), phase)
        accumulator = warpgroup_mma(
            fp8_ring.half_b8.index(2 * stage),
            fp8_ring.half_r8.index(2 * stage).permute((1, 0)),
            accumulator,
            is_async=True,
        )
        accumulator = warpgroup_mma_wait(1, (accumulator,))
        previous = _previous_stage(stage, NUM_STAGES)
        mbarrier.arrive(shared.empty_bars.index(previous), pred=k_steps > 1)
        stage, phase = _advance(stage, phase, NUM_STAGES)
    accumulator = warpgroup_mma_wait(0, (accumulator,))
    mbarrier.arrive(shared.empty_bars.index(_previous_stage(stage, NUM_STAGES)))
    return accumulator, stage, phase


@gluon.jit
def _mma_partition(
    shared,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    TRANS_B: gl.constexpr,
    num_warps: gl.constexpr,
    SPLIT: gl.constexpr = False,
    fp8_ring=None,
):
    """Calculate the product of each task, and store it in the product buffer.

    The product buffer holds fp32 or bf16 (its dtype). A bf16 buffer gives the
    rounding of ``bmm`` in the split path. SPLIT (the fp16 update): the accumulator
    starts with the fp8 chain from zero (:func:`_mma_chain8`), and the fp16 chain
    continues in it.
    """
    layout: gl.constexpr = _accumulator_layout(BLOCK_M, BLOCK_N, num_warps)
    if SPLIT:
        layout8: gl.constexpr = _accumulator_layout(BLOCK_M, BLOCK_N, num_warps, 32)
    stage = gl.to_tensor(0)
    phase = gl.to_tensor(0)
    # The first wait on the "empty" barrier of the product completes immediately.
    product_phase = gl.to_tensor(1)
    task_slot = gl.to_tensor(0)
    task_phase = gl.to_tensor(0)
    task, k_steps = _task_get(
        shared.task_ring,
        shared.task_ready,
        shared.task_empty,
        task_slot,
        task_phase,
        num_warps,
    )
    task_slot, task_phase = _advance(task_slot, task_phase, TASK_DEPTH)
    while task >= 0:
        if SPLIT:
            accumulator8 = gl.zeros(
                (BLOCK_M, BLOCK_N), dtype=gl.float32, layout=layout8
            )
            accumulator8, stage, phase = _mma_chain8(
                shared, fp8_ring, stage, phase, k_steps, accumulator8
            )
            accumulator = gl.convert_layout(accumulator8, layout)
        else:
            accumulator = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=layout)
        accumulator, stage, phase = _mma_loop(
            shared, stage, phase, k_steps, accumulator, TRANS_B
        )
        mbarrier.wait(shared.product_empty.index(0), product_phase)
        shared.product.store(accumulator.to(shared.product.dtype))
        mbarrier.arrive(shared.product_ready.index(0))
        product_phase = product_phase ^ 1
        task, k_steps = _task_get(
            shared.task_ring,
            shared.task_ready,
            shared.task_empty,
            task_slot,
            task_phase,
            num_warps,
        )
        task_slot, task_phase = _advance(task_slot, task_phase, TASK_DEPTH)


# ── A = X Xᵀ and B = c·A A + b·A ────────────────────────────────────────────


@gluon.jit
def _syrk_epilogue_partition(shared, coef_ptr, step, WITH_ADD: gl.constexpr):
    """Store the tile (tile_row, tile_col) of each task and its mirror tile.

    Without WITH_ADD: A = bf16(p). With WITH_ADD: B = bf16(fma(c, p, rn(b·a))), with
    a the element of A at the same place (``syrk_epilogue``). A diagonal tile is
    symmetric bit for bit, thus it has one store. The masks keep the rows and the
    columns below m.
    """
    BLOCK: gl.constexpr = shared.a_bufs.type.shape[1]
    SLICE: gl.constexpr = shared.SLICE
    THREADS_N: gl.constexpr = min(32, BLOCK // 8)
    row_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [32 // THREADS_N, THREADS_N], [EPILOGUE_WARPS, 1], [1, 0]
    )
    # The mirror store writes the rows of the tile as columns: a layout with the
    # rows of a slice contiguous in each thread.
    col_layout: gl.constexpr = gl.BlockedLayout(
        [8, 1], [SLICE // 8, 256 // SLICE], [1, EPILOGUE_WARPS], [0, 1]
    )
    if WITH_ADD:
        beta = gl.load(coef_ptr + 3 * step + 1)
        alpha = gl.load(coef_ptr + 3 * step + 2)
    product_phase = gl.to_tensor(0)
    task_slot = gl.to_tensor(0)
    task_phase = gl.to_tensor(0)
    task, k_steps = _task_get(
        shared.task_ring,
        shared.task_ready,
        shared.task_empty,
        task_slot,
        task_phase,
        EPILOGUE_WARPS,
    )
    task_slot, task_phase = _advance(task_slot, task_phase, TASK_DEPTH)
    while task >= 0:
        record = shared.records_ptr + task * RECORD_WIDTH
        group_row = shared.group_ptr + gl.load(record + R_GROUP) * GROUP_WIDTH
        matrix = gl.load(record + R_MATRIX)
        tile_row = gl.load(record + R_TILE_ROW)
        tile_col = gl.load(record + R_TILE_COL)
        rows, cols = _dims(group_row, shared.HINTS)
        square = gl.load(group_row + COL_SLOT_OFFSET).to(gl.int32) + matrix
        square_offset = square.to(gl.int64) * rows * rows
        a_ptr = shared.arena_ptr + gl.load(group_row + COL_A16) * 16 + square_offset
        if WITH_ADD:
            out_ptr = (
                shared.arena_ptr + gl.load(group_row + COL_B16) * 16 + square_offset
            )
        else:
            out_ptr = a_ptr
        offs_col = tile_col * BLOCK + gl.arange(
            0, BLOCK, layout=gl.SliceLayout(0, row_layout)
        )
        offs_col_t = tile_col * BLOCK + gl.arange(
            0, BLOCK, layout=gl.SliceLayout(0, col_layout)
        )
        mbarrier.wait(shared.product_ready.index(0), product_phase)
        for part in gl.static_range(BLOCK // SLICE):
            values = shared.product.slice(part * SLICE, SLICE, dim=0).load(row_layout)
            # The load of the last slice releases the product for the next task.
            if part == BLOCK // SLICE - 1:
                mbarrier.arrive(shared.product_empty.index(0))
            offs_row = (
                tile_row * BLOCK
                + part * SLICE
                + gl.arange(0, SLICE, layout=gl.SliceLayout(1, row_layout))
            )
            offsets = offs_row[:, None] * rows + offs_col[None, :]
            mask = (offs_row[:, None] < rows) & (offs_col[None, :] < rows)
            if WITH_ADD:
                a_add = gl.load(a_ptr + offsets, mask=mask, other=0.0).to(gl.float32)
                alpha_tile = gl.full((SLICE, BLOCK), alpha, gl.float32, row_layout)
                beta_tile = gl.full((SLICE, BLOCK), beta, gl.float32, row_layout)
                values = gl.fma(alpha_tile, values, beta_tile * a_add)
            output = values.to(gl.bfloat16)
            gl.store(out_ptr + offsets, output, mask=mask)
            if tile_row != tile_col:
                output_t = gl.convert_layout(output, col_layout)
                offs_row_t = (
                    tile_row * BLOCK
                    + part * SLICE
                    + gl.arange(0, SLICE, layout=gl.SliceLayout(1, col_layout))
                )
                offsets_t = offs_col_t[None, :] * rows + offs_row_t[:, None]
                mask_t = (offs_row_t[:, None] < rows) & (offs_col_t[None, :] < rows)
                gl.store(out_ptr + offsets_t, output_t, mask=mask_t)
        product_phase = product_phase ^ 1
        task, k_steps = _task_get(
            shared.task_ring,
            shared.task_ready,
            shared.task_empty,
            task_slot,
            task_phase,
            EPILOGUE_WARPS,
        )
        task_slot, task_phase = _advance(task_slot, task_phase, TASK_DEPTH)


@gluon.jit
def _syrk_mma(shared, num_warps: gl.constexpr):
    """Do the MMA partition of the syrk kernel: A_i A_jᵀ, fp32 into the product."""
    BLOCK: gl.constexpr = shared.a_bufs.type.shape[1]
    _mma_partition(shared, BLOCK, BLOCK, True, num_warps)


@gluon.jit
def _syrk_load(shared, descriptors):
    """Do the loader partition of the syrk kernel."""
    _load_partition(shared, descriptors, descriptors, False)


# The counts and the step are runtime values with no specialization: a different
# batch or step compiles no different variant.
@gluon.jit(do_not_specialize=["num_tasks", "step"])
def _syrk_kernel(
    group_ptr,  # (groups, GROUP_WIDTH) int64 group table of the plan
    records_ptr,  # (num_tasks, RECORD_WIDTH) int32 task records, longest first
    counter_ptr,  # (2,) int32 claim counter and done counter, zero between launches
    arena_ptr,  # bf16 arena: X, A and B of each slot
    coef_ptr,  # (3·steps,) fp32: (a, b, c) of each step
    descriptors,  # NUM_SLOTS TMA descriptors of X (gram) or A, bf16, box [128, 64]
    num_tasks,  # int32 tasks of the level
    step,  # int32 step of the level
    NUM_SLOTS: gl.constexpr,  # the WS slots of the plan
    WITH_ADD: gl.constexpr,  # False: A = X Xᵀ. True: B = c·A A + b·A
    HINTS: gl.constexpr,  # the m and n of each group are multiples of 16
    NUM_STAGES: gl.constexpr,  # the stages of the k ring
    SLICE: gl.constexpr,  # the rows of one epilogue slice
    num_warps: gl.constexpr,  # the warps of the MMA partition
):
    """Do all the WS tasks of one gram level (A = X Xᵀ) or polynomial level (B)."""
    BLOCK: gl.constexpr = descriptors[0].block_type.shape[0]
    BLOCK_K: gl.constexpr = descriptors[0].block_type.shape[1]
    # ── Shared memory: the k ring, the product and the task ring
    a_bufs = gl.allocate_shared_memory(
        gl.bfloat16, [NUM_STAGES, BLOCK, BLOCK_K], descriptors[0].layout
    )
    b_bufs = gl.allocate_shared_memory(
        gl.bfloat16, [NUM_STAGES, BLOCK, BLOCK_K], descriptors[0].layout
    )
    product_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK, BLOCK], gl.float32
    )
    product = gl.allocate_shared_memory(gl.float32, [BLOCK, BLOCK], product_layout)
    barrier_layout: gl.constexpr = mbarrier.MBarrierLayout()
    empty_bars = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], barrier_layout)
    ready_bars = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], barrier_layout)
    product_empty = gl.allocate_shared_memory(gl.int64, [1, 1], barrier_layout)
    product_ready = gl.allocate_shared_memory(gl.int64, [1, 1], barrier_layout)
    task_ring = gl.allocate_shared_memory(
        gl.int32, [TASK_DEPTH, 2], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    task_ready = gl.allocate_shared_memory(gl.int64, [TASK_DEPTH, 1], barrier_layout)
    task_empty = gl.allocate_shared_memory(gl.int64, [TASK_DEPTH, 1], barrier_layout)
    _init_rings(
        empty_bars,
        ready_bars,
        product_empty,
        product_ready,
        task_ready,
        task_empty,
        NUM_STAGES,
    )
    shared = _Shared(
        group_ptr,
        records_ptr,
        counter_ptr,
        arena_ptr,
        a_bufs,
        b_bufs,
        product,
        empty_bars,
        ready_bars,
        product_empty,
        product_ready,
        task_ring,
        task_ready,
        task_empty,
        gl.to_tensor(num_tasks),
        NUM_SLOTS,
        HINTS,
        SLICE,
    )
    # ── The partitions: MMA (the default), loader, epilogue
    gl.warp_specialize(
        [
            (_syrk_mma, (shared, num_warps)),
            (_syrk_load, (shared, descriptors)),
            (
                _syrk_epilogue_partition,
                (shared, coef_ptr, gl.to_tensor(step), WITH_ADD),
            ),
        ],
        [1, EPILOGUE_WARPS],
        [_LOADER_REGISTERS, _SYRK_EPILOGUE_REGISTERS],
    )


# ── X = a·X + B X ───────────────────────────────────────────────────────────


@gluon.jit
def _update_epilogue_partition(shared, out_ptr, coef_ptr, step, LAST: gl.constexpr):
    """Store the tile of a·X + B X of each task, into the other half of X or the output.

    The form of each group comes from the group table (``update_epilogue``): fma(a,
    x, p) or p + rn(a·x), with p rounded to bf16 first for a group with
    split_baddbmm. LAST: the step is the last one, thus the result goes to the output
    arena (bf16, then the dtype of the output). The masks keep the rows below m and
    the columns below n.
    """
    BLOCK_M: gl.constexpr = shared.a_bufs.type.shape[1]
    BLOCK_N: gl.constexpr = shared.b_bufs.type.shape[2]
    SLICE: gl.constexpr = shared.SLICE
    THREADS_N: gl.constexpr = min(32, BLOCK_N // 8)
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [32 // THREADS_N, THREADS_N], [EPILOGUE_WARPS, 1], [1, 0]
    )
    coef_a = gl.load(coef_ptr + 3 * step)
    parity = step % 2
    product_phase = gl.to_tensor(0)
    task_slot = gl.to_tensor(0)
    task_phase = gl.to_tensor(0)
    task, k_steps = _task_get(
        shared.task_ring,
        shared.task_ready,
        shared.task_empty,
        task_slot,
        task_phase,
        EPILOGUE_WARPS,
    )
    task_slot, task_phase = _advance(task_slot, task_phase, TASK_DEPTH)
    while task >= 0:
        record = shared.records_ptr + task * RECORD_WIDTH
        group_row = shared.group_ptr + gl.load(record + R_GROUP) * GROUP_WIDTH
        matrix = gl.load(record + R_MATRIX)
        tile_row = gl.load(record + R_TILE_ROW)
        tile_col = gl.load(record + R_TILE_COL)
        rows, cols = _dims(group_row, shared.HINTS)
        slot_offset = gl.load(group_row + COL_SLOT_OFFSET).to(gl.int32)
        slot_batch = gl.load(group_row + COL_SLOT_BATCH).to(gl.int32)
        split = gl.load(group_row + COL_SPLIT).to(gl.int32)
        fma_form = gl.load(group_row + COL_EPILOGUE).to(gl.int32) == _EPI_FMA
        matrix_elements = rows.to(gl.int64) * cols
        x_base = shared.arena_ptr + gl.load(group_row + COL_X16) * 16
        x_matrix = parity * slot_batch + slot_offset + matrix
        x_ptr = x_base + x_matrix.to(gl.int64) * matrix_elements
        if LAST:
            target_ptr = out_ptr + gl.load(group_row + COL_OUT16) * 16
            target_ptr += matrix.to(gl.int64) * matrix_elements
        else:
            next_matrix = (1 - parity) * slot_batch + slot_offset + matrix
            target_ptr = x_base + next_matrix.to(gl.int64) * matrix_elements
        offs_col = tile_col * BLOCK_N + gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(0, layout)
        )
        mbarrier.wait(shared.product_ready.index(0), product_phase)
        for part in gl.static_range(BLOCK_M // SLICE):
            values = shared.product.slice(part * SLICE, SLICE, dim=0).load(layout)
            values = values.to(gl.float32)
            # The load of the last slice releases the product for the next task.
            if part == BLOCK_M // SLICE - 1:
                mbarrier.arrive(shared.product_empty.index(0))
            offs_row = (
                tile_row * BLOCK_M
                + part * SLICE
                + gl.arange(0, SLICE, layout=gl.SliceLayout(1, layout))
            )
            offsets = offs_row[:, None] * cols + offs_col[None, :]
            mask = (offs_row[:, None] < rows) & (offs_col[None, :] < cols)
            x_add = gl.load(x_ptr + offsets, mask=mask, other=0.0).to(gl.float32)
            if split != 0:
                values = values.to(gl.bfloat16).to(gl.float32)
            a_tile = gl.full((SLICE, BLOCK_N), coef_a, gl.float32, layout)
            if fma_form:
                result = gl.fma(a_tile, x_add, values)
            else:
                result = values + a_tile * x_add
            output = result.to(gl.bfloat16).to(target_ptr.dtype.element_ty)
            gl.store(target_ptr + offsets, output, mask=mask)
        product_phase = product_phase ^ 1
        task, k_steps = _task_get(
            shared.task_ring,
            shared.task_ready,
            shared.task_empty,
            task_slot,
            task_phase,
            EPILOGUE_WARPS,
        )
        task_slot, task_phase = _advance(task_slot, task_phase, TASK_DEPTH)


@gluon.jit
def _update_mma(shared, num_warps: gl.constexpr):
    """Do the MMA partition of the update kernel: B X into the product."""
    BLOCK_M: gl.constexpr = shared.a_bufs.type.shape[1]
    BLOCK_N: gl.constexpr = shared.b_bufs.type.shape[2]
    _mma_partition(shared, BLOCK_M, BLOCK_N, False, num_warps)


@gluon.jit
def _update_load(shared, b_descriptors, x_descriptors):
    """Do the loader partition of the update kernel."""
    _load_partition(shared, b_descriptors, x_descriptors, True)


# The counts and the step are runtime values with no specialization: a different
# batch or step compiles no different variant.
@gluon.jit(do_not_specialize=["num_tasks", "step"])
def _update_kernel(
    group_ptr,  # (groups, GROUP_WIDTH) int64 group table of the plan
    records_ptr,  # (num_tasks, RECORD_WIDTH) int32 task records, longest first
    counter_ptr,  # (2,) int32 claim counter and done counter, zero between launches
    arena_ptr,  # bf16 arena: X, A and B of each slot
    out_ptr,  # output arena (bf16, fp32 or fp16)
    coef_ptr,  # (3·steps,) fp32: (a, b, c) of each step
    b_descriptors,  # NUM_SLOTS TMA descriptors of B, bf16, box [128, 64]
    x_descriptors,  # NUM_SLOTS TMA descriptors of X, bf16, box [64, 128]
    num_tasks,  # int32 tasks of the level
    step,  # int32 step of the level
    NUM_SLOTS: gl.constexpr,  # the WS slots of the plan
    LAST: gl.constexpr,  # the last step: the result goes to the output arena
    PRODUCT_FP32: gl.constexpr,  # a group has no split_baddbmm: an fp32 product
    HINTS: gl.constexpr,  # the m and n of each group are multiples of 16
    NUM_STAGES: gl.constexpr,  # the stages of the k ring
    SLICE: gl.constexpr,  # the rows of one epilogue slice
    num_warps: gl.constexpr,  # the warps of the MMA partition
):
    """Do all the WS tasks of one update level: X = a·X + B X."""
    BLOCK_M: gl.constexpr = b_descriptors[0].block_type.shape[0]
    BLOCK_K: gl.constexpr = b_descriptors[0].block_type.shape[1]
    BLOCK_N: gl.constexpr = x_descriptors[0].block_type.shape[1]
    # ── Shared memory: the k ring, the product and the task ring
    a_bufs = gl.allocate_shared_memory(
        gl.bfloat16, [NUM_STAGES, BLOCK_M, BLOCK_K], b_descriptors[0].layout
    )
    b_bufs = gl.allocate_shared_memory(
        gl.bfloat16, [NUM_STAGES, BLOCK_K, BLOCK_N], x_descriptors[0].layout
    )
    # With split_baddbmm in each group, the product rounds to bf16 in the MMA
    # partition: the rounding of ``bmm``. Else it stays fp32, and the epilogue
    # rounds it for each split group.
    if PRODUCT_FP32:
        product_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
            [BLOCK_M, BLOCK_N], gl.float32
        )
        product = gl.allocate_shared_memory(
            gl.float32, [BLOCK_M, BLOCK_N], product_layout
        )
    else:
        product_layout16: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
            [BLOCK_M, BLOCK_N], gl.bfloat16
        )
        product = gl.allocate_shared_memory(
            gl.bfloat16, [BLOCK_M, BLOCK_N], product_layout16
        )
    barrier_layout: gl.constexpr = mbarrier.MBarrierLayout()
    empty_bars = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], barrier_layout)
    ready_bars = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], barrier_layout)
    product_empty = gl.allocate_shared_memory(gl.int64, [1, 1], barrier_layout)
    product_ready = gl.allocate_shared_memory(gl.int64, [1, 1], barrier_layout)
    task_ring = gl.allocate_shared_memory(
        gl.int32, [TASK_DEPTH, 2], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    task_ready = gl.allocate_shared_memory(gl.int64, [TASK_DEPTH, 1], barrier_layout)
    task_empty = gl.allocate_shared_memory(gl.int64, [TASK_DEPTH, 1], barrier_layout)
    _init_rings(
        empty_bars,
        ready_bars,
        product_empty,
        product_ready,
        task_ready,
        task_empty,
        NUM_STAGES,
    )
    shared = _Shared(
        group_ptr,
        records_ptr,
        counter_ptr,
        arena_ptr,
        a_bufs,
        b_bufs,
        product,
        empty_bars,
        ready_bars,
        product_empty,
        product_ready,
        task_ring,
        task_ready,
        task_empty,
        gl.to_tensor(num_tasks),
        NUM_SLOTS,
        HINTS,
        SLICE,
    )
    # ── The partitions: MMA (the default), loader, epilogue
    gl.warp_specialize(
        [
            (_update_mma, (shared, num_warps)),
            (_update_load, (shared, b_descriptors, x_descriptors)),
            (
                _update_epilogue_partition,
                (shared, out_ptr, coef_ptr, gl.to_tensor(step), LAST),
            ),
        ],
        [1, EPILOGUE_WARPS],
        [_LOADER_REGISTERS, _UPDATE_EPILOGUE_REGISTERS],
    )


# ── fp16 policy: Â = fp16(α1·X̂ X̂ᵀ) and B̂ = fp16(fma(Â Â, α2, fp32(β2·Â))) ──────


@gluon.jit
def _s4_slice_part(square, offs_row, offs_col, rows):
    """Give the int64 S4 part of one row slice of a step-1 tile of X̂ X̂ᵀ.

    ``square`` is fp32(v²)·2^32 of the slice, v = α1·p. The terms are those of
    ``s4_tile_part``: w·trunc(min(square, 2^62)), with w = 2 below the diagonal, 1 on
    it, and 0 above it and outside the matrix (also the rows of the next matrix in a
    row box). A NaN term counts as 2^62. Each element of a tile below the diagonal
    has w = 2. The terms are integers, thus the order of the adds does not matter.
    """
    square = gl.where(square < D_S4_LIMIT, square, D_S4_LIMIT)
    inside = (offs_row[:, None] < rows) & (offs_col[None, :] < rows)
    terms = gl.where(inside, square, 0.0).to(gl.int64)
    below = offs_row[:, None] > offs_col[None, :]
    diagonal = offs_row[:, None] == offs_col[None, :]
    terms = gl.where(below, terms + terms, gl.where(diagonal, terms, 0))
    return gl.sum(gl.sum(terms, axis=1), axis=0)


@gluon.jit
def _syrk16_epilogue_partition(
    shared,
    arena8_ptr,
    schedule_ptr,
    s4_ptr,
    coef_ptr,
    margin,
    eps,
    step,
    WITH_ADD: gl.constexpr,
    FIRST_STEP: gl.constexpr,
    STEPS: gl.constexpr,
    WIDTH: gl.constexpr,
    SPLIT: gl.constexpr,
):
    """Store the fp16 tile (tile_row, tile_col) of each task and its mirror tile.

    Without WITH_ADD: v = α1·p and Â = fp16(v). FIRST_STEP adds the S4 part of the
    tile to the S4 sum of its matrix with one relaxed int64 atomic. With WITH_ADD:
    B̂ = fp16(fma(p, α2, fp32(β2·a))), with a the element of Â at the same place, and
    with SPLIT B̂₈ = fp8(2^-6·fp32(B̂)) (``syrk_store``). FIRST_STEP calculates α2 and
    β2 from the S4 sum (``s4_step1``), and tile (0, 0) writes the schedule of the
    next steps (``s4_rest``). A diagonal tile is symmetric bit for bit, thus it has
    one store. The masks keep the rows and the columns below m.
    """
    BLOCK: gl.constexpr = shared.a_bufs.type.shape[1]
    SLICE: gl.constexpr = shared.SLICE
    THREADS_N: gl.constexpr = min(32, BLOCK // 8)
    row_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [32 // THREADS_N, THREADS_N], [EPILOGUE_WARPS, 1], [1, 0]
    )
    # The mirror store writes the rows of the tile as columns: a layout with the
    # rows of a slice contiguous in each thread.
    col_layout: gl.constexpr = gl.BlockedLayout(
        [8, 1], [SLICE // 8, 256 // SLICE], [1, EPILOGUE_WARPS], [0, 1]
    )
    lane_layout: gl.constexpr = gl.BlockedLayout([1], [32], [EPILOGUE_WARPS], [0])
    scale_tile = gl.full((SLICE, BLOCK), D_S4_SCALE, gl.float32, row_layout)
    b8_tile = gl.full((SLICE, BLOCK), B8_DOWN, gl.float32, row_layout)
    STORE_B8: gl.constexpr = WITH_ADD and SPLIT
    product_phase = gl.to_tensor(0)
    task_slot = gl.to_tensor(0)
    task_phase = gl.to_tensor(0)
    task, k_steps = _task_get(
        shared.task_ring,
        shared.task_ready,
        shared.task_empty,
        task_slot,
        task_phase,
        EPILOGUE_WARPS,
    )
    task_slot, task_phase = _advance(task_slot, task_phase, TASK_DEPTH)
    while task >= 0:
        record = shared.records_ptr + task * RECORD_WIDTH
        group_row = shared.group_ptr + gl.load(record + R_GROUP) * G16_WIDTH
        matrix = gl.load(record + R_MATRIX)
        tile_row = gl.load(record + R_TILE_ROW)
        tile_col = gl.load(record + R_TILE_COL)
        rows, cols = _dims16(group_row, shared.HINTS)
        square = gl.load(group_row + G16_SLOT_OFFSET).to(gl.int32) + matrix
        square_offset = square.to(gl.int64) * rows * rows
        matrix_index = gl.load(group_row + G16_MATRIX_BASE) + matrix
        row_ptr = schedule_ptr + matrix_index * WIDTH
        step_ptr = row_ptr + SC_FIRST_STEP + step * STEP_WIDTH
        a_ptr = shared.arena_ptr + gl.load(group_row + G16_A16) * 16 + square_offset
        if WITH_ADD:
            out_ptr = (
                shared.arena_ptr + gl.load(group_row + G16_B16) * 16 + square_offset
            )
            b8_ptr = arena8_ptr + gl.load(group_row + G16_B8_16) * 16 + square_offset
            if FIRST_STEP:
                k0, ka1, total, coef_b, coef_c = s4_loads(
                    row_ptr, s4_ptr + matrix_index, coef_ptr
                )
                ka1_int, t, u0, alpha, beta = s4_step1(
                    rows, k0, ka1, total, coef_b, coef_c, margin, eps
                )
                if (tile_row == 0) & (tile_col == 0):
                    s4_rest(row_ptr, coef_ptr, ka1_int, t, u0, STEPS)
            else:
                alpha = gl.load(step_ptr + ST_ALPHA2)
                beta = gl.load(step_ptr + ST_BETA2)
        else:
            out_ptr = a_ptr
            alpha = gl.load(step_ptr + ST_ALPHA1)
        s4_part = gl.to_tensor(0).to(gl.int64)
        offs_col = tile_col * BLOCK + gl.arange(
            0, BLOCK, layout=gl.SliceLayout(0, row_layout)
        )
        offs_col_t = tile_col * BLOCK + gl.arange(
            0, BLOCK, layout=gl.SliceLayout(0, col_layout)
        )
        alpha_tile = gl.full((SLICE, BLOCK), alpha, gl.float32, row_layout)
        if WITH_ADD:
            beta_tile = gl.full((SLICE, BLOCK), beta, gl.float32, row_layout)
        mbarrier.wait(shared.product_ready.index(0), product_phase)
        for part in gl.static_range(BLOCK // SLICE):
            values = shared.product.slice(part * SLICE, SLICE, dim=0).load(row_layout)
            # The load of the last slice releases the product for the next task.
            if part == BLOCK // SLICE - 1:
                mbarrier.arrive(shared.product_empty.index(0))
            offs_row = (
                tile_row * BLOCK
                + part * SLICE
                + gl.arange(0, SLICE, layout=gl.SliceLayout(1, row_layout))
            )
            offsets = offs_row[:, None] * rows + offs_col[None, :]
            mask = (offs_row[:, None] < rows) & (offs_col[None, :] < rows)
            if WITH_ADD:
                a_add = gl.load(a_ptr + offsets, mask=mask, other=0.0).to(gl.float32)
                values = gl.fma(values, alpha_tile, a_add * beta_tile)
            else:
                values = values * alpha_tile
                if FIRST_STEP:
                    square_terms = values * values * scale_tile
                    s4_part += _s4_slice_part(square_terms, offs_row, offs_col, rows)
            output = values.to(gl.float16)
            gl.store(out_ptr + offsets, output, mask=mask)
            if STORE_B8:
                output8 = (output.to(gl.float32) * b8_tile).to(gl.float8e4nv)
                gl.store(b8_ptr + offsets, output8, mask=mask)
            if tile_row != tile_col:
                offs_row_t = (
                    tile_row * BLOCK
                    + part * SLICE
                    + gl.arange(0, SLICE, layout=gl.SliceLayout(1, col_layout))
                )
                offsets_t = offs_col_t[None, :] * rows + offs_row_t[:, None]
                mask_t = (offs_row_t[:, None] < rows) & (offs_col_t[None, :] < rows)
                gl.store(
                    out_ptr + offsets_t,
                    gl.convert_layout(output, col_layout),
                    mask=mask_t,
                )
                if STORE_B8:
                    gl.store(
                        b8_ptr + offsets_t,
                        gl.convert_layout(output8, col_layout),
                        mask=mask_t,
                    )
        if FIRST_STEP:
            if not WITH_ADD:
                # One relaxed atomic for each tile, from one thread of the partition.
                lane = gl.arange(0, 32 * EPILOGUE_WARPS, layout=lane_layout)
                parts = gl.full((32 * EPILOGUE_WARPS,), 0, gl.int64, lane_layout)
                gl.atomic_add(
                    s4_ptr + matrix_index + lane * 0,
                    parts + s4_part,
                    mask=lane == 0,
                    sem="relaxed",
                    scope="gpu",
                )
        product_phase = product_phase ^ 1
        task, k_steps = _task_get(
            shared.task_ring,
            shared.task_ready,
            shared.task_empty,
            task_slot,
            task_phase,
            EPILOGUE_WARPS,
        )
        task_slot, task_phase = _advance(task_slot, task_phase, TASK_DEPTH)


# The counts and the step are runtime values with no specialization: a different
# batch or step compiles no different variant.
@gluon.jit(do_not_specialize=["num_tasks", "step"])
def _syrk16_kernel(
    group_ptr,  # (groups, G16_WIDTH) int64 group table of the fp16 plan
    records_ptr,  # (num_tasks, RECORD_WIDTH) int32 task records, longest first
    counter_ptr,  # (2,) int32 claim counter and done counter, zero between launches
    arena_ptr,  # fp16 arena: X̂, Â and B̂ of each slot
    arena8_ptr,  # fp8 e4m3 arena: R̂ᵀ and B̂₈ of each slot
    schedule_ptr,  # (matrices, WIDTH) fp32 schedule table
    s4_ptr,  # (matrices,) int64 S4 sums, zero from the schedule level on
    coef_ptr,  # (steps, COEF_WIDTH) fp64 coefficient table
    descriptors,  # NUM_SLOTS TMA descriptors of X̂ (gram) or Â, fp16, box [128, 64]
    num_tasks,  # int32 tasks of the level
    step,  # int32 step of the level
    margin,  # fp32 margin of the normalization
    eps,  # fp32 epsilon of the normalization
    NUM_SLOTS: gl.constexpr,  # the WS slots of the plan
    WITH_ADD: gl.constexpr,  # False: Â = fp16(α1·X̂ X̂ᵀ). True: B̂ and B̂₈
    FIRST_STEP: gl.constexpr,  # step 1 of the robust scaling: S4 and its factors
    HINTS: gl.constexpr,  # the m and n of each group are multiples of 16
    NUM_STAGES: gl.constexpr,  # the stages of the k ring
    SLICE: gl.constexpr,  # the rows of one epilogue slice
    STEPS: gl.constexpr,  # the steps of the schedule
    WIDTH: gl.constexpr,  # the fp32 values of the schedule row of one matrix
    SPLIT: gl.constexpr,  # the split storage of X: the polynomial level stores B̂₈
    num_warps: gl.constexpr,  # the warps of the MMA partition
):
    """Do all the WS tasks of one fp16 gram level (Â) or polynomial level (B̂, B̂₈)."""
    BLOCK: gl.constexpr = descriptors[0].block_type.shape[0]
    BLOCK_K: gl.constexpr = descriptors[0].block_type.shape[1]
    DTYPE: gl.constexpr = descriptors[0].block_type.element_ty
    # ── Shared memory: the k ring, the product and the task ring
    a_bufs = gl.allocate_shared_memory(
        DTYPE, [NUM_STAGES, BLOCK, BLOCK_K], descriptors[0].layout
    )
    b_bufs = gl.allocate_shared_memory(
        DTYPE, [NUM_STAGES, BLOCK, BLOCK_K], descriptors[0].layout
    )
    product_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK, BLOCK], gl.float32
    )
    product = gl.allocate_shared_memory(gl.float32, [BLOCK, BLOCK], product_layout)
    barrier_layout: gl.constexpr = mbarrier.MBarrierLayout()
    empty_bars = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], barrier_layout)
    ready_bars = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], barrier_layout)
    product_empty = gl.allocate_shared_memory(gl.int64, [1, 1], barrier_layout)
    product_ready = gl.allocate_shared_memory(gl.int64, [1, 1], barrier_layout)
    task_ring = gl.allocate_shared_memory(
        gl.int32, [TASK_DEPTH, 2], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    task_ready = gl.allocate_shared_memory(gl.int64, [TASK_DEPTH, 1], barrier_layout)
    task_empty = gl.allocate_shared_memory(gl.int64, [TASK_DEPTH, 1], barrier_layout)
    _init_rings(
        empty_bars,
        ready_bars,
        product_empty,
        product_ready,
        task_ready,
        task_empty,
        NUM_STAGES,
    )
    shared = _Shared(
        group_ptr,
        records_ptr,
        counter_ptr,
        arena_ptr,
        a_bufs,
        b_bufs,
        product,
        empty_bars,
        ready_bars,
        product_empty,
        product_ready,
        task_ring,
        task_ready,
        task_empty,
        gl.to_tensor(num_tasks),
        NUM_SLOTS,
        HINTS,
        SLICE,
    )
    # ── The partitions: MMA (the default), loader, epilogue
    gl.warp_specialize(
        [
            (_syrk_mma, (shared, num_warps)),
            (_syrk_load, (shared, descriptors)),
            (
                _syrk16_epilogue_partition,
                (
                    shared,
                    arena8_ptr,
                    schedule_ptr,
                    s4_ptr,
                    coef_ptr,
                    gl.to_tensor(margin),
                    gl.to_tensor(eps),
                    gl.to_tensor(step),
                    WITH_ADD,
                    FIRST_STEP,
                    STEPS,
                    WIDTH,
                    SPLIT,
                ),
            ),
        ],
        [1, EPILOGUE_WARPS],
        [_LOADER_REGISTERS, _SYRK_EPILOGUE_REGISTERS],
    )


# ── fp16 policy: X′ = fma(B̂₈·R̂ + B̂·X̂, α3, fp32(β3·(X̂ + 2^-6·R̂))) ─────────────


@gluon.jit
def _update16_epilogue_partition(
    shared,
    arena8_ptr,
    out_ptr,
    schedule_ptr,
    step,
    LAST: gl.constexpr,
    WIDTH: gl.constexpr,
    SPLIT_IN: gl.constexpr,
    SPLIT_OUT: gl.constexpr,
):
    """Store the tile of X′ = fma(p, α3, fp32(β3·X)) of each task.

    SPLIT_IN: X = X̂ + 2^-6·R̂, and p is the product of the split chain. Else X = X̂,
    p = B̂·X̂ and no R̂ᵀ load. Not LAST: X̂′ = fp16(X′) goes to the other half of X̂,
    and with SPLIT_OUT R̂′ = fp8(2^6·(X′ − X̂′)) to the other half of R̂ᵀ. LAST: the
    output is (X̂′ + 2^-6·R̂′)·f1·f2 (SPLIT_OUT) or fp32(X̂′)·f1·f2, with 2^-kx = f1·f2,
    in the dtype of the output arena (``update_store``). R̂ᵀ is (n, m) for each
    matrix, thus its loads and stores go through a layout with the rows of a slice
    contiguous in each thread. The masks keep the rows below m and the columns below
    n.
    """
    BLOCK_M: gl.constexpr = shared.a_bufs.type.shape[1]
    BLOCK_N: gl.constexpr = shared.b_bufs.type.shape[2]
    SLICE: gl.constexpr = shared.SLICE
    THREADS_N: gl.constexpr = min(32, BLOCK_N // 8)
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [32 // THREADS_N, THREADS_N], [EPILOGUE_WARPS, 1], [1, 0]
    )
    col_layout: gl.constexpr = gl.BlockedLayout(
        [8, 1], [SLICE // 8, 256 // SLICE], [1, EPILOGUE_WARPS], [0, 1]
    )
    down_tile = gl.full((SLICE, BLOCK_N), RESID_DOWN, gl.float32, layout)
    up_tile = gl.full((SLICE, BLOCK_N), RESID_UP, gl.float32, layout)
    parity = step % 2
    product_phase = gl.to_tensor(0)
    task_slot = gl.to_tensor(0)
    task_phase = gl.to_tensor(0)
    task, k_steps = _task_get(
        shared.task_ring,
        shared.task_ready,
        shared.task_empty,
        task_slot,
        task_phase,
        EPILOGUE_WARPS,
    )
    task_slot, task_phase = _advance(task_slot, task_phase, TASK_DEPTH)
    while task >= 0:
        record = shared.records_ptr + task * RECORD_WIDTH
        group_row = shared.group_ptr + gl.load(record + R_GROUP) * G16_WIDTH
        matrix = gl.load(record + R_MATRIX)
        tile_row = gl.load(record + R_TILE_ROW)
        tile_col = gl.load(record + R_TILE_COL)
        rows, cols = _dims16(group_row, shared.HINTS)
        slot_offset = gl.load(group_row + G16_SLOT_OFFSET).to(gl.int32)
        slot_batch = gl.load(group_row + G16_SLOT_BATCH).to(gl.int32)
        matrix_elements = rows.to(gl.int64) * cols
        matrix_index = gl.load(group_row + G16_MATRIX_BASE) + matrix
        row_ptr = schedule_ptr + matrix_index * WIDTH
        step_ptr = row_ptr + SC_FIRST_STEP + step * STEP_WIDTH
        alpha = gl.load(step_ptr + ST_ALPHA3)
        beta = gl.load(step_ptr + ST_BETA3)
        x_base = shared.arena_ptr + gl.load(group_row + G16_X16) * 16
        rt_base = arena8_ptr + gl.load(group_row + G16_RT16) * 16
        x_matrix = (parity * slot_batch + slot_offset + matrix).to(gl.int64)
        x_ptr = x_base + x_matrix * matrix_elements
        rt_ptr = rt_base + x_matrix * matrix_elements
        if LAST:
            target_ptr = out_ptr + gl.load(group_row + G16_OUT16) * 16
            target_ptr += matrix.to(gl.int64) * matrix_elements
            out_factor1 = gl.load(row_ptr + SC_OUT)
            out_factor2 = gl.load(row_ptr + SC_OUT + 1)
            factor1_tile = gl.full((SLICE, BLOCK_N), out_factor1, gl.float32, layout)
            factor2_tile = gl.full((SLICE, BLOCK_N), out_factor2, gl.float32, layout)
        else:
            next_matrix = ((1 - parity) * slot_batch + slot_offset + matrix).to(
                gl.int64
            )
            x_next_ptr = x_base + next_matrix * matrix_elements
            rt_next_ptr = rt_base + next_matrix * matrix_elements
        alpha_tile = gl.full((SLICE, BLOCK_N), alpha, gl.float32, layout)
        beta_tile = gl.full((SLICE, BLOCK_N), beta, gl.float32, layout)
        offs_col = tile_col * BLOCK_N + gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(0, layout)
        )
        offs_col_t = tile_col * BLOCK_N + gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(0, col_layout)
        )
        mbarrier.wait(shared.product_ready.index(0), product_phase)
        for part in gl.static_range(BLOCK_M // SLICE):
            values = shared.product.slice(part * SLICE, SLICE, dim=0).load(layout)
            # The load of the last slice releases the product for the next task.
            if part == BLOCK_M // SLICE - 1:
                mbarrier.arrive(shared.product_empty.index(0))
            offs_row = (
                tile_row * BLOCK_M
                + part * SLICE
                + gl.arange(0, SLICE, layout=gl.SliceLayout(1, layout))
            )
            offs_row_t = (
                tile_row * BLOCK_M
                + part * SLICE
                + gl.arange(0, SLICE, layout=gl.SliceLayout(1, col_layout))
            )
            offsets = offs_row[:, None] * cols + offs_col[None, :]
            mask = (offs_row[:, None] < rows) & (offs_col[None, :] < cols)
            offsets_t = offs_col_t[None, :] * rows + offs_row_t[:, None]
            mask_t = (offs_row_t[:, None] < rows) & (offs_col_t[None, :] < cols)
            x_value = gl.load(x_ptr + offsets, mask=mask, other=0.0).to(gl.float32)
            if SPLIT_IN:
                residual_t = gl.load(rt_ptr + offsets_t, mask=mask_t, other=0.0)
                residual_in = gl.convert_layout(residual_t, layout).to(gl.float32)
                x_value = x_value + residual_in * down_tile
            value = gl.fma(values, alpha_tile, x_value * beta_tile)
            stored = value.to(gl.float16)
            if SPLIT_OUT:
                residual = (value - stored.to(gl.float32)) * up_tile
                residual = residual.to(gl.float8e4nv)
            if LAST:
                # No add without a residual: -0 + 0 is +0, and the output keeps
                # the sign of a zero.
                exact = stored.to(gl.float32)
                if SPLIT_OUT:
                    exact = exact + residual.to(gl.float32) * down_tile
                output = exact * factor1_tile * factor2_tile
                gl.store(
                    target_ptr + offsets,
                    output.to(target_ptr.dtype.element_ty),
                    mask=mask,
                )
            else:
                gl.store(x_next_ptr + offsets, stored, mask=mask)
                if SPLIT_OUT:
                    gl.store(
                        rt_next_ptr + offsets_t,
                        gl.convert_layout(residual, col_layout),
                        mask=mask_t,
                    )
        product_phase = product_phase ^ 1
        task, k_steps = _task_get(
            shared.task_ring,
            shared.task_ready,
            shared.task_empty,
            task_slot,
            task_phase,
            EPILOGUE_WARPS,
        )
        task_slot, task_phase = _advance(task_slot, task_phase, TASK_DEPTH)


@gluon.jit
def _update16_mma(shared, fp8_ring, num_warps: gl.constexpr, SPLIT: gl.constexpr):
    """Do the MMA partition of the fp16 update: B̂₈ R̂ (SPLIT), then B̂ X̂."""
    BLOCK_M: gl.constexpr = shared.a_bufs.type.shape[1]
    BLOCK_N: gl.constexpr = shared.b_bufs.type.shape[2]
    _mma_partition(shared, BLOCK_M, BLOCK_N, False, num_warps, SPLIT, fp8_ring)


@gluon.jit
def _update16_load(
    shared,
    b_descriptors,
    x_descriptors,
    fp8_ring,
    fp8_descriptors,
    SPLIT: gl.constexpr,
):
    """Do the loader partition of the fp16 update: the fp8 stages (SPLIT), then fp16."""
    _load_partition(
        shared, b_descriptors, x_descriptors, True, SPLIT, fp8_ring, fp8_descriptors
    )


# The counts and the step are runtime values with no specialization: a different
# batch or step compiles no different variant.
@gluon.jit(do_not_specialize=["num_tasks", "step"])
def _update16_kernel(
    group_ptr,  # (groups, G16_WIDTH) int64 group table of the fp16 plan
    records_ptr,  # (num_tasks, RECORD_WIDTH) int32 task records, longest first
    counter_ptr,  # (2,) int32 claim counter and done counter, zero between launches
    arena_ptr,  # fp16 arena: X̂, Â and B̂ of each slot
    arena8_ptr,  # fp8 e4m3 arena: R̂ᵀ and B̂₈ of each slot
    out_ptr,  # output arena (fp32, fp16 or bf16)
    schedule_ptr,  # (matrices, WIDTH) fp32 schedule table
    b_descriptors,  # NUM_SLOTS TMA descriptors of B̂, fp16, box [128, 64]
    x_descriptors,  # NUM_SLOTS TMA descriptors of X̂, fp16, box [64, 128]
    fp8_descriptors,  # 4 tuples of NUM_SLOTS fp8 descriptors (robust), else None
    num_tasks,  # int32 tasks of the level
    step,  # int32 step of the level
    NUM_SLOTS: gl.constexpr,  # the WS slots of the plan
    LAST: gl.constexpr,  # the last step: the result goes to the output arena
    HINTS: gl.constexpr,  # the m and n of each group are multiples of 16
    NUM_STAGES: gl.constexpr,  # the stages of the k ring
    SLICE: gl.constexpr,  # the rows of one epilogue slice
    WIDTH: gl.constexpr,  # the fp32 values of the schedule row of one matrix
    SPLIT_IN: gl.constexpr,  # the step reads R̂ᵀ: the fp8 chain and the residual
    SPLIT_OUT: gl.constexpr,  # the step writes R̂′ (or adds it to the LAST output)
    num_warps: gl.constexpr,  # the warps of the MMA partition
):
    """Do all the WS tasks of one fp16 update level, with or without the split."""
    BLOCK_M: gl.constexpr = b_descriptors[0].block_type.shape[0]
    BLOCK_K: gl.constexpr = b_descriptors[0].block_type.shape[1]
    BLOCK_N: gl.constexpr = x_descriptors[0].block_type.shape[1]
    DTYPE: gl.constexpr = b_descriptors[0].block_type.element_ty
    if SPLIT_IN:
        FULL_K: gl.constexpr = fp8_descriptors[0][0].block_type.shape[1]
        HALF_K: gl.constexpr = fp8_descriptors[1][0].block_type.shape[1]
        # An fp8 stage of FULL_K has the bytes of an fp16 stage of BLOCK_K, and the
        # fp8 chain has the k steps of the task.
        gl.static_assert(FULL_K == 2 * BLOCK_K, "an fp8 stage has two k steps")
        gl.static_assert(HALF_K == BLOCK_K, "a half fp8 stage has one k step")
    # ── Shared memory: the k ring, the product and the task ring
    a_bufs = gl.allocate_shared_memory(
        DTYPE, [NUM_STAGES, BLOCK_M, BLOCK_K], b_descriptors[0].layout
    )
    b_bufs = gl.allocate_shared_memory(
        DTYPE, [NUM_STAGES, BLOCK_K, BLOCK_N], x_descriptors[0].layout
    )
    product_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK_M, BLOCK_N], gl.float32
    )
    product = gl.allocate_shared_memory(gl.float32, [BLOCK_M, BLOCK_N], product_layout)
    barrier_layout: gl.constexpr = mbarrier.MBarrierLayout()
    empty_bars = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], barrier_layout)
    ready_bars = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], barrier_layout)
    product_empty = gl.allocate_shared_memory(gl.int64, [1, 1], barrier_layout)
    product_ready = gl.allocate_shared_memory(gl.int64, [1, 1], barrier_layout)
    task_ring = gl.allocate_shared_memory(
        gl.int32, [TASK_DEPTH, 2], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    task_ready = gl.allocate_shared_memory(gl.int64, [TASK_DEPTH, 1], barrier_layout)
    task_empty = gl.allocate_shared_memory(gl.int64, [TASK_DEPTH, 1], barrier_layout)
    _init_rings(
        empty_bars,
        ready_bars,
        product_empty,
        product_ready,
        task_ready,
        task_empty,
        NUM_STAGES,
    )
    # ── The fp8 views of the stages: the B̂₈ boxes in the B stages, the R̂ᵀ boxes in
    # the X stages. A half box uses the first half of its stage (index 2·s).
    if SPLIT_IN:
        if _PUBLIC_REINTERPRET:
            full_b8 = a_bufs.reinterpret(
                gl.float8e4nv,
                [NUM_STAGES, BLOCK_M, FULL_K],
                fp8_descriptors[0][0].layout,
            )
            half_b8 = a_bufs.reinterpret(
                gl.float8e4nv,
                [2 * NUM_STAGES, BLOCK_M, HALF_K],
                fp8_descriptors[1][0].layout,
            )
            full_r8 = b_bufs.reinterpret(
                gl.float8e4nv,
                [NUM_STAGES, BLOCK_N, FULL_K],
                fp8_descriptors[2][0].layout,
            )
            half_r8 = b_bufs.reinterpret(
                gl.float8e4nv,
                [2 * NUM_STAGES, BLOCK_N, HALF_K],
                fp8_descriptors[3][0].layout,
            )
        else:
            full_b8 = a_bufs._reinterpret(
                gl.float8e4nv,
                [NUM_STAGES, BLOCK_M, FULL_K],
                fp8_descriptors[0][0].layout,
            )
            half_b8 = a_bufs._reinterpret(
                gl.float8e4nv,
                [2 * NUM_STAGES, BLOCK_M, HALF_K],
                fp8_descriptors[1][0].layout,
            )
            full_r8 = b_bufs._reinterpret(
                gl.float8e4nv,
                [NUM_STAGES, BLOCK_N, FULL_K],
                fp8_descriptors[2][0].layout,
            )
            half_r8 = b_bufs._reinterpret(
                gl.float8e4nv,
                [2 * NUM_STAGES, BLOCK_N, HALF_K],
                fp8_descriptors[3][0].layout,
            )
        fp8_ring = _Fp8Ring(full_b8, full_r8, half_b8, half_r8)
        fp8_loads = fp8_descriptors
    else:
        # Without SPLIT_IN no partition reads the fp8 ring or the fp8 descriptors, but
        # each argument of a partition must have a type: these are placeholders.
        fp8_ring = _Fp8Ring(a_bufs, b_bufs, a_bufs, b_bufs)
        fp8_loads = b_descriptors
    shared = _Shared(
        group_ptr,
        records_ptr,
        counter_ptr,
        arena_ptr,
        a_bufs,
        b_bufs,
        product,
        empty_bars,
        ready_bars,
        product_empty,
        product_ready,
        task_ring,
        task_ready,
        task_empty,
        gl.to_tensor(num_tasks),
        NUM_SLOTS,
        HINTS,
        SLICE,
    )
    # ── The partitions: MMA (the default), loader, epilogue
    gl.warp_specialize(
        [
            (_update16_mma, (shared, fp8_ring, num_warps, SPLIT_IN)),
            (
                _update16_load,
                (
                    shared,
                    b_descriptors,
                    x_descriptors,
                    fp8_ring,
                    fp8_loads,
                    SPLIT_IN,
                ),
            ),
            (
                _update16_epilogue_partition,
                (
                    shared,
                    arena8_ptr,
                    out_ptr,
                    schedule_ptr,
                    gl.to_tensor(step),
                    LAST,
                    WIDTH,
                    SPLIT_IN,
                    SPLIT_OUT,
                ),
            ),
        ],
        [1, EPILOGUE_WARPS],
        [_LOADER_REGISTERS, _UPDATE16_EPILOGUE_REGISTERS],
    )


# ── Host side ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Level:
    """The records and the task count of one (phase, parity) of the WS levels."""

    records: torch.Tensor
    num_tasks: int


@dataclass(frozen=True)
class _Compiled:
    """One compiled WS kernel: the binary, its occupancy and its constexpr values.

    ``constexprs`` are the compile-time arguments in the order of the kernel
    signature. A launch gives them after the runtime arguments to the binary, with
    no argument binding.
    """

    binary: Any
    ctas_per_sm: int
    constexprs: tuple


@dataclass(frozen=True)
class Fp16Tables:
    """The tables and the arenas of an fp16 plan that the fp16 WS kernels read.

    Attributes:
        group_table: The int64 group table of the plan (``_ns16_kernel``)
        arena: The fp16 arena: X̂, Â and B̂ of each slot
        arena8: The fp8 e4m3 arena: R̂ᵀ and B̂₈ of each slot
        out_arena: The output arena (fp32, fp16 or bf16)
        schedule: The (matrices, width) fp32 schedule table
        s4: The (matrices,) int64 S4 sums
        coef: The (steps, COEF_WIDTH) fp64 coefficient table
        margin: The fp32 margin of the normalization
        eps: The fp32 epsilon of the normalization
    """

    group_table: torch.Tensor
    arena: torch.Tensor
    arena8: torch.Tensor
    out_arena: torch.Tensor
    schedule: torch.Tensor
    s4: torch.Tensor
    coef: torch.Tensor
    margin: float
    eps: float


class WSLevels:
    """The task records, the claim counters and the kernels of the WS levels of a plan.

    The plan gives its group table, its arenas and its scalar tables at each launch:
    :meth:`launch` for the bf16 policy, :meth:`launch_fp16` for the fp16 policy. One
    instance serves each call of its plan, one call at a time: the claim counters
    belong to the instance. Two plans have two instances, thus they can run one
    after the other on one stream.
    """

    def __init__(
        self,
        groups: Sequence[WSGroup],
        sm_budget: int,
        device: torch.device,
        policy: str = "bf16",
        steps: int = 0,
        robust: bool = True,
        residual_steps: int | None = None,
    ) -> None:
        """Make the task records of each level and copy them to the device.

        Args:
            groups: The groups of the WS class, in the order of the group table
            sm_budget: The SMs that the caller can count on as free
            device: The CUDA device
            policy: "bf16" (``GroupedNewtonSchulz``) or "fp16"
                (``GroupedNewtonSchulzFp16``)
            steps: The steps of the schedule of an fp16 plan, from 1 to 8. The bf16
                policy ignores it
            robust: The scaling of an fp16 plan. True: the robust scaling (the S4
                code in step 1, the split storage of X). False: the default scaling
                (no S4 code, no split). The bf16 policy ignores it
            residual_steps: The robust steps with the split storage, from 0 to
                ``steps`` (``split_flags``). None gives ``steps``. The other
                scalings ignore it

        Raises:
            ValueError: If the policy, the steps or the residual steps are not valid,
                if the groups are not valid for the WS class, or if a record does not
                fit int32

        No host synchronization (``upload``). O(tasks of one step) host work.
        """
        _check_policy(policy)
        if policy == "fp16" and not MIN_STEPS <= steps <= MAX_STEPS:
            raise ValueError(
                "the fp16 WS levels must get the steps of the schedule, from "
                f"{MIN_STEPS} to {MAX_STEPS}, got {steps}. Give the steps of the plan"
            )
        _check_groups(groups)
        self.policy = policy
        self.steps = steps
        self.robust = robust
        if policy == "fp16" and robust:
            self.residual_steps = check_residual_steps(residual_steps, steps, steps)
        else:
            self.residual_steps = 0
        self.width = schedule_width(steps) if policy == "fp16" else 0
        self.groups = list(groups)
        self.device = device
        self.num_slots = 1 + max(group.slot for group in self.groups)
        self.hints = all(group.cols % 16 == 0 for group in self.groups)
        self.product_fp32 = any(group.update and not group.split for group in groups)
        self.grid_limit = min(sm_budget, device_sms(device))
        self.counters = torch.zeros(2, dtype=torch.int32, device=device)
        self._levels: dict[tuple[int, int], _Level] = {}
        for phase, parities in (
            (PHASE_GRAM, (0, 1)),
            (PHASE_POLYNOMIAL, (0,)),
            (PHASE_UPDATE, (0, 1)),
        ):
            for parity in parities:
                records = task_records(
                    self.groups, phase, parity, residual=policy == "fp16"
                )
                self._levels[(phase, parity)] = _Level(
                    upload(records, device), records.shape[0]
                )
        # (phase,) or (phase, last, out dtype), and a first element "fp16" for the
        # fp16 policy -> the compiled kernel of the level.
        self._compiled: dict[tuple, _Compiled] = {}

    def device_tensors(self) -> list[torch.Tensor]:
        """Give the device tensors of the instance: the claim counters and the records.

        O(levels).
        """
        return [self.counters, *(level.records for level in self._levels.values())]

    @staticmethod
    def _key(phase: int, step: int) -> tuple[int, int]:
        """Give the (phase, parity) key of the records of a level."""
        return (phase, 0 if phase == PHASE_POLYNOMIAL else step % 2)

    def descriptors(self, slot_buffers: Sequence[tuple[torch.Tensor, ...]]) -> dict:
        """Give the TMA descriptors of each slot for one set of arenas.

        Args:
            slot_buffers: The buffers of each WS slot, in slot order, as views of the
                arenas. bf16: (X, A, B), (2·S, m, n), (S, m, m) and (S, m, m) bf16.
                fp16 with the robust scaling: (X̂, Â, B̂, R̂ᵀ, B̂₈), the same three in
                fp16, then (2·S, n, m) and (S, m, m) fp8 e4m3. fp16 with the default
                scaling: (X̂, Â, B̂)

        Returns:
            "gram" (X) and "polynomial" (A) with the box [128, 64], "update_b" (B) with
            the box [128, 64] and "update_x" (X) with the box [64, 128]: one tuple of
            descriptors each. The robust fp16 policy also gives "update_fp8": the
            tuples of the B̂₈ boxes [128, 128] and [128, 64], then of the R̂ᵀ boxes
            [128, 128] and [128, 64]. A descriptor holds the address of its buffer,
            thus a different arena needs its own descriptors.

        Raises:
            ValueError: If a slot does not have the buffers of the policy

        O(slots).
        """
        fp16 = self.policy == "fp16"
        split = fp16 and self.robust
        count = 5 if split else 3
        if any(len(buffers) != count for buffers in slot_buffers):
            raise ValueError(
                f"the {self.policy} WS levels must get {count} buffers for each slot, "
                f"got {[len(buffers) for buffers in slot_buffers]}. Give (X, A, B) for "
                "bf16, (X̂, Â, B̂, R̂ᵀ, B̂₈) for the robust fp16 levels and (X̂, Â, B̂) "
                "for the default fp16 levels"
            )
        dtype = gl.float16 if fp16 else gl.bfloat16
        syrk_box = [SYRK_BLOCK, SYRK_BLOCK_K]
        b_box = [UPDATE_BLOCK_M, UPDATE_BLOCK_K]
        x_box = [UPDATE_BLOCK_K, UPDATE_BLOCK_N]
        layouts = {
            "syrk": gl.NVMMASharedLayout.get_default_for(syrk_box, dtype),
            "b": gl.NVMMASharedLayout.get_default_for(b_box, dtype),
            "x": gl.NVMMASharedLayout.get_default_for(x_box, dtype),
        }
        names = {"gram": [], "polynomial": [], "update_b": [], "update_x": []}
        for x_buffer, a_buffer, b_buffer, *_ in slot_buffers:
            x_rows = x_buffer.view(-1, x_buffer.shape[-1])
            a_rows = a_buffer.view(-1, a_buffer.shape[-1])
            b_rows = b_buffer.view(-1, b_buffer.shape[-1])
            names["gram"].append(
                TensorDescriptor.from_tensor(x_rows, syrk_box, layouts["syrk"])
            )
            names["polynomial"].append(
                TensorDescriptor.from_tensor(a_rows, syrk_box, layouts["syrk"])
            )
            names["update_b"].append(
                TensorDescriptor.from_tensor(b_rows, b_box, layouts["b"])
            )
            names["update_x"].append(
                TensorDescriptor.from_tensor(x_rows, x_box, layouts["x"])
            )
        result: dict = {name: tuple(values) for name, values in names.items()}
        if split:
            result["update_fp8"] = self._fp8_descriptors(slot_buffers)
        return result

    @staticmethod
    def _fp8_descriptors(slot_buffers: Sequence[tuple[torch.Tensor, ...]]) -> tuple:
        """Give the four tuples of fp8 descriptors of the fp16 update.

        The B̂₈ boxes [128, 2·64] and [128, 64] on the 2-D view (S·m, m), then the R̂ᵀ
        boxes [128, 2·64] and [128, 64] on the 2-D view (2·S·n, m). O(slots).
        """
        boxes = (
            [UPDATE_BLOCK_M, 2 * UPDATE_BLOCK_K],
            [UPDATE_BLOCK_M, UPDATE_BLOCK_K],
            [UPDATE_BLOCK_N, 2 * UPDATE_BLOCK_K],
            [UPDATE_BLOCK_N, UPDATE_BLOCK_K],
        )
        layouts = [
            gl.NVMMASharedLayout.get_default_for(box, gl.float8e4nv) for box in boxes
        ]
        per_box: list[list] = [[], [], [], []]
        for *_, rt_buffer, b8_buffer in slot_buffers:
            rt_rows = rt_buffer.view(-1, rt_buffer.shape[-1])
            b8_rows = b8_buffer.view(-1, b8_buffer.shape[-1])
            for index, (box, layout) in enumerate(zip(boxes, layouts, strict=True)):
                rows = b8_rows if index < 2 else rt_rows
                per_box[index].append(TensorDescriptor.from_tensor(rows, box, layout))
        return tuple(tuple(values) for values in per_box)

    def _meta(self, phase: int, last: bool) -> dict:
        """Give the compile-time parameters of the bf16 kernel of one level."""
        if phase == PHASE_UPDATE:
            stages = _UPDATE_STAGES_FP32 if self.product_fp32 else _UPDATE_STAGES_BF16
            return dict(
                NUM_SLOTS=self.num_slots,
                LAST=last,
                PRODUCT_FP32=self.product_fp32,
                HINTS=self.hints,
                NUM_STAGES=stages,
                SLICE=_UPDATE_SLICE if self.hints else _UPDATE_SLICE_NO_HINTS,
                num_warps=_MMA_WARPS,
                maxnreg=_MAX_REGISTERS,
                enable_fp_fusion=False,
            )
        return dict(
            NUM_SLOTS=self.num_slots,
            WITH_ADD=phase == PHASE_POLYNOMIAL,
            HINTS=self.hints,
            NUM_STAGES=_SYRK_STAGES,
            SLICE=_SYRK_SLICE,
            num_warps=_MMA_WARPS,
            maxnreg=_MAX_REGISTERS,
            enable_fp_fusion=False,
        )

    def _split16(self, phase: int, step: int) -> tuple[bool, bool]:
        """Give (SPLIT_IN, SPLIT_OUT) of an fp16 update level, or (SPLIT, False) of a
        syrk level: only the polynomial level of a step that reads R̂ stores B̂₈."""
        split_in, split_out = split_flags(step, self.steps, self.residual_steps)
        if phase == PHASE_UPDATE:
            return split_in, split_out
        return phase == PHASE_POLYNOMIAL and split_in, False

    def _meta16(
        self, phase: int, last: bool, first_step: bool, split: tuple[bool, bool]
    ) -> dict:
        """Give the compile-time parameters of the fp16 kernel of one level.

        FP fusion is off: the fp64 scalars of step 1 must keep their roundings.
        ``split`` comes from :meth:`_split16`.
        """
        common = dict(
            NUM_SLOTS=self.num_slots,
            HINTS=self.hints,
            WIDTH=self.width,
            num_warps=_MMA_WARPS,
            maxnreg=_MAX_REGISTERS,
            enable_fp_fusion=False,
        )
        if phase == PHASE_UPDATE:
            return dict(
                LAST=last,
                NUM_STAGES=_UPDATE16_STAGES,
                SLICE=_UPDATE_SLICE if self.hints else _UPDATE_SLICE_NO_HINTS,
                SPLIT_IN=split[0],
                SPLIT_OUT=split[1],
                **common,
            )
        return dict(
            WITH_ADD=phase == PHASE_POLYNOMIAL,
            FIRST_STEP=first_step,
            NUM_STAGES=_SYRK_STAGES,
            SLICE=_SYRK_SLICE,
            STEPS=self.steps,
            SPLIT=split[0],
            **common,
        )

    def _run(
        self,
        kernel: Any,
        args: tuple,
        key: tuple,
        meta: Callable[[], dict],
        num_tasks: int,
    ) -> None:
        """Launch one compiled WS kernel on its grid. The first launch compiles it.

        ``meta`` gives the compile-time parameters, only for the first launch of
        ``key``. No host synchronization. O(1) host work after the first launch.
        """
        compiled = self._compiled.get(key)
        if compiled is None:
            parameters = meta()
            binary = kernel.warmup(*args, grid=(1,), **parameters)
            names = kernel.arg_names[len(args) :]
            constexprs = tuple(parameters[name] for name in names)
            compiled = _Compiled(binary, ctas_per_sm(binary), constexprs)
            self._compiled[key] = compiled
        grid = stream_grid(num_tasks, self.grid_limit, compiled.ctas_per_sm)
        compiled.binary[(grid, 1, 1)](*args, *compiled.constexprs)

    def launch(
        self,
        phase: int,
        step: int,
        last: bool,
        descriptors: dict[str, tuple],
        group_table: torch.Tensor,
        arena: torch.Tensor,
        out_arena: torch.Tensor,
        coef: torch.Tensor,
    ) -> None:
        """Launch the WS kernel of one GEMM level, if the level has WS tasks.

        The first launch of a variant compiles it and reads its occupancy. The key
        of a variant holds each property of the arguments that Gluon specializes:
        the tensors come from the caching allocator (aligned), the descriptors of one
        plan have one box and one layout, and the counts are not specialized. Thus a
        launch gives the arguments to the binary directly, with no argument binding.
        No host synchronization. O(1) host work after the first launch.

        Args:
            phase: PHASE_GRAM, PHASE_POLYNOMIAL or PHASE_UPDATE
            step: The step of the level, from 0
            last: True for the update level of the last step
            descriptors: The descriptors of ``arena`` (:meth:`descriptors`)
            group_table: The int64 group table of the plan
            arena: The bf16 arena of the plan
            out_arena: The output arena of the plan
            coef: The fp32 (a, b, c) table of the steps

        Raises:
            ValueError: If the instance has the fp16 policy
        """
        if self.policy != "bf16":
            raise ValueError(
                "launch() runs the bf16 kernels, but these WS levels have the "
                f"{self.policy} policy. Use launch_fp16()"
            )
        level = self._levels[self._key(phase, step)]
        if not level.num_tasks:
            return
        if phase == PHASE_UPDATE:
            kernel = _update_kernel
            args: tuple = (
                group_table,
                level.records,
                self.counters,
                arena,
                out_arena,
                coef,
                descriptors["update_b"],
                descriptors["update_x"],
                level.num_tasks,
                step,
            )
            key: tuple = (phase, last, out_arena.dtype)
        else:
            kernel = _syrk_kernel
            name = "gram" if phase == PHASE_GRAM else "polynomial"
            args = (
                group_table,
                level.records,
                self.counters,
                arena,
                coef,
                descriptors[name],
                level.num_tasks,
                step,
            )
            key = (phase,)
        self._run(kernel, args, key, lambda: self._meta(phase, last), level.num_tasks)

    def launch_fp16(
        self,
        phase: int,
        step: int,
        last: bool,
        descriptors: dict,
        tables: Fp16Tables,
    ) -> None:
        """Launch the fp16 WS kernel of one GEMM level, if the level has WS tasks.

        The variants are those of :meth:`launch`. With the robust scaling, step 1 has
        its own syrk variants (the S4 code), and the residual flags of a step
        (:meth:`_split16`) select the split variants. No host synchronization. O(1)
        host work after the first launch.

        Args:
            phase: PHASE_GRAM, PHASE_POLYNOMIAL or PHASE_UPDATE (the fp16 level
                kernel has the same numbers)
            step: The step of the level, from 0
            last: True for the update level of the last step
            descriptors: The descriptors of the arenas of ``tables``
                (:meth:`descriptors`)
            tables: The tables and the arenas of the plan

        Raises:
            ValueError: If the instance has the bf16 policy
        """
        if self.policy != "fp16":
            raise ValueError(
                "launch_fp16() runs the fp16 kernels, but these WS levels have the "
                f"{self.policy} policy. Use launch()"
            )
        level = self._levels[self._key(phase, step)]
        if not level.num_tasks:
            return
        first_step = step == 0 and self.robust
        split = self._split16(phase, step)
        if phase == PHASE_UPDATE:
            kernel = _update16_kernel
            args: tuple = (
                tables.group_table,
                level.records,
                self.counters,
                tables.arena,
                tables.arena8,
                tables.out_arena,
                tables.schedule,
                descriptors["update_b"],
                descriptors["update_x"],
                descriptors.get("update_fp8"),
                level.num_tasks,
                step,
            )
            key: tuple = ("fp16", phase, last, tables.out_arena.dtype, split)
        else:
            kernel = _syrk16_kernel
            name = "gram" if phase == PHASE_GRAM else "polynomial"
            args = (
                tables.group_table,
                level.records,
                self.counters,
                tables.arena,
                tables.arena8,
                tables.schedule,
                tables.s4,
                tables.coef,
                descriptors[name],
                level.num_tasks,
                step,
                tables.margin,
                tables.eps,
            )
            key = ("fp16", phase, first_step, split)
        self._run(
            kernel,
            args,
            key,
            lambda: self._meta16(phase, last, first_step, split),
            level.num_tasks,
        )
