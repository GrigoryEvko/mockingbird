"""The apply stage of the routed Muon step: all the returned pieces in one launch.

What the kernel computes
------------------------
The routed step returns the Muon update of each param slab of a rank in pieces. A
piece is a 2-D view of a param (the target) and a range of the update buffer that
holds the update of the target in row-major order. For each piece, the kernel does
three steps:

1. It adds the number of non-finite update values to an int64 counter (the
   tripwire). The piece gives the row of the counter.
2. It sets each non-finite update value to zero (``nan_to_num``).
3. It applies the weight decay and the update to the target.

The path of step 3 depends on the effective weight decay wd, on the cautious flag
and on the layout of the target. p is the param value, u the update value. The two
are fp32 values, from the param dtype P and the wire dtype U of the update buffer.
Round_X is a rounding to the dtype X::

    plain              wd == 0               round_P(fma(-lr, u, p))
    decay              not cautious          q = round_P(p · (1 - wd))
                                             round_P(fma(-lr, u, q))
    cautious, the      target.is_contiguous  d = wd · p if p · u >= 0, else 0
    fused formula                            round_P(fma(-lr, u, p - d))
    cautious, the      a strided target      s = round_promote(P,U)(p · u)
    torch formula                            d = round_P(wd · p) if s >= 0, else 0
                                             t = round_P(p - d)
                                             round_P(fma(-lr, u, t))

The bit contract
----------------
The targets and the counters have the bits of the formulas of the table, for each
path, for fp32 and bf16 params, and for bf16, fp16 and fp32 update buffers. NaN
values can have a different payload. :func:`mockingbird.functional.apply_update_`
holds the plain path, the decay path and the torch formula for one target, and
``tests/common/routed_step.py`` builds the routed pieces.

The rounding points
-------------------
- The update goes to fp32 with no rounding: the step does not cast the update to
  the param dtype, and each update dtype is a subset of fp32.
- ``-lr``, ``wd`` and ``1 - wd`` are fp64 values, rounded to fp32 one time, as ATen
  converts a Python scalar. Thus ``1 - wd`` has one rounding in fp64 first.
- Each fp32 operation rounds to nearest one time. The launch sets
  ``enable_fp_fusion=False``, thus the compiler does not contract a product and
  an add where the formula rounds two times. Each FMA is an explicit ``tl.fma``.
- The last step is one FMA. ATen computes ``a + alpha · b`` with an FMA, and the
  fused formula ``p - d - lr · u`` ends with one FMA too.
- In the torch formula, ``p · u`` has the dtype that torch gives to
  ``param * update``: bf16 if the param and the update are bf16, else fp32.

For fp32 params, the two cautious formulas give the same bits. For bf16 params they
do not, thus the plan keeps the layout of each target (``cautious_rounding="layout"``,
the preset). Then the bits of a bf16 param depend on the layout of its pieces, and
thus on the FSDP shard boundaries and the routing. ``cautious_rounding="fp32"`` gives
each target the fused formula (one fp32 rounding), thus the bits do not depend on the
layout. That option does not give the bits of the torch formula for a strided bf16
target.

The work layout
---------------
:class:`ApplyPlan` cuts each piece into tiles of ``_BLOCK`` elements in row-major
order, and makes three tables in device memory:

- The piece table: int64 (pieces, ``_PIECE_COLUMNS``). The ``_PIECE_*`` constants
  name its columns. The offset of each target is in elements from the first target
  (the base). The offsets and the element counts are in units of ``UNIT`` elements:
  16 if each one is a multiple of 16, else 1. The kernel multiplies them by the
  constexpr ``UNIT``, thus the compiler knows their alignment and makes vector loads
  and stores.
- The tile table: int32 (tiles, ``_TILE_COLUMNS``): the piece of each tile and the
  index of the tile in its piece.
- The hyperparameter table: fp64 (params, ``_HYPER_COLUMNS``): lr, wd and the
  cautious flag of each param index. The plan writes it from host values. A device
  tensor of the caller can replace each column.

Program pid does the tiles pid, pid + grid, and so on. In a tile, the kernel loads
the update and the target, and stores the target. A contiguous target has vector loads
and stores. A strided target gets the row and the column of each element from a
division.

The tripwire count of a tile is one integer atomic, thus the counts do not depend on
the order of the tiles. The arithmetic of an element does not depend on its program.

The input prerequisites
-----------------------
- Each target is a view with a column stride of 1 and any row stride, that
  ``view(-1, cols)`` can make 2-D. All targets have one dtype (fp32 or bf16) and one
  CUDA device. No two targets overlap, because the kernel applies all the pieces at
  the same time.
- The update buffer is a contiguous 1-D bf16, fp16 or fp32 tensor on the same device.
- ``weight_decay`` is the effective weight decay: the weight decay of the param
  group times lr.
- The plan keeps its target views from the build. If a param gets a new storage,
  build a new plan.

What sm_budget does
-------------------
The plan launches in ``partition_scope``: on a partition of ``sm_budget`` SMs, or on
the current stream with ``partition=False`` (``_launch``). The grid has not more than
the SM count of the scope times the CTAs that one SM holds
(:func:`~mockingbird.kernels._launch.stream_grid`), also when the budget includes all
the SMs of the device: on an H200 that grid is faster than one program for each tile.
Each program does the tiles pid, pid + grid, and so on. This kernel has no block queue:
on an H200 at 116 SMs, the static split takes 0.102 ms, and a queue takes 0.105 ms
with a chunk of 2 tiles and more with larger chunks. The budget and the stream never
change the bits.

Public names: :class:`ApplyPiece`, :class:`ApplyPlan`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from mockingbird.kernels._launch import (
    SCALAR_DTYPES,
    kernel_occupancy,
    owner_index,
    resolve_sm_budget,
    round_to,
    stream_grid,
    tile_grid_stream,
    upload,
)
from mockingbird.sm_partition import partition_scope

__all__ = ["ApplyPiece", "ApplyPlan"]

# ── constants ───────────────────────────────────────────────────────────────

# The elements of one tile, and the warps of one program for each param dtype. Each
# thread then holds 32 bytes of the target.
_BLOCK = 1024
_NUM_WARPS = {torch.float32: 4, torch.bfloat16: 2}
# The register limit of a thread. With no limit the compiler gives the fp32 kernel
# 80 registers, and one SM holds 6 CTAs of 128 threads. The limit keeps 8 CTAs on
# each SM, with no spill. It changes no bits. On an H200 at 116 SMs, a call takes
# 0.102 ms with the limit and 0.117 ms without it.
_MAX_REGISTERS = 64
# The formulas of the cautious decay (the module docstring).
_CAUTIOUS_ROUNDINGS = ("layout", "fp32")

# The unit of the offsets and element counts of an aligned piece table.
_ALIGN = 16

# The kernel gets the column of an element in int32 from the first column of a tile.
_MAX_COLS = 2**31 - _BLOCK

_PARAM_DTYPES = (torch.float32, torch.bfloat16)
_UPDATE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# The columns of the piece table: int64 (pieces, _PIECE_COLUMNS).
_PIECE_PARAM_OFFSET = tl.constexpr(0)  # elements from the base target, in units
_PIECE_UPDATE_OFFSET = tl.constexpr(1)  # elements from the update start, in units
_PIECE_NUMEL = tl.constexpr(2)  # the element count of the piece, in units
_PIECE_NUM_COLS = tl.constexpr(3)  # the columns of the target
_PIECE_ROW_STRIDE = tl.constexpr(4)  # the row stride of the target, in elements
_PIECE_COUNTER_ROW = tl.constexpr(5)  # the row of the tripwire counter
_PIECE_PARAM_INDEX = tl.constexpr(6)  # the row of the piece in the hyperparameters
_PIECE_CONTIGUOUS = tl.constexpr(7)  # 1 if target.is_contiguous(), else 0
_PIECE_COLUMNS = tl.constexpr(8)

# The columns of the tile table: int32 (tiles, _TILE_COLUMNS).
_TILE_PIECE = tl.constexpr(0)  # the row of the piece in the piece table
_TILE_INDEX = tl.constexpr(1)  # the index of the tile in its piece
_TILE_COLUMNS = tl.constexpr(2)

# The columns of the hyperparameter table: fp64 (params, _HYPER_COLUMNS).
_HYPER_LR = 0
_HYPER_WEIGHT_DECAY = 1
_HYPER_CAUTIOUS = 2  # 1.0 for True, 0.0 for False
_HYPER_COLUMNS = 3


# ── kernel ──────────────────────────────────────────────────────────────────


@triton.jit
def _update_tile(
    param_ptrs,
    mask,
    update,
    neg_lr,
    keep,
    decay,
    decay_off,
    cautious_off,
    PARAM_DTYPE: tl.constexpr,
    UPDATE_DTYPE: tl.constexpr,
    FUSED_CAUTIOUS: tl.constexpr,
):
    """Load the target elements of a tile, apply the path of the piece, and store them.

    ``update`` is the fp32 update after ``nan_to_num``. ``neg_lr``, ``keep`` (1 - wd)
    and ``decay`` (wd) are fp32 scalars. ``decay_off`` and ``cautious_off`` are the
    scalar flags of the piece. FUSED_CAUTIOUS selects the cautious formula: the fused
    formula (True), or the torch formula (False).
    """
    param = tl.load(param_ptrs, mask=mask, other=0.0).to(tl.float32)
    neg_lr = tl.broadcast_to(neg_lr, param.shape)
    if decay_off:
        # param.add_(update, alpha=-lr)
        new = tl.fma(neg_lr, update, param)
    elif cautious_off:
        # param.mul_(1 - weight_decay), then param.add_(update, alpha=-lr)
        kept = param * tl.broadcast_to(keep, param.shape)
        new = tl.fma(neg_lr, update, round_to(kept, PARAM_DTYPE))
    elif FUSED_CAUTIOUS:
        # The fused formula: fp32, one rounding at the store
        decay_value = tl.broadcast_to(decay, param.shape) * param
        sign_value = param * update
        decay_value = tl.where(sign_value >= 0.0, decay_value, 0.0)
        new = tl.fma(neg_lr, update, param - decay_value)
    else:
        # The torch formula of the cautious decay: a rounding after each op.
        # torch gives param * update the param dtype only if the two dtypes agree.
        sign_value = param * update
        if PARAM_DTYPE == UPDATE_DTYPE:
            sign_value = round_to(sign_value, PARAM_DTYPE)
        decay_value = tl.broadcast_to(decay, param.shape) * param
        decay_value = round_to(decay_value, PARAM_DTYPE)
        decay_value = tl.where(sign_value >= 0.0, decay_value, 0.0)
        kept = round_to(param - decay_value, PARAM_DTYPE)
        new = tl.fma(neg_lr, update, kept)
    tl.store(param_ptrs, new.to(PARAM_DTYPE), mask=mask)


@triton.jit
def _apply_tile(
    tile,
    update_ptr,
    param_ptr,
    counters_ptr,
    piece_ptr,
    tile_ptr,
    hypers,
    UNIT: tl.constexpr,
    BLOCK: tl.constexpr,
    CAUTIOUS_FP32: tl.constexpr,
):
    """Do one tile: the tripwire, nan_to_num and the update of its target elements.

    ``hypers`` holds the pointers and the strides of lr, the weight decay and the
    cautious flag, and the stride of the counters. The path of a piece is the same
    for all its elements, thus its branches do not diverge in a tile.
    """
    (
        lr_ptr,
        weight_decay_ptr,
        cautious_ptr,
        stride_counter,
        stride_lr,
        stride_weight_decay,
        stride_cautious,
    ) = hypers
    # ── the piece of the tile
    tile_record = tile_ptr + tile.to(tl.int64) * _TILE_COLUMNS
    piece = tl.load(tile_record + _TILE_PIECE).to(tl.int64)
    start = tl.load(tile_record + _TILE_INDEX).to(tl.int64) * BLOCK
    record = piece_ptr + piece * _PIECE_COLUMNS
    param_offset = tl.load(record + _PIECE_PARAM_OFFSET) * UNIT
    update_offset = tl.load(record + _PIECE_UPDATE_OFFSET) * UNIT
    numel = tl.load(record + _PIECE_NUMEL) * UNIT
    num_cols = tl.load(record + _PIECE_NUM_COLS)
    row_stride = tl.load(record + _PIECE_ROW_STRIDE)
    counter_row = tl.load(record + _PIECE_COUNTER_ROW)
    param_index = tl.load(record + _PIECE_PARAM_INDEX)
    contiguous = tl.load(record + _PIECE_CONTIGUOUS) != 0

    # ── the hyperparameters: fp64, then one rounding to fp32
    lr = tl.load(lr_ptr + param_index * stride_lr).to(tl.float64)
    weight_decay = tl.load(weight_decay_ptr + param_index * stride_weight_decay)
    weight_decay = weight_decay.to(tl.float64)
    cautious_off = tl.load(cautious_ptr + param_index * stride_cautious) == 0
    neg_lr = (-lr).to(tl.float32)
    keep = (1.0 - weight_decay).to(tl.float32)
    decay = weight_decay.to(tl.float32)
    # The negation of `weight_decay != 0`, also for -0.0 and NaN
    decay_off = weight_decay == 0.0

    # ── the tripwire and nan_to_num. A masked lane loads 0, which is finite
    index = start + tl.arange(0, BLOCK)
    mask = index < numel
    update = tl.load(update_ptr + update_offset + index, mask=mask, other=0.0)
    update = update.to(tl.float32)
    finite = tl.abs(update) < float("inf")
    nonfinite = tl.sum((~finite).to(tl.int32), axis=0).to(tl.int64)
    tl.atomic_add(
        counters_ptr + counter_row * stride_counter,
        nonfinite,
        mask=nonfinite > 0,
        sem="relaxed",
    )
    update = tl.where(finite, update, 0.0)

    # ── the update of the target. Each branch has its own load and store, thus
    # the compiler sees the contiguous offsets of the first branch.
    if contiguous:
        param_ptrs = param_ptr + param_offset + index
        _update_tile(
            param_ptrs,
            mask,
            update,
            neg_lr,
            keep,
            decay,
            decay_off,
            cautious_off,
            param_ptr.dtype.element_ty,
            update_ptr.dtype.element_ty,
            True,
        )
    else:
        # The row and the column of each element, from the first element of the
        # tile. A row of the target has less than 2^31 elements.
        first_row = start // num_cols
        first_col = (start - first_row * num_cols).to(tl.int32)
        cols32 = num_cols.to(tl.int32)
        local = first_col + tl.arange(0, BLOCK)
        row = local // cols32
        col = local - row * cols32
        tile_base = param_offset + first_row * row_stride
        param_ptrs = param_ptr + tile_base + row.to(tl.int64) * row_stride + col
        _update_tile(
            param_ptrs,
            mask,
            update,
            neg_lr,
            keep,
            decay,
            decay_off,
            cautious_off,
            param_ptr.dtype.element_ty,
            update_ptr.dtype.element_ty,
            CAUTIOUS_FP32,
        )


@triton.jit(
    do_not_specialize=[
        "stride_counter",
        "stride_lr",
        "stride_weight_decay",
        "stride_cautious",
        "num_tiles",
    ]
)
def _apply_kernel(
    update_ptr,  # (update elements,) the update buffer: bf16, fp16 or fp32
    param_ptr,  # the base target, fp32 or bf16: the piece table gives offsets from it
    counters_ptr,  # (counter rows,) int64 tripwire counters, with stride_counter
    piece_ptr,  # (pieces, _PIECE_COLUMNS) int64: the piece table
    tile_ptr,  # (tiles, _TILE_COLUMNS) int32: the tile table
    lr_ptr,  # (params,) fp64 or fp32 lr, with stride_lr (0: one value for all)
    weight_decay_ptr,  # (params,) fp64 or fp32 effective weight decay
    cautious_ptr,  # (params,) the cautious flag, True if not zero
    stride_counter,  # int: the element stride of counters_ptr
    stride_lr,  # int: the element stride of lr_ptr, 0 for one value
    stride_weight_decay,  # int: the element stride of weight_decay_ptr, 0 for one
    stride_cautious,  # int: the element stride of cautious_ptr, 0 for one value
    num_tiles,  # int: the rows of the tile table
    UNIT: tl.constexpr,  # the unit of the offsets and counts of the piece table
    BLOCK: tl.constexpr,  # the elements of one tile
    CAUTIOUS_FP32: tl.constexpr,  # True: one fp32 rounding for a strided target too
):
    """Apply the tiles pid, pid + grid, ...: the tripwire, nan_to_num and the update.

    A tile does not depend on its program, thus each grid gives the same bits.
    """
    hypers = (
        lr_ptr,
        weight_decay_ptr,
        cautious_ptr,
        stride_counter,
        stride_lr,
        stride_weight_decay,
        stride_cautious,
    )
    for tile in tl.range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        _apply_tile(
            tile,
            update_ptr,
            param_ptr,
            counters_ptr,
            piece_ptr,
            tile_ptr,
            hypers,
            UNIT,
            BLOCK,
            CAUTIOUS_FP32,
        )


# ── host: input checks ──────────────────────────────────────────────────────


class ApplyPiece(NamedTuple):
    """One returned piece of the routed step.

    target: the view of the param that the piece updates, fp32 or bf16, with a
        column stride of 1 and any row stride
    update_offset: the element offset of the piece in the update buffer
    counter_row: the row of the tripwire counter of the param
    param_index: the row of the param in ``lr``, ``weight_decay`` and ``cautious``
    """

    target: torch.Tensor
    update_offset: int
    counter_row: int
    param_index: int = 0


def _check_tensor(name: str, value: object) -> torch.Tensor:
    """Check that an input is a tensor, and give it.

    Raises:
        ValueError: If ``value`` is not a torch.Tensor
    """
    if not isinstance(value, torch.Tensor):
        raise ValueError(
            f"{name} must be a torch.Tensor, got {type(value).__name__}. Give a tensor."
        )
    return value


def _check_device(name: str, tensor: torch.Tensor, device: torch.device) -> None:
    """Check that a tensor is on the CUDA device of the plan.

    Raises:
        ValueError: If ``tensor`` is not on ``device``
    """
    if tensor.device != device:
        raise ValueError(
            f"{name} must be on {device}, the device of the targets, got "
            f"{tensor.device}. Move it to {device}, or keep the torch path for the "
            "CPU."
        )


def _check_index(name: str, value: object) -> int:
    """Check that an index is an int of 0 or more, and give it.

    Raises:
        ValueError: If ``value`` is not an int, is a bool, or is less than 0
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an int of 0 or more, got {value!r}")
    return value


def _check_piece(position: int, piece: object) -> ApplyPiece:
    """Check the fields of one piece, but not its target, and give it as ApplyPiece.

    Raises:
        ValueError: If ``piece`` is not a tuple of 3 or 4 fields, or if an offset or
            an index is not an int of 0 or more
    """
    if not isinstance(piece, tuple) or len(piece) not in (3, 4):
        raise ValueError(
            f"pieces[{position}] must be an ApplyPiece (target, update_offset, "
            f"counter_row, param_index), got {type(piece).__name__}."
        )
    piece = ApplyPiece(*piece)
    _check_index(f"pieces[{position}].update_offset", piece.update_offset)
    _check_index(f"pieces[{position}].counter_row", piece.counter_row)
    _check_index(f"pieces[{position}].param_index", piece.param_index)
    return piece


def _check_target(position: int, target: object) -> torch.Tensor:
    """Check the dtype, the device and the layout of one target, and give it as 2-D.

    The 2-D form comes from ``view``, thus it shares the storage of the target.

    Raises:
        ValueError: If the target is not a tensor, is not on CUDA, has a dtype other
            than fp32 or bf16, has less than 2 dimensions, has a layout that
            ``view(-1, cols)`` cannot make 2-D, has a column stride other than 1, or
            has rows that overlap
    """
    name = f"pieces[{position}].target"
    target = _check_tensor(name, target)
    if target.device.type != "cuda":
        raise ValueError(
            f"{name} must be on a CUDA device, got {target.device}. Keep the torch "
            "path for the CPU."
        )
    if target.dtype not in _PARAM_DTYPES:
        raise ValueError(
            f"{name} must have a dtype in {_PARAM_DTYPES}, got {target.dtype}. "
            "Keep the torch path for this param."
        )
    if target.dim() < 2:
        raise ValueError(
            f"{name} must have 2 or more dimensions, got shape {tuple(target.shape)}. "
            "Give the target as a (rows, cols) view."
        )
    if target.numel() == 0:
        return target.reshape(0, 0)
    try:
        matrix = target.view(-1, target.size(-1))
    except RuntimeError as error:
        raise ValueError(
            f"{name} must be a view that view(-1, cols) can make 2-D, got shape "
            f"{tuple(target.shape)} and strides {target.stride()}. Give one piece "
            "for each 2-D block."
        ) from error
    rows, cols = matrix.shape
    if cols > 1 and matrix.stride(1) != 1:
        raise ValueError(
            f"{name} must have a column stride of 1, got strides {target.stride()}. "
            "Give the target in its storage order, or keep the torch path."
        )
    if rows > 1 and matrix.stride(0) < cols:
        raise ValueError(
            f"{name} must have a row stride of {cols} (its columns) or more, got "
            f"{matrix.stride(0)}: its rows overlap. Give a view with no overlap."
        )
    if cols > _MAX_COLS:
        raise ValueError(
            f"{name} must have {_MAX_COLS} columns or less, got {cols}. Give the "
            "target in pieces of fewer columns."
        )
    return matrix


def _check_update(update: object, device: torch.device, numel: int) -> torch.Tensor:
    """Check the update buffer of a call, and give it.

    Raises:
        ValueError: If ``update`` is not a contiguous 1-D bf16, fp16 or fp32 tensor
            on ``device`` with ``numel`` elements or more
    """
    update = _check_tensor("update", update)
    _check_device("update", update, device)
    if update.dtype not in _UPDATE_DTYPES:
        raise ValueError(
            f"update must have a dtype in {_UPDATE_DTYPES}, got {update.dtype}. "
            "Give the update buffer in the wire dtype."
        )
    if update.dim() != 1 or update.stride(0) != 1:
        raise ValueError(
            f"update must be a contiguous 1-D tensor, got shape "
            f"{tuple(update.shape)} and strides {update.stride()}. Give the flat "
            "update buffer."
        )
    if update.numel() < numel:
        raise ValueError(
            f"update must have {numel} elements or more (the end of the last piece), "
            f"got {update.numel()}. Give the update buffer of this plan."
        )
    return update


def _check_counters(counters: object, device: torch.device, rows: int) -> torch.Tensor:
    """Check the tripwire counters of a call, and give them.

    Raises:
        ValueError: If ``counters`` is not a 1-D int64 tensor on ``device`` with
            ``rows`` elements or more
    """
    counters = _check_tensor("counters", counters)
    _check_device("counters", counters, device)
    if counters.dtype != torch.int64 or counters.dim() != 1:
        raise ValueError(
            f"counters must be a 1-D int64 tensor, got {counters.dtype} with shape "
            f"{tuple(counters.shape)}. Give the int64 tripwire counters."
        )
    if counters.numel() < rows:
        raise ValueError(
            f"counters must have {rows} elements or more (the largest counter row "
            f"plus 1), got {counters.numel()}. Give the counters of all the rows."
        )
    return counters


def _check_device_scalars(
    name: str,
    values: torch.Tensor,
    device: torch.device,
    num_params: int,
    dtypes: tuple[torch.dtype, ...],
) -> int:
    """Check a device tensor of hyperparameters, and give its stride in the kernel.

    Raises:
        ValueError: If ``values`` is not on ``device``, has a dtype that is not in
            ``dtypes``, or does not have the shape () or (num_params,)
    """
    _check_device(name, values, device)
    if values.dtype not in dtypes:
        raise ValueError(
            f"{name} must have a dtype in {dtypes}, got {values.dtype}. Give the "
            "tensor in one of these dtypes, or give a host value."
        )
    if values.dim() == 0:
        return 0
    if values.dim() != 1 or values.numel() != num_params:
        raise ValueError(
            f"{name} must have the shape () or ({num_params},) (one value for each "
            f"param index), got {tuple(values.shape)}."
        )
    return values.stride(0)


def _check_host_scalars(
    name: str, value: object, num_params: int, kind: type
) -> tuple[float, ...]:
    """Check host hyperparameters, and give one fp64 value for each param index.

    ``kind`` is float (lr and the weight decay: an int or a float) or bool (the
    cautious flag: True or False). O(num_params).

    Raises:
        ValueError: If ``value`` is not one value of ``kind`` or a sequence of
            ``num_params`` such values
    """

    def accepted(item: object) -> bool:
        """Give True if ``item`` is one host value of ``kind``."""
        if kind is bool:
            return isinstance(item, bool)
        return isinstance(item, (int, float)) and not isinstance(item, bool)

    if accepted(value):
        return (float(value),) * num_params
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) == num_params and all(accepted(item) for item in value):
            return tuple(float(item) for item in value)
    expected = "a bool" if kind is bool else "an int or a float"
    raise ValueError(
        f"{name} must be {expected}, a sequence of {num_params} such values (one "
        f"for each param index), or a CUDA tensor, got {value!r}."
    )


# ── host: the plan ──────────────────────────────────────────────────────────


class ApplyPlan:
    """The device tables of one launch of the apply kernel for a fixed set of pieces.

    The plan holds a reference to each target view, thus the storages stay alive and
    the offsets of the piece table stay correct. If a param gets a new storage (for
    example ``param.data = ...``), the plan continues to write to the old storage:
    build a new plan.

    The memory. The plan keeps ``device_bytes`` of tables, and the storages of its
    targets. Each call gets these buffers of the caller: the update buffer
    (``update_numel`` values of the wire dtype) and the tripwire counters
    (``counter_rows`` int64 values).

    The plan copies its tables to the device on the current stream. Thus the first
    call must use the same stream, or must come after a wait for that stream. The
    plan holds a table of hyperparameters in device memory: do not call one plan on
    two streams at the same time.
    """

    def __init__(
        self,
        pieces: Sequence[ApplyPiece],
        *,
        sm_budget: int | None = None,
        partition: bool = True,
        cautious_rounding: str = "layout",
    ) -> None:
        """Check the pieces and make the device tables. O(pieces + tiles).

        The piece table and the tile table go to the device with no host
        synchronization (:func:`~mockingbird.kernels._launch.upload`).

        Args:
            pieces: The pieces, as :class:`ApplyPiece` values or tuples
            sm_budget: The SMs that the kernel can count on as free, or None for the
                preset ``DEFAULT_SM_BUDGET`` (116)
            partition: True (the preset) launches on a partition of ``sm_budget``
                SMs. False launches on the current stream (``_launch``)
            cautious_rounding: "layout" (the preset): the cautious formula of the
                layout of each target, contiguous or strided. "fp32": the fused
                formula (one fp32 rounding) for each target (the module docstring)

        Raises:
            ValueError: If a piece, ``sm_budget`` or ``cautious_rounding`` is not
                correct (the message gives the rule), or
                if the targets have different dtypes or devices
        """
        if cautious_rounding not in _CAUTIOUS_ROUNDINGS:
            raise ValueError(
                f"cautious_rounding must be one of {_CAUTIOUS_ROUNDINGS}, got "
                f"{cautious_rounding!r}"
            )
        self.cautious_rounding = cautious_rounding
        self.partition = bool(partition)
        pieces = [
            _check_piece(position, piece) for position, piece in enumerate(pieces)
        ]
        matrices = [
            _check_target(position, piece.target)
            for position, piece in enumerate(pieces)
        ]
        dtypes = {piece.target.dtype for piece in pieces}
        devices = {piece.target.device for piece in pieces}
        if len(dtypes) > 1 or len(devices) > 1:
            raise ValueError(
                "all targets of one plan must have one dtype and one device, got "
                f"dtypes {sorted(map(str, dtypes))} and devices "
                f"{sorted(map(str, devices))}. Make one plan for each dtype."
            )

        # These references keep the storages of the targets. The piece table holds
        # their addresses.
        self._targets = tuple(piece.target for piece in pieces)
        self.num_pieces = len(pieces)
        self.param_dtype: torch.dtype | None = dtypes.pop() if dtypes else None
        self.device: torch.device | None = devices.pop() if devices else None
        self.num_params = 1 + max((piece.param_index for piece in pieces), default=-1)
        self.counter_rows = 1 + max((piece.counter_row for piece in pieces), default=-1)
        self.update_numel = max(
            (piece.update_offset + piece.target.numel() for piece in pieces),
            default=0,
        )
        self.num_tiles = 0
        # A plan with no pieces has no device, and keeps no budget.
        self.sm_budget = (
            resolve_sm_budget(sm_budget)
            if self.device is not None or sm_budget is not None
            else None
        )
        if not any(matrix.numel() for matrix in matrices):
            return

        self._build_tables(pieces, matrices)
        tile_grid_stream(self.sm_budget, self.device, self.partition)
        self._grids: dict[tuple, int] = {}
        self._hyper_table = torch.zeros(
            (self.num_params, _HYPER_COLUMNS), dtype=torch.float64, device=self.device
        )
        self._hyper_values: tuple[tuple[float, ...], ...] | None = None

    def _build_tables(
        self, pieces: list[ApplyPiece], matrices: list[torch.Tensor]
    ) -> None:
        """Make the piece table and the tile table, and copy them to the device.

        The base of the param offsets is the first target with elements. A CUDA
        storage starts at an aligned address, and a view starts a whole number of
        elements after it. Thus the distance of two targets of one dtype is a whole
        number of elements. O(pieces + tiles).
        """
        base = next(matrix for matrix in matrices if matrix.numel())
        element_size = base.element_size()
        records: list[list[int]] = []
        tile_counts: list[int] = []
        for piece, matrix in zip(pieces, matrices, strict=True):
            if matrix.numel() == 0:
                continue
            # The kernel constants are tl.constexpr values. Host code indexes with
            # their int value.
            rows, cols = matrix.shape
            record = [0] * _PIECE_COLUMNS.value
            distance = matrix.data_ptr() - base.data_ptr()
            record[_PIECE_PARAM_OFFSET.value] = distance // element_size
            record[_PIECE_UPDATE_OFFSET.value] = piece.update_offset
            record[_PIECE_NUMEL.value] = matrix.numel()
            record[_PIECE_NUM_COLS.value] = cols
            record[_PIECE_ROW_STRIDE.value] = matrix.stride(0) if rows > 1 else cols
            record[_PIECE_COUNTER_ROW.value] = piece.counter_row
            record[_PIECE_PARAM_INDEX.value] = piece.param_index
            record[_PIECE_CONTIGUOUS.value] = int(piece.target.is_contiguous())
            records.append(record)
            tile_counts.append(triton.cdiv(matrix.numel(), _BLOCK))

        scaled = [
            column.value
            for column in (_PIECE_PARAM_OFFSET, _PIECE_UPDATE_OFFSET, _PIECE_NUMEL)
        ]
        aligned = all(
            record[column] % _ALIGN == 0 for record in records for column in scaled
        )
        self._unit = _ALIGN if aligned else 1
        for record in records:
            for column in scaled:
                record[column] //= self._unit
        piece_table = torch.tensor(records, dtype=torch.int64)

        tile_piece, tile_index = owner_index(
            torch.tensor(tile_counts, dtype=torch.int64)
        )
        tile_table = torch.empty(
            (tile_piece.numel(), _TILE_COLUMNS.value), dtype=torch.int32
        )
        tile_table[:, _TILE_PIECE.value] = tile_piece
        tile_table[:, _TILE_INDEX.value] = tile_index

        self.num_tiles = tile_piece.numel()
        self._base = base
        self._piece_table = upload(piece_table, self.device)
        self._tile_table = upload(tile_table, self.device)

    @property
    def device_bytes(self) -> int:
        """Give the device bytes of the tables that the plan keeps.

        The piece table (64 bytes for each piece with elements), the tile table (8
        bytes for each tile) and the hyperparameter table (24 bytes for each param
        index). The storages of the targets are not included. The caching allocator
        rounds each tensor up to a multiple of 512 bytes. O(1).
        """
        return sum(tensor.nbytes for tensor in self._device_tensors())

    def _device_tensors(self) -> list[torch.Tensor]:
        """Give the device tensors of the tables: none for a plan with no tile."""
        if self.num_tiles == 0:
            return []
        return [self._piece_table, self._tile_table, self._hyper_table]

    def _hyper_arguments(
        self, lr: object, weight_decay: object, cautious: object
    ) -> tuple[list[torch.Tensor], list[int]]:
        """Give the tensor and the stride of each hyperparameter column for the kernel.

        A host input goes to the hyperparameter table of the plan
        (``_write_host_values``), and the kernel reads its column of the table. A
        device input goes to the kernel as it is. The lists have the index order of
        the ``_HYPER_*`` columns. O(params).

        Raises:
            ValueError: If an input is not correct (``_check_device_scalars`` and
                ``_check_host_scalars``), or if host values changed during the
                capture of a CUDA graph
        """
        inputs = {
            _HYPER_LR: ("lr", lr, float),
            _HYPER_WEIGHT_DECAY: ("weight_decay", weight_decay, float),
            _HYPER_CAUTIOUS: ("cautious", cautious, bool),
        }
        tensors: list[torch.Tensor] = [self._hyper_table] * _HYPER_COLUMNS
        strides = [0] * _HYPER_COLUMNS
        host_columns: list[tuple[float, ...] | None] = [None] * _HYPER_COLUMNS
        for column, (name, value, kind) in inputs.items():
            if isinstance(value, torch.Tensor):
                dtypes = (torch.bool,) if kind is bool else SCALAR_DTYPES
                strides[column] = _check_device_scalars(
                    name, value, self.device, self.num_params, dtypes
                )
                tensors[column] = value
            else:
                host_columns[column] = _check_host_scalars(
                    name, value, self.num_params, kind
                )
                strides[column] = self._hyper_table.stride(0)
                tensors[column] = self._hyper_table[:, column]
        if any(values is not None for values in host_columns):
            self._write_host_values(host_columns)
        return tensors, strides

    def _write_host_values(self, host_columns: list[tuple[float, ...] | None]) -> None:
        """Copy the host hyperparameters to the device table if they changed. O(params).

        A column that comes from a device tensor keeps its last host values. The copy
        comes from pinned memory with no host synchronization.

        Raises:
            ValueError: If the values changed during the capture of a CUDA graph
        """
        last = self._hyper_values
        values = tuple(
            column
            if column is not None
            else (last[index] if last is not None else (0.0,) * self.num_params)
            for index, column in enumerate(host_columns)
        )
        if values == last:
            return
        if torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "the host values of lr, weight_decay or cautious changed during the "
                "capture of a CUDA graph. Call the plan one time with these values "
                "before the capture, or give CUDA tensors."
            )
        host = torch.tensor(values, dtype=torch.float64).T.contiguous()
        self._hyper_table.copy_(host.pin_memory(), non_blocking=True)
        self._hyper_values = values

    def __call__(
        self,
        update: torch.Tensor,
        counters: torch.Tensor,
        *,
        lr: float | Sequence[float] | torch.Tensor,
        weight_decay: float | Sequence[float] | torch.Tensor,
        cautious: bool | Sequence[bool] | torch.Tensor,
    ) -> None:
        """Apply the pieces from ``update``, and add the tripwire counts to counters.

        One kernel launch and no host synchronization. If the host hyperparameters
        changed since the last call, one copy to the device comes first. The kernel
        does not change ``update``. O(elements of the pieces) on the device and
        O(params) on the host.

        Each of ``lr``, ``weight_decay`` and ``cautious`` is one host value for all
        param indices, a sequence with one host value for each param index, or a CUDA
        tensor of the shape () or (params,). The kernel reads a tensor when it runs,
        thus a CUDA graph can read new values at each replay. A tensor of lr or of the
        weight decay is fp32 or fp64, and a tensor of the cautious flag is bool.

        Args:
            update: The update buffer of the step, 1-D and contiguous, in the wire
                dtype (bf16, fp16 or fp32)
            counters: The int64 tripwire counters, one row for each param
            lr: The learning rate of each param index
            weight_decay: The effective weight decay of each param index (the module
                docstring tells what it is)
            cautious: True for the sign-matched decay

        Raises:
            ValueError: If an input is not correct (the message gives the rule), or
                if host values changed during the capture of a CUDA graph
        """
        if self.num_tiles == 0:
            return
        update = _check_update(update, self.device, self.update_numel)
        counters = _check_counters(counters, self.device, self.counter_rows)
        # Triton launches on the current stream of the current device, thus the
        # device of the plan becomes the current device for the call.
        with torch.cuda.device(self.device):
            hypers, strides = self._hyper_arguments(lr, weight_decay, cautious)
            args = (
                update,
                self._base,
                counters,
                self._piece_table,
                self._tile_table,
                hypers[_HYPER_LR],
                hypers[_HYPER_WEIGHT_DECAY],
                hypers[_HYPER_CAUTIOUS],
                counters.stride(0),
                strides[_HYPER_LR],
                strides[_HYPER_WEIGHT_DECAY],
                strides[_HYPER_CAUTIOUS],
                self.num_tiles,
            )
            meta = {
                "UNIT": self._unit,
                "BLOCK": _BLOCK,
                "CAUTIOUS_FP32": self.cautious_rounding == "fp32",
                "num_warps": _NUM_WARPS[self.param_dtype],
                "enable_fp_fusion": False,
                "maxnreg": _MAX_REGISTERS,
            }
            with partition_scope(self.sm_budget, self.device, self.partition) as count:
                _apply_kernel[(self._grid(args, meta, count),)](*args, **meta)

    def _grid(self, args: tuple, meta: dict, sm_count: int) -> int:
        """Give the grid of a launch: :func:`~mockingbird.kernels._launch.stream_grid`.

        The grid is cached for each SM count and compile variant of the arguments. Only
        the first launch of a variant compiles it
        (:func:`~mockingbird.kernels._launch.kernel_occupancy`). O(arguments).
        """
        key = (
            sm_count,
            *(
                (arg.dtype, arg.data_ptr() % 16 == 0)
                for arg in args
                if isinstance(arg, torch.Tensor)
            ),
        )
        grid = self._grids.get(key)
        if grid is None:
            occupancy = kernel_occupancy(_apply_kernel, args, meta)
            grid = self._grids[key] = stream_grid(self.num_tiles, sm_count, occupancy)
        return grid

    def __repr__(self) -> str:
        """Give the size, the dtype and the device of the plan."""
        return (
            f"ApplyPlan(pieces={self.num_pieces}, tiles={self.num_tiles}, "
            f"params={self.num_params}, dtype={self.param_dtype}, "
            f"device={self.device}, sm_budget={self.sm_budget}, "
            f"partition={self.partition}, cautious_rounding="
            f"{self.cautious_rounding!r})"
        )
