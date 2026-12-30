"""The routed Muon step in torch: the expected values of the stage kernels.

The stage kernels of ``mockingbird.kernels`` do the routed Muon step of one rank. This
module gives the expected result of each stage. It computes with the torch functions
of ``mockingbird.functional``, on the piece records that the kernels get:

- :func:`nesterov_`: the momentum stage of ``MomentumPack``. The repair of the inputs,
  the momentum and the Nesterov combine of each param.
- :func:`pack`: the pack of ``MomentumPack``. Each piece of a Nesterov tensor goes into
  ``out`` in row-major order, in the wire dtype.
- :func:`gather`: the gather of ``ResidentPlan``. Each piece of an item comes from
  ``recv`` or from the send arena into the stack of its group, in the state dtype.
- :func:`scatter`: the epilogue of ``ResidentPlan``. The update of each item is
  :func:`mockingbird.functional.scaled_update` of its NS output. Each piece of the
  update goes into ``rev_send`` or into the local update buffer. A replica is one more
  piece of the same item.
- :func:`apply`: ``ApplyPlan``. The update of each returned piece goes into its param
  view (:func:`mockingbird.functional.apply_update_`).

Two rules of the kernels are not in ``mockingbird.functional``:

- The input policy "inherit": a non-finite gradient value becomes 0. And the policy
  "repair" for a momentum dtype narrower than the gradient dtype. There the kernel
  selects the value in the dtype of ``tl.where``: for a bf16 momentum and fp16
  gradients, in fp16 (:func:`finite_gradient`).
- The cautious decay of a contiguous apply target. It has one fp32 rounding at the end
  (:func:`fused_cautious_update_`), not the rounding after each op of ``apply_update_``.

The second part of the module is the geometry of a world of ranks: the items of a param
(:func:`lower`), the slabs of the ranks (:func:`fsdp_slabs`, :func:`ragged_slabs`), the
pieces of an item (:func:`item_pieces`) and the routing of a wave (:func:`wave_table`).

The functions compute on the device of their tensors. The bit contracts of the kernels
hold on a CUDA device, where ATen computes ``a + alpha·b`` as one FMA.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch

from mockingbird import functional

if TYPE_CHECKING:
    from mockingbird.kernels.momentum import PackPiece
    from mockingbird.kernels.resident import GatherPiece, ResidentGroup, ScatterPiece

__all__ = [
    "Item",
    "Piece",
    "Slab",
    "View",
    "WaveTable",
    "apply",
    "box_view",
    "covers_exactly",
    "dim0_chunks",
    "finite_gradient",
    "fsdp_slabs",
    "fused_cautious_update_",
    "gather",
    "head_blocks",
    "interval_boxes",
    "item_pieces",
    "lower",
    "nesterov_",
    "pack",
    "ragged_slabs",
    "scatter",
    "shape_groups",
    "wave_table",
]

# A half-open range (lo, hi) for each dim of a tensor.
Box = tuple[tuple[int, int], ...]


# ── views ───────────────────────────────────────────────────────────────────


class View(NamedTuple):
    """A strided view of a local tensor: ``local.as_strided(shape, strides, offset)``.

    Attributes:
        offset: The element offset of the first element from the start of the local
            tensor
        shape: The shape of the view
        strides: The element strides of the view
    """

    offset: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]

    @property
    def numel(self) -> int:
        """Give the element count of the view. O(dims)."""
        return math.prod(self.shape)

    def of(self, local: torch.Tensor) -> torch.Tensor:
        """Give the view of ``local``. The view shares the storage of ``local``."""
        return local.as_strided(
            self.shape, self.strides, local.storage_offset() + self.offset
        )


def _row_major_strides(shape: Sequence[int]) -> tuple[int, ...]:
    """Give the element strides of a contiguous tensor of ``shape``. O(dims)."""
    strides = []
    stride = 1
    for size in reversed(shape):
        strides.append(stride)
        stride *= size
    return tuple(reversed(strides))


def box_view(shape: Sequence[int], box: Box, start: int = 0) -> View:
    """Give the view of a box of a row-major array of ``shape``.

    The local tensor holds the elements of the array from the flat index ``start``: 0
    for the full array, or the start of a ragged interval. O(dims).
    """
    strides = _row_major_strides(shape)
    corner = sum(lo * stride for (lo, _), stride in zip(box, strides, strict=True))
    return View(corner - start, tuple(hi - lo for lo, hi in box), strides)


def _matrix_ranges(ranges: Box) -> tuple[tuple[int, int], tuple[int, int]]:
    """Give the row range and the column range of a piece of an item.

    Raises:
        ValueError: If a range before the last two is not (0, 1)
    """
    *leading, rows, cols = ranges
    if any(tuple(span) != (0, 1) for span in leading):
        raise ValueError(
            f"a piece of an item must have the range (0, 1) in each dim before the "
            f"last two, got {ranges}"
        )
    return rows, cols


# ── the stages ──────────────────────────────────────────────────────────────


def _selection_dtype(grad_dtype: torch.dtype, state_dtype: torch.dtype) -> torch.dtype:
    """Give the dtype in which the momentum kernel selects a gradient or momentum value.

    The type rule of ``tl.where``: fp32 if one dtype is fp32, else fp16 if one dtype is
    fp16, else bf16.
    """
    for dtype in (torch.float32, torch.float16):
        if dtype in (grad_dtype, state_dtype):
            return dtype
    return torch.bfloat16


def finite_gradient(
    grad: torch.Tensor,
    momentum: torch.Tensor,
    counts: torch.Tensor,
    *,
    substitute_momentum: bool,
) -> torch.Tensor:
    """Give the repaired gradient in the momentum dtype, as the momentum kernel does.

    The momentum changes in place: each non-finite value becomes 0, and counts[0] gets
    their count. counts[1] gets the count of the non-finite gradient values. Each one
    becomes the repaired momentum value for ``substitute_momentum`` (the policy
    "repair"), else 0. O(numel), no host synchronization.

    For the policy "repair" and a gradient dtype that promotes to the momentum dtype,
    the function is :func:`mockingbird.functional.finite_gradient_`. The optimizer keeps
    fp32 momenta, thus it has only such pairs. For a narrower momentum, the selection
    has the dtype of ``tl.where`` (:func:`_selection_dtype`), and then rounds to the
    momentum dtype.

    Args:
        grad: The gradient, of the shape of ``momentum``
        momentum: The momentum
        counts: Two int64 counters on the device of the tensors
        substitute_momentum: True for the input policy "repair"

    Returns:
        A new tensor of the momentum dtype
    """
    promoted = torch.promote_types(grad.dtype, momentum.dtype)
    if substitute_momentum and promoted == momentum.dtype:
        return functional.finite_gradient_(grad, momentum, counts)
    functional.repair_state_(momentum, counts)
    finite = torch.isfinite(grad)
    counts[1].add_((~finite).sum())
    if substitute_momentum:
        # For a bf16 momentum and fp16 gradients, the kernel rounds the momentum value
        # to fp16 before the store.
        selection = _selection_dtype(grad.dtype, momentum.dtype)
        chosen = torch.where(finite, grad.to(selection), momentum.to(selection))
    else:
        chosen = torch.where(finite, grad, 0.0)
    return chosen.to(momentum.dtype)


def nesterov_(
    grads: Sequence[torch.Tensor],
    momenta: Sequence[torch.Tensor],
    betas: Sequence[float],
    counts: torch.Tensor,
    *,
    substitute_momentum: bool,
) -> list[torch.Tensor]:
    """Do the momentum stage of ``MomentumPack``, and give the Nesterov tensors.

    For each param: :func:`finite_gradient`, then
    :func:`mockingbird.functional.momentum_`. Each momentum changes in place.
    O(elements).

    Args:
        grads: The local gradient of each param
        momenta: The local momentum of each param
        betas: The momentum β of each param
        counts: The two input counters
        substitute_momentum: True for the input policy "repair"

    Returns:
        The Nesterov tensor of each param, of the momentum dtype
    """
    nesterov = []
    for grad, momentum, beta in zip(grads, momenta, betas, strict=True):
        repaired = finite_gradient(
            grad, momentum, counts, substitute_momentum=substitute_momentum
        )
        nesterov.append(functional.momentum_(repaired, momentum, beta))
    return nesterov


def pack(
    sources: Sequence[torch.Tensor], pieces: Iterable[PackPiece], out: torch.Tensor
) -> None:
    """Write each piece of the source tensors into ``out``, as ``MomentumPack`` does.

    A piece is the view ``View(offset, shape, strides)`` of ``sources[piece.param]``.
    Its values go to ``out[piece.out_offset:]`` in row-major order, in the dtype of
    ``out``: a rounding to nearest even. O(elements of the pieces).
    """
    for piece in pieces:
        block = View(piece.offset, piece.shape, piece.strides).of(sources[piece.param])
        start = piece.out_offset
        out[start : start + block.numel()].copy_(block.reshape(-1))


def gather(
    groups: Sequence[ResidentGroup],
    pieces: Iterable[GatherPiece],
    buffers: Mapping[str, torch.Tensor],
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Give the stack of each group, as ``ResidentPlan.gather`` writes it.

    Each piece copies ``buffers[piece.source][piece.offset:]``, in row-major order,
    into its rectangle of its item. The copy rounds to ``dtype`` to nearest even. An
    element that no piece holds is NaN. O(elements of the stacks).

    Args:
        groups: The (rows, cols, batch) of each group
        pieces: The gather pieces
        buffers: The source buffers: "recv" and "arena"
        dtype: The state dtype

    Returns:
        The (batch, rows, cols) stack of each group

    Raises:
        ValueError: If ``buffers`` is empty
    """
    if not buffers:
        raise ValueError("give the source buffers of the gather: recv and arena")
    device = next(iter(buffers.values())).device
    stacks = [
        torch.full(
            (group.batch, group.rows, group.cols),
            float("nan"),
            dtype=dtype,
            device=device,
        )
        for group in groups
    ]
    for piece in pieces:
        rows, cols = _matrix_ranges(piece.ranges)
        target = stacks[piece.group][piece.item, slice(*rows), slice(*cols)]
        values = buffers[piece.source][piece.offset : piece.offset + target.numel()]
        target.copy_(values.view(target.shape))
    return stacks


def scatter(
    groups: Sequence[ResidentGroup],
    pieces: Iterable[ScatterPiece],
    ns_outputs: Sequence[torch.Tensor],
    buffers: Mapping[str, torch.Tensor],
    *,
    dtype: torch.dtype,
    counts: torch.Tensor,
    states: Sequence[torch.Tensor] | None = None,
    beta2: float | Sequence[float] = 0.95,
) -> None:
    """Write the update of each scatter piece into its buffer, as the epilogue does.

    The NS output of a group goes to ``dtype`` with ``.to``, which keeps its layout.
    Thus the NorMuon sums have the order of the layout of the NS output, as in the
    kernel. The update of an item is :func:`mockingbird.functional.scaled_update`.
    Each piece copies its rectangle of the update into
    ``buffers[piece.target][piece.offset:]`` in row-major order. The copy rounds to
    the buffer dtype. O(elements of the stacks and of the pieces).

    Args:
        groups: The (rows, cols, batch) of each group
        pieces: The scatter pieces. A replica is one more piece of an item
        ns_outputs: The NS output of each group: a (batch, rows, cols) stack, or one
            (rows, cols) matrix
        buffers: The target buffers: "rev_send" and "local"
        dtype: The state dtype
        counts: The two input counters. The repair of the states adds to counts[0]
        states: The NorMuon state of each item, in the order of the groups and of
            their items, or None for no NorMuon. The states change in place
        beta2: The β2 of all the items, or one value for each item
    """
    num_items = sum(group.batch for group in groups)
    betas = [beta2] * num_items if isinstance(beta2, (int, float)) else list(beta2)
    updates: list[list[torch.Tensor]] = []
    position = 0
    for group, output in zip(groups, ns_outputs, strict=True):
        stack = (output if output.dim() == 3 else output.unsqueeze(0)).to(dtype)
        blocks = []
        for index in range(group.batch):
            state = None if states is None else states[position]
            blocks.append(
                functional.scaled_update(stack[index], state, betas[position], counts)
            )
            position += 1
        updates.append(blocks)
    for piece in pieces:
        rows, cols = _matrix_ranges(piece.ranges)
        block = updates[piece.group][piece.item][slice(*rows), slice(*cols)]
        start = piece.offset
        buffers[piece.target][start : start + block.numel()].copy_(block.reshape(-1))


def fused_cautious_update_(
    param: torch.Tensor, update: torch.Tensor, *, lr: float, weight_decay: float
) -> None:
    """Apply the cautious decay and a finite update with one fp32 rounding at the end.

    This is the formula of the apply kernel for a contiguous target. With p and u in
    fp32, and d = wd·p where p·u >= 0, else 0: W ← round(fma(−lr, u, p − d)). ATen on
    CUDA computes ``add`` with ``alpha`` as one FMA. O(numel).

    Args:
        param: The param, changed in place
        update: The update, finite, of the shape of ``param``
        lr: The learning rate
        weight_decay: The effective weight decay wd
    """
    p = param.float()
    u = update.float()
    decay = torch.where(p * u >= 0, p * weight_decay, 0.0)
    param.copy_((p - decay).add_(u, alpha=-lr))


def apply(
    pieces: Iterable[tuple[torch.Tensor, int, int, int]],
    update: torch.Tensor,
    hypers: Sequence[tuple[float, float, bool]],
    counters: torch.Tensor,
    *,
    cautious_rounding: str = "layout",
) -> None:
    """Apply each returned piece to its target, as ``ApplyPlan`` does.

    A piece is (target, update offset, counter row, param index). Its update is
    ``update[offset:]`` in the row-major order of the target. The cautious decay of a
    contiguous target is :func:`fused_cautious_update_`, and with
    ``cautious_rounding="fp32"`` the cautious decay of each target is too. Each other
    path is :func:`mockingbird.functional.apply_update_`. O(elements of the pieces).

    Args:
        pieces: The pieces, in any order. Two targets do not overlap
        update: The update buffer
        hypers: (lr, effective weight decay, cautious) of each param index
        counters: The int64 tripwire counters
        cautious_rounding: "layout" or "fp32", as in ``ApplyPlan``
    """
    for target, offset, row, index in pieces:
        lr, weight_decay, cautious = hypers[index]
        values = update[offset : offset + target.numel()].view(target.shape)
        fused = cautious_rounding == "fp32" or target.is_contiguous()
        if not (cautious and weight_decay != 0 and fused):
            functional.apply_update_(
                target,
                values,
                lr=lr,
                weight_decay=weight_decay,
                cautious=cautious,
                counters=counters,
                row=row,
            )
            continue
        counters[row] += (~torch.isfinite(values)).sum()
        finite = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        fused_cautious_update_(target, finite, lr=lr, weight_decay=weight_decay)


# ── the items of a param ────────────────────────────────────────────────────


@dataclass(frozen=True)
class Item:
    """One matrix of the step: a box of one param, of size 1 in each batch dim.

    Attributes:
        item_id: The index of the item in the step
        param: The index of the param
        box: The half-open range of each dim of the param
    """

    item_id: int
    param: int
    box: Box

    @property
    def extent(self) -> tuple[int, ...]:
        """Give the size of the item in each dim of the param."""
        return tuple(hi - lo for lo, hi in self.box)

    @property
    def block_shape(self) -> tuple[int, int]:
        """Give the (rows, cols) of the matrix of the item."""
        rows, cols = self.extent[-2:]
        return rows, cols

    @property
    def slices(self) -> tuple[slice, ...]:
        """Give the index of the item in the full param."""
        return tuple(slice(lo, hi) for lo, hi in self.box)


def head_blocks(
    length: int,
    heads: int,
    *,
    group_size: int = 1,
    sub_splits: Sequence[int] = (),
) -> list[int]:
    """Give the sizes of the blocks of one matrix dim cut into heads.

    A block holds ``group_size`` adjacent heads. With ``sub_splits``, each head is cut
    again into blocks of these sizes, for example the K and the V rows of one head.

    Raises:
        ValueError: If the heads do not divide ``length``, the group size does not
            divide the heads, or the sub-splits do not give one head
    """
    if heads < 1 or length % heads:
        raise ValueError(f"{heads} heads do not divide the length {length}")
    per_head = length // heads
    if sub_splits:
        if group_size != 1 or sum(sub_splits) != per_head:
            raise ValueError(
                f"the sub-splits {tuple(sub_splits)} must give one head of {per_head} "
                f"with the group size 1, got the group size {group_size}"
            )
        return [size for _ in range(heads) for size in sub_splits]
    if group_size < 1 or heads % group_size:
        raise ValueError(f"the group size {group_size} does not divide {heads} heads")
    return [per_head * group_size] * (heads // group_size)


def lower(
    param: int,
    shape: Sequence[int],
    *,
    batch_ndim: int = 0,
    split_dim: int = 0,
    blocks: Sequence[int] | None = None,
    first_id: int = 0,
) -> list[Item]:
    """Give the items of one param: one for each batch index and each block.

    The first ``batch_ndim`` dims index independent matrices, for example the experts
    of a stack. The matrix dim ``split_dim`` (0 for the rows, 1 for the columns) is cut
    into ``blocks``, for example the heads of an attention matrix. The items go in the
    order of the batch indices, then of the blocks. O(items).

    Args:
        param: The index of the param
        shape: The shape of the param
        batch_ndim: The count of the batch dims
        split_dim: The matrix dim of the cut
        blocks: The sizes of the blocks along ``split_dim``, or None for one block
        first_id: The item id of the first item

    Raises:
        ValueError: If the shape does not have two matrix dims after the batch dims,
            or the blocks do not cover the dim of the cut
    """
    shape = tuple(shape)
    matrix = shape[batch_ndim:]
    if len(matrix) != 2 or split_dim not in (0, 1):
        raise ValueError(
            f"the shape {shape} must have two matrix dims after {batch_ndim} batch "
            f"dims, and the cut must be in dim 0 or 1, got {split_dim}"
        )
    sizes = list(blocks) if blocks is not None else [matrix[split_dim]]
    if sum(sizes) != matrix[split_dim] or min(sizes) < 1:
        raise ValueError(
            f"the blocks {sizes} must cover the {matrix[split_dim]} indices of the cut"
        )
    whole = (0, matrix[1 - split_dim])
    items = []
    for index in itertools.product(*(range(size) for size in shape[:batch_ndim])):
        batch = tuple((position, position + 1) for position in index)
        start = 0
        for size in sizes:
            cut = (start, start + size)
            rows, cols = (cut, whole) if split_dim == 0 else (whole, cut)
            items.append(Item(first_id + len(items), param, (*batch, rows, cols)))
            start += size
    return items


def shape_groups(
    items: Iterable[Item],
) -> list[tuple[tuple[int, int], list[Item]]]:
    """Give the items by block shape, in the order of the shapes: one NS group each.

    The items of a group keep their order. O(items log items).
    """
    groups: dict[tuple[int, int], list[Item]] = {}
    for item in items:
        groups.setdefault(item.block_shape, []).append(item)
    return sorted(groups.items(), key=lambda entry: entry[0])


# ── the slabs of the ranks ──────────────────────────────────────────────────


def interval_boxes(shape: Sequence[int], start: int, stop: int) -> list[Box]:
    """Give the boxes of the flat interval [start, stop) of a row-major array.

    The boxes go in row-major order. A box holds a run of whole rows of the dims after
    its first dim, thus an interval gives at most 2·dims − 1 boxes. O(dims²).

    Raises:
        ValueError: If the interval is not inside the array
    """
    shape = tuple(shape)
    if not 0 <= start <= stop <= math.prod(shape):
        raise ValueError(
            f"the interval [{start}, {stop}) is not inside an array of shape {shape}"
        )
    if start == stop:
        return []
    if not shape:
        return [()]
    row = math.prod(shape[1:])
    head_row, head = divmod(start, row)
    tail_row, tail = divmod(stop, row)
    inner = shape[1:]
    if head_row == tail_row:
        return [
            ((head_row, head_row + 1), *box)
            for box in interval_boxes(inner, head, tail)
        ]
    boxes: list[Box] = []
    if head:
        boxes += [
            ((head_row, head_row + 1), *box) for box in interval_boxes(inner, head, row)
        ]
        head_row += 1
    if head_row < tail_row:
        boxes.append(((head_row, tail_row), *((0, size) for size in inner)))
    if tail:
        boxes += [
            ((tail_row, tail_row + 1), *box) for box in interval_boxes(inner, 0, tail)
        ]
    return boxes


def _intersect(first: Box, second: Box) -> Box | None:
    """Give the common box of two boxes, or None if they have no common element."""
    common = tuple(
        (max(a_lo, b_lo), min(a_hi, b_hi))
        for (a_lo, a_hi), (b_lo, b_hi) in zip(first, second, strict=True)
    )
    return None if any(lo >= hi for lo, hi in common) else common


@dataclass(frozen=True)
class Slab:
    """The region of one param that one rank holds, and the layout of its local tensor.

    The rank holds the box ``box`` of the param. With ``interval``, the rank holds only
    the flat interval [start, stop) of the row-major order of the box, and its local
    tensor is flat, as a ragged shard. Else its local tensor has the shape of the box.

    Attributes:
        box: The half-open range of each dim of the param: an FSDP shard, or an EP or
            TP partition
        interval: The flat interval of a ragged shard in the box, or None
    """

    box: Box
    interval: tuple[int, int] | None = None

    @property
    def extent(self) -> tuple[int, ...]:
        """Give the size of the box in each dim."""
        return tuple(hi - lo for lo, hi in self.box)

    @property
    def local_shape(self) -> tuple[int, ...]:
        """Give the shape of the local tensor: the box, or flat for an interval."""
        if self.interval is None:
            return self.extent
        start, stop = self.interval
        return (stop - start,)

    def regions(self) -> list[Box]:
        """Give the boxes of the param that the rank holds, in row-major order."""
        if self.interval is None:
            return [] if 0 in self.extent else [self.box]
        corner = tuple(lo for lo, _ in self.box)
        return [
            tuple(
                (origin + lo, origin + hi)
                for (lo, hi), origin in zip(box, corner, strict=True)
            )
            for box in interval_boxes(self.extent, *self.interval)
        ]

    def view(self, region: Box) -> View:
        """Give the view of a box of the param in the local tensor.

        Raises:
            ValueError: If the box is not inside the elements of the rank
        """
        local = tuple(
            (lo - origin, hi - origin)
            for (lo, hi), (origin, _) in zip(region, self.box, strict=True)
        )
        sizes = zip(local, self.extent, strict=True)
        if any(lo < 0 or hi > size for (lo, hi), size in sizes):
            raise ValueError(f"the box {region} is not inside the slab {self}")
        start = 0 if self.interval is None else self.interval[0]
        view = box_view(self.extent, local, start)
        last = view.offset + sum(
            (size - 1) * stride
            for size, stride in zip(view.shape, view.strides, strict=True)
        )
        if view.offset < 0 or last >= math.prod(self.local_shape):
            raise ValueError(f"the box {region} is not inside the interval of {self}")
        return view


def dim0_chunks(size: int, parts: int) -> list[tuple[int, int]]:
    """Give the half-open range of each part of dim 0 with the chunk rule of Shard(0).

    Each part holds ceil(size / parts) indices, and the last parts hold fewer or none.
    An empty part starts and stops at ``size``.
    """
    chunk = -(-size // parts)
    return [
        (min(part * chunk, size), min((part + 1) * chunk, size))
        for part in range(parts)
    ]


def fsdp_slabs(shape: Sequence[int], world: int) -> list[Slab]:
    """Give the slab of each rank for FSDP shards along dim 0 (DTensor ``Shard(0)``)."""
    rest = tuple((0, size) for size in shape[1:])
    return [Slab((chunk, *rest)) for chunk in dim0_chunks(shape[0], world)]


def ragged_slabs(
    shape: Sequence[int],
    world: int,
    rng: random.Random,
    *,
    partitions: int = 1,
    empty_last: bool = False,
) -> list[Slab]:
    """Give the slab of each rank for ragged flat intervals, as CFSDP2 shards a param.

    With ``partitions`` 1, the ranks share the flat order of the full param. With more,
    an EP or TP shard along dim 0 gives a partition to each group of adjacent ranks.
    Each rank of a group holds one flat interval of its partition. Each cut is a random
    distance from an equal share, at most a fifth of a share. With ``empty_last``, the
    last rank holds no element, at the end of its partition.
    """
    ranks = world // partitions
    rest = tuple((0, size) for size in shape[1:])
    slabs = []
    for part, chunk in enumerate(dim0_chunks(shape[0], partitions)):
        box = (chunk, *rest)
        total = math.prod(hi - lo for lo, hi in box)
        jitter = total // (5 * ranks)
        cuts = [
            total * index // ranks + rng.randint(-jitter, jitter)
            for index in range(1, ranks)
        ]
        if empty_last and part == partitions - 1:
            cuts[-1] = total
        edges = [0, *cuts, total]
        slabs.extend(Slab(box, (edges[rank], edges[rank + 1])) for rank in range(ranks))
    return slabs


def covers_exactly(slabs: Sequence[Slab], shape: Sequence[int]) -> bool:
    """Give True if the slabs hold each element of a param one time. O(numel)."""
    shape = tuple(shape)
    count = torch.zeros(shape, dtype=torch.int32)
    for slab in slabs:
        for region in slab.regions():
            inside = len(region) == len(shape) and all(
                0 <= lo <= hi <= size
                for (lo, hi), size in zip(region, shape, strict=True)
            )
            if not inside:
                return False
            count[tuple(slice(lo, hi) for lo, hi in region)] += 1
    return bool((count == 1).all())


# ── the pieces and the routing of a wave ────────────────────────────────────


class Piece(NamedTuple):
    """The part of one item that one rank holds.

    Attributes:
        item_id: The item
        param: The param of the item
        owner: The rank that holds the part
        ranges: The half-open range of each dim of the item
        view: The part in the local tensor of the owner
    """

    item_id: int
    param: int
    owner: int
    ranges: Box
    view: View

    @property
    def numel(self) -> int:
        """Give the element count of the piece. O(dims)."""
        return self.view.numel


def item_pieces(item: Item, slabs: Sequence[Slab]) -> list[Piece]:
    """Give the parts of an item that the ranks hold: by rank, then in row-major order.

    O(ranks · dims²).
    """
    pieces = []
    for owner, slab in enumerate(slabs):
        for region in slab.regions():
            common = _intersect(item.box, region)
            if common is None:
                continue
            ranges = tuple(
                (lo - origin, hi - origin)
                for (lo, hi), (origin, _) in zip(common, item.box, strict=True)
            )
            pieces.append(
                Piece(item.item_id, item.param, owner, ranges, slab.view(common))
            )
    return pieces


@dataclass
class WaveTable:
    """The routing of one wave for one rank, when no element has two owners.

    Then the reverse all-to-all is the transpose of the forward all-to-all. The update
    of each received piece goes back at the offset where the piece came in. The update
    of each sent piece comes back at its send offset.

    Attributes:
        items: The items of the wave that the rank holds as resident, by item id
        send: (piece, offset) of each piece that the rank sends, by destination rank
        send_splits: The elements that the rank sends to each rank
        recv: (piece, offset) of each piece that the rank receives, by source rank
        recv_splits: The elements that the rank receives from each rank
        local: (piece, offset in the local update buffer) of each piece of an item of
            the rank that the rank holds
    """

    items: list[Item]
    send: list[tuple[Piece, int]]
    send_splits: list[int]
    recv: list[tuple[Piece, int]]
    recv_splits: list[int]
    local: list[tuple[Piece, int]]

    @property
    def send_total(self) -> int:
        """Give the element count of the send buffer."""
        return sum(self.send_splits)

    @property
    def recv_total(self) -> int:
        """Give the element count of the receive buffer."""
        return sum(self.recv_splits)

    @property
    def local_total(self) -> int:
        """Give the element count of the local update buffer."""
        return sum(piece.numel for piece, _ in self.local)


def _lay_out(
    links: Iterable[tuple[int, Sequence[Piece]]], world: int
) -> tuple[list[tuple[Piece, int]], list[int]]:
    """Give each piece of the links an offset in one buffer, and the size of each link.

    ``links`` holds (peer rank, pieces). The pieces go one after the other.
    """
    placed: list[tuple[Piece, int]] = []
    splits = [0] * world
    offset = 0
    for peer, pieces in links:
        for piece in pieces:
            placed.append((piece, offset))
            offset += piece.numel
            splits[peer] += piece.numel
    return placed, splits


def wave_table(
    items: Iterable[Item],
    slabs: Mapping[int, Sequence[Slab]],
    residents: Mapping[int, int],
    rank: int,
    world: int,
) -> WaveTable:
    """Give the routing table of one wave for one rank.

    The pieces of one link (owner, resident) go in the order of the item ids, then of
    :func:`item_pieces`. Each rank makes the same order, thus the send offsets of a
    rank agree with the receive offsets of the other ranks. O(pieces).

    Args:
        items: The items of the wave
        slabs: The slab of each rank, for each param
        residents: The resident rank of each item id
        rank: The rank of the table
        world: The number of ranks
    """
    ordered = sorted(items, key=lambda item: item.item_id)
    links: dict[tuple[int, int], list[Piece]] = {}
    for item in ordered:
        resident = residents[item.item_id]
        for piece in item_pieces(item, slabs[item.param]):
            links.setdefault((piece.owner, resident), []).append(piece)
    peers = [peer for peer in range(world) if peer != rank]
    send, send_splits = _lay_out(
        ((peer, links.get((rank, peer), [])) for peer in peers), world
    )
    recv, recv_splits = _lay_out(
        ((peer, links.get((peer, rank), [])) for peer in peers), world
    )
    local, _ = _lay_out([(rank, links.get((rank, rank), []))], world)
    mine = [item for item in ordered if residents[item.item_id] == rank]
    return WaveTable(mine, send, send_splits, recv, recv_splits, local)
