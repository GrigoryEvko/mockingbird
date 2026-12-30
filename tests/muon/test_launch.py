"""The launch helpers of the Muon kernels: the SM budget, the grid and the queue."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

import mockingbird.kernels as muon  # noqa: E402
from mockingbird.kernels import (  # noqa: E402
    _launch,
    newton_schulz,
    newton_schulz_fp16,
)
from mockingbird.kernels._launch import (  # noqa: E402
    ARENA_ALIGN,
    DEFAULT_SM_BUDGET,
    block_queue,
    carve,
    device_sms,
    full_budget,
    kernel_occupancy,
    queue_claim,
    queue_done,
    resolve_sm_budget,
    stream_grid,
    upload,
)


@triton.jit
def _claim_kernel(
    queue_ptr,  # (2,) int32 counters of the block queue, zero before the launch
    hits_ptr,  # (num_tiles,) int32: each program adds 1 for each tile that it does
    num_tiles,
    num_programs,
    CHUNK: tl.constexpr,
):
    """Claim chunks of tiles from the block queue, and count each tile one time."""
    first = tl.program_id(0) * CHUNK
    while first < num_tiles:
        tiles = first + tl.arange(0, CHUNK)
        tl.atomic_add(hits_ptr + tiles, 1, mask=tiles < num_tiles)
        first = queue_claim(queue_ptr, num_programs, CHUNK)
    queue_done(queue_ptr, num_programs)


# ── CPU ─────────────────────────────────────────────────────────────────────


def test_stream_grid_obeys_the_tiles_and_the_budget() -> None:
    """Do a test of the three limits of ``stream_grid``."""
    assert stream_grid(tiles=10, sm_budget=4, occupancy=8) == 10
    assert stream_grid(tiles=1000, sm_budget=4, occupancy=8) == 32
    assert stream_grid(tiles=0, sm_budget=4, occupancy=8) == 1


def test_a_budget_less_than_one_gives_a_value_error() -> None:
    """Do a test of the budget check of ``stream_grid`` and ``resolve_sm_budget``."""
    with pytest.raises(ValueError, match="sm_budget must be at least 1"):
        stream_grid(tiles=10, sm_budget=0, occupancy=1)
    with pytest.raises(ValueError, match="sm_budget must be at least 1"):
        resolve_sm_budget(0)


def test_carve_aligns_each_buffer() -> None:
    """Do a test of the offsets and the total of ``carve``."""
    offsets, total = carve([1, ARENA_ALIGN, ARENA_ALIGN + 1, 0, 5])
    assert offsets == [ARENA_ALIGN * block for block in (0, 1, 2, 4, 4)]
    assert total == 5 * ARENA_ALIGN
    assert carve([]) == ([], ARENA_ALIGN)


# ── GPU ─────────────────────────────────────────────────────────────────────


@pytest.mark.gpu
def test_none_gives_the_preset_budget(device: torch.device) -> None:
    """Do a test of the budget None and of ``full_budget``."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    assert device_sms(device) == sms
    assert resolve_sm_budget(None) == DEFAULT_SM_BUDGET == 116
    assert resolve_sm_budget(7) == 7
    assert full_budget(sms, device)
    assert not full_budget(sms - 1, device)


@pytest.mark.gpu
def test_upload_does_not_sync_the_host(device: torch.device) -> None:
    """Do a test of ``upload`` to a CUDA device under the sync debug mode."""
    table = torch.arange(1000, dtype=torch.int64)
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        copy = upload(table, device)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert torch.equal(copy.cpu(), table)


@pytest.mark.gpu
def test_upload_of_a_cuda_tensor_gives_a_value_error(device: torch.device) -> None:
    """Do a test of the input check of ``upload``."""
    with pytest.raises(ValueError, match="CPU table"):
        upload(torch.zeros(4, device=device), device)


@pytest.mark.gpu
def test_kernel_occupancy_is_positive_and_in_the_cache(device: torch.device) -> None:
    """Do a test of ``kernel_occupancy``: at least 1, and one cache entry."""
    queue = block_queue(device)
    hits = torch.zeros(64, dtype=torch.int32, device=device)
    args = (queue, hits, 64, 1)
    kwargs = {"CHUNK": 8}
    first = kernel_occupancy(_claim_kernel, args, kwargs)
    entries = len(_launch._OCCUPANCY)
    second = kernel_occupancy(_claim_kernel, args, kwargs)
    assert first >= 1
    assert second == first
    assert len(_launch._OCCUPANCY) == entries


@pytest.mark.gpu
@pytest.mark.parametrize(("num_tiles", "num_programs"), [(1000, 4), (5, 3), (64, 8)])
def test_block_queue_gives_each_tile_one_time(
    device: torch.device, num_tiles: int, num_programs: int
) -> None:
    """Do a test of the queue: each tile one time, and the counters zero again."""
    queue = block_queue(device)
    hits = torch.zeros(num_tiles, dtype=torch.int32, device=device)
    for launch in range(1, 3):
        _claim_kernel[(num_programs,)](queue, hits, num_tiles, num_programs, CHUNK=8)
        assert torch.equal(hits.cpu(), torch.full((num_tiles,), launch))
        assert torch.equal(queue.cpu(), torch.zeros(2, dtype=torch.int32))


@pytest.mark.gpu
def test_block_queue_starts_at_zero_in_each_graph_replay(device: torch.device) -> None:
    """Do a test of the queue in a CUDA graph: each replay gives each tile one time."""
    num_tiles, num_programs = 777, 5
    queue = block_queue(device)
    hits = torch.zeros(num_tiles, dtype=torch.int32, device=device)
    _claim_kernel[(num_programs,)](queue, hits, num_tiles, num_programs, CHUNK=8)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _claim_kernel[(num_programs,)](queue, hits, num_tiles, num_programs, CHUNK=8)
    hits.zero_()
    for replay in range(1, 4):
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(hits.cpu(), torch.full((num_tiles,), replay))
        assert torch.equal(queue.cpu(), torch.zeros(2, dtype=torch.int32))


def test_the_package_freeze_applies_to_the_two_ns_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``mockingbird.kernels.freeze_plans`` gives its value to each NS module."""
    calls: list[tuple[str, bool]] = []
    for name, module in (("bf16", newton_schulz), ("fp16", newton_schulz_fp16)):
        monkeypatch.setattr(
            module,
            "freeze_plans",
            lambda frozen, name=name: calls.append((name, frozen)),
            raising=False,
        )
    muon.freeze_plans(False)
    assert calls == [("bf16", False), ("fp16", False)]
