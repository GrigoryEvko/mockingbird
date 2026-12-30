"""SM partitions: the SM count that the driver gives, and the SMs that the kernels use.

The probe kernel writes the SM id of each of its CTAs (``triton.language.extra.cuda
.smid``). A grid of many CTAs on a partition stream must use the SMs of the partition
only, and a grid on a plain stream uses all the SMs.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

triton = pytest.importorskip("triton", minversion="3.8")

import triton.language as tl  # noqa: E402
from triton.language.extra import cuda as tl_cuda  # noqa: E402

from mockingbird import sm_partition as partition_module  # noqa: E402
from mockingbird.sm_partition import (  # noqa: E402
    DEFAULT_SM_BUDGET,
    SmPartition,
    on_green_context,
    partition_scope,
    sm_partition,
)

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="green contexts need sm_90 or a subsequent architecture",
)


@triton.jit
def _smid_kernel(out_ptr, spin):
    """Write the SM id of each CTA. The spin keeps the CTAs on their SMs."""
    pid = tl.program_id(0)
    total = pid.to(tl.float32)
    for _ in range(spin):
        total = total * 1.0000001 + 1.0
    tl.store(out_ptr + pid, tl_cuda.smid() + (total * 0.0).to(tl.int32))


def used_sms(stream: torch.cuda.Stream, ctas: int = 8192) -> int:
    """Give the number of distinct SMs that one probe launch on ``stream`` uses."""
    out = torch.full((ctas,), -1, dtype=torch.int32, device=stream.device)
    torch.cuda.synchronize(stream.device)
    with torch.cuda.stream(stream):
        _smid_kernel[(ctas,)](out, 2000)
    torch.cuda.synchronize(stream.device)
    assert int(out.min()) >= 0
    return int(out.unique().numel())


@pytest.fixture
def fresh_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test its own cache of partitions."""
    monkeypatch.setattr(partition_module, "_PARTITIONS", {})
    monkeypatch.setattr(partition_module, "_STREAM_SMS", {})


def test_a_bad_request_gives_a_value_error() -> None:
    """A count that is not a positive int, or a CPU device, gives a ValueError."""
    for count in (0, -3, True, 2.0, "116"):
        with pytest.raises(ValueError, match="num_sms must be a positive int"):
            sm_partition(count)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CUDA device"):
        sm_partition(116, "cpu")


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("count", [116, 100])
def test_the_exact_split_gives_the_requested_sms(fresh_cache: None, count: int) -> None:
    """The driver split gives the count, and the kernels use only those SMs."""
    partition = sm_partition(count)
    device_sms = torch.cuda.get_device_properties(0).multi_processor_count
    assert isinstance(partition, SmPartition)
    assert partition.method == "exact"
    assert partition.sm_count == count
    assert partition.device_sms == device_sms
    assert partition.free_sms == device_sms - count
    assert sm_partition(count, 0) is partition
    assert used_sms(partition.stream) == count
    assert used_sms(torch.cuda.Stream()) == device_sms


@pytest.mark.gpu
@_GPU
def test_the_torch_fallback_reads_back_its_rounded_count(
    fresh_cache: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no driver split, torch rounds the count up, and the partition says so."""

    def no_split(num_sms: int, device: torch.device) -> tuple:
        """Fail as a machine with no cuda.bindings package."""
        raise ImportError("no cuda.bindings")

    monkeypatch.setattr(partition_module, "_exact_partition", no_split)
    partition = sm_partition(106)
    assert partition.method == "torch"
    assert partition.sm_count >= 106
    assert used_sms(partition.stream) == partition.sm_count


@pytest.mark.gpu
@_GPU
def test_a_request_of_all_the_sms_gives_a_plain_stream(fresh_cache: None) -> None:
    """A count of the device SMs or more gives a plain stream on all the SMs."""
    device_sms = torch.cuda.get_device_properties(0).multi_processor_count
    partition = sm_partition(device_sms + 4)
    assert partition.method == "full"
    assert partition.sm_count == device_sms
    assert partition.free_sms == 0
    assert used_sms(partition.stream) == device_sms


@pytest.mark.gpu
@_GPU
def test_the_driver_tells_the_green_context_of_a_stream(
    fresh_cache: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The streams of the primary context give False, and the stream of each partition
    method gives True. With no ``cuda.bindings``, each stream gives True."""
    device_sms = torch.cuda.get_device_properties(0).multi_processor_count
    assert not on_green_context(torch.cuda.default_stream())
    assert not on_green_context(torch.cuda.Stream())
    assert not on_green_context(sm_partition(device_sms).stream)
    assert on_green_context(sm_partition(100).stream)
    # Keep the context: the stream of a destroyed green context is not valid.
    green, torch_stream, _ = partition_module._torch_partition(
        64, torch.device("cuda", 0)
    )
    assert on_green_context(torch_stream)
    del green
    monkeypatch.setitem(sys.modules, "cuda.bindings", None)
    assert on_green_context(torch.cuda.default_stream())


# ── partition_scope ─────────────────────────────────────────────────────────


@triton.jit
def _add_one_kernel(in_ptr, out_ptr, count):
    """Write in + 1 into out, for the first 16 values, on one CTA."""
    offsets = tl.arange(0, 16)
    values = tl.load(in_ptr + offsets, mask=offsets < count, other=0.0)
    tl.store(out_ptr + offsets, values + 1.0, mask=offsets < count)


def _current_handle() -> int:
    """Give the handle of the current stream."""
    return torch.cuda.current_stream().cuda_stream


def test_the_import_needs_no_optional_package() -> None:
    """The module imports with no ``cuda.bindings`` and no ``triton``."""
    code = (
        "import sys\n"
        "for name in ('cuda', 'cuda.bindings', 'triton'):\n"
        "    sys.modules[name] = None\n"
        "import mockingbird.sm_partition as module\n"
        "assert module.DEFAULT_SM_BUDGET == 116\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_a_bad_scope_gives_a_value_error() -> None:
    """A budget that is not a positive int, or a CPU device, gives a ValueError."""
    for budget in (0, -3, True, 2.0, "116"):
        with pytest.raises(ValueError, match="sm_budget must be a positive int"):
            with partition_scope(budget, partition=False):  # type: ignore[arg-type]
                pass
    with pytest.raises(ValueError, match="CUDA device"):
        with partition_scope(116, "cpu"):
            pass


@pytest.mark.gpu
@_GPU
def test_the_preset_scope_uses_a_partition_and_orders_the_streams() -> None:
    """The preset goes to 116 SMs, and the two streams stay in order with no sync."""
    caller = _current_handle()
    source = torch.zeros(16, device="cuda")
    target = torch.zeros(16, device="cuda")
    # A slow write on the caller stream: a kernel with no wait reads zeros.
    torch.cuda._sleep(10_000_000)
    source.fill_(41.0)
    with partition_scope() as sm_count:
        assert sm_count == DEFAULT_SM_BUDGET
        assert _current_handle() != caller
        _add_one_kernel[(1,)](source, target, 16)
    assert _current_handle() == caller
    # The read on the caller stream gets the value of the partition stream.
    assert target.sum().item() == 16 * 42.0


@pytest.mark.gpu
@_GPU
def test_the_kernels_of_a_scope_use_the_sms_of_the_partition() -> None:
    """A grid of many CTAs in the scope stays on the SMs of the count."""
    out = torch.full((8192,), -1, dtype=torch.int32, device="cuda")
    with partition_scope(100) as sm_count:
        _smid_kernel[(8192,)](out, 2000)
    assert int(out.min()) >= 0
    assert int(out.unique().numel()) == sm_count == 100


@pytest.mark.gpu
@_GPU
def test_the_scope_restores_the_stream_and_orders_it_after_an_exception() -> None:
    """An exception in the block leaves the caller stream current, and in order."""
    caller = _current_handle()
    target = torch.zeros(16, device="cuda")
    with pytest.raises(KeyError, match="stop"):
        with partition_scope(116):
            torch.cuda._sleep(10_000_000)
            target.fill_(7.0)
            raise KeyError("stop")
    assert _current_handle() == caller
    assert target.sum().item() == 16 * 7.0


@pytest.mark.gpu
@_GPU
def test_the_scope_with_no_partition_stays_on_the_stream_of_the_caller() -> None:
    """``partition=False`` gives no switch, and a count of at most the device SMs."""
    device_sms = torch.cuda.get_device_properties(0).multi_processor_count
    caller = _current_handle()
    with partition_scope(100, partition=False) as sm_count:
        assert sm_count == 100
        assert _current_handle() == caller
    with partition_scope(device_sms + 8, partition=False) as sm_count:
        assert sm_count == device_sms
    with partition_scope(partition=False) as sm_count:
        assert sm_count == DEFAULT_SM_BUDGET


@pytest.mark.gpu
@_GPU
def test_a_budget_of_all_the_sms_gives_no_switch() -> None:
    """A budget of the device SMs or more stays on the stream of the caller."""
    device_sms = torch.cuda.get_device_properties(0).multi_processor_count
    caller = _current_handle()
    for budget in (device_sms, device_sms + 8):
        with partition_scope(budget) as sm_count:
            assert sm_count == device_sms
            assert _current_handle() == caller


@pytest.mark.gpu
@_GPU
def test_a_scope_on_a_partition_stream_gives_no_switch() -> None:
    """On a partition stream, the scope keeps that stream and gives its count."""
    part = sm_partition(100)
    with torch.cuda.stream(part.stream):
        handle = _current_handle()
        assert handle == part.stream.cuda_stream
        for budget in (None, 100, 50, 500):
            with partition_scope(budget) as sm_count:
                assert sm_count == 100
                assert _current_handle() == handle


@pytest.mark.gpu
@_GPU
def test_a_capture_and_a_replay_on_a_partition_stream() -> None:
    """A capture on a partition stream records the kernels, and a replay stays on it."""
    part = sm_partition(100)
    source = torch.full((16,), 41.0, device="cuda")
    target = torch.zeros(16, device="cuda")
    out = torch.full((8192,), -1, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=part.stream):
        handle = _current_handle()
        with partition_scope(100) as sm_count:
            assert sm_count == 100
            assert _current_handle() == handle
            _add_one_kernel[(1,)](source, target, 16)
            _smid_kernel[(8192,)](out, 2000)
    torch.cuda.synchronize()
    target.zero_()
    out.fill_(-1)
    with torch.cuda.stream(part.stream):
        graph.replay()
    torch.cuda.synchronize()
    assert target.sum().item() == 16 * 42.0
    assert int(out.min()) >= 0
    assert int(out.unique().numel()) <= 100


@pytest.mark.gpu
@_GPU
def test_a_capture_on_a_plain_stream_gives_no_switch_and_no_error() -> None:
    """A capture on a plain stream stays on its stream, with the count of the budget."""
    source = torch.full((16,), 41.0, device="cuda")
    target = torch.zeros(16, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        handle = _current_handle()
        with partition_scope(100) as sm_count:
            assert sm_count == 100
            assert _current_handle() == handle
            _add_one_kernel[(1,)](source, target, 16)
    target.zero_()
    graph.replay()
    assert target.sum().item() == 16 * 42.0


@pytest.mark.gpu
@_GPU
def test_a_scope_with_no_method_gives_an_error_with_the_fix(
    fresh_cache: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the two methods fail, the scope raises, and it does not use a plain stream."""

    def fail(num_sms: int, device: torch.device) -> tuple:
        raise RuntimeError(f"no split for {num_sms}")

    monkeypatch.setattr(partition_module, "_exact_partition", fail)
    monkeypatch.setattr(partition_module, "_torch_partition", fail)
    caller = _current_handle()
    with pytest.raises(RuntimeError, match="partition=False"):
        with partition_scope(116):
            pytest.fail("the block must not run with no partition")
    assert _current_handle() == caller
