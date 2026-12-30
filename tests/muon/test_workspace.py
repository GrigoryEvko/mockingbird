"""The caller workspace of the two Newton-Schulz plans, and the device bytes of plans.

``GroupedNewtonSchulz`` and ``GroupedNewtonSchulzFp16`` with ``workspace="caller"`` get
their arenas from each call (``NSWorkspace``). Each GPU test compares the integer view
of each output with the output of the same plan with ``workspace="plan"``, for each
gemm mode and each fp16 scaling. The tests also cover a workspace at a new address,
one shared workspace of the maximum size for two plans, a CUDA graph, the release of
a workspace, and each ValueError rule. The last tests compare ``device_bytes`` of the
five plans with the deltas of ``torch.cuda.memory_allocated``.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Sequence

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

from mockingbird.kernels import newton_schulz as ns  # noqa: E402
from mockingbird.kernels import newton_schulz_fp16 as ns16  # noqa: E402
from mockingbird.kernels.apply import ApplyPiece, ApplyPlan  # noqa: E402
from mockingbird.kernels.newton_schulz import NSGroupSpec, NSWorkspace  # noqa: E402
from tests.common.muon_checks import assert_same_layout_bits  # noqa: E402
from tests.muon import test_apply, test_momentum, test_resident  # noqa: E402
from tests.muon.test_newton_schulz import momentum_like  # noqa: E402
from tests.muon.test_newton_schulz_fp16 import _ws_available  # noqa: E402

# The groups of the plans. With gemm="triton": the TMA class (1408 x 2048) and the
# PTR class. With gemm="ws": the WS class for the three groups with m a multiple of
# 64. gemm="auto" puts them into the WS class, because the 1408 x 2048 group has a
# GEMM work of 2^33 or more. The 128 x 512 group is 2-D.
SPECS = [
    NSGroupSpec(1408, 2048, 3),
    NSGroupSpec(2048, 192, 2),
    NSGroupSpec(200, 520, 2),
    NSGroupSpec(128, 512, 1, two_d=True),
]
# The groups of a second, smaller plan, for a workspace that two plans share.
OTHER_SPECS = [NSGroupSpec(192, 2048, 4), NSGroupSpec(512, 512, 2)]
# (precision, plan options) of each variant: each gemm mode, and for the fp16 plan
# each scaling.
VARIANTS = [("bf16", {"gemm": gemm}) for gemm in ns.GEMM_CHOICES] + [
    ("fp16", {"gemm": gemm, "scaling": scaling})
    for scaling in ns16.SCALINGS
    for gemm in ns.GEMM_CHOICES
]
# The caching allocator of torch rounds each allocation up to this number of bytes.
ALLOCATOR_BLOCK = 512
# A tensor of this size or more can get a cached block that is larger by less than
# this size: the caching allocator does not divide such a block.
LARGE_BLOCK = 2**20


def _variant_id(variant: tuple[str, dict]) -> str:
    """Give the test id of a variant: the precision and the option values."""
    precision, options = variant
    return "-".join([precision, *options.values()])


def _variant_marks(variant: tuple[str, dict]) -> object:
    """Give the variant as a pytest param: the WS mode skips with no WS kernels."""
    marks = []
    if variant[1]["gemm"] == "ws":
        marks.append(
            pytest.mark.skipif(
                not _ws_available(), reason="gemm='ws' needs sm_90 with Gluon"
            )
        )
    return pytest.param(variant, id=_variant_id(variant), marks=marks)


VARIANT_PARAMS = [_variant_marks(variant) for variant in VARIANTS]


def build(
    precision: str,
    workspace: str,
    specs: Sequence[NSGroupSpec] = SPECS,
    **options: object,
) -> ns.GroupedNewtonSchulz | ns16.GroupedNewtonSchulzFp16:
    """Give the bf16 or the fp16 plan of ``specs`` with a workspace mode."""
    plan_class = (
        ns.GroupedNewtonSchulz if precision == "bf16" else ns16.GroupedNewtonSchulzFp16
    )
    return plan_class(list(specs), workspace=workspace, **options)


def make_inputs(specs: Sequence[NSGroupSpec], seed: int) -> list[torch.Tensor]:
    """Give one fp32 input of each spec: a stack, or a matrix for a 2-D spec."""
    inputs = []
    for index, spec in enumerate(specs):
        stack = momentum_like(spec.batch, spec.rows, spec.cols, seed=seed + index)
        inputs.append(stack[0] if spec.two_d else stack)
    return inputs


def assert_outputs(
    actual: Sequence[torch.Tensor], expected: Sequence[torch.Tensor]
) -> None:
    """Assert the shapes, the strides and the bits of each output."""
    assert len(actual) == len(expected)
    for out, wanted in zip(actual, expected, strict=True):
        assert_same_layout_bits(out, wanted)


def plan_outputs(
    precision: str,
    inputs: Sequence[torch.Tensor],
    specs: Sequence[NSGroupSpec],
    **options: object,
) -> list[torch.Tensor]:
    """Give copies of the outputs of a plan with workspace="plan"."""
    plan = build(precision, "plan", specs, **options)
    return [out.clone() for out in plan(inputs)]


def shared_workspace(plans: Sequence[object]) -> NSWorkspace:
    """Give one workspace with the maximum elements of each field over the plans."""
    first = plans[0]
    dtypes = {
        "arena": first.new_workspace().arena.dtype,
        "out_arena": first.out_dtype,
        "arena8": torch.float8_e4m3fn,
    }
    buffers = {
        name: torch.empty(
            max(plan.workspace_numels[name] for plan in plans),
            dtype=dtypes[name],
            device=first.device,
        )
        for name in first.workspace_numels
    }
    return NSWorkspace(**buffers)


def memory_counts() -> tuple[int, int]:
    """Give the allocated and the requested bytes of the caching allocator.

    A garbage collection comes first. Else a collection during a plan build can free
    the CUDA tensors of a reference cycle of an earlier test, and a delta of two
    counts gets those bytes too.
    """
    gc.collect()
    requested = torch.cuda.memory_stats()["requested_bytes.all.current"]
    return torch.cuda.memory_allocated(), requested


def allocator_bytes(tensors: Sequence[torch.Tensor]) -> int:
    """Give the bytes that the caching allocator holds for tensors of their own."""
    return sum(
        -(-tensor.nbytes // ALLOCATOR_BLOCK) * ALLOCATOR_BLOCK for tensor in tensors
    )


# ── CPU: the workspace mode ─────────────────────────────────────────────────


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@pytest.mark.parametrize("workspace", ["plans", "", None, 0])
def test_a_bad_workspace_mode_gives_a_value_error(
    precision: str, workspace: object
) -> None:
    """Do a test of the workspace mode check: it comes before the device check."""
    with pytest.raises(ValueError, match="workspace must be one of"):
        build(precision, workspace, device="cpu")


def test_the_workspace_has_the_fields_of_the_api() -> None:
    """Do a test of the NSWorkspace fields: a bf16 workspace has no fp8 arena."""
    assert NSWorkspace._fields == ("arena", "out_arena", "arena8")
    assert NSWorkspace(1, 2).arena8 is None
    assert ns.WORKSPACE_CHOICES == ("plan", "caller")


# ── GPU: the bits of a caller workspace ─────────────────────────────────────


@pytest.mark.gpu
@pytest.mark.parametrize("variant", VARIANT_PARAMS)
def test_a_caller_workspace_gives_the_bits_of_the_plan_workspace(
    variant: tuple[str, dict],
) -> None:
    """Do a test of each gemm mode and scaling: the same bits, in the workspace."""
    precision, options = variant
    inputs = make_inputs(SPECS, seed=10)
    expected = plan_outputs(precision, inputs, SPECS, **options)
    plan = build(precision, "caller", **options)
    if options["gemm"] in ("ws", "auto") and _ws_available():
        assert "ws" in plan.classes.values()
    assert plan.arena is None and plan.out_arena is None
    workspace = plan.new_workspace()
    outputs = plan(inputs, workspace=workspace)
    assert_outputs(outputs, expected)
    storage = workspace.out_arena.untyped_storage().data_ptr()
    assert all(out.untyped_storage().data_ptr() == storage for out in outputs)
    assert plan.workspace_bytes == sum(
        buffer.nbytes for buffer in workspace if buffer is not None
    )


@pytest.mark.gpu
@pytest.mark.parametrize("variant", VARIANT_PARAMS)
def test_a_workspace_at_a_new_address_gives_the_same_bits(
    variant: tuple[str, dict],
) -> None:
    """Do a test of two workspaces in turn: new descriptors, no new compile."""
    precision, options = variant
    inputs = make_inputs(SPECS, seed=20)
    expected = plan_outputs(precision, inputs, SPECS, **options)
    plan = build(precision, "caller", **options)
    first, second = plan.new_workspace(), plan.new_workspace()
    assert_outputs(plan(inputs, workspace=first), expected)
    first_key = plan._descriptor_key
    variants = len(plan._plan._launches)
    ws_variants = len(plan._plan.ws._compiled) if plan._plan.ws is not None else 0
    assert_outputs(plan(inputs, workspace=second), expected)
    assert plan._descriptor_key != first_key
    assert_outputs(plan(inputs, workspace=first), expected)
    assert plan._descriptor_key == first_key
    # A call at the same addresses keeps the descriptor objects of the last call.
    descriptors = plan._descriptors
    assert_outputs(plan(inputs, workspace=first), expected)
    assert plan._descriptors is descriptors
    assert len(plan._plan._launches) == variants
    if plan._plan.ws is not None:
        assert len(plan._plan.ws._compiled) == ws_variants


@pytest.mark.gpu
@pytest.mark.parametrize("variant", VARIANT_PARAMS)
def test_one_shared_workspace_serves_two_plans(variant: tuple[str, dict]) -> None:
    """Do a test of one workspace of the maximum size for plans A and B: A, B, A."""
    precision, options = variant
    inputs_a = make_inputs(SPECS, seed=30)
    inputs_b = make_inputs(OTHER_SPECS, seed=40)
    expected_a = plan_outputs(precision, inputs_a, SPECS, **options)
    expected_b = plan_outputs(precision, inputs_b, OTHER_SPECS, **options)
    plan_a = build(precision, "caller", SPECS, **options)
    plan_b = build(precision, "caller", OTHER_SPECS, **options)
    workspace = shared_workspace([plan_a, plan_b])
    numels = plan_a.workspace_numels, plan_b.workspace_numels
    assert any(numels[0][name] != numels[1][name] for name in numels[0])
    assert_outputs(
        [out.clone() for out in plan_a(inputs_a, workspace=workspace)], expected_a
    )
    key_a = plan_a._descriptor_key
    assert_outputs(
        [out.clone() for out in plan_b(inputs_b, workspace=workspace)], expected_b
    )
    assert_outputs(plan_a(inputs_a, workspace=workspace), expected_a)
    assert plan_a._descriptor_key == key_a


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_warmup_of_a_caller_plan_uses_a_temporary_workspace(precision: str) -> None:
    """Do a test of warmup() with workspace="caller": then a call with a new one."""
    plan = build(precision, "caller")
    plan.warmup()
    inputs = make_inputs(SPECS, seed=50)
    expected = plan_outputs(precision, inputs, SPECS)
    assert_outputs(plan(inputs, workspace=plan.new_workspace()), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_the_plan_keeps_no_reference_to_a_caller_workspace(precision: str) -> None:
    """Do a test of the release: the memory of a workspace goes back after its use."""
    plan = build(precision, "caller")
    inputs = make_inputs(SPECS, seed=60)
    plan(inputs, workspace=plan.new_workspace())
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    workspace = plan.new_workspace()
    outputs = plan(inputs, workspace=workspace)
    del workspace
    assert torch.cuda.memory_allocated() > before, "the outputs keep the workspace"
    del outputs
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == before


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_a_cuda_graph_of_a_caller_workspace_reads_new_inputs(precision: str) -> None:
    """Do a test of a captured call with a caller workspace, and of two replays."""
    plan = build(precision, "caller")
    workspace = plan.new_workspace()
    inputs = make_inputs(SPECS, seed=70)
    plan(inputs, workspace=workspace)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = plan(inputs, workspace=workspace)
    for seed in (71, 72):
        for tensor, new in zip(inputs, make_inputs(SPECS, seed=seed), strict=True):
            tensor.copy_(new)
        graph.replay()
        assert_outputs(outputs, plan_outputs(precision, inputs, SPECS))


@pytest.mark.gpu
def test_a_cublas_group_with_a_caller_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do a test of a group that keeps cuBLAS for a·X + B X, in the caller arenas."""
    from mockingbird.kernels import _ns_probe as probe

    real_probe = probe.probe_mode

    def keep_cublas(rows: int, cols: int, *args: object) -> int:
        """Keep cuBLAS for the 192 x 2048 group only."""
        if (rows, cols) == (192, 2048):
            return probe.EPI_CUBLAS
        return real_probe(rows, cols, *args)

    monkeypatch.setattr(probe, "probe_mode", keep_cublas)
    inputs = make_inputs(SPECS, seed=80)
    expected = plan_outputs("bf16", inputs, SPECS)
    plan = build("bf16", "caller")
    assert plan.modes[1] == "cublas"
    assert_outputs(plan(inputs, workspace=plan.new_workspace()), expected)


# ── GPU: the ValueError rules ───────────────────────────────────────────────


def _overlap(workspace: NSWorkspace) -> NSWorkspace:
    """Give a bf16 workspace whose output arena starts inside its arena."""
    numel = workspace.arena.numel() + workspace.out_arena.numel()
    flat = torch.empty(numel, dtype=torch.bfloat16, device=workspace.arena.device)
    return NSWorkspace(arena=flat, out_arena=flat[128:])


def _change(**fields: Callable[[torch.Tensor], object]) -> Callable:
    """Give a function that gives a workspace with new values of some fields."""

    def changed(workspace: NSWorkspace) -> NSWorkspace:
        """Give the workspace with the changed fields."""
        values = {
            name: change(getattr(workspace, name)) for name, change in fields.items()
        }
        return workspace._replace(**values)

    return changed


# Each value: (precision, a function of a correct workspace, the message pattern).
BAD_WORKSPACES: dict[str, tuple[str, Callable[[NSWorkspace], object], str]] = {
    "a tuple": ("bf16", tuple, "workspace='caller'"),
    "no arena": ("bf16", _change(arena=lambda arena: None), "arena must be a tensor"),
    "arena on the cpu": (
        "bf16",
        _change(arena=lambda arena: arena.cpu()),
        "arena must be torch.bfloat16 on cuda",
    ),
    "arena dtype": (
        "bf16",
        _change(arena=lambda arena: arena.half()),
        "arena must be torch.bfloat16 on cuda",
    ),
    "out dtype": (
        "bf16",
        _change(out_arena=lambda out: out.float()),
        "out_arena must be torch.bfloat16 on cuda",
    ),
    "2-D arena": (
        "bf16",
        _change(arena=lambda arena: arena.view(-1, 64)),
        "contiguous 1-D",
    ),
    "strided arena": (
        "bf16",
        _change(arena=lambda arena: arena.repeat(2)[::2]),
        "contiguous 1-D",
    ),
    "small arena": (
        "bf16",
        _change(arena=lambda arena: arena[:-1]),
        "arena must have .* elements or more",
    ),
    "small out": (
        "bf16",
        _change(out_arena=lambda out: out[:-1]),
        "out_arena must have .* elements or more",
    ),
    "unaligned arena": (
        "bf16",
        _change(arena=lambda arena: torch.cat([arena, arena[:8]])[1:]),
        "16-byte boundary",
    ),
    "overlap": ("bf16", _overlap, "overlap"),
    "fp8 arena of a bf16 plan": (
        "bf16",
        _change(arena8=lambda arena8: torch.empty(128, dtype=torch.float8_e4m3fn)),
        "no fp8 arena",
    ),
    "no fp8 arena": (
        "fp16",
        _change(arena8=lambda arena8: None),
        "arena8 must be a tensor",
    ),
    "fp8 dtype": (
        "fp16",
        _change(arena8=lambda arena8: arena8.view(torch.uint8)),
        "arena8 must be torch.float8_e4m3fn on cuda",
    ),
    "fp16 arena dtype": (
        "fp16",
        _change(arena=lambda arena: arena.bfloat16()),
        "arena must be torch.float16 on cuda",
    ),
    "small fp8 arena": (
        "fp16",
        _change(arena8=lambda arena8: arena8[:-1]),
        "arena8 must have .* elements or more",
    ),
    "unaligned out": (
        "fp16",
        _change(out_arena=lambda out: torch.cat([out, out[:4]])[1:]),
        "16-byte boundary",
    ),
}


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(BAD_WORKSPACES))
def test_a_bad_workspace_gives_a_value_error(name: str) -> None:
    """Do a test of each buffer rule of a caller workspace, after a correct call."""
    precision, change, pattern = BAD_WORKSPACES[name]
    plan = build(precision, "caller")
    inputs = make_inputs(SPECS, seed=100)
    workspace = plan.new_workspace()
    plan(inputs, workspace=workspace)
    with pytest.raises(ValueError, match=pattern):
        plan(inputs, workspace=change(workspace))


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_a_workspace_that_does_not_agree_with_the_mode_gives_a_value_error(
    precision: str,
) -> None:
    """Do a test of the two mode rules: a caller plan needs one, a plan plan none."""
    inputs = make_inputs(SPECS, seed=110)
    caller = build(precision, "caller")
    with pytest.raises(ValueError, match="workspace='caller'"):
        caller(inputs)
    owner = build(precision, "plan")
    with pytest.raises(ValueError, match="workspace='plan'"):
        owner(inputs, workspace=caller.new_workspace())


# ── GPU: the device bytes of the plans ──────────────────────────────────────


def assert_device_bytes(
    plan: object,
    tensors: Sequence[torch.Tensor],
    at_build: int,
    before: tuple[int, int],
) -> None:
    """Assert device_bytes against the tensors of a plan and the allocator deltas.

    ``at_build`` is device_bytes before the first call, and ``before`` the
    ``memory_counts`` before the build. The requested bytes must agree exactly. The
    allocated bytes are the 512-byte blocks of the tensors, and a large tensor can
    get a block that is larger by less than LARGE_BLOCK.
    """
    torch.cuda.synchronize()
    allocated, requested = memory_counts()
    total = sum(tensor.nbytes for tensor in tensors)
    assert plan.device_bytes == at_build == total
    assert requested - before[1] == total
    blocks = allocator_bytes(tensors)
    large = sum(tensor.nbytes >= LARGE_BLOCK for tensor in tensors)
    assert blocks <= allocated - before[0] <= blocks + large * LARGE_BLOCK


@pytest.mark.gpu
@pytest.mark.parametrize("workspace", ["plan", "caller"])
@pytest.mark.parametrize("variant", VARIANT_PARAMS)
def test_device_bytes_of_the_ns_plans(
    variant: tuple[str, dict], workspace: str
) -> None:
    """Do a test of device_bytes of each NS variant, before and after the first call."""
    precision, options = variant
    inputs = make_inputs(SPECS, seed=120)
    # The first plan runs the probe and allocates the workspace of cuBLAS.
    build(precision, "plan", **options).warmup()
    torch.cuda.synchronize()
    before = memory_counts()
    plan = build(precision, workspace, **options)
    at_build = plan.device_bytes
    caller_workspace = plan.new_workspace() if workspace == "caller" else None
    outputs = plan(inputs, workspace=caller_workspace)
    del outputs, caller_workspace
    tensors = plan._plan.device_tensors()
    if workspace == "plan":
        arenas = (plan.arena, getattr(plan, "arena8", None), plan.out_arena)
        tensors += [arena for arena in arenas if arena is not None]
        assert plan.device_bytes > plan.workspace_bytes
    assert_device_bytes(plan, tensors, at_build, before)


@pytest.mark.gpu
def test_device_bytes_of_the_momentum_pack() -> None:
    """Do a test of device_bytes of MomentumPack: the tables of the first call too."""
    _, arguments = test_momentum._call_case()
    torch.cuda.synchronize()
    before = memory_counts()
    plan = test_momentum._call_case()[0]
    at_build = plan.device_bytes
    plan(**arguments)
    assert_device_bytes(plan, plan._device_tensors(), at_build, before)


@pytest.mark.gpu
@pytest.mark.parametrize("use_normuon", [False, True])
def test_device_bytes_of_the_resident_plan(use_normuon: bool) -> None:
    """Do a test of device_bytes of ResidentPlan: also the tables of the epilogue."""
    wave = test_resident.make_wave(
        [(4, 8, 2), (16, 4, 1)], seed=64, local_fraction=0.5, local_target_fraction=0.5
    )
    buffers = test_resident.make_buffers(wave, torch.bfloat16, 65)
    stack = torch.empty(test_resident.make_plan(wave).stack_numel, device="cuda")
    wire = {"dtype": torch.bfloat16, "device": "cuda"}
    rev_send = torch.empty(max(wave.rev_send_numel, 1), **wire)
    local = torch.empty(max(wave.local_numel, 1), **wire)
    outputs = test_resident.ns_outputs(wave.groups, torch.bfloat16, 66)
    normuon: dict[str, object] = {}
    if use_normuon:
        normuon = {
            "states": test_resident.normuon_states(wave.groups, 67),
            "beta2": 0.95,
            "counts": torch.zeros(2, dtype=torch.int64, device="cuda"),
        }
    torch.cuda.synchronize()
    before = memory_counts()
    plan = test_resident.make_plan(wave, use_normuon=use_normuon)
    at_build = plan.device_bytes
    plan.gather(buffers.recv, buffers.arena, stack)
    plan.epilogue(outputs, rev_send, local, **normuon)
    assert_device_bytes(plan, plan._device_tensors(), at_build, before)


@pytest.mark.gpu
def test_device_bytes_of_the_apply_plan(device: torch.device) -> None:
    """Do a test of device_bytes of ApplyPlan: the piece, tile and value tables."""
    _, pieces, back = test_apply._small_case(device)
    values = test_apply.hypers("mixed", len(test_apply.SMALL_WORKLOAD))
    counters = torch.zeros(len(values), dtype=torch.int64, device=device)
    torch.cuda.synchronize()
    before = memory_counts()
    plan = ApplyPlan([ApplyPiece(*piece) for piece in pieces])
    at_build = plan.device_bytes
    test_apply.run_plan(plan, back, values, counters)
    assert_device_bytes(plan, plan._device_tensors(), at_build, before)
    assert ApplyPlan([]).device_bytes == 0
