"""The WS GEMM levels of the bf16 Newton-Schulz plan, bit for bit.

``GroupedNewtonSchulz(gemm="ws")`` runs the GEMM levels of its WS groups in the Gluon
kernels of ``_ns_ws``. Each GPU test compares the integer view of each output with
the output of the Triton levels (``gemm="triton"``) and with the specification
(``ns_bf16`` of ``tests/common/ns_bf16_spec.py``). The tests
cover the workload shapes, partial tiles, the two split modes, 5 to 8 steps, the SM
budgets, classes that mix in one level, two plans of one step, a CUDA graph, the host
synchronization and each input rule. The GPU tests need an sm_90 device. The CPU
tests also cover the records and the policy rules of the fp16 policy, whose GPU
tests are in ``test_newton_schulz_fp16``.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")
pytest.importorskip("triton.experimental.gluon")

import mockingbird.kernels  # noqa: E402
from mockingbird.kernels import _ns_probe as probe  # noqa: E402
from mockingbird.kernels import _ns_ws as ws  # noqa: E402
from mockingbird.kernels import newton_schulz as ns  # noqa: E402
from tests.common.muon_checks import assert_same_layout_bits  # noqa: E402
from tests.muon.test_newton_schulz import (  # noqa: E402
    WORKLOAD_CASES,
    _case_id,
    momentum_like,
    run_spec,
)


def _hopper() -> bool:
    """Give True on an sm_90 device."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


needs_ws = pytest.mark.skipif(not _hopper(), reason="the WS kernels need sm_90")

# One group of each orientation, of a small and a large m, in the WS class.
SMALL_WS = [(128, 512, 4), (192, 512, 3), (2048, 192, 2), (1408, 2048, 2)]


def make_specs(groups: list[tuple[int, ...]]) -> list[ns.NSGroupSpec]:
    """Give the spec of each (rows, cols, batch) or (rows, cols, batch, split) group."""
    return [ns.NSGroupSpec(*group) for group in groups]


def make_group_inputs(
    specs: list[ns.NSGroupSpec], kind: str = "fp32_bf16vals", seed: int = 0
) -> list[torch.Tensor]:
    """Give one input stack (or matrix for a 2-D spec) for each spec."""
    inputs = []
    for index, spec in enumerate(specs):
        stack = momentum_like(spec.batch, spec.rows, spec.cols, kind, seed + index)
        inputs.append(stack[0] if spec.two_d else stack)
    return inputs


def spec_output(
    spec: ns.NSGroupSpec, G: torch.Tensor, num_iters: int = 5
) -> torch.Tensor:
    """Give the output of the specification for one group, with its split flag."""
    split = max(spec.rows, spec.cols) > 1024 if spec.split is None else spec.split
    return run_spec(G, split, num_iters)


def assert_ws_bits(
    specs: list[ns.NSGroupSpec],
    inputs: list[torch.Tensor],
    outputs: list[torch.Tensor],
    num_iters: int = 5,
    **kwargs: object,
) -> None:
    """Assert the bits of the Triton levels and of the specification for each output.

    ``kwargs`` go to the Triton plan (out_dtype, g_dtype, sm_budget).
    """
    actual = [out.clone() for out in outputs]
    triton_plan = ns.GroupedNewtonSchulz(specs, num_iters=num_iters, **kwargs)
    for spec, G, out, expected in zip(
        specs, inputs, actual, triton_plan(inputs), strict=True
    ):
        assert_same_layout_bits(out, expected)
        assert_same_layout_bits(out, spec_output(spec, G, num_iters).to(out.dtype))


def assert_counters_zero(plan: ns.GroupedNewtonSchulz) -> None:
    """Assert that the claim counter and the done counter of the WS levels are zero."""
    assert plan._plan.ws.counters.tolist() == [0, 0]


# ── CPU: the records and the input rules ────────────────────────────────────


def test_eligible_takes_multiples_of_64() -> None:
    """Do a test of the WS rule: m a multiple of 64, n of 8, m·n below 2^31."""
    assert ws.eligible(128, 512) and ws.eligible(192, 2048) and ws.eligible(64, 72)
    assert not ws.eligible(200, 512)
    assert not ws.eligible(520, 1024)
    assert not ws.eligible(192, 516)
    assert not ws.eligible(65536, 65536)


def test_task_records_cover_each_tile_one_time() -> None:
    """Do a test of the records: each tile of each matrix one time, longest first."""
    groups = [
        ws.WSGroup(0, 192, 512, 3, 0, 0, 5, False, True),
        ws.WSGroup(1, 192, 512, 2, 0, 3, 5, True, False),
        ws.WSGroup(2, 1408, 2048, 2, 1, 0, 2, True, True),
    ]
    fields = {name: index for index, name in enumerate(ws.RECORD_FIELDS)}
    for phase, parity in [
        (ws.PHASE_GRAM, 0),
        (ws.PHASE_GRAM, 1),
        (ws.PHASE_POLYNOMIAL, 0),
        (ws.PHASE_UPDATE, 0),
        (ws.PHASE_UPDATE, 1),
    ]:
        records = ws.task_records(groups, phase, parity)
        assert records.dtype == torch.int32 and records.shape[1] == len(fields)
        k_steps = records[:, fields["k_steps"]]
        assert torch.equal(k_steps, k_steps.sort(descending=True, stable=True).values)
        for group in groups:
            mine = records[records[:, fields["group"]] == group.row]
            if phase == ws.PHASE_UPDATE and not group.update:
                assert mine.shape[0] == 0
                continue
            if phase == ws.PHASE_UPDATE:
                tiles_m, tiles_n = -(-group.rows // 128), -(-group.cols // 128)
                want = {(row, col) for row in range(tiles_m) for col in range(tiles_n)}
                inner = group.rows
            else:
                blocks = -(-group.rows // 128)
                want = {(row, col) for row in range(blocks) for col in range(row + 1)}
                inner = group.cols if phase == ws.PHASE_GRAM else group.rows
            assert torch.all(mine[:, fields["k_steps"]] == -(-inner // 64))
            assert torch.all(mine[:, fields["slot"]] == group.slot)
            for matrix in range(group.batch):
                tiles = mine[mine[:, fields["matrix"]] == matrix]
                pairs = {
                    (int(row), int(col))
                    for row, col in tiles[:, [fields["tile_row"], fields["tile_col"]]]
                }
                assert tiles.shape[0] == len(want) and pairs == want
                square = group.slot_offset + matrix
                x_matrix = parity * group.slot_batch + square
                first = x_matrix if phase == ws.PHASE_GRAM else square
                rows_a = first * group.rows + tiles[:, fields["tile_row"]] * 128
                assert torch.equal(tiles[:, fields["row_a"]], rows_a.to(torch.int32))
                if phase == ws.PHASE_UPDATE:
                    assert torch.all(tiles[:, fields["row_b"]] == x_matrix * group.rows)


def test_fp16_records_give_the_rows_of_the_residual_tiles() -> None:
    """Do a test of the R̂ᵀ rows of the fp16 update records, and of zero elsewhere.

    The R̂ᵀ view (2·S·n, m) has the n rows of each matrix together, thus the first
    row of the tile of a record is x_matrix·n + tile_col·128.
    """
    groups = [
        ws.WSGroup(0, 192, 520, 3, 0, 0, 5, False, True),
        ws.WSGroup(1, 192, 520, 2, 0, 3, 5, False, True),
        ws.WSGroup(2, 1408, 2048, 2, 1, 0, 2, False, True),
    ]
    fields = {name: index for index, name in enumerate(ws.RECORD_FIELDS)}
    by_row = {group.row: group for group in groups}
    for parity in (0, 1):
        records = ws.task_records(groups, ws.PHASE_UPDATE, parity, residual=True)
        for record in records.tolist():
            group = by_row[record[fields["group"]]]
            x_matrix = parity * group.slot_batch + group.slot_offset
            x_matrix += record[fields["matrix"]]
            want = x_matrix * group.cols + record[fields["tile_col"]] * 128
            assert record[fields["row_c"]] == want
        plain = ws.task_records(groups, ws.PHASE_UPDATE, parity)
        assert torch.all(plain[:, fields["row_c"]] == 0)
        same = [name for name in ws.RECORD_FIELDS if name != "row_c"]
        columns = [fields[name] for name in same]
        assert torch.equal(plain[:, columns], records[:, columns])
    for phase in (ws.PHASE_GRAM, ws.PHASE_POLYNOMIAL):
        records = ws.task_records(groups, phase, 0, residual=True)
        assert torch.all(records[:, fields["row_c"]] == 0)


def test_the_two_level_kernels_number_the_gemm_phases_the_same() -> None:
    """Do a test of the phase numbers: the fp16 plan gives its phases to WSLevels."""
    from mockingbird.kernels import _ns16_kernel as fp16_kernel

    fp16_phases = (
        fp16_kernel.PHASE_GRAM,
        fp16_kernel.PHASE_POLYNOMIAL,
        fp16_kernel.PHASE_UPDATE,
        fp16_kernel.FIRST_GEMM_LEVEL,
    )
    bf16_phases = (
        ws.PHASE_GRAM,
        ws.PHASE_POLYNOMIAL,
        ws.PHASE_UPDATE,
        ns.FIRST_GEMM_LEVEL,
    )
    assert tuple(int(value) for value in fp16_phases) == bf16_phases


def test_bad_policies_give_a_value_error() -> None:
    """Do a test of the policy rules of the WS levels and of the auto rule."""
    good = ws.WSGroup(0, 192, 512, 2, 0, 0, 2, False, True)
    with pytest.raises(ValueError, match="policy must be one of"):
        ws.WSLevels([good], 7, torch.device("cpu"), policy="fp32")
    with pytest.raises(ValueError, match="policy must be one of"):
        ws.auto_uses_ws([(192, 512, 2)], "fp8")
    for steps in (0, 9):
        with pytest.raises(ValueError, match="steps of the schedule, from 1 to 8"):
            ws.WSLevels([good], 7, torch.device("cpu"), policy="fp16", steps=steps)
    assert ws.POLICIES == ("bf16", "fp16")


def test_bad_ws_groups_give_a_value_error() -> None:
    """Do a test of each rule of the WS groups and of the task records."""
    good = ws.WSGroup(0, 192, 512, 2, 0, 0, 2, False, True)
    with pytest.raises(ValueError, match="at least one group"):
        ws.WSLevels([], 7, torch.device("cpu"))
    with pytest.raises(ValueError, match="multiple of 64"):
        ws._check_groups([ws.WSGroup(0, 200, 512, 2, 0, 0, 2, False, True)])
    with pytest.raises(ValueError, match="from 0 to 7"):
        ws._check_groups([ws.WSGroup(0, 192, 512, 2, 8, 0, 2, False, True)])
    with pytest.raises(ValueError, match="its own slot"):
        ws._check_groups([good, ws.WSGroup(1, 128, 512, 2, 0, 2, 4, False, True)])
    with pytest.raises(ValueError, match="0, 1, 2 and so on"):
        ws._check_groups([ws.WSGroup(0, 192, 512, 2, 1, 0, 2, False, True)])
    records = ws.task_records([good], ws.PHASE_GRAM, 0).to(torch.int64)
    no_step = records.clone()
    no_step[0, ws.RECORD_FIELDS.index("k_steps")] = 0
    with pytest.raises(ValueError, match="no k step"):
        ws._check_records(no_step)
    too_large = records.clone()
    too_large[0, ws.RECORD_FIELDS.index("row_a")] = 2**31
    with pytest.raises(ValueError, match="int32"):
        ws._check_records(too_large)


def test_import_does_not_load_gluon() -> None:
    """Do a test of the lazy import: the package does not import the WS module."""
    code = (
        "import sys, mockingbird.kernels; "
        "assert 'mockingbird.kernels._ns_ws' not in sys.modules; "
        "assert 'triton.experimental.gluon' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ── GPU: the input rules ────────────────────────────────────────────────────


@pytest.mark.gpu
def test_ws_without_gluon_gives_a_value_error(
    monkeypatch: pytest.MonkeyPatch, device: torch.device
) -> None:
    """Do a test of gemm="ws" and "auto" when the import of the WS module fails."""
    monkeypatch.delattr(mockingbird.kernels, "_ns_ws", raising=False)
    monkeypatch.setitem(sys.modules, "mockingbird.kernels._ns_ws", None)
    specs = make_specs([(192, 512, 2)])
    with pytest.raises(ValueError, match="Gluon API.*Use gemm='triton'"):
        ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    plan = ns.GroupedNewtonSchulz(specs, gemm="auto", device=device)
    assert plan.classes == {0: "ptr"}


@pytest.mark.gpu
def test_ws_on_a_different_architecture_gives_a_value_error(
    monkeypatch: pytest.MonkeyPatch, device: torch.device
) -> None:
    """Do a test of gemm="ws" and "auto" on a device that is not sm_90."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 0))
    specs = make_specs([(1408, 2048, 2)])
    with pytest.raises(ValueError, match="sm_90 device, got sm_100"):
        ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    plan = ns.GroupedNewtonSchulz(specs, gemm="auto", device=device)
    assert plan.classes == {0: "tma"}


@pytest.mark.gpu
@needs_ws
def test_a_launch_of_the_other_policy_gives_a_value_error(
    device: torch.device,
) -> None:
    """Do a test of the launch rule: each policy has its own launch method."""
    plan = ns.GroupedNewtonSchulz(make_specs([(192, 512, 2)]), gemm="ws", device=device)
    with pytest.raises(ValueError, match="Use launch\\(\\)"):
        plan._plan.ws.launch_fp16(ws.PHASE_GRAM, 0, False, {}, None)
    group = ws.WSGroup(0, 192, 512, 2, 0, 0, 2, False, True)
    levels = ws.WSLevels([group], 7, device, policy="fp16", steps=6)
    with pytest.raises(ValueError, match="Use launch_fp16\\(\\)"):
        levels.launch(ws.PHASE_GRAM, 0, False, {}, None, None, None, None)
    with pytest.raises(ValueError, match="5 buffers for each slot"):
        levels.descriptors([(None, None, None)])


@pytest.mark.gpu
@needs_ws
def test_stats_with_a_ws_group_give_a_value_error(device: torch.device) -> None:
    """Do a test of the stats rule: the WS levels do not record the stats."""
    specs = make_specs([(192, 512, 2)])
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    stats = torch.zeros(1, len(ns.STATS_FIELDS), dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="do not record the stats"):
        plan._plan.run(
            make_group_inputs(specs),
            plan.arena,
            plan.out_arena,
            plan._descriptors,
            5,
            stats,
        )


# ── GPU: the bits ───────────────────────────────────────────────────────────


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("case", [(192, 512, 3), (1408, 2048, 3)], ids=_case_id)
def test_subnormal_and_zero_inputs_give_the_triton_bits(
    case: tuple[int, int, int], device: torch.device
) -> None:
    """Do a test of the plain operations of the WS epilogues near zero.

    Matrix 0 has values near 1e-21 and subnormal entries. Matrix 1 has one value 1
    and values near 1e-36, thus X has subnormal values. The last matrix is zero.
    """
    rows, cols, batch = case
    specs = make_specs([case])
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    assert plan.classes == {0: "ws"}
    G = momentum_like(batch, rows, cols, "fp32", seed=9)
    G[0] = G[0] * 1e-18
    G[0].view(-1)[::97] = 1e-40
    G[1] = G[1] * 1e-33
    G[1, 0, 0] = 1.0
    G[-1] = 0.0
    assert_ws_bits(specs, [G], plan([G]))


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("case", WORKLOAD_CASES, ids=_case_id)
def test_workload_shapes_give_the_triton_bits(
    case: tuple[int, int, int], device: torch.device
) -> None:
    """Do a test of each workload shape group at its smallest and largest batch."""
    specs = make_specs([case])
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    assert plan.classes == {0: "ws"}
    inputs = make_group_inputs(specs, seed=1)
    assert_ws_bits(specs, inputs, plan(inputs))
    assert_counters_zero(plan)


@pytest.mark.gpu
@needs_ws
def test_all_workload_groups_in_one_plan(device: torch.device) -> None:
    """Do a test of the workload groups in one plan: six WS slots, two calls."""
    groups = [case for case in WORKLOAD_CASES[::2]]
    specs = make_specs(groups)
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    assert plan._plan.num_ws_slots == 6 and set(plan.classes.values()) == {"ws"}
    for seed in (2, 200):
        inputs = make_group_inputs(specs, seed=seed)
        assert_ws_bits(specs, inputs, plan(inputs))
        assert_counters_zero(plan)


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize(
    "groups",
    [
        [(320, 1040, 2), (1040, 320, 3)],
        [(192, 520, 3), (64, 72, 2)],
        [(64, 1408, 4), (128, 128, 5), (256, 2056, 1)],
    ],
    ids=["partial", "no_hints", "small"],
)
def test_partial_tiles_give_the_triton_bits(
    groups: list[tuple[int, int, int]], device: torch.device
) -> None:
    """Do a test of partial row tiles (m = 320), partial column tiles and no hints.

    n = 520, 72 and 2056 are not multiples of 16, thus the kernels read the sizes
    with no hint and the update epilogue uses slices of 32 rows. m = 64 gives row
    boxes that hold rows of the next matrix.
    """
    specs = make_specs(groups)
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    assert set(plan.classes.values()) == {"ws"}
    long_sides = [max(rows, cols) for rows, cols, _ in groups]
    assert plan._plan.ws.hints == all(side % 16 == 0 for side in long_sides)
    inputs = make_group_inputs(specs, seed=3)
    assert_ws_bits(specs, inputs, plan(inputs))


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("split", [False, True])
def test_each_split_mode_gives_the_triton_bits(
    split: bool, device: torch.device
) -> None:
    """Do a test of a·X + B X as one baddbmm and as bmm then add_ in each group.

    With split in each group the product rounds to bf16 in the MMA partition, else
    it stays fp32 in shared memory.
    """
    groups = [(192, 512, 3, split), (2048, 192, 2, split), (1408, 2048, 2, split)]
    specs = make_specs(groups)
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    assert plan._plan.ws.product_fp32 == (not split)
    inputs = make_group_inputs(specs, seed=4)
    assert_ws_bits(specs, inputs, plan(inputs))


@pytest.mark.gpu
@needs_ws
def test_one_slot_with_the_two_split_modes(device: torch.device) -> None:
    """Do a test of one slot that holds a group with and a group without the split.

    The product stays fp32, and the epilogue rounds it for the split group only.
    """
    specs = make_specs([(512, 1024, 3), (1024, 512, 2, True), (192, 2048, 2, False)])
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    assert plan._plan.num_ws_slots == 2 and plan._plan.ws.product_fp32
    inputs = make_group_inputs(specs, seed=5)
    assert_ws_bits(specs, inputs, plan(inputs))


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("num_iters", [6, 7, 8])
def test_each_step_count_gives_the_triton_bits(
    num_iters: int, device: torch.device
) -> None:
    """Do a test of 6, 7 and 8 steps: the last step writes the output."""
    specs = make_specs(SMALL_WS)
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", num_iters=num_iters, device=device)
    inputs = make_group_inputs(specs, seed=6)
    assert_ws_bits(specs, inputs, plan(inputs), num_iters)


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("partition", [True, False])
def test_sm_budgets_give_the_same_bits(device: torch.device, partition: bool) -> None:
    """Do a test of the budgets None, 7 and the SM count, and of a grid of 3 CTAs.

    With a small grid each CTA claims many tasks, thus a claim error (a task done
    two times or not at all) changes the bits.
    """
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    specs = make_specs(SMALL_WS)
    inputs = make_group_inputs(specs, seed=7)
    expected = [
        out.clone() for out in ns.GroupedNewtonSchulz(specs, device=device)(inputs)
    ]
    for budget in (None, 7, sms, 3):
        plan = ns.GroupedNewtonSchulz(
            specs, gemm="ws", sm_budget=budget, device=device, partition=partition
        )
        for _ in range(2):
            for out, want in zip(plan(inputs), expected, strict=True):
                assert_same_layout_bits(out, want)
            assert_counters_zero(plan)
        limit = min(plan.sm_budget, sms)
        for compiled in plan._plan.ws._compiled.values():
            assert compiled.ctas_per_sm == 1
            assert compiled.binary.n_spills == 0
        assert plan._plan.ws.grid_limit == limit


@pytest.mark.gpu
@needs_ws
def test_ws_tma_and_ptr_classes_in_one_level(device: torch.device) -> None:
    """Do a test of a plan whose GEMM levels have WS, TMA and PTR tasks.

    m = 520 is not a multiple of 64 (TMA class), and m = 200 is less than 512 (PTR
    class). Each GEMM level then has one WS launch and one Triton launch.
    """
    specs = make_specs([(520, 1024, 2), (200, 512, 2), (192, 512, 3), (1408, 2048, 2)])
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    assert plan.classes == {0: "tma", 1: "ptr", 2: "ws", 3: "ws"}
    for seed in (8, 80):
        inputs = make_group_inputs(specs, seed=seed)
        assert_ws_bits(specs, inputs, plan(inputs))


@pytest.mark.gpu
@needs_ws
def test_a_cublas_group_in_the_ws_class(
    monkeypatch: pytest.MonkeyPatch, device: torch.device
) -> None:
    """Do a test of a WS group whose probe keeps cuBLAS for a·X + B X.

    The WS kernels do its two syrk levels, and cuBLAS its update level.
    """
    real_probe = probe.probe_mode

    def keep_cublas(rows: int, cols: int, *args: object) -> int:
        """Keep cuBLAS for the 192 × 2048 groups only."""
        if (rows, cols) == (192, 2048):
            return probe.EPI_CUBLAS
        return real_probe(rows, cols, *args)

    monkeypatch.setattr(probe, "probe_mode", keep_cublas)
    specs = make_specs([(128, 512, 2), (2048, 192, 2), (1408, 2048, 2)])
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    assert plan.modes[1] == "cublas" and plan.classes[1] == "ws"
    inputs = make_group_inputs(specs, seed=9)
    assert_ws_bits(specs, inputs, plan(inputs))


@pytest.mark.gpu
@needs_ws
def test_special_inputs_give_the_triton_bits(device: torch.device) -> None:
    """Do a test of a 2-D group, a transposed view, an overflow, a NaN and a zero."""
    specs = [
        ns.NSGroupSpec(1408, 2048, 1, two_d=True),
        ns.NSGroupSpec(2048, 192, 3),
        ns.NSGroupSpec(192, 512, 4),
    ]
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", device=device)
    matrix = momentum_like(1, 1408, 2048, seed=10)[0]
    tall = momentum_like(3, 192, 2048, seed=11).mT
    wide = momentum_like(4, 192, 512, "fp32", seed=12)
    wide[1] = wide[1] / wide[1].abs().amax() * 1e30
    wide[2, 3, 4] = float("nan")
    wide[3] = 0.0
    inputs = [matrix, tall, wide]
    assert_ws_bits(specs, inputs, plan(inputs))


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("kind", ["bf16", "fp16"])
def test_input_and_output_dtypes(kind: str, device: torch.device) -> None:
    """Do a test of bf16 and fp16 inputs, with an output of the input dtype."""
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[kind]
    specs = make_specs(SMALL_WS)
    plan = ns.GroupedNewtonSchulz(
        specs, gemm="ws", g_dtype=dtype, out_dtype=dtype, device=device
    )
    inputs = make_group_inputs(specs, kind, seed=13)
    assert_ws_bits(specs, inputs, plan(inputs), g_dtype=dtype, out_dtype=dtype)


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize(
    "groups, expected",
    [
        ([(1408, 2048, 8), (192, 512, 16), (520, 1024, 2)], ["ws", "ws", "tma"]),
        ([(192, 2048, 16), (128, 512, 16), (192, 512, 16)], ["ptr", "ptr", "ptr"]),
        ([(2048, 192, 64), (128, 512, 64), (200, 512, 4)], ["ws", "ws", "ptr"]),
        ([(128, 512, 256)], ["ws"]),
        ([(128, 512, 255)], ["ptr"]),
    ],
    ids=["large_group", "small_groups", "one_large_small_group", "limit", "below"],
)
def test_auto_follows_its_rule(
    groups: list[tuple[int, int, int]], expected: list[str], device: torch.device
) -> None:
    """Do a test of gemm="auto": the WS class only for a plan with a large group.

    128 × 512 × 256 has a GEMM work of 2^31 (the limit), and a batch of 255 is
    below it. A group that the WS kernels do not accept keeps its Triton class.
    """
    specs = make_specs(groups)
    plan = ns.GroupedNewtonSchulz(specs, gemm="auto", device=device)
    assert list(plan.classes.values()) == expected
    shapes = [(min(rows, cols), max(rows, cols), batch) for rows, cols, batch in groups]
    assert ws.auto_uses_ws(shapes) == ("ws" in expected)
    inputs = make_group_inputs(specs, seed=20)
    assert_ws_bits(specs, inputs, plan(inputs))


# ── GPU: plans, graphs and the host ─────────────────────────────────────────


@pytest.mark.gpu
@needs_ws
def test_two_plans_of_one_step(device: torch.device) -> None:
    """Do a test of two wave plans that exist at the same time on one stream.

    Each plan has its own arenas and counters. The calls alternate, and the outputs
    of the first plan stay correct after a call of the second plan.
    """
    first_specs = make_specs([(1408, 2048, 2), (192, 512, 3)])
    second_specs = make_specs([(2048, 1408, 2), (128, 512, 4), (2048, 192, 2)])
    first = ns.GroupedNewtonSchulz(first_specs, gemm="ws", device=device)
    second = ns.GroupedNewtonSchulz(second_specs, gemm="ws", device=device)
    for seed in (14, 140):
        first_inputs = make_group_inputs(first_specs, seed=seed)
        second_inputs = make_group_inputs(second_specs, seed=seed + 1)
        first_outputs = first(first_inputs)
        second_outputs = second(second_inputs)
        assert_ws_bits(first_specs, first_inputs, first_outputs)
        assert_ws_bits(second_specs, second_inputs, second_outputs)
        assert_counters_zero(first)
        assert_counters_zero(second)


@pytest.mark.gpu
@needs_ws
def test_first_call_has_no_host_sync(device: torch.device) -> None:
    """Do a test of the first call and of a repeat call under the sync debug mode.

    The plan build copies the records to the device. The first call compiles the
    kernels and reads their occupancy, with no host synchronization.
    """
    specs = make_specs([(1408, 2048, 2), (192, 512, 3), (2048, 192, 2)])
    plan = ns.GroupedNewtonSchulz(specs, gemm="ws", num_iters=6, device=device)
    inputs = make_group_inputs(specs, seed=15)
    torch.cuda.synchronize(device)
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        first = [out.clone() for out in plan(inputs)]
        second = plan(inputs)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    for out, again in zip(first, second, strict=True):
        assert_same_layout_bits(again, out)
    assert_ws_bits(specs, inputs, first, 6)


@pytest.mark.gpu
@needs_ws
def test_cuda_graph_of_two_plans(device: torch.device) -> None:
    """Do a test of a capture of two plans and of replays with new inputs."""
    first_specs = make_specs([(1408, 2048, 2), (128, 512, 4)])
    second_specs = make_specs([(2048, 192, 2), (192, 512, 3)])
    first = ns.GroupedNewtonSchulz(first_specs, gemm="ws", device=device)
    second = ns.GroupedNewtonSchulz(second_specs, gemm="ws", device=device)
    first_inputs = make_group_inputs(first_specs, seed=16)
    second_inputs = make_group_inputs(second_specs, seed=17)
    first(first_inputs)
    second(second_inputs)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        first_outputs = first(first_inputs)
        second_outputs = second(second_inputs)
    for seed in (18, 19):
        for target, new in zip(
            first_inputs, make_group_inputs(first_specs, seed=seed), strict=True
        ):
            target.copy_(new)
        for target, new in zip(
            second_inputs, make_group_inputs(second_specs, seed=seed + 50), strict=True
        ):
            target.copy_(new)
        graph.replay()
        assert_ws_bits(first_specs, first_inputs, first_outputs)
        assert_ws_bits(second_specs, second_inputs, second_outputs)
        assert_counters_zero(first)
        assert_counters_zero(second)


@pytest.mark.gpu
def test_a_triton_plan_does_not_load_gluon(device: torch.device) -> None:
    """Do a test of the lazy import after the build and a call of a Triton plan.

    Triton itself can import its Gluon package when it compiles a kernel, thus the
    test looks only for the WS module.
    """
    code = (
        "import sys, torch; from mockingbird.kernels import GroupedNewtonSchulz, "
        "NSGroupSpec; plan = GroupedNewtonSchulz([NSGroupSpec(192, 512, 2)]); "
        "plan([torch.randn(2, 192, 512, device='cuda')]); "
        "torch.cuda.synchronize(); "
        "assert 'mockingbird.kernels._ns_ws' not in sys.modules, 'the WS module loaded'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
