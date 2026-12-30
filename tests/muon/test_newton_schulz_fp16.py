"""The fp16 Newton-Schulz kernels against their specification and an fp64 iteration.

The kernels have two scalings, "default" and "robust" (``SCALINGS``). The contract of
``newton_schulz_fp16`` has three parts for each scaling, and these tests do a test of
each one:

1. The bits of ``ns_fp16`` of ``tests/common/ns_fp16_spec.py`` with the
   same scaling, for each GEMM class (pointer and TMA), each workload shape (a sample
   of each batch), sizes that are not multiples of the tiles, square, tall and wide
   groups, each input and output dtype, the SM budgets, other tiles and strided
   inputs.
2. A relative Frobenius error less than ERROR_LIMITS against ``ns_exact``, the fp64
   iteration with the same schedule and the same normalization.
3. A finite output for each finite input, also the stress matrices, and no change of
   the other matrices of a batch.

The other tests cover the grouped plan of a wave, two plans of one step, a CUDA graph,
the host synchronization, the compiled levels and the ValueError rules. The CPU tests
cover the schedule module and the specification. The robust scaling has three certified
schedules: CERT6_ROBUST (the preset, in each test of the robust scaling), CERT7_ROBUST
and CERT8_ROBUST (the tests with "long_schedule" in their names, one case for each).

The WS levels (``gemm="ws"``, the Gluon kernels of ``_ns_ws``) must give the bits of
the Triton levels and of the specification. Their tests compare the integer view of
each output with the Triton plan, for the same set of cases: the workload shapes,
partial tiles, square, tall and wide groups, the two scalings, the budgets, two plans
of one step, a CUDA graph, the host synchronization and the compiled kernels. These
tests run only on an sm_90 device with the Gluon API of Triton.
"""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
import torch

pytest.importorskip("triton", minversion="3.8")

import mockingbird.kernels  # noqa: E402
from mockingbird import schedules as certified  # noqa: E402
from mockingbird.kernels import _ns16_schedule as schedule_module  # noqa: E402
from mockingbird.kernels import _ns16_tiles as ns16_tiles  # noqa: E402
from mockingbird.kernels import newton_schulz_fp16 as ns16  # noqa: E402
from mockingbird.kernels._launch import carve  # noqa: E402
from mockingbird.kernels.newton_schulz import NSGroupSpec  # noqa: E402
from tests.common import ns_bf16_spec  # noqa: E402
from tests.common import ns_fp16_spec as spec  # noqa: E402
from tests.common.muon_checks import assert_same_layout_bits  # noqa: E402
from tests.muon.test_newton_schulz import (  # noqa: E402
    WORKLOAD,
    WORKLOAD_CASES,
    _case_id,
)

SCALINGS = list(ns16.SCALINGS)
SCHEDULES = {"default": ns16.CLIENT_5, "robust": ns16.CERT6_ROBUST}
# The certified schedules of the robust scaling.
ROBUST_SCHEDULES = {
    "cert6": ns16.CERT6_ROBUST,
    "cert7": ns16.CERT7_ROBUST,
    "cert8": ns16.CERT8_ROBUST,
}
# The certified schedules after CERT6, with tests of their own.
LONG_SCHEDULES = {"cert7": ns16.CERT7_ROBUST, "cert8": ns16.CERT8_ROBUST}
# The error limit of each scaling against the fp64 iteration of the same scaling.
# The default limit comes from a measurement of the matrices of these tests: a
# maximum of 1.85e-3 (a 7 × 9 matrix), and 7.9e-4 or less on the workload shapes. The
# robust limit holds for CERT6 with its preset and for CERT7 and CERT8 with the split
# in each step: on the CPU form of the specification, the inputs of these tests (the
# shapes of the error tests, the three column profiles, two seeds) give at most
# 1.17e-3, 1.21e-3 and 1.07e-3 (a 64 × 64 matrix).
ERROR_LIMITS = {"default": 2.5e-3, "robust": 1.5e-3}
STORE_LIMIT = 2.0**14
# The residual steps of the robust scaling with tests of their own. The preset (3)
# is in each test of the robust scaling, and 6 is the schedule of the certificate.
RESIDUAL_STEPS = [0, 2, 4, 6]
# A small set of groups of the two GEMM classes, tall and wide.
SMALL_GROUPS = [(128, 512, 3), (2048, 192, 2), (200, 520, 2), (1408, 2048, 2)]
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def momentum_like(
    batch: int,
    rows: int,
    cols: int,
    seed: int = 0,
    power: float = 0.5,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Give a CUDA stack with the column profile col^-power and scale 1e-3."""
    generator = torch.Generator("cuda").manual_seed(seed)
    profile = torch.arange(1, cols + 1, device="cuda", dtype=torch.float32).pow(-power)
    stack = torch.randn(batch, rows, cols, device="cuda", generator=generator)
    return (stack * profile * 1e-3).to(dtype)


def relative_errors(actual: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Give the relative Frobenius error of each matrix (fp64)."""
    difference = torch.linalg.vector_norm(actual.double() - reference, dim=(-2, -1))
    return difference / torch.linalg.vector_norm(reference, dim=(-2, -1))


def spec_bits(
    G: torch.Tensor,
    scaling: str,
    out_dtype: torch.dtype = torch.float32,
    residual_steps: int | None = None,
    schedule: tuple | None = None,
) -> torch.Tensor:
    """Give the result of the specification of a scaling (and a robust schedule)."""
    return spec.ns_fp16(
        G,
        SCHEDULES[scaling] if schedule is None else schedule,
        out_dtype=out_dtype,
        scaling=scaling,
        residual_steps=residual_steps,
    )


def exact(G: torch.Tensor, scaling: str, schedule: tuple | None = None) -> torch.Tensor:
    """Give the fp64 iteration with the schedule and the norm of a scaling."""
    steps = SCHEDULES[scaling] if schedule is None else schedule
    return spec.ns_exact(G, steps, scaling=scaling)


def sample_indices(batch: int) -> list[int]:
    """Give the first, the middle and the last matrix of a batch."""
    return sorted({0, batch // 2, batch - 1})


def check_samples(
    G: torch.Tensor,
    out: torch.Tensor,
    scaling: str,
    indices: list[int] | None = None,
    schedule: tuple | None = None,
) -> None:
    """Assert the bits of the specification and the error bound for sampled matrices.

    The result of a matrix does not depend on the batch, thus the specification of one
    matrix gives the bits of that matrix in a stack of each size. ``schedule`` None
    gives the schedule of the scaling, with the preset residual steps.
    """
    indices = sample_indices(G.shape[0]) if indices is None else indices
    for index in indices:
        wanted = spec_bits(G[index], scaling, out.dtype, schedule=schedule)
        assert_same_layout_bits(out[index], wanted)
        reference = exact(G[index].float(), scaling, schedule)
        error = float(relative_errors(out[index], reference))
        assert error < ERROR_LIMITS[scaling], f"matrix {index}: error {error:.2e}"


def make_inputs(
    groups: list[tuple[int, int, int]],
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> list[torch.Tensor]:
    """Give one input stack for each (rows, cols, batch) group."""
    return [
        momentum_like(batch, rows, cols, seed=seed + index, dtype=dtype)
        for index, (rows, cols, batch) in enumerate(groups)
    ]


def build_plan(
    groups: list[tuple[int, int, int]], **kwargs: object
) -> ns16.GroupedNewtonSchulzFp16:
    """Give a grouped plan of (rows, cols, batch) groups."""
    specs = [NSGroupSpec(rows, cols, batch) for rows, cols, batch in groups]
    return ns16.GroupedNewtonSchulzFp16(specs, **kwargs)


def shaped(kind: str, rows: int, cols: int, scale: float, seed: int) -> torch.Tensor:
    """Give a (rows, cols) fp32 CPU matrix of one spectrum kind, σ_max near ``scale``.

    "rank1" is u·vᵀ, "flat" has equal singular values, "steep" has singular values from
    1 to 1e-6 in a geometric sequence, and "noise" is Gaussian.
    """
    generator = torch.Generator().manual_seed(seed)
    side = min(rows, cols)
    left, _ = torch.linalg.qr(torch.randn(rows, side, generator=generator).double())
    right, _ = torch.linalg.qr(torch.randn(cols, side, generator=generator).double())
    if kind == "noise":
        noise = torch.randn(rows, cols, generator=generator, dtype=torch.float64)
        return (noise / torch.linalg.matrix_norm(noise, ord=2) * scale).float()
    if kind == "rank1":
        singular = torch.zeros(side, dtype=torch.float64)
        singular[0] = 1.0
    elif kind == "flat":
        singular = torch.ones(side, dtype=torch.float64)
    else:
        singular = torch.logspace(0, -6, side, dtype=torch.float64)
    return ((left * singular) @ right.mT * scale).float()


def stress_cases(rows: int, cols: int, seed: int) -> dict[str, torch.Tensor]:
    """Give the stress matrices: they attack the scales, the range and the rank."""
    generator = torch.Generator("cuda").manual_seed(seed)
    base = momentum_like(1, rows, cols, seed=seed)[0]
    zero = torch.zeros(rows, cols, device="cuda")
    single = zero.clone()
    single[rows // 2, cols // 3] = 3e-3
    spike = base.clone()
    spike[0, 0] = 1e3 * float(base.abs().max())
    left = torch.randn(rows, 1, device="cuda", generator=generator)
    right = torch.randn(1, cols, device="cuda", generator=generator)
    second = torch.randn(rows, 1, device="cuda", generator=generator)
    second = second @ torch.randn(1, cols, device="cuda", generator=generator)
    profile = torch.arange(1, cols + 1, device="cuda", dtype=torch.float32).pow(-2.0)
    steep = torch.randn(rows, cols, device="cuda", generator=generator) * profile
    low = (left @ right).double()
    noise = torch.randn(rows, cols, device="cuda", generator=generator).double()
    near_rank1 = low / low.norm() * math.sqrt(1 - 1e-6) + noise / noise.norm() * 1e-3
    cases = {
        "zero": zero,
        "constant": torch.full((rows, cols), 1e-3, device="cuda"),
        "single entry": single,
        "spike": spike,
        "rank 1": left @ right * 1e-3,
        "rank 2": left @ right * 1e-3 + second * 1e-9,
        "spectrum col^-2": steep * 1e-3,
        "rank 1 plus noise": (near_rank1 * 1e-3).float(),
    }
    # The products are fp64: the fp32 value of the scalar 1e39 is inf.
    scales = {"1e-38": 1e-35, "1e-20": 1e-17, "1e20": 1e23, "1e30": 1e33, "1e36": 1e39}
    for label, factor in scales.items():
        cases[f"scale {label}"] = (base.double() * factor).float()
    return cases


# ── CPU: the checks and the specification ───────────────────────────────────


def test_scaling_check() -> None:
    """Do a test of the scaling rule: the two values, and bad values."""
    for scaling in ("default", "robust"):
        assert ns16._check_scaling(scaling) == scaling
    for bad in ("other", "Default", "", None, 3, ["robust"]):
        with pytest.raises(ValueError, match="'default' or 'robust', got"):
            ns16._check_scaling(bad)
    assert ns16.SCALINGS == ("default", "robust")


def test_a_cpu_tensor_gives_a_value_error() -> None:
    """Do a test of the device check: the package has no CPU path."""
    with pytest.raises(ValueError, match="only a CUDA tensor"):
        ns16.orthogonalize_fp16(torch.randn(2, 8, 16))


def test_bad_plan_arguments_give_a_value_error() -> None:
    """Do a test of the spec, dtype, gemm, scaling and device checks of the plan."""
    good = NSGroupSpec(8, 16, 2)
    plan = ns16.GroupedNewtonSchulzFp16
    with pytest.raises(ValueError, match="at least one shape group"):
        plan([])
    with pytest.raises(ValueError, match="batch of 1 or more"):
        plan([NSGroupSpec(8, 16, 0)])
    with pytest.raises(ValueError, match="2-D group has a batch of 1"):
        plan([NSGroupSpec(8, 16, 2, two_d=True)])
    with pytest.raises(ValueError, match="int32 offsets"):
        plan([NSGroupSpec(65536, 65536, 1)])
    with pytest.raises(ValueError, match="g_dtype"):
        plan([good], g_dtype=torch.float64)
    with pytest.raises(ValueError, match="out_dtype"):
        plan([good], out_dtype=torch.int8)
    with pytest.raises(ValueError, match="gemm must be one of"):
        plan([good], gemm="cublas")
    with pytest.raises(ValueError, match="'default' or 'robust', got 'other'"):
        plan([good], scaling="other")
    with pytest.raises(ValueError, match="CUDA device"):
        plan([good], device="cpu")


def test_step_bounds_agree_and_stay_in_the_band() -> None:
    """Do a test of the bounds of each schedule in the package and in the specification.

    The envelope after each step stays near 1. The certified schedule lifts to about
    2.1 in its first two steps.
    """
    limits = {"default": 1.1, "cert6": 3.5, "cert7": 3.5, "cert8": 3.5}
    for name, steps in {"default": ns16.CLIENT_5, **ROBUST_SCHEDULES}.items():
        bounds = schedule_module.step_bounds(steps)
        assert bounds == spec.step_bounds(steps), name
        assert all(envelope < limits[name] for envelope, _ in bounds), bounds


def test_package_and_specification_constants_agree() -> None:
    """Do a test of the constants that the specification defines on its own.

    CLIENT_5 is the schedule of the bf16 iteration (``ns_bf16_spec.BASE_STEPS``).
    """
    assert spec.SCALINGS == ns16.SCALINGS
    assert spec.MARGIN == schedule_module.FP32_MARGIN
    assert spec.EPS == schedule_module.FP32_EPS
    assert spec.U_MARGIN == schedule_module.FP32_U_MARGIN
    assert spec.ROUNDING_MARGIN == schedule_module.FP32_ROUNDING_MARGIN
    assert spec.GRAM_MARGIN == schedule_module.FP32_GRAM_MARGIN
    assert spec.NORM_CHUNK == schedule_module.NORM_CHUNK
    assert spec.NORM_LANES == schedule_module.NORM_LANES
    for name in ("NORM_BITS", "NORM_SHIFT", "S4_FRACTION_BITS", "S4_ROUND_SHIFT"):
        assert getattr(spec, name) == getattr(schedule_module, name), name
    assert ns16.CLIENT_5 == ns_bf16_spec.BASE_STEPS
    assert [len(steps) for steps in ROBUST_SCHEDULES.values()] == [6, 7, 8]
    assert ns16.CERT6_ROBUST is certified.CERT6_ROBUST
    assert ns16.CERT7_ROBUST is certified.CERT7_ROBUST
    assert ns16.CERT8_ROBUST is certified.CERT8_ROBUST
    assert certified.CERTIFIED == ROBUST_SCHEDULES


def test_schedule_check_and_the_preset_residual_steps() -> None:
    """Do a test of the schedule rule and of the preset residual steps of a schedule.

    None gives the schedule of the scaling. A list of lists gives the same tuple. The
    preset is 3 for CERT6_ROBUST and the split in each step for another schedule.
    """
    assert ns16._check_schedule("robust", None) == ns16.CERT6_ROBUST
    assert ns16._check_schedule("default", None) == ns16.CLIENT_5
    as_lists = [list(step) for step in ns16.CERT7_ROBUST]
    assert ns16._check_schedule("robust", as_lists) == ns16.CERT7_ROBUST
    assert ns16_tiles.preset_residual_steps(ns16.CERT6_ROBUST) == 3
    assert ns16_tiles.preset_residual_steps(ns16.CERT7_ROBUST) == 7
    assert ns16_tiles.preset_residual_steps(ns16.CERT8_ROBUST) == 8
    assert ns16_tiles.preset_residual_steps([list(s) for s in ns16.CERT6_ROBUST]) == 3
    assert spec.preset_residual_steps(ns16.CERT6_ROBUST) == 3
    assert spec.preset_residual_steps(ns16.CERT7_ROBUST) == 7
    assert spec.preset_residual_steps(ns16.CERT8_ROBUST) == 8
    check = ns16._check_residual_option
    assert check("robust", None, ns16.CERT7_ROBUST) == 7
    assert check("robust", None, ns16.CERT8_ROBUST) == 8
    assert check("robust", 4, ns16.CERT7_ROBUST) == 4
    with pytest.raises(ValueError, match="from 0 to 7"):
        check("robust", 8, ns16.CERT7_ROBUST)
    with pytest.raises(ValueError, match="from 0 to 8"):
        check("robust", 9, ns16.CERT8_ROBUST)
    bad_schedules = [
        (),
        ((1.0, 0.0, 0.0),) * 9,
        ((1.0, 0.0),),
        ((1.0, 0.0, float("nan")),),
        ((1.0, 0.0, float("inf")),),
        "cert7",
        3,
    ]
    for bad in bad_schedules:
        with pytest.raises(ValueError, match="schedule must be a sequence"):
            ns16._check_schedule("robust", bad)
    with pytest.raises(ValueError, match="option of the robust scaling"):
        ns16._check_schedule("default", ns16.CERT7_ROBUST)
    good = NSGroupSpec(8, 16, 2)
    with pytest.raises(ValueError, match="schedule must be a sequence"):
        ns16.GroupedNewtonSchulzFp16([good], scaling="robust", schedule=((1.0,),))
    with pytest.raises(ValueError, match="option of the robust scaling"):
        ns16.GroupedNewtonSchulzFp16([good], schedule=ns16.CERT7_ROBUST)


@pytest.mark.parametrize("kind", ["rank1", "flat", "steep", "noise"])
@pytest.mark.parametrize("scale", [1e-30, 1e-8, 1.0, 1e8, 1e30])
def test_spec_s4_is_a_tight_upper_bound(kind: str, scale: float) -> None:
    """Do a test of S4 of the specification against S4 and σ_max of the fp16 input.

    S4 bounds the two from above within the fp32 rounding of the GEMM, and it is at
    most 1e-5 more.
    """
    for shape in ((48, 160), (160, 48)):
        got, exact_s4, largest = spec.s4_of_input(
            shaped(kind, *shape, scale, seed=1), ()
        )
        low = 1 - 2.0**-20
        assert exact_s4 * low <= got <= exact_s4 * (1 + 1e-5), (got, exact_s4)
        assert largest * low <= got, (got, largest)


@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize("kind", ["rank1", "flat", "steep", "noise"])
def test_spec_stored_values_stay_below_the_limit(scaling: str, kind: str) -> None:
    """Do a test of the scales: each stored fp16 tensor is below 2^14, at each scale.

    The default scaling stores no residual R̂.
    """
    names = {"X0", "A", "B", "X"} | ({"R"} if scaling == "robust" else set())
    for scale in (1e-30, 1e-8, 1.0, 1e8, 1e30):
        G = torch.stack([shaped(kind, 48, 160, scale, seed=seed) for seed in (2, 3)])
        trace: list = []
        out = spec.ns_fp16(G, SCHEDULES[scaling], trace=trace, scaling=scaling)
        assert torch.isfinite(out).all(), (scaling, kind, scale)
        assert {name for _, name, _, _ in trace} == names
        worst = max(trace, key=lambda entry: entry[3])
        assert worst[3] < STORE_LIMIT, (scaling, kind, scale, worst)


@pytest.mark.parametrize("scaling", SCALINGS)
def test_spec_accuracy_on_the_cpu(scaling: str) -> None:
    """Do a test of the specification with fp32 GEMM sums against the fp64 iteration."""
    generator = torch.Generator().manual_seed(4)
    G = torch.randn(3, 96, 256, generator=generator) * 1e-3
    error = relative_errors(spec_bits(G, scaling), exact(G, scaling))
    assert float(error.max()) < ERROR_LIMITS[scaling]


def test_spec_default_norm_adds_in_the_fixed_order() -> None:
    """Do a test of the fp64 norm of the default scaling (item D1 of the spec).

    The pairs of a chunk add first, then the lanes of the chunk sums. A square of 1
    and four squares of 2^-54 show the order: an add of 1 and 2^-54 gives 1, but the
    four small squares add to 2^-52 before they meet 1. The large case has more chunks
    than lanes. A NaN gives a NaN sum and does not change the maximum.
    """
    pairs = torch.tensor([1.0, 0.0, 0.0, 0.0] + [2.0**-27] * 4 + [0.0] * 4088)
    _, total = spec._default_norm(pairs)
    assert total == 1.0 + 2.0**-52
    generator = torch.Generator().manual_seed(5)
    values = torch.randn(4096 * 1027 + 17, generator=generator) * 1e-3
    maximum, total = spec._default_norm(values)
    reference = float(values.double().square().sum())
    assert maximum == float(values.abs().max())
    assert abs(total - reference) <= 1e-12 * reference
    values[3] = float("nan")
    maximum_nan, total_nan = spec._default_norm(values)
    assert maximum_nan == maximum and math.isnan(total_nan)
    with pytest.raises(ValueError, match="scaling must be one of"):
        spec.ns_fp16(values[:16].view(4, 4), ns16.CLIENT_5, scaling="other")


def test_spec_residual_steps_keep_r_in_the_first_steps() -> None:
    """Do a test of the residual steps k of the specification.

    k = 3 gives the preset bits. With k = 3 the prologue and the steps 1 and 2 make
    R̂, and step 3 reads it but makes none. k = 0 has no R̂. The default scaling
    refuses k.
    """
    G = shaped("noise", 24, 40, 1.0, seed=6)
    robust = SCHEDULES["robust"]
    preset = spec.ns_fp16(G, robust, scaling="robust")
    explicit = spec.ns_fp16(G, robust, scaling="robust", residual_steps=3)
    assert torch.equal(preset, explicit)
    assert not torch.equal(
        preset, spec.ns_fp16(G, robust, scaling="robust", residual_steps=6)
    )
    for residual_steps, r_steps in ((3, [0, 1, 2]), (1, [0]), (0, [])):
        trace: list = []
        spec.ns_fp16(
            G, robust, trace=trace, scaling="robust", residual_steps=residual_steps
        )
        assert [step for _, name, step, _ in trace if name == "R"] == r_steps
    with pytest.raises(ValueError, match="residual_steps"):
        spec.ns_fp16(G, ns16.CLIENT_5, scaling="default", residual_steps=0)
    with pytest.raises(ValueError, match="residual_steps"):
        spec.ns_fp16(G, robust, scaling="robust", residual_steps=7)


@pytest.mark.parametrize("name", LONG_SCHEDULES)
def test_spec_long_schedule_has_the_split_in_each_step_by_default(name: str) -> None:
    """Do a test of the preset of CERT7 and CERT8: R̂ in the prologue and in each step.

    The preset gives the bits of k = the steps, and k = 4 gives other bits. The last
    step writes R̂′ only with the split in each step.
    """
    G = shaped("noise", 24, 40, 1.0, seed=6)
    schedule = LONG_SCHEDULES[name]
    steps = len(schedule)
    trace: list = []
    preset = spec.ns_fp16(G, schedule, trace=trace, scaling="robust")
    assert [step for _, kind, step, _ in trace if kind == "R"] == list(range(steps + 1))
    explicit = spec.ns_fp16(G, schedule, scaling="robust", residual_steps=steps)
    assert torch.equal(preset, explicit)
    assert not torch.equal(
        preset, spec.ns_fp16(G, schedule, scaling="robust", residual_steps=4)
    )
    with pytest.raises(ValueError, match="residual_steps"):
        spec.ns_fp16(G, schedule, scaling="robust", residual_steps=steps + 1)


@pytest.mark.parametrize("name", LONG_SCHEDULES)
@pytest.mark.parametrize("kind", ["rank1", "flat", "steep", "noise"])
def test_spec_long_schedule_stored_values_stay_below_the_limit(
    kind: str, name: str
) -> None:
    """Do a test of the scales of CERT7 and CERT8: each fp16 tensor is below 2^14."""
    schedule = LONG_SCHEDULES[name]
    for scale in (1e-30, 1e-8, 1.0, 1e8, 1e30):
        G = torch.stack([shaped(kind, 48, 160, scale, seed=seed) for seed in (2, 3)])
        trace: list = []
        out = spec.ns_fp16(G, schedule, trace=trace, scaling="robust")
        assert torch.isfinite(out).all(), (kind, scale)
        assert {tensor for _, tensor, _, _ in trace} == {"X0", "R", "A", "B", "X"}
        x_steps = {step for _, tensor, step, _ in trace if tensor == "X"}
        assert x_steps == set(range(1, len(schedule) + 1))
        worst = max(trace, key=lambda entry: entry[3])
        assert worst[3] < STORE_LIMIT, (kind, scale, worst)


@pytest.mark.parametrize("name", LONG_SCHEDULES)
@pytest.mark.parametrize("residual_steps", [None, 4])
def test_spec_long_schedule_accuracy_on_the_cpu(
    residual_steps: int | None, name: str
) -> None:
    """Do a test of CERT7 and CERT8 in the specification against the fp64 iteration.

    The split in each step (the preset) is more accurate than 4 residual steps on a
    steep spectrum, where the long schedules lift the noise of the fp16 store most.
    """
    generator = torch.Generator().manual_seed(4)
    G = torch.randn(3, 96, 256, generator=generator) * 1e-3
    schedule = LONG_SCHEDULES[name]
    out = spec.ns_fp16(G, schedule, scaling="robust", residual_steps=residual_steps)
    error = relative_errors(out, exact(G, "robust", schedule))
    assert float(error.max()) < ERROR_LIMITS["robust"]
    steep = shaped("steep", 128, 512, 1.0, seed=7)
    errors = [
        float(
            relative_errors(
                spec.ns_fp16(steep, schedule, scaling="robust", residual_steps=k),
                exact(steep, "robust", schedule),
            )
        )
        for k in (len(schedule), 4, 3)
    ]
    assert errors[0] < errors[1] < errors[2], errors


# ── GPU: the input checks ───────────────────────────────────────────────────


@pytest.mark.gpu
def test_bad_cuda_inputs_give_a_value_error(device: torch.device) -> None:
    """Do a test of each input rule of ``orthogonalize_fp16`` on a CUDA device."""
    good = torch.randn(2, 8, 16, device=device)
    with pytest.raises(ValueError, match="2 or 3 dimensions"):
        ns16.orthogonalize_fp16(torch.randn(2, 2, 8, 16, device=device))
    with pytest.raises(ValueError, match="fp32, bf16 or fp16"):
        ns16.orthogonalize_fp16(good.double())
    with pytest.raises(ValueError, match="batch of 0"):
        ns16.orthogonalize_fp16(torch.randn(0, 8, 16, device=device))
    with pytest.raises(ValueError, match="at least one row"):
        ns16.orthogonalize_fp16(torch.randn(2, 0, 16, device=device))
    with pytest.raises(ValueError, match="sm_budget must be at least 1"):
        ns16.orthogonalize_fp16(good, sm_budget=0)
    with pytest.raises(ValueError, match="out_dtype"):
        ns16.orthogonalize_fp16(good, out_dtype=torch.float64)
    with pytest.raises(ValueError, match="'default' or 'robust', got 'other'"):
        ns16.orthogonalize_fp16(good, scaling="other")
    with pytest.raises(ValueError, match="gemm must be one of"):
        ns16.orthogonalize_fp16(good, gemm="cublas")
    bad_steps = "residual_steps must be an int from 0 to 6"
    for bad in (-1, 7, 2.0, True):
        with pytest.raises(ValueError, match=bad_steps):
            ns16.orthogonalize_fp16(good, scaling="robust", residual_steps=bad)
        with pytest.raises(ValueError, match=bad_steps):
            build_plan([(8, 16, 2)], scaling="robust", residual_steps=bad)
    with pytest.raises(ValueError, match="option of the robust scaling"):
        ns16.orthogonalize_fp16(good, residual_steps=0)
    with pytest.raises(ValueError, match="option of the robust scaling"):
        build_plan([(8, 16, 2)], residual_steps=6)
    with pytest.raises(ValueError, match="torch.Tensor"):
        ns16.orthogonalize_fp16([[1.0]])


@pytest.mark.gpu
def test_bad_grouped_inputs_give_a_value_error(device: torch.device) -> None:
    """Do a test of the input checks of a call of the grouped plan."""
    plan = build_plan([(64, 128, 2)], device=device)
    good = torch.randn(2, 64, 128, device=device)
    with pytest.raises(ValueError, match="1 shape groups, got 2 inputs"):
        plan([good, good])
    with pytest.raises(ValueError, match="does not match"):
        plan([good.bfloat16()])
    with pytest.raises(ValueError, match="does not match"):
        plan([good[:, :32]])
    with pytest.raises(ValueError, match="torch.Tensor"):
        plan([None])


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_a_device_before_sm90_gives_a_value_error(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, scaling: str
) -> None:
    """Do a test of the device rule: each scaling needs sm_90, with no fallback."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (8, 0))
    with pytest.raises(ValueError, match="sm_80.*192 x 512"):
        build_plan([(192, 512, 2)], scaling=scaling, device=device)
    with pytest.raises(ValueError, match="wgmma instructions of sm_90"):
        ns16.orthogonalize_fp16(torch.randn(2, 8, 16, device=device), scaling=scaling)


# ── GPU: the bits and the error ─────────────────────────────────────────────


@pytest.mark.gpu
def test_default_is_the_preset_scaling(device: torch.device) -> None:
    """Do a test of the preset scaling and gemm, and of the attributes of each scaling.

    No argument gives the default scaling and gemm="auto". The robust scaling gives
    other bits. The plan of the default scaling has no fp8 buffer: its fp8 arena is a
    placeholder.
    """
    G = momentum_like(2, 192, 512, seed=27)
    preset = ns16.orthogonalize_fp16(G).clone()
    assert_same_layout_bits(preset, ns16.orthogonalize_fp16(G, scaling="default"))
    robust = ns16.orthogonalize_fp16(G, scaling="robust")
    assert not torch.equal(preset, robust)
    assert next(reversed(ns16._SINGLE_PLANS.values())).gemm == "auto"
    plan = build_plan([(192, 512, 2)], device=device)
    assert plan.gemm == "auto" and plan._plan.gemm == "auto"
    assert plan.scaling == "default" and plan.schedule == ns16.CLIENT_5
    assert plan.arena8.numel() == carve([])[1]
    robust_plan = build_plan([(192, 512, 2)], scaling="robust", device=device)
    assert robust_plan.scaling == "robust"
    assert robust_plan.residual_steps == robust_plan._plan.residual_steps == 3
    assert ns16_tiles.PRESET_RESIDUAL_STEPS == spec.PRESET_RESIDUAL_STEPS == 3
    assert plan.residual_steps is None and plan._plan.residual_steps == 0
    assert robust_plan.schedule == ns16.CERT6_ROBUST
    assert robust_plan.arena8.numel() > carve([])[1]


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize("case", WORKLOAD_CASES, ids=_case_id)
def test_workload_shapes_give_the_spec_bits(
    case: tuple[int, int, int], scaling: str
) -> None:
    """Do a test of each workload shape group at its smallest and largest batch.

    The kernel runs the full batch, and the specification a sample of its matrices.
    """
    rows, cols, batch = case
    G = momentum_like(batch, rows, cols, seed=1)
    out = ns16.orthogonalize_fp16(G, scaling=scaling)
    indices = [batch - 1] if rows * cols > 2**24 else None
    check_samples(G, out, scaling, indices=indices)


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize(
    "case",
    [
        (300, 700, 2),
        (700, 300, 2),
        (100, 130, 3),
        (511, 129, 2),
        (1, 64, 2),
        (7, 9, 2),
        (520, 1000, 2),
        (528, 1000, 2),
        (1000, 1504, 1),
        (64, 64, 3),
        (512, 512, 2),
        (1024, 1024, 2),
    ],
    ids=_case_id,
)
def test_partial_tiles_and_square_groups(
    case: tuple[int, int, int], scaling: str
) -> None:
    """Do a test of partial tiles, tiny matrices, square groups and the two classes.

    520 × 1000 has m = 8 modulo 16: a TMA group of the default scaling and a pointer
    group of the robust scaling. 528 × 1000 and 1000 × 1504 are TMA groups with a
    partial last tile.
    """
    rows, cols, batch = case
    G = momentum_like(batch, rows, cols, seed=2)
    out = ns16.orthogonalize_fp16(G, scaling=scaling)
    check_samples(G, out, scaling)


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_the_classes_of_the_tma_rule(device: torch.device, scaling: str) -> None:
    """Do a test of the class of each group, and of the slot limit of 4 (m, n) pairs.

    1000 × 528 is the transpose of 528 × 1000, thus the two share one slot. With the
    default scaling, m of a TMA group is a multiple of 8, thus 520 × 1000 takes a slot
    and 1536 × 512 is a fifth (m, n) pair. With the robust scaling, m is a multiple of
    16 (the fp8 rows of R̂ᵀ), thus 2048 × 2048 is the fifth pair.
    """
    groups = [
        (520, 1000, 1),
        (528, 1000, 1),
        (1000, 528, 1),
        (512, 512, 1),
        (1024, 1024, 1),
        (1536, 512, 1),
        (2048, 192, 1),
        (2048, 2048, 1),
    ]
    plan = build_plan(groups, scaling=scaling, device=device, gemm="triton")
    tma, ptr = "tma", "ptr"
    expected = {
        "default": [tma, tma, tma, tma, tma, ptr, ptr, ptr],
        "robust": [ptr, tma, tma, tma, tma, tma, ptr, ptr],
    }[scaling]
    assert list(plan.classes.values()) == expected
    assert plan._plan.num_slots == 4
    inputs = make_inputs(groups, seed=26)
    for G, out in zip(inputs, plan(inputs), strict=True):
        check_samples(G, out, scaling)


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize("kind", list(DTYPES))
def test_each_input_dtype_gives_the_spec_bits(kind: str, scaling: str) -> None:
    """Do a test of fp32, bf16 and fp16 inputs, in one group and in a grouped plan."""
    groups = [(192, 512, 3), (2048, 1408, 1)]
    inputs = make_inputs(groups, seed=3, dtype=DTYPES[kind])
    singles = [ns16.orthogonalize_fp16(G, scaling=scaling) for G in inputs]
    for G, out in zip(inputs, singles, strict=True):
        check_samples(G, out, scaling)
    plan = build_plan(groups, g_dtype=DTYPES[kind], scaling=scaling)
    for actual, wanted in zip(plan(inputs), singles, strict=True):
        assert_same_layout_bits(actual, wanted)


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize("out_kind", ["fp16", "bf16"])
def test_each_output_dtype_is_the_rounded_fp32_output(
    out_kind: str, scaling: str
) -> None:
    """Do a test of out_dtype fp16 and bf16: the fp32 output, rounded to nearest.

    The fp32 output of the default scaling is an fp16 value times a power of two,
    thus its fp16 output is exact for each entry of 2^-14 or more.
    """
    out_dtype = DTYPES[out_kind]
    for rows, cols, batch in [(192, 512, 3), (2048, 1408, 1)]:
        G = momentum_like(batch, rows, cols, seed=4)
        full = ns16.orthogonalize_fp16(G, scaling=scaling)
        rounded = ns16.orthogonalize_fp16(G, scaling=scaling, out_dtype=out_dtype)
        assert_same_layout_bits(rounded, full.to(out_dtype))
        assert_same_layout_bits(rounded[0], spec_bits(G[0], scaling, out_dtype))
        if scaling == "default" and out_kind == "fp16":
            normal = full.abs() >= 2.0**-14
            assert torch.equal(rounded.float()[normal], full[normal])


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize("power", [0.0, 0.5, 1.0])
def test_error_against_fp64_on_the_workload_groups(scaling: str, power: float) -> None:
    """Do a test of the error bound on each workload group for three column profiles."""
    groups = [(rows, cols, min(2, batches[0])) for (rows, cols), batches in WORKLOAD]
    inputs = [
        momentum_like(batch, rows, cols, seed=6 + index, power=power)
        for index, (rows, cols, batch) in enumerate(groups)
    ]
    outputs = build_plan(groups, scaling=scaling)(inputs)
    for (rows, cols, _), G, out in zip(groups, inputs, outputs, strict=True):
        assert torch.isfinite(out).all()
        error = float(relative_errors(out, exact(G, scaling)).max())
        assert error < ERROR_LIMITS[scaling], f"{rows}x{cols}: error {error:.2e}"


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize("input_kind", ["fp32", "bf16"])
@pytest.mark.parametrize("shape", [(192, 2048), (512, 512)], ids=_case_id)
def test_stress_matrices_stay_finite_and_isolated(
    shape: tuple[int, int], input_kind: str, scaling: str
) -> None:
    """Do a test of the stress matrices: the bits, finite, bounded, isolated.

    Each special matrix S goes into a stack [S, a, b, S] with two ordinary matrices.
    The stack has the bits of the specification, a and b keep the bits of a stack of
    their own, each output is finite, and its error against fp64 is at most 0.5. A
    zero matrix gives zeros. With the default scaling, the matrices of rank 1 have an
    error near 0.1 (measured: 9.8e-2): the fp16 rounding of X adds small singular
    values, which the five steps of CLIENT_5 multiply by approximately 485.
    """
    rows, cols = shape
    ordinary = momentum_like(2, rows, cols, seed=7)
    if input_kind == "bf16":
        ordinary = ordinary.bfloat16().float()
    alone = ns16.orthogonalize_fp16(ordinary, scaling=scaling).clone()
    for label, special in stress_cases(rows, cols, seed=8).items():
        if input_kind == "bf16":
            special = special.bfloat16().float()
        G = torch.stack([special, ordinary[0], ordinary[1], special])
        assert torch.isfinite(G).all(), label
        out = ns16.orthogonalize_fp16(G, scaling=scaling)
        assert_same_layout_bits(out[1:3], alone)
        assert_same_layout_bits(out[:1], spec_bits(G[:1], scaling))
        assert torch.isfinite(out).all(), label
        reference = exact(G[:1], scaling)[0]
        norm = float(torch.linalg.vector_norm(reference))
        if norm == 0.0:
            assert float(out[0].abs().max()) == 0.0, label
        else:
            error = float(torch.linalg.vector_norm(out[0].double() - reference)) / norm
            assert error <= 0.5, f"{label}: error {error:.2e}"


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_nan_and_inf_matrices_stay_isolated(scaling: str) -> None:
    """Do a test of a NaN, an inf and a zero matrix in one stack.

    The NaN and the inf matrix give NaN, the zero matrix gives zeros, the other
    matrices keep their bits, and the stack has the bits of the specification.
    """
    for rows, cols in [(192, 512), (1408, 2048)]:
        G = momentum_like(6, rows, cols, seed=9)
        alone = ns16.orthogonalize_fp16(G[[1, 4]], scaling=scaling).clone()
        G[0, 5, 7] = float("nan")
        G[2, 3, 3] = float("inf")
        G[3] = 0.0
        G[5, 1, 1] = float("-inf")
        out = ns16.orthogonalize_fp16(G, scaling=scaling)
        assert torch.isnan(out[0]).all() and torch.isnan(out[2]).all()
        assert torch.isnan(out[5]).all()
        assert torch.equal(out[3], torch.zeros_like(out[3]))
        assert_same_layout_bits(out[[1, 4]], alone)
        assert_same_layout_bits(out, spec_bits(G, scaling))


@pytest.mark.gpu
@pytest.mark.parametrize("partition", [True, False])
@pytest.mark.parametrize("scaling", SCALINGS)
def test_sm_budgets_give_the_same_bits(
    device: torch.device, scaling: str, partition: bool
) -> None:
    """Do a test of the budgets None, 7 and the SM count on a plan of two classes."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    groups = [(128, 512, 64), (1408, 2048, 2), (200, 520, 3)]
    inputs = make_inputs(groups, seed=10)
    results = []
    for budget in (None, 7, sms):
        plan = build_plan(
            groups,
            scaling=scaling,
            sm_budget=budget,
            device=device,
            partition=partition,
        )
        results.append([out.clone() for out in plan(inputs)])
    for result in results[1:]:
        for actual, expected in zip(result, results[0], strict=True):
            assert_same_layout_bits(actual, expected)
    for G, out in zip(inputs, results[1], strict=True):
        check_samples(G, out, scaling, indices=[G.shape[0] - 1])


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_other_tiles_give_the_same_bits(
    monkeypatch: pytest.MonkeyPatch, scaling: str
) -> None:
    """Do a test of different tiles, warps, stages and grids: the bits stay."""
    groups = [(192, 512, 3), (1408, 2048, 1)]
    inputs = make_inputs(groups, seed=11)
    triton = dict(scaling=scaling, gemm="triton")
    expected = [out.clone() for out in build_plan(groups, **triton)(inputs)]
    monkeypatch.setattr(ns16, "_PTR_TILES", (32, 32, 64, 64, 32, 4, 0))
    monkeypatch.setattr(ns16, "_TMA_TILES", (128, 64, 128, 128, 64, 4, 2))
    monkeypatch.setattr(ns16, "_PRO_TILE", (32, 128))
    monkeypatch.setattr(ns16, "_GEMM_WARPS", 4)
    monkeypatch.setattr(ns16, "_NUM_STAGES", 2)
    monkeypatch.setattr(ns16, "_STREAMING_TILE_LOOP", True)
    monkeypatch.setattr(ns16, "_PTR_GEMM_TILE_LOOP", False)
    monkeypatch.setattr(ns16, "_TMA_GEMM_TILE_LOOP", True)
    actuals = build_plan(groups, **triton)(inputs)
    for actual, wanted in zip(actuals, expected, strict=True):
        assert_same_layout_bits(actual, wanted)


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_strided_inputs_give_the_bits_of_contiguous_inputs(
    device: torch.device, scaling: str
) -> None:
    """Do a test of views: transposed, sliced, and with an offset that is not 16."""
    base = momentum_like(4, 192, 1024, seed=12)
    for view in (
        base.mT,
        base[:, :, ::2],
        base[1:3],
        base[:, :, 1:513],
        base[0, :, 3:515],
    ):
        expected = ns16.orthogonalize_fp16(view.contiguous(), scaling=scaling)
        assert_same_layout_bits(
            ns16.orthogonalize_fp16(view, scaling=scaling), expected
        )
    groups = [(192, 1024, 4), (1024, 192, 4)]
    plan = build_plan(groups, scaling=scaling, device=device)
    contiguous = [base, base.mT.contiguous()]
    expected = [out.clone() for out in plan(contiguous)]
    for actual, wanted in zip(plan([base, base.mT]), expected, strict=True):
        assert_same_layout_bits(actual, wanted)


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_compiled_levels_disable_fusion_and_use_wgmma(
    device: torch.device, scaling: str
) -> None:
    """Do a test of the compiled levels: no FP fusion, and each product on wgmma.

    The accumulator bits of a chain depend on the instruction family: an update tile
    of fewer than 64 rows compiles to mma.sync and gives other bits. Thus each update
    level of the two classes must have the wgmma instructions: fp8 and fp16 with the
    robust scaling and the split in each step, fp16 only with the default scaling.
    """
    options = dict(residual_steps=6) if scaling == "robust" else {}
    plan = build_plan(
        SMALL_GROUPS, scaling=scaling, device=device, gemm="triton", **options
    )
    plan(make_inputs(SMALL_GROUPS, seed=13))
    launches = [
        launch for key in plan._plan._launches for launch in plan._plan._launches[key]
    ]
    assert len(launches) == 3 + 3 * len(SCHEDULES[scaling])
    for launch in launches:
        assert launch.compiled.metadata.enable_fp_fusion is False
        if launch.phase == ns16.PHASE_UPDATE:
            ptx = launch.compiled.asm["ptx"]
            assert "wgmma.mma_async" in ptx and "mma.sync" not in ptx, launch.level
            assert (".e4m3.e4m3" in ptx) == (scaling == "robust"), launch.level


# ── GPU: the residual steps of the robust scaling ───────────────────────────


@pytest.mark.gpu
@pytest.mark.parametrize("residual_steps", RESIDUAL_STEPS)
def test_residual_steps_give_the_spec_bits(
    device: torch.device, residual_steps: int
) -> None:
    """Do a test of k residual steps in the two Triton classes and in a single call.

    1408 × 2048 is a TMA group, and the other groups are pointer groups. Each group
    gives the bits of the specification with the same k, for the fp32 and the bf16
    output.
    """
    inputs = make_inputs(SMALL_GROUPS, seed=60)
    options = dict(scaling="robust", residual_steps=residual_steps, gemm="triton")
    for out_dtype in (torch.float32, torch.bfloat16):
        plan = build_plan(SMALL_GROUPS, device=device, out_dtype=out_dtype, **options)
        assert set(plan.classes.values()) == {"ptr", "tma"}
        for G, out in zip(inputs, plan(inputs), strict=True):
            last = G.shape[0] - 1
            wanted = spec_bits(G[last], "robust", out_dtype, residual_steps)
            assert_same_layout_bits(out[last], wanted)
    single = ns16.orthogonalize_fp16(inputs[2], **options)
    assert_same_layout_bits(
        single[0], spec_bits(inputs[2][0], "robust", residual_steps=residual_steps)
    )


@pytest.mark.gpu
def test_residual_steps_select_the_fp8_levels(device: torch.device) -> None:
    """Do a test of the compiled levels of k = 2: only the update levels of the steps
    1 and 2 have the fp8 chain. k = 3 gives the bits of the preset plan."""
    inputs = make_inputs(SMALL_GROUPS, seed=62)
    plan = build_plan(
        SMALL_GROUPS, scaling="robust", residual_steps=2, device=device, gemm="triton"
    )
    plan(inputs)
    launches = [
        launch for key in plan._plan._launches for launch in plan._plan._launches[key]
    ]
    updates = [launch for launch in launches if launch.phase == ns16.PHASE_UPDATE]
    assert len(updates) == 6
    for launch in updates:
        step = (launch.level - ns16.FIRST_GEMM_LEVEL) // 3
        ptx = launch.compiled.asm["ptx"]
        assert (".e4m3.e4m3" in ptx) == (step < 2), launch.level
    explicit = build_plan(
        SMALL_GROUPS, scaling="robust", residual_steps=3, device=device
    )
    preset = build_plan(SMALL_GROUPS, scaling="robust", device=device)
    for actual, wanted in zip(explicit(inputs), preset(inputs), strict=True):
        assert_same_layout_bits(actual, wanted)


# ── GPU: the long schedules CERT7_ROBUST and CERT8_ROBUST ───────────────────


@pytest.mark.gpu
@pytest.mark.parametrize("name", LONG_SCHEDULES)
def test_long_schedule_plan_has_its_steps_and_the_split_in_each(
    device: torch.device, name: str
) -> None:
    """Do a test of the attributes and the compiled levels of a CERT7 or CERT8 plan.

    The preset residual steps are the steps S, the plan has 3 + 3·S levels, and each
    update level has the fp8 chain on wgmma. A single call keeps one cached plan for
    each schedule, and a schedule of lists has the key of its tuple.
    """
    schedule = LONG_SCHEDULES[name]
    steps = len(schedule)
    plan = build_plan(
        SMALL_GROUPS, scaling="robust", schedule=schedule, device=device, gemm="triton"
    )
    assert plan.schedule == plan._plan.schedule == schedule
    assert plan.residual_steps == plan._plan.residual_steps == steps
    plan(make_inputs(SMALL_GROUPS, seed=70))
    launches = [
        launch for key in plan._plan._launches for launch in plan._plan._launches[key]
    ]
    assert len(launches) == 3 + 3 * steps
    for launch in launches:
        if launch.phase == ns16.PHASE_UPDATE:
            ptx = launch.compiled.asm["ptx"]
            assert "wgmma.mma_async" in ptx and "mma.sync" not in ptx, launch.level
            assert ".e4m3.e4m3" in ptx, launch.level
    G = momentum_like(2, 192, 512, seed=71)
    six = ns16.orthogonalize_fp16(G, scaling="robust").clone()
    longer = ns16.orthogonalize_fp16(G, scaling="robust", schedule=schedule).clone()
    assert not torch.equal(six, longer)
    count = len(ns16._SINGLE_PLANS)
    as_lists = [list(step) for step in schedule]
    again = ns16.orthogonalize_fp16(G, scaling="robust", schedule=as_lists)
    assert len(ns16._SINGLE_PLANS) == count
    assert_same_layout_bits(again, longer)


@pytest.mark.gpu
@pytest.mark.parametrize("name", LONG_SCHEDULES)
@pytest.mark.parametrize("residual_steps", [None, 4])
def test_long_schedule_gives_the_spec_bits_in_each_class(
    device: torch.device, residual_steps: int | None, name: str
) -> None:
    """Do a test of CERT7 and CERT8 in the two Triton classes and in a single call.

    1408 × 2048 is a TMA group, and the other groups are pointer groups. Each group
    gives the bits of the specification with the same schedule and k, for the fp32 and
    the bf16 output. The preset k also obeys the error bound of the robust scaling.
    """
    schedule = LONG_SCHEDULES[name]
    inputs = make_inputs(SMALL_GROUPS, seed=72)
    options = dict(
        scaling="robust",
        schedule=schedule,
        residual_steps=residual_steps,
        gemm="triton",
    )
    for out_dtype in (torch.float32, torch.bfloat16):
        plan = build_plan(SMALL_GROUPS, device=device, out_dtype=out_dtype, **options)
        assert set(plan.classes.values()) == {"ptr", "tma"}
        for G, out in zip(inputs, plan(inputs), strict=True):
            last = G.shape[0] - 1
            wanted = spec_bits(G[last], "robust", out_dtype, residual_steps, schedule)
            assert_same_layout_bits(out[last], wanted)
    single = ns16.orthogonalize_fp16(inputs[2], **options)
    wanted = spec_bits(inputs[2][0], "robust", torch.float32, residual_steps, schedule)
    assert_same_layout_bits(single[0], wanted)
    if residual_steps is None:
        for G in inputs:
            out = ns16.orthogonalize_fp16(G, scaling="robust", schedule=schedule)
            check_samples(G, out, "robust", indices=[0], schedule=schedule)


@pytest.mark.gpu
@pytest.mark.parametrize("name", LONG_SCHEDULES)
@pytest.mark.parametrize("power", [0.0, 0.5, 1.0])
def test_long_schedule_error_against_fp64_on_the_workload_groups(
    power: float, name: str
) -> None:
    """Do a test of the error bound of CERT7 and CERT8 on each workload group."""
    schedule = LONG_SCHEDULES[name]
    groups = [(rows, cols, min(2, batches[0])) for (rows, cols), batches in WORKLOAD]
    inputs = [
        momentum_like(batch, rows, cols, seed=73 + index, power=power)
        for index, (rows, cols, batch) in enumerate(groups)
    ]
    outputs = build_plan(groups, scaling="robust", schedule=schedule)(inputs)
    for (rows, cols, _), G, out in zip(groups, inputs, outputs, strict=True):
        assert torch.isfinite(out).all()
        error = float(relative_errors(out, exact(G, "robust", schedule)).max())
        assert error < ERROR_LIMITS["robust"], f"{rows}x{cols}: error {error:.2e}"


@pytest.mark.gpu
@pytest.mark.parametrize("name", LONG_SCHEDULES)
@pytest.mark.parametrize("shape", [(192, 2048), (512, 512)], ids=_case_id)
def test_long_schedule_stress_matrices_stay_finite_and_isolated(
    shape: tuple[int, int], name: str
) -> None:
    """Do a test of the stress matrices with CERT7 and CERT8: bits, finite, isolated.

    The test of the stress matrices of each scaling, with the schedule and its preset
    (the split in each step). On the CPU spec, the matrices of rank 1 get an error
    near 7.3e-3 with CERT6, 1.9e-2 with CERT7 and 4.1e-2 with CERT8: the longer
    schedules lift the fp16 noise of the null directions more.
    """
    schedule = LONG_SCHEDULES[name]
    rows, cols = shape
    ordinary = momentum_like(2, rows, cols, seed=74)
    alone = ns16.orthogonalize_fp16(
        ordinary, scaling="robust", schedule=schedule
    ).clone()
    for label, special in stress_cases(rows, cols, seed=75).items():
        G = torch.stack([special, ordinary[0], ordinary[1], special])
        out = ns16.orthogonalize_fp16(G, scaling="robust", schedule=schedule)
        assert_same_layout_bits(out[1:3], alone)
        wanted = spec_bits(G[:1], "robust", schedule=schedule)
        assert_same_layout_bits(out[:1], wanted)
        assert torch.isfinite(out).all(), label
        reference = exact(G[:1], "robust", schedule)[0]
        norm = float(torch.linalg.vector_norm(reference))
        if norm == 0.0:
            assert float(out[0].abs().max()) == 0.0, label
        else:
            error = float(torch.linalg.vector_norm(out[0].double() - reference)) / norm
            assert error <= 0.5, f"{label}: error {error:.2e}"


# ── GPU: the grouped plan of a wave ─────────────────────────────────────────


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_grouped_plan_of_the_workload_groups(
    device: torch.device, scaling: str
) -> None:
    """Do a test of all workload groups in one plan, two calls with new values.

    Each group gives the bits of a plan of its own, thus the result of a group does
    not depend on the other groups.
    """
    groups = [(rows, cols, min(batches)) for (rows, cols), batches in WORKLOAD]
    triton = dict(scaling=scaling, device=device, gemm="triton")
    plan = build_plan(groups, **triton)
    assert plan._plan.num_slots == 3
    for seed in (14, 114):
        inputs = make_inputs(groups, seed=seed)
        outputs = [out.clone() for out in plan(inputs)]
        for group, G, out in zip(groups, inputs, outputs, strict=True):
            alone = build_plan([group], **triton)([G])[0]
            assert_same_layout_bits(out, alone)
    small = [
        index for index, (rows, cols, _) in enumerate(groups) if rows * cols < 2**22
    ]
    for index in small:
        check_samples(inputs[index], outputs[index], scaling, indices=[0])


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_two_plans_of_one_step(device: torch.device, scaling: str) -> None:
    """Do a test of two waves: two plans that run one after the other on one stream.

    Each plan keeps its outputs after the call of the other plan.
    """
    first_groups = [(1408, 2048, 4), (128, 512, 16)]
    second_groups = [(2048, 1408, 4), (192, 512, 16), (2048, 192, 8)]
    first = build_plan(first_groups, scaling=scaling, device=device)
    second = build_plan(second_groups, scaling=scaling, device=device)
    first_inputs = make_inputs(first_groups, seed=15)
    second_inputs = make_inputs(second_groups, seed=16)
    first_outputs = first(first_inputs)
    second_outputs = second(second_inputs)
    pairs = [(first_inputs, first_outputs), (second_inputs, second_outputs)]
    for inputs, outputs in pairs:
        for G, out in zip(inputs, outputs, strict=True):
            check_samples(G, out, scaling, indices=[1])


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_cuda_graph_replay_gives_the_eager_bits(
    device: torch.device, scaling: str
) -> None:
    """Do a test of a captured call of the grouped plan and of ``orthogonalize_fp16``.

    A replay with new values in the same input tensors gives the bits of an eager
    call with these values. The graph holds the scratch of the plan, thus the eager
    call of the same cached plan comes after the replay.
    """
    plan = build_plan(SMALL_GROUPS, scaling=scaling, device=device)
    plan.warmup()
    inputs = make_inputs(SMALL_GROUPS, seed=17)
    single_input = momentum_like(4, 192, 512, seed=18)
    plan(inputs)
    ns16.orthogonalize_fp16(single_input, scaling=scaling)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = plan(inputs)
        single_output = ns16.orthogonalize_fp16(single_input, scaling=scaling)
    new_inputs = make_inputs(SMALL_GROUPS, seed=19)
    new_single = momentum_like(4, 192, 512, seed=20)
    for index, new_input in enumerate(new_inputs):
        inputs[index].copy_(new_input)
    single_input.copy_(new_single)
    graph.replay()
    replayed = [out.clone() for out in outputs]
    replayed_single = single_output.clone()
    fresh = build_plan(SMALL_GROUPS, scaling=scaling, device=device)
    for actual, wanted in zip(replayed, fresh(new_inputs), strict=True):
        assert_same_layout_bits(actual, wanted)
    assert_same_layout_bits(
        replayed_single, ns16.orthogonalize_fp16(new_single, scaling=scaling)
    )


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_no_host_sync_after_the_first_call(device: torch.device, scaling: str) -> None:
    """Do a test of the call paths under the sync debug mode, after the first call."""
    plan = build_plan(SMALL_GROUPS, scaling=scaling, device=device)
    plan.warmup()
    inputs = make_inputs(SMALL_GROUPS, seed=21)
    strided = momentum_like(3, 512, 192, seed=22).mT
    plan(inputs)
    ns16.orthogonalize_fp16(inputs[0], scaling=scaling)
    ns16.orthogonalize_fp16(strided, scaling=scaling)
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        outputs = [out.clone() for out in plan(inputs)]
        single = ns16.orthogonalize_fp16(inputs[0], scaling=scaling)
        single_strided = ns16.orthogonalize_fp16(strided, scaling=scaling)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert_same_layout_bits(single, outputs[0])
    contiguous = ns16.orthogonalize_fp16(strided.contiguous(), scaling=scaling)
    assert_same_layout_bits(single_strided, contiguous)


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_repeat_calls_are_deterministic(device: torch.device, scaling: str) -> None:
    """Do a test of two calls with one input: the scratch of a call starts again."""
    plan = build_plan(SMALL_GROUPS, scaling=scaling, device=device)
    inputs = make_inputs(SMALL_GROUPS, seed=23)
    first = [out.clone() for out in plan(inputs)]
    plan(make_inputs(SMALL_GROUPS, seed=24))
    for actual, wanted in zip(plan(inputs), first, strict=True):
        assert_same_layout_bits(actual, wanted)


# ── GPU: the WS levels ──────────────────────────────────────────────────────


def _ws_available() -> bool:
    """Give True on an sm_90 device with the Gluon API of Triton."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        import triton.experimental.gluon  # noqa: F401
    except ImportError:
        return False
    return True


needs_ws = pytest.mark.skipif(
    not _ws_available(), reason="the WS kernels run only on sm_90 with Gluon"
)
# One WS group of each orientation, of a small and a large m.
SMALL_WS = [(128, 512, 3), (192, 512, 2), (2048, 192, 2), (1408, 2048, 1)]


def assert_ws_bits(
    groups: list[tuple[int, int, int]],
    inputs: list[torch.Tensor],
    outputs: list[torch.Tensor],
    scaling: str,
    **kwargs: object,
) -> None:
    """Assert the bits of the Triton levels for each output, and of the spec.

    The Triton plan gets ``scaling`` and ``kwargs`` (g_dtype, out_dtype,
    residual_steps, schedule). The specification gets the last matrix of each group.
    """
    actual = [out.clone() for out in outputs]
    expected = build_plan(groups, scaling=scaling, gemm="triton", **kwargs)(inputs)
    residual_steps = kwargs.get("residual_steps")
    schedule = kwargs.get("schedule")
    for G, out, wanted in zip(inputs, actual, expected, strict=True):
        assert_same_layout_bits(out, wanted)
        last = G.shape[0] - 1
        wanted_last = spec_bits(G[last], scaling, out.dtype, residual_steps, schedule)
        assert_same_layout_bits(out[last], wanted_last)


def assert_ws_counters_zero(plan: ns16.GroupedNewtonSchulzFp16) -> None:
    """Assert that the claim counter and the done counter of the WS levels are zero."""
    assert plan._plan.ws.counters.tolist() == [0, 0]


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize("case", WORKLOAD_CASES, ids=_case_id)
def test_ws_workload_shapes_give_the_triton_bits(
    case: tuple[int, int, int], scaling: str
) -> None:
    """Do a test of each workload shape group at its smallest and largest batch."""
    plan = build_plan([case], gemm="ws", scaling=scaling)
    assert plan.classes == {0: "ws"}
    inputs = make_inputs([case], seed=31)
    assert_ws_bits([case], inputs, plan(inputs), scaling)
    assert_ws_counters_zero(plan)


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize(
    "groups",
    [
        [(320, 1040, 2), (1040, 320, 3)],
        [(192, 520, 3), (64, 72, 2)],
        [(512, 512, 2), (1024, 1024, 2), (64, 64, 3)],
        [(64, 1408, 4), (128, 128, 5), (256, 2056, 1)],
    ],
    ids=["partial", "no_hints", "square", "small"],
)
def test_ws_partial_tiles_and_square_groups(
    groups: list[tuple[int, int, int]], scaling: str
) -> None:
    """Do a test of partial tiles, square groups, odd k steps and no hints.

    m = 320 has partial row tiles and 5 k steps: with the robust scaling, the fp8
    chain ends with a half stage. m = 64 has one k step, thus only the half stage.
    n = 520, 72 and 2056 are not multiples of 16, thus the kernels read the sizes
    with no hint and the update epilogue uses slices of 32 rows.
    """
    plan = build_plan(groups, gemm="ws", scaling=scaling)
    assert set(plan.classes.values()) == {"ws"}
    long_sides = [max(rows, cols) for rows, cols, _ in groups]
    assert plan._plan.ws.hints == all(side % 16 == 0 for side in long_sides)
    inputs = make_inputs(groups, seed=32)
    assert_ws_bits(groups, inputs, plan(inputs), scaling)


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("scaling", SCALINGS)
def test_ws_tma_and_ptr_classes_in_one_level(scaling: str) -> None:
    """Do a test of a plan whose GEMM levels have WS, TMA and PTR tasks.

    m = 528 is not a multiple of 64 (TMA class), and m = 200 is not a multiple of 8
    (PTR class). Each GEMM level then has one WS launch and one Triton launch.
    """
    groups = [(528, 1000, 2), (200, 520, 2), (192, 512, 3), (1408, 2048, 2)]
    plan = build_plan(groups, gemm="ws", scaling=scaling)
    assert plan.classes == {0: "tma", 1: "ptr", 2: "ws", 3: "ws"}
    for seed in (33, 133):
        inputs = make_inputs(groups, seed=seed)
        assert_ws_bits(groups, inputs, plan(inputs), scaling)
        assert_ws_counters_zero(plan)


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize(
    "kind, out_kind", [("fp32", "fp16"), ("bf16", "bf16"), ("fp16", "fp32")]
)
def test_ws_input_and_output_dtypes(kind: str, out_kind: str, scaling: str) -> None:
    """Do a test of each input dtype and each output dtype of the last update."""
    dtypes = {"g_dtype": DTYPES[kind], "out_dtype": DTYPES[out_kind]}
    plan = build_plan(SMALL_WS, gemm="ws", scaling=scaling, **dtypes)
    inputs = make_inputs(SMALL_WS, seed=35, dtype=DTYPES[kind])
    assert_ws_bits(SMALL_WS, inputs, plan(inputs), scaling, **dtypes)


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("partition", [True, False])
@pytest.mark.parametrize("scaling", SCALINGS)
def test_ws_sm_budgets_give_the_same_bits(
    device: torch.device, scaling: str, partition: bool
) -> None:
    """Do a test of the budgets None, 7 and the SM count, two calls each.

    With a small grid each CTA claims many tasks, thus a claim error (a task done
    two times or not at all) changes the bits.
    """
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    inputs = make_inputs(SMALL_WS, seed=36)
    expected = [out.clone() for out in build_plan(SMALL_WS, scaling=scaling)(inputs)]
    for budget in (None, 7, sms):
        plan = build_plan(
            SMALL_WS,
            gemm="ws",
            scaling=scaling,
            sm_budget=budget,
            device=device,
            partition=partition,
        )
        for _ in range(2):
            for out, wanted in zip(plan(inputs), expected, strict=True):
                assert_same_layout_bits(out, wanted)
            assert_ws_counters_zero(plan)
        assert plan._plan.ws.grid_limit == min(plan.sm_budget, sms)
    for G, out in zip(inputs, expected, strict=True):
        check_samples(G, out, scaling, indices=[0])


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize("shape", [(192, 2048), (1408, 2048)], ids=_case_id)
def test_ws_stress_matrices_give_the_triton_bits(
    shape: tuple[int, int], scaling: str
) -> None:
    """Do a test of the stress matrices, a NaN, an inf and a zero matrix in one stack.

    The stack has the bits of the Triton plan, and the first matrix (zero) the bits
    of the specification.
    """
    rows, cols = shape
    cases = stress_cases(rows, cols, seed=37)
    special = momentum_like(3, rows, cols, seed=38)
    special[0, 5, 7] = float("nan")
    special[1, 3, 3] = float("inf")
    special[2, 1, 1] = float("-inf")
    G = torch.cat([torch.stack(list(cases.values())), special])
    group = [(rows, cols, G.shape[0])]
    out = build_plan(group, gemm="ws", scaling=scaling)([G])[0].clone()
    assert_same_layout_bits(out, build_plan(group, scaling=scaling)([G])[0])
    assert_same_layout_bits(out[:1], spec_bits(G[:1], scaling))
    assert torch.isnan(out[-3:]).all()


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("scaling", SCALINGS)
def test_ws_two_plans_of_one_step(device: torch.device, scaling: str) -> None:
    """Do a test of two WS wave plans that exist at the same time on one stream.

    Each plan has its own arenas and counters. The calls alternate, and the outputs
    of the first plan stay correct after a call of the second plan.
    """
    first_groups = [(1408, 2048, 2), (128, 512, 4)]
    second_groups = [(2048, 1408, 2), (192, 512, 3), (2048, 192, 2)]
    first = build_plan(first_groups, gemm="ws", scaling=scaling, device=device)
    second = build_plan(second_groups, gemm="ws", scaling=scaling, device=device)
    for seed in (39, 139):
        first_inputs = make_inputs(first_groups, seed=seed)
        second_inputs = make_inputs(second_groups, seed=seed + 1)
        first_outputs = first(first_inputs)
        second_outputs = second(second_inputs)
        assert_ws_bits(first_groups, first_inputs, first_outputs, scaling)
        assert_ws_bits(second_groups, second_inputs, second_outputs, scaling)
        assert_ws_counters_zero(first)
        assert_ws_counters_zero(second)


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("scaling", SCALINGS)
def test_ws_cuda_graph_replay_gives_the_eager_bits(
    device: torch.device, scaling: str
) -> None:
    """Do a test of a capture of two WS plans and of replays with new inputs."""
    first_groups = [(1408, 2048, 2), (128, 512, 4)]
    second_groups = [(2048, 192, 2), (192, 512, 3)]
    first = build_plan(first_groups, gemm="ws", scaling=scaling, device=device)
    second = build_plan(second_groups, gemm="ws", scaling=scaling, device=device)
    first_inputs = make_inputs(first_groups, seed=40)
    second_inputs = make_inputs(second_groups, seed=41)
    first(first_inputs)
    second(second_inputs)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        first_outputs = first(first_inputs)
        second_outputs = second(second_inputs)
    for seed in (42, 43):
        pairs = [
            (first_inputs, make_inputs(first_groups, seed=seed)),
            (second_inputs, make_inputs(second_groups, seed=seed + 50)),
        ]
        for targets, values in pairs:
            for target, value in zip(targets, values, strict=True):
                target.copy_(value)
        graph.replay()
        assert_ws_bits(first_groups, first_inputs, first_outputs, scaling)
        assert_ws_bits(second_groups, second_inputs, second_outputs, scaling)
        assert_ws_counters_zero(first)
        assert_ws_counters_zero(second)


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("scaling", SCALINGS)
def test_ws_first_call_has_no_host_sync(device: torch.device, scaling: str) -> None:
    """Do a test of the first call and of a repeat call under the sync debug mode.

    The plan build copies the records to the device. The first call compiles the
    kernels and reads their occupancy, with no host synchronization.
    """
    groups = [(1408, 2048, 2), (192, 512, 3), (2048, 192, 2)]
    plan = build_plan(groups, gemm="ws", scaling=scaling, device=device)
    inputs = make_inputs(groups, seed=44)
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
    assert_ws_bits(groups, inputs, first, scaling)


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("scaling", SCALINGS)
def test_ws_compiled_kernels(device: torch.device, scaling: str) -> None:
    """Do a test of the compiled WS kernels: one CTA for each SM, no spills.

    FP fusion is off in each kernel. Each update kernel has the wgmma instructions
    and no mma.sync. With the robust scaling and the split in each step, the update
    also has the fp8 wgmma instructions with the imprecise accumulation preset of the
    Triton levels, and the plan compiles six variants: the gram and polynomial levels
    of step 1 and of the other steps, and the update into X̂ and into the output. The
    default scaling has no step-1 variant, thus four variants and no fp8 instruction.
    """
    options = dict(residual_steps=6) if scaling == "robust" else {}
    plan = build_plan(SMALL_WS, gemm="ws", scaling=scaling, device=device, **options)
    plan(make_inputs(SMALL_WS, seed=45))
    compiled = plan._plan.ws._compiled
    robust = scaling == "robust"
    assert len(compiled) == (6 if robust else 4), list(compiled)
    for key, kernel in compiled.items():
        binary = kernel.binary
        assert kernel.ctas_per_sm == 1 and binary.n_spills == 0, key
        assert binary.metadata.enable_fp_fusion is False, key
        if key[1] == ns16.PHASE_UPDATE:
            ptx = binary.asm["ptx"]
            assert "wgmma.mma_async" in ptx and "mma.sync" not in ptx, key
            assert (".e4m3.e4m3" in ptx) == robust, key
            if robust:
                ttgir = binary.asm["ttgir"]
                assert "maxNumImpreciseAcc = 1073741824" in ttgir, key


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize(
    "groups, expected",
    [
        ([(1408, 2048, 8), (192, 512, 16), (528, 1000, 2)], ["ws", "ws", "tma"]),
        ([(192, 2048, 16), (128, 512, 16), (192, 512, 16)], ["ptr", "ptr", "ptr"]),
        ([(2048, 192, 256), (192, 512, 256), (200, 520, 4)], ["ws", "ws", "ptr"]),
        ([(192, 512, 256)], ["ptr"]),
        ([(256, 512, 256)], ["ws"]),
        ([(256, 512, 255)], ["ptr"]),
    ],
    ids=[
        "large_group",
        "small_groups",
        "one_large_small_group",
        "below",
        "limit",
        "below_limit",
    ],
)
def test_ws_auto_follows_its_rule(
    groups: list[tuple[int, int, int]], expected: list[str], scaling: str
) -> None:
    """Do a test of gemm="auto": the WS class only for a plan with a large group.

    256 × 512 × 256 has a GEMM work of 2^33 (the fp16 limit), and a batch of 255
    is below it. 192 × 2048 × 256 is above the limit, and 192 × 512 × 256 below it.
    A group that the WS kernels do not accept keeps its Triton class.
    """
    plan = build_plan(groups, gemm="auto", scaling=scaling)
    assert list(plan.classes.values()) == expected
    from mockingbird.kernels import _ns_ws as ws

    shapes = [(min(rows, cols), max(rows, cols), batch) for rows, cols, batch in groups]
    assert ws.auto_uses_ws(shapes, "fp16") == ("ws" in expected)
    inputs = make_inputs(groups, seed=46)
    assert_ws_bits(groups, inputs, plan(inputs), scaling)


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("residual_steps", RESIDUAL_STEPS)
def test_ws_residual_steps_give_the_triton_bits(residual_steps: int) -> None:
    """Do a test of k residual steps in the WS levels, with fp32 and bf16 outputs.

    The plan has the variants of the update with the split, with the split in and
    no split out (step k), and with no split. Only an update with the split in has
    the fp8 instructions. Each variant has one CTA for each SM and no spills. The
    polynomial levels store B̂₈ only in the steps 1 to k.
    """
    inputs = make_inputs(SMALL_WS, seed=63)
    for out_dtype in (torch.float32, torch.bfloat16):
        options = dict(residual_steps=residual_steps, out_dtype=out_dtype)
        plan = build_plan(SMALL_WS, gemm="ws", scaling="robust", **options)
        assert set(plan.classes.values()) == {"ws"}
        assert_ws_bits(SMALL_WS, inputs, plan(inputs), "robust", **options)
        assert_ws_counters_zero(plan)
        for key, kernel in plan._plan.ws._compiled.items():
            assert kernel.ctas_per_sm == 1 and kernel.binary.n_spills == 0, key
            if key[1] == ns16.PHASE_UPDATE:
                split_in = key[-1][0]
                assert (".e4m3.e4m3" in kernel.binary.asm["ptx"]) == split_in, key


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("name", LONG_SCHEDULES)
@pytest.mark.parametrize("residual_steps", [None, 4])
def test_ws_long_schedule_gives_the_triton_bits(
    residual_steps: int | None, name: str
) -> None:
    """Do a test of CERT7 and CERT8 in the WS levels: the Triton and the spec bits.

    The WS levels have the steps of the schedule, one CTA for each SM and no spills.
    """
    schedule = LONG_SCHEDULES[name]
    inputs = make_inputs(SMALL_WS, seed=76)
    options = dict(schedule=schedule, residual_steps=residual_steps)
    plan = build_plan(SMALL_WS, gemm="ws", scaling="robust", **options)
    assert set(plan.classes.values()) == {"ws"}
    assert plan._plan.ws.steps == len(schedule)
    assert_ws_bits(SMALL_WS, inputs, plan(inputs), "robust", **options)
    assert_ws_counters_zero(plan)
    for key, kernel in plan._plan.ws._compiled.items():
        assert kernel.ctas_per_sm == 1 and kernel.binary.n_spills == 0, key


@pytest.mark.gpu
@needs_ws
@pytest.mark.parametrize("scaling", SCALINGS)
def test_ws_single_call_uses_the_preset_auto(scaling: str) -> None:
    """Do a test of ``orthogonalize_fp16`` with the preset gemm on a group of 2^33.

    The call puts the group into the WS class, and gives the bits of the Triton
    levels. Each gemm value has its own plan in the cache.
    """
    G = momentum_like(256, 256, 512, seed=47)
    preset = ns16.orthogonalize_fp16(G, scaling=scaling).clone()
    cached = next(reversed(ns16._SINGLE_PLANS.values()))
    assert [group.gemm_class for group in cached.by_index] == [ns16.CLASS_WS]
    triton = ns16.orthogonalize_fp16(G, scaling=scaling, gemm="triton")
    assert next(reversed(ns16._SINGLE_PLANS.values())) is not cached
    assert_same_layout_bits(preset, triton)


@pytest.mark.gpu
def test_a_triton_plan_does_not_load_the_ws_module() -> None:
    """Do a test of the lazy import after the build and a call of an fp16 Triton plan.

    Triton itself can import its Gluon package when it compiles a kernel, thus the
    test looks only for the WS module.
    """
    code = (
        "import sys, torch; from mockingbird.kernels import GroupedNewtonSchulzFp16, "
        "NSGroupSpec; plan = GroupedNewtonSchulzFp16([NSGroupSpec(192, 512, 2)], "
        "gemm='triton'); "
        "plan([torch.randn(2, 192, 512, device='cuda')]); "
        "torch.cuda.synchronize(); "
        "assert 'mockingbird.kernels._ns_ws' not in sys.modules, 'the WS module loaded'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.gpu
def test_ws_gemm_rules(monkeypatch: pytest.MonkeyPatch, device: torch.device) -> None:
    """Do a test of gemm="ws" and "auto" with no WS module and on sm_100.

    The rules and the messages are those of the bf16 plan.
    """
    groups = [(1408, 2048, 2)]
    with monkeypatch.context() as patch:
        patch.delattr(mockingbird.kernels, "_ns_ws", raising=False)
        patch.setitem(sys.modules, "mockingbird.kernels._ns_ws", None)
        with pytest.raises(ValueError, match="Gluon API.*Use gemm='triton'"):
            build_plan(groups, gemm="ws", device=device)
        assert build_plan(groups, gemm="auto", device=device).classes == {0: "tma"}
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 0))
        with pytest.raises(ValueError, match="sm_90 device, got sm_100"):
            build_plan(groups, gemm="ws", device=device)
        assert build_plan(groups, gemm="auto", device=device).classes == {0: "tma"}
