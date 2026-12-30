"""The torch form of the step, ``mockingbird.functional``, against its formulas.

Each test checks one stage on its own terms, on the CPU. A selection or a repair
compares bit for bit with an independent statement of the rule. An fp32 formula
compares with its fp64 recomputation, within the error bound of its fp32 operations.
AdamW compares bit for bit with ``torch.optim.AdamW``. The NS compares with the fp64
iteration of ``tests/common/ns_fp16_spec.py``, and a test checks its singular values.
The kernel tests of ``tests/muon`` use these functions for their expected bits.
"""

from __future__ import annotations

import pytest
import torch

from mockingbird import functional
from mockingbird.schedules import CERT6_ROBUST
from tests.common import ns_fp16_spec as spec

SHAPES = [(64, 64), (96, 40), (24, 130), (1, 17)]
# The unit roundoff of fp32: the relative error bound of one rounding.
UNIT = 2.0**-24
LR = 0.01
WEIGHT_DECAY = 0.1


def _poisoned(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Give a random fp32 tensor with a NaN, a +inf and a -inf in it."""
    generator = torch.Generator().manual_seed(seed)
    value = torch.randn(shape, generator=generator)
    flat = value.view(-1)
    flat[0] = float("nan")
    flat[-1] = float("inf")
    flat[flat.numel() // 2] = float("-inf")
    return value


def _random(shape: tuple[int, ...], seed: int, scale: float = 1.0) -> torch.Tensor:
    """Give a random fp32 tensor of normal values times ``scale``."""
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * scale


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """Give the int32 view of an fp32 tensor, with each NaN as one value."""
    clean = torch.where(
        torch.isnan(tensor), torch.full_like(tensor, float("nan")), tensor
    )
    return clean.contiguous().view(torch.int32)


def _same_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Assert that two fp32 tensors have the same bits (each NaN equals each NaN)."""
    assert actual.dtype == expected.dtype == torch.float32
    assert actual.shape == expected.shape
    assert torch.equal(_bits(actual), _bits(expected))


def _within(actual: torch.Tensor, exact: torch.Tensor, bound: torch.Tensor) -> None:
    """Assert that each fp32 value is at most ``bound`` from its fp64 recomputation."""
    error = (actual.double() - exact).abs()
    worst = float((error / bound.clamp_min(1e-300)).max())
    assert bool((error <= bound).all()), f"the error is {worst:.3g} times the bound"


# ── the repair of the inputs ────────────────────────────────────────────────


def test_normuon_shape_keeps_the_long_side() -> None:
    """The NorMuon state has one value for each index of the long side."""
    assert functional.normuon_shape(5, 3) == (5, 1)
    assert functional.normuon_shape(3, 5) == (1, 5)
    assert functional.normuon_shape(4, 4) == (4, 1)


def test_repair_state_sets_each_non_finite_value_to_zero_and_counts_it() -> None:
    """A non-finite state value becomes +0.0, and counts[0] gets the count.

    The finite values keep their bits, and counts[1] does not change.
    """
    value = _poisoned((7, 9), 1)
    original = value.clone()
    counts = torch.tensor([4, 6])
    functional.repair_state_(value, counts)
    finite = torch.isfinite(original)
    assert counts.tolist() == [4 + 3, 6]
    assert torch.equal(_bits(value[finite]), _bits(original[finite]))
    assert torch.equal(_bits(value[~finite]), torch.zeros(3, dtype=torch.int32))


@pytest.mark.parametrize("grad_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_a_non_finite_gradient_value_takes_the_repaired_momentum_value(
    grad_dtype: torch.dtype,
) -> None:
    """The policy "repair": first the momentum, then each bad gradient value.

    The momentum loses its non-finite values (counts[0]). Each non-finite gradient
    value becomes the repaired momentum value (counts[1]). Where both are bad, the
    result is 0. The result is a new fp32 tensor, and each finite gradient value goes
    to fp32 with no rounding.
    """
    shape = (24, 33)
    specials = [float("nan"), float("inf"), float("-inf")]
    grad = _random(shape, 2).to(grad_dtype)
    grad.view(-1)[[0, 5, 9]] = torch.tensor(specials, dtype=grad_dtype)
    momentum = _random(shape, 3)
    momentum.view(-1)[[0, 7, 11]] = torch.tensor(specials[::-1])
    repaired = momentum.clone()
    repaired[~torch.isfinite(repaired)] = 0.0
    bad = ~torch.isfinite(grad)
    expected = grad.to(torch.float32, copy=True)
    expected[bad] = repaired[bad]
    counts = torch.zeros(2, dtype=torch.int64)

    result = functional.finite_gradient_(grad, momentum, counts)

    assert result.dtype == torch.float32 and result.data_ptr() != grad.data_ptr()
    _same_bits(momentum, repaired)
    _same_bits(result, expected)
    assert counts.tolist() == [3, 3]
    assert float(result.view(-1)[0]) == 0.0, "the NaN of the two inputs gives 0"


# ── the momentum ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("beta", [0.95, 0.9, 0.5, 0.0])
def test_the_momentum_and_the_nesterov_combine(beta: float) -> None:
    """M ← β·M + (1 − β)·G, then N = (1 − β)·G + β·M with the new M.

    Each value is within the bound of its fp32 operations from the fp64 formula. The
    function writes N into the gradient buffer and gives that buffer.
    """
    grad = _random((64, 48), 4)
    momentum = _random((64, 48), 5)
    old = momentum.double()
    gradient = grad.double()

    result = functional.momentum_(grad, momentum, beta)

    assert result is grad
    kept, added = (beta * old).abs(), ((1 - beta) * gradient).abs()
    _within(momentum, beta * old + (1 - beta) * gradient, 4 * UNIT * (kept + added))
    new = momentum.double()
    kept, added = (beta * new).abs(), ((1 - beta) * gradient).abs()
    _within(result, (1 - beta) * gradient + beta * new, 4 * UNIT * (kept + added))


# ── NorMuon and the update scale ────────────────────────────────────────────


def _normuon_exact(
    ortho: torch.Tensor, state: torch.Tensor, floor: float = 1e-10
) -> torch.Tensor:
    """Give the fp64 NorMuon output for a new state: the formula with the floor.

    Each index of the long side gets the scale rsqrt(max(state, floor)). Then one
    factor for the matrix gives the result the Frobenius norm of ``ortho``.
    """
    exact = ortho.double()
    scaled = exact * state.double().clamp_min(floor).rsqrt()
    return scaled * (torch.linalg.vector_norm(exact) / torch.linalg.vector_norm(scaled))


@pytest.mark.parametrize("shape", [(48, 16), (16, 48), (24, 24), (1, 17)])
def test_normuon_updates_its_state_and_keeps_the_frobenius_norm(
    shape: tuple[int, int],
) -> None:
    """The state takes lerp(v, mean of squares along the short side, 1 − β2).

    The output is ``_normuon_exact`` of the new state: each index of the long side
    gets rsqrt(v), and the output keeps the Frobenius norm of the input.
    """
    rows, cols = shape
    ortho = _random(shape, 6, scale=min(rows, cols) ** -0.5)
    state = torch.rand(
        functional.normuon_shape(rows, cols), generator=torch.Generator().manual_seed(7)
    )
    state = state * 1e-2
    old = state.double()
    counts = torch.zeros(2, dtype=torch.int64)

    result = functional.normuon_(ortho, state, 0.9, counts)

    short_side = -1 if rows >= cols else -2
    mean = ortho.double().square().mean(dim=short_side, keepdim=True)
    torch.testing.assert_close(
        state.double(), old + 0.1 * (mean - old), rtol=1e-6, atol=0
    )
    torch.testing.assert_close(
        result.double(), _normuon_exact(ortho, state), rtol=1e-5, atol=0
    )
    ratio = torch.linalg.vector_norm(result.double()) / torch.linalg.vector_norm(
        ortho.double()
    )
    assert abs(float(ratio) - 1.0) < 1e-6
    assert counts.tolist() == [0, 0]


def test_the_floor_of_normuon_sets_the_largest_step() -> None:
    """A new state value under 1e-10 gives the step size rsqrt(1e-10) = 1e5.

    Row 0 has values of 1e-7, thus its new state 0.5·1e-14 is under the floor. The
    formula with the floor gives the output, and the formula without it does not.
    """
    ortho = _random((8, 4), 8)
    ortho[0] = 1e-7
    state = torch.zeros(8, 1)
    counts = torch.zeros(2, dtype=torch.int64)

    result = functional.normuon_(ortho, state, 0.5, counts)

    assert float(state[0]) < 1e-10
    torch.testing.assert_close(
        result.double(), _normuon_exact(ortho, state), rtol=1e-5, atol=0
    )
    unfloored = _normuon_exact(ortho, state, floor=0.0)
    assert not torch.allclose(result.double(), unfloored, rtol=1e-2, atol=0)


def test_normuon_of_a_zero_matrix_is_zero() -> None:
    """The floor of the norm quotient: a zero matrix and a zero state give no NaN."""
    ortho = torch.zeros(6, 10)
    state = torch.zeros(1, 10)
    counts = torch.zeros(2, dtype=torch.int64)
    result = functional.normuon_(ortho, state, 0.95, counts)
    assert torch.equal(result, torch.zeros(6, 10))
    assert torch.equal(state, torch.zeros(1, 10))


def test_normuon_repairs_its_state_and_keeps_the_dtype() -> None:
    """A non-finite state value becomes 0 before the lerp, and counts[0] gets it.

    The output has the dtype of the NS output: bf16 here.
    """
    ortho = _random((12, 20), 9, scale=0.25).bfloat16()
    state = torch.full((1, 20), 1e-2)
    state[0, 3] = float("nan")
    state[0, 7] = float("inf")
    counts = torch.zeros(2, dtype=torch.int64)

    result = functional.normuon_(ortho, state, 0.75, counts)

    assert result.dtype == torch.bfloat16
    assert counts.tolist() == [2, 0]
    mean = ortho.float().square().mean(dim=-2, keepdim=True)
    for index in (3, 7):
        assert float(state[0, index]) == pytest.approx(0.25 * float(mean[0, index]))
    assert bool(torch.isfinite(state).all())


@pytest.mark.parametrize("shape", SHAPES)
def test_the_update_scale_is_0_2_times_the_root_of_the_long_side(
    shape: tuple[int, int],
) -> None:
    """With no NorMuon, U = fp32(0.2·sqrt(max(rows, cols)))·F, one rounding.

    The product of two fp32 values is exact in fp64, thus its rounding to fp32 gives
    the bits of the fp32 product.
    """
    rows, cols = shape
    ortho = _random(shape, 10)
    counts = torch.zeros(2, dtype=torch.int64)
    result = functional.scaled_update(ortho, None, 0.9, counts)
    scale = torch.tensor(0.2 * max(rows, cols) ** 0.5, dtype=torch.float32)
    _same_bits(result, (ortho.double() * scale.double()).float())
    assert counts.tolist() == [0, 0]


@pytest.mark.parametrize("shape", SHAPES)
def test_with_normuon_the_update_is_the_scaled_normuon_output(
    shape: tuple[int, int],
) -> None:
    """U = fp32(0.2·sqrt(max(rows, cols)))·NorMuon(F), with the same state update."""
    rows, cols = shape
    ortho = _random(shape, 11)
    state = torch.rand(
        functional.normuon_shape(rows, cols),
        generator=torch.Generator().manual_seed(12),
    )
    state.view(-1)[0] = float("nan")
    states = [state.clone(), state.clone()]
    counts = [torch.zeros(2, dtype=torch.int64) for _ in states]

    result = functional.scaled_update(ortho, states[0], 0.9, counts[0])
    normed = functional.normuon_(ortho, states[1], 0.9, counts[1])

    scale = torch.tensor(0.2 * max(rows, cols) ** 0.5, dtype=torch.float32)
    _same_bits(result, (normed.double() * scale.double()).float())
    _same_bits(states[0], states[1])
    assert torch.equal(counts[0], counts[1]) and counts[0].tolist() == [1, 0]


@pytest.mark.parametrize("normuon", [False, True])
@pytest.mark.parametrize("shape", [(96, 32), (32, 96)])
def test_the_update_of_a_semi_orthogonal_matrix_has_an_rms_of_0_2(
    shape: tuple[int, int], normuon: bool
) -> None:
    """The scale gives the update the RMS 0.2 of an AdamW update.

    A matrix with orthonormal rows or columns has the Frobenius norm sqrt(min(m, n)).
    NorMuon keeps that norm.
    """
    rows, cols = shape
    tall, _ = torch.linalg.qr(_random((max(shape), min(shape)), 13))
    ortho = tall if rows >= cols else tall.mT.contiguous()
    state = torch.zeros(functional.normuon_shape(rows, cols)) if normuon else None
    counts = torch.zeros(2, dtype=torch.int64)
    result = functional.scaled_update(ortho, state, 0.95, counts)
    rms = float(result.double().square().mean().sqrt())
    assert rms == pytest.approx(0.2, rel=1e-5)


# ── the apply ───────────────────────────────────────────────────────────────


def _apply(
    param: torch.Tensor, update: torch.Tensor, weight_decay: float, cautious: bool
) -> torch.Tensor:
    """Run ``apply_update_`` on the param in place, and give its counters."""
    counters = torch.zeros(3, dtype=torch.int64)
    functional.apply_update_(
        param,
        update,
        lr=LR,
        weight_decay=weight_decay,
        cautious=cautious,
        counters=counters,
        row=1,
    )
    return counters


@pytest.mark.parametrize("cautious", [False, True])
def test_the_plain_update_is_w_minus_lr_u(cautious: bool) -> None:
    """With no weight decay, W ← W − lr·U, also with the cautious flag."""
    param, update = _random((48, 80), 14), _random((48, 80), 15)
    old, change = param.double(), LR * update.double()
    counters = _apply(param, update, 0.0, cautious)
    _within(param, old - change, 3 * UNIT * (old.abs() + change.abs()))
    assert counters.tolist() == [0, 0, 0]


def test_the_decay_is_decoupled() -> None:
    """With the decay and no cautious flag: W ← W·(1 − wd) − lr·U."""
    param, update = _random((48, 80), 16), _random((48, 80), 17)
    kept = param.double() * (1 - WEIGHT_DECAY)
    change = LR * update.double()
    _apply(param, update, WEIGHT_DECAY, False)
    _within(param, kept - change, 4 * UNIT * (kept.abs() + change.abs()))


def test_the_cautious_decay_acts_only_where_w_times_u_is_not_negative() -> None:
    """With the cautious flag: W ← W − wd·W·[W·U >= 0] − lr·U.

    Where W·U < 0, the result is far from the decayed value, thus the mask has an
    effect. A zero in W or U gives W·U = 0, thus the decay acts there.
    """
    param, update = _random((48, 80), 18), _random((48, 80), 19)
    param[0, :4] = 0.0
    update[1, :4] = 0.0
    old, change = param.double(), LR * update.double()
    agree = old * update.double() >= 0
    decay = torch.where(agree, WEIGHT_DECAY * old, torch.zeros_like(old))
    bound = 5 * UNIT * (old.abs() + change.abs())

    _apply(param, update, WEIGHT_DECAY, True)

    _within(param, old - decay - change, bound)
    everywhere = old - WEIGHT_DECAY * old - change
    disagree = ~agree & (old != 0)
    assert bool(disagree.any())
    assert bool(((param.double() - everywhere).abs() > bound)[disagree].all())


@pytest.mark.parametrize(
    ("weight_decay", "cautious"),
    [(0.0, False), (WEIGHT_DECAY, False), (WEIGHT_DECAY, True)],
)
def test_a_non_finite_update_value_counts_and_acts_as_zero(
    weight_decay: float, cautious: bool
) -> None:
    """Each non-finite update value adds 1 to counters[row] and becomes 0.

    At such a position only the decay acts: W ← W·(1 − wd). The cautious decay acts
    there too, because W·0 = 0.
    """
    param = _random((40, 50), 20)
    update = _poisoned((40, 50), 21)
    bad = ~torch.isfinite(update)
    old = param.double()

    counters = _apply(param, update, weight_decay, cautious)

    assert counters.tolist() == [0, 3, 0]
    assert bool(torch.isfinite(param).all())
    kept = old[bad] * (1 - weight_decay)
    _within(param[bad], kept, 3 * UNIT * kept.abs())


def test_a_zero_weight_decay_ignores_the_cautious_flag() -> None:
    """With wd = 0, the cautious flag gives the bits of the plain update."""
    params = [_random((16, 32), 22) for _ in range(2)]
    update = _random((16, 32), 23)
    for param, cautious in zip(params, (False, True), strict=True):
        _apply(param, update, 0.0, cautious)
    _same_bits(params[0], params[1])


# ── the NS ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("shape", [(64, 64), (96, 40), (40, 96), (3, 200)])
def test_the_ns_is_the_exact_iteration_of_the_specification(
    shape: tuple[int, int],
) -> None:
    """The fp32 NS against the fp64 iteration of ns_fp16_spec (robust scaling)."""
    stack = torch.randn((3, *shape), generator=torch.Generator().manual_seed(7))
    result = functional.newton_schulz(stack)
    exact = spec.ns_exact(stack, CERT6_ROBUST, scaling="robust")
    error = torch.linalg.matrix_norm(
        result.double() - exact
    ) / torch.linalg.matrix_norm(exact)
    assert result.dtype == torch.float32 and result.shape == stack.shape
    assert float(error.max()) < 1e-5


def test_the_ns_gives_singular_values_near_one() -> None:
    """CERT6_ROBUST maps each normalized singular value of 1.18e-3 or more near 1.

    The output singular values are in [0.99, 1.002].
    """
    generator = torch.Generator().manual_seed(8)
    u, _ = torch.linalg.qr(
        torch.randn(128, 128, generator=generator, dtype=torch.float64)
    )
    v, _ = torch.linalg.qr(
        torch.randn(256, 128, generator=generator, dtype=torch.float64)
    )
    sigma = torch.logspace(0, -2, 128, dtype=torch.float64)
    G = (u * sigma) @ v.mT
    out = torch.linalg.svdvals(functional.newton_schulz(G, dtype=torch.float64))
    assert float(out.min()) > 0.99
    assert float(out.max()) < 1.002


def test_the_ns_of_a_zero_matrix_is_zero() -> None:
    """The guarded division of the normalization: no NaN for a zero input."""
    out = functional.newton_schulz(torch.zeros(2, 16, 32))
    assert torch.equal(out, torch.zeros(2, 16, 32))


def test_the_ns_refuses_a_vector() -> None:
    """A 1-D input gives a ValueError that names the fix."""
    with pytest.raises(ValueError, match="Reshape the input"):
        functional.newton_schulz(torch.ones(8))


# ── AdamW ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_adamw_has_the_bits_of_the_torch_adamw(weight_decay: float) -> None:
    """Five steps of ``adamw_`` against ``torch.optim.AdamW(foreach=False)``."""
    generator = torch.Generator().manual_seed(9)
    start = torch.randn(33, generator=generator)
    grads = [torch.randn(33, generator=generator) for _ in range(5)]
    mine = start.clone()
    theirs = torch.nn.Parameter(start.clone())
    torch_opt = torch.optim.AdamW(
        [theirs],
        lr=3e-3,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=weight_decay,
        foreach=False,
    )
    exp_avg, exp_avg_sq = torch.zeros_like(mine), torch.zeros_like(mine)
    step = torch.tensor(0.0)
    for grad in grads:
        functional.adamw_(
            mine,
            grad,
            exp_avg,
            exp_avg_sq,
            step,
            lr=3e-3,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=weight_decay,
        )
        theirs.grad = grad.clone()
        torch_opt.step()
    _same_bits(mine, theirs.detach())
    assert float(step) == 5.0
