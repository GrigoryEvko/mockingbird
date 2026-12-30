"""The Mockingbird optimizer: the rule of each param, the step, the state, the errors.

The CPU tests run the torch path. One test compares one step with a transcription of
the stages of ``mockingbird.functional`` (``test_functional`` tests each stage). The
GPU tests compare the kernel path with the torch path on an sm_90 device, and run the
preset path on any CUDA device.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import pytest
import torch
from torch import nn

from mockingbird import Mockingbird, functional
from mockingbird.schedules import CERT6_ROBUST, CERTIFIED


def _model(
    seed: int = 0, device: str = "cpu", dtype: torch.dtype = torch.float32
) -> nn.Module:
    """Give a small model with matrices of three shapes, a 4-D weight and vectors."""
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(24, 48),
        nn.LayerNorm(48),
        nn.GELU(),
        nn.Linear(48, 48),
        nn.GELU(),
        nn.Linear(48, 10),
    )
    model.conv = nn.Conv2d(3, 6, 3)
    return model.to(device=device, dtype=dtype)


def _loss(model: nn.Module, seed: int, device: str = "cpu") -> torch.Tensor:
    """Give the loss of one batch of a fixed regression task."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(32, 24, generator=generator).to(device)
    target = torch.randn(32, 10, generator=generator).to(device)
    images = torch.randn(2, 3, 8, 8, generator=generator).to(device)
    dtype = next(model.parameters()).dtype
    out = model[:6](x.to(dtype))
    return (out.float() - target).square().mean() + model.conv(
        images.to(dtype)
    ).float().square().mean()


def _steps(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    seeds: Sequence[int],
    device: str = "cpu",
) -> list[float]:
    """Do one step for each seed (the batch of the seed), and give the losses."""
    losses = []
    for seed in seeds:
        optimizer.zero_grad()
        loss = _loss(model, seed, device)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def test_each_param_gets_its_rule() -> None:
    """The matrices (2-D and 4-D) get the matrix state, the vectors the AdamW state."""
    model = _model()
    optimizer = Mockingbird(model.parameters(), lr=1e-3, backend="torch")
    _steps(model, optimizer, range(1))
    for name, param in model.named_parameters():
        state = optimizer.state[param]
        if param.ndim >= 2:
            rows = param.shape[0]
            cols = param.numel() // rows
            assert set(state) == {"momentum_buffer", "normuon_v"}, name
            assert state["momentum_buffer"].shape == param.shape
            assert state["momentum_buffer"].dtype == torch.float32
            assert state["normuon_v"].shape == functional.normuon_shape(rows, cols)
        else:
            assert set(state) == {"step", "exp_avg", "exp_avg_sq"}, name


def test_a_group_with_use_muon_false_gets_adamw() -> None:
    """use_muon=False gives AdamW to a matrix, for example a head."""
    model = _model()
    head = model[5]
    rest = [p for p in model.parameters() if p is not head.weight]
    optimizer = Mockingbird(
        [{"params": rest}, {"params": [head.weight], "use_muon": False}],
        backend="torch",
    )
    _steps(model, optimizer, range(1))
    assert set(optimizer.state[head.weight]) == {"step", "exp_avg", "exp_avg_sq"}


def test_use_muon_true_on_a_vector_raises() -> None:
    """use_muon=True needs 2 dimensions or more: the error names the fix."""
    bias = nn.Parameter(torch.zeros(4))
    bias.grad = torch.ones(4)
    optimizer = Mockingbird([{"params": [bias], "use_muon": True}], backend="torch")
    with pytest.raises(ValueError, match="use_muon=False"):
        optimizer.step()


@pytest.mark.parametrize("ns_schedule", ["cert6", "cert7", "cert8"])
def test_one_step_is_the_transcription_of_the_stages(ns_schedule: str) -> None:
    """One step of two matrices and one vector against the stages, bit for bit.

    The NS of the transcription has the schedule of ``ns_schedule``.
    """
    schedule = CERTIFIED[ns_schedule]
    generator = torch.Generator().manual_seed(11)
    weights = [
        torch.randn(16, 24, generator=generator),
        torch.randn(16, 24, generator=generator),
        torch.randn(40, 8, generator=generator),
    ]
    bias = torch.randn(16, generator=generator)
    grads = [torch.randn_like(w) for w in weights]
    bias_grad = torch.randn_like(bias)
    params = [nn.Parameter(w.clone()) for w in weights]
    bias_param = nn.Parameter(bias.clone())
    for p, g in zip(params, grads, strict=True):
        p.grad = g.clone()
    bias_param.grad = bias_grad.clone()
    optimizer = Mockingbird(
        params + [bias_param],
        lr=0.02,
        momentum=0.9,
        weight_decay=0.1,
        cautious=True,
        beta2=0.95,
        adamw_lr_ratio=0.5,
        ns_schedule=ns_schedule,
        backend="torch",
    )
    optimizer.step()

    counts = torch.zeros(2, dtype=torch.int64)
    counters = torch.zeros(1, dtype=torch.int64)
    nesterov = []
    for g in grads:
        momentum = torch.zeros(g.shape)
        repaired = functional.finite_gradient_(g, momentum, counts)
        nesterov.append(functional.momentum_(repaired, momentum, 0.9))
    first = functional.newton_schulz(torch.stack(nesterov[:2]), schedule)
    last = functional.newton_schulz(nesterov[2][None], schedule)[0]
    ortho = [first[0], first[1], last]
    for w, f, p in zip(weights, ortho, params, strict=True):
        v = torch.zeros(functional.normuon_shape(*f.shape))
        update = functional.scaled_update(f, v, 0.95, counts)
        expected = w.clone()
        functional.apply_update_(
            expected,
            update,
            lr=0.02,
            weight_decay=0.02 * 0.1,
            cautious=True,
            counters=counters,
        )
        assert torch.equal(p.detach(), expected)
    expected_bias = bias.clone()
    functional.adamw_(
        expected_bias,
        bias_grad,
        torch.zeros(16),
        torch.zeros(16),
        torch.tensor(0.0),
        lr=0.01,
        beta1=0.9,
        beta2=0.95,
        eps=1e-20,
        weight_decay=2.2e-5,
    )
    assert torch.equal(bias_param.detach(), expected_bias)


def test_the_defaults_are_the_tuned_settings() -> None:
    """The defaults: the tuned matrix step and AdamW options of the module docstring."""
    optimizer = Mockingbird([nn.Parameter(torch.zeros(2, 2))])
    group = optimizer.param_groups[0]
    assert group["lr"] == 2e-3
    assert (group["momentum"], group["beta2"]) == (0.95, 0.95)
    assert (group["weight_decay"], group["cautious"]) == (0.0, False)
    assert group["adamw_lr_ratio"] == 1.0
    assert group["adamw_betas"] == (0.9, 0.95)
    assert (group["adamw_eps"], group["adamw_weight_decay"]) == (1e-20, 2.2e-5)
    assert group["use_muon"] is None
    assert optimizer.normuon is True
    assert optimizer.ns_schedule == "cert6" and optimizer.schedule is CERT6_ROBUST
    assert optimizer.ns_residual_steps == 6


def test_each_schedule_gives_another_step_with_the_split_in_each_of_its_steps() -> None:
    """Each ns_schedule: its steps as residual steps by default, and its own weights.

    An explicit ns_residual_steps stays as it is.
    """
    for name, steps in (("cert7", 7), ("cert8", 8)):
        optimizer = Mockingbird([nn.Parameter(torch.zeros(2, 2))], ns_schedule=name)
        assert optimizer.schedule is CERTIFIED[name]
        assert optimizer.ns_residual_steps == steps
    explicit = Mockingbird(
        [nn.Parameter(torch.zeros(2, 2))], ns_schedule="cert8", ns_residual_steps=4
    )
    assert explicit.ns_residual_steps == 4
    weights = []
    for ns_schedule in ("cert6", "cert7", "cert8"):
        model = _model(9)
        optimizer = Mockingbird(
            model.parameters(), ns_schedule=ns_schedule, backend="torch"
        )
        _steps(model, optimizer, range(1))
        weights.append(model[0].weight.detach().clone())
    assert not torch.equal(weights[0], weights[1])
    assert not torch.equal(weights[1], weights[2])


def test_the_scheduler_moves_the_two_rates() -> None:
    """A scheduler changes lr of the group: the AdamW rate is lr times the ratio."""
    bias = nn.Parameter(torch.zeros(3))
    optimizer = Mockingbird(
        [bias], lr=1.0, adamw_lr_ratio=0.25, adamw_weight_decay=0.0, backend="torch"
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.1)
    reference_bias = torch.zeros(3)
    exp_avg, exp_avg_sq, step = torch.zeros(3), torch.zeros(3), torch.tensor(0.0)
    bias.grad = torch.tensor([1.0, -2.0, 3.0])
    optimizer.step()
    scheduler.step()
    functional.adamw_(
        reference_bias,
        bias.grad,
        exp_avg,
        exp_avg_sq,
        step,
        lr=0.025,
        beta1=0.9,
        beta2=0.95,
        eps=1e-20,
        weight_decay=0.0,
    )
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    assert torch.equal(bias.detach(), reference_bias)


def test_a_state_round_trip_continues_the_same_steps() -> None:
    """Save after 3 steps, load into a new optimizer: steps 4 to 6 keep the bits."""
    model = _model(1)
    optimizer = Mockingbird(
        model.parameters(), lr=3e-3, weight_decay=0.01, backend="torch"
    )
    _steps(model, optimizer, range(3))
    saved_model = copy.deepcopy(model.state_dict())
    saved_opt = copy.deepcopy(optimizer.state_dict())
    _steps(model, optimizer, range(3, 6))

    twin = _model(1)
    twin.load_state_dict(saved_model)
    twin_opt = Mockingbird(
        twin.parameters(), lr=3e-3, weight_decay=0.01, backend="torch"
    )
    twin_opt.load_state_dict(saved_opt)
    _steps(twin, twin_opt, range(3, 6))
    for a, b in zip(model.parameters(), twin.parameters(), strict=True):
        assert torch.equal(a, b)


def test_the_matrix_state_of_a_bf16_param_stays_fp32_after_a_load() -> None:
    """Torch casts the state to bf16 at a load: the optimizer keeps fp32 values."""
    model = _model(2, dtype=torch.bfloat16)
    optimizer = Mockingbird(model.parameters(), backend="torch")
    _steps(model, optimizer, range(2))
    saved = copy.deepcopy(optimizer.state_dict())
    twin_opt = Mockingbird(model.parameters(), backend="torch")
    twin_opt.load_state_dict(saved)
    weight = model[0].weight
    for key in ("momentum_buffer", "normuon_v"):
        assert twin_opt.state[weight][key].dtype == torch.float32
        assert torch.equal(twin_opt.state[weight][key], optimizer.state[weight][key])


def test_the_optimizer_fits_one_batch() -> None:
    """60 steps on one fixed batch take its loss to less than half.

    The preset lr 2e-3 is the rate of a long run: in 60 steps the loss falls from 1.44
    to 1.03 at 2e-3, to 0.82 at 3e-3 and to 0.05 at 1e-2. Thus the test takes 1e-2.
    """
    model = _model(3)
    optimizer = Mockingbird(model.parameters(), lr=1e-2, backend="torch")
    losses = _steps(model, optimizer, [0] * 60)
    assert all(math.isfinite(loss) for loss in losses)
    assert losses[-1] < 0.5 * losses[0]


def test_non_finite_gradients_are_repaired_and_counted() -> None:
    """A NaN gradient value takes the momentum value, and the params stay finite."""
    weight = nn.Parameter(torch.randn(8, 8))
    bias = nn.Parameter(torch.zeros(8))
    optimizer = Mockingbird([weight, bias], backend="torch")
    weight.grad = torch.randn(8, 8)
    weight.grad[0, 0] = float("nan")
    weight.grad[1, 1] = float("inf")
    bias.grad = torch.zeros(8)
    optimizer.step()
    assert torch.isfinite(weight).all()
    assert optimizer.nonfinite_counts() == {
        "momentum_and_state": 0,
        "gradient": 2,
        "update": 0,
    }


def test_params_with_no_gradient_do_not_step() -> None:
    """A param with grad None keeps its value and gets no state."""
    model = _model(4)
    frozen = model[3].weight
    before = frozen.detach().clone()
    optimizer = Mockingbird(model.parameters(), backend="torch")
    optimizer.zero_grad()
    _loss(model, 0).backward()
    frozen.grad = None
    optimizer.step()
    assert torch.equal(frozen.detach(), before)
    assert frozen not in optimizer.state


def test_the_closure_gives_the_loss() -> None:
    """step(closure) computes the loss with gradients, and gives it."""
    model = _model(5)
    optimizer = Mockingbird(model.parameters(), backend="torch")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = _loss(model, 0)
        loss.backward()
        return loss

    loss = optimizer.step(closure)
    assert isinstance(loss, torch.Tensor) and math.isfinite(float(loss.detach()))


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"lr": -1.0}, "lr"),
        ({"momentum": 1.0}, "momentum"),
        ({"beta2": -0.1}, "beta2"),
        ({"adamw_betas": (0.9,)}, "adamw_betas"),
        ({"backend": "cuda"}, "backend"),
        ({"sm_budget": 0}, "sm_budget"),
        ({"cautious": 1}, "cautious"),
        ({"ns_schedule": "cert9"}, "ns_schedule"),
        ({"ns_schedule": "cert8", "ns_residual_steps": 9}, "from 0 to 8"),
        ({"ns_schedule": 6}, "ns_schedule"),
        ({"ns_residual_steps": 7}, "None or an int from 0 to 6"),
        ({"ns_schedule": "cert7", "ns_residual_steps": 8}, "from 0 to 7"),
        ({"ns_residual_steps": -1}, "ns_residual_steps"),
        ({"ns_residual_steps": True}, "ns_residual_steps"),
        ({"ns_residual_steps": 2.0}, "ns_residual_steps"),
    ],
)
def test_bad_options_raise(options: dict, match: str) -> None:
    """Each option that is not valid gives a ValueError that names it."""
    with pytest.raises(ValueError, match=match):
        Mockingbird([nn.Parameter(torch.zeros(2, 2))], **options)


def test_a_bad_group_option_raises() -> None:
    """The options of a param group get the same checks."""
    with pytest.raises(ValueError, match="weight_decay"):
        Mockingbird([{"params": [nn.Parameter(torch.zeros(2, 2))], "weight_decay": -1}])


def test_the_kernel_backend_on_the_cpu_raises() -> None:
    """backend='kernels' with CPU params gives the reason and the fix."""
    weight = nn.Parameter(torch.randn(4, 4))
    weight.grad = torch.randn(4, 4)
    optimizer = Mockingbird([weight], backend="kernels")
    with pytest.raises(ValueError, match="CUDA device"):
        optimizer.step()


def test_sparse_gradients_raise() -> None:
    """A sparse gradient gives a ValueError."""
    weight = nn.Parameter(torch.randn(4, 4))
    weight.grad = torch.randn(4, 4).to_sparse()
    with pytest.raises(ValueError, match="dense"):
        Mockingbird([weight], backend="torch").step()


# ── GPU ──────────────────────────────────────────────────────────────────────


def _sm90() -> bool:
    """Give True on a CUDA device of sm_90 or a subsequent architecture."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9


@pytest.mark.gpu
def test_auto_on_a_cuda_device_fits_one_batch() -> None:
    """backend='auto' on the CUDA device of the host: kernels on sm_90, else torch."""
    model = _model(6, device="cuda")
    optimizer = Mockingbird(model.parameters(), lr=1e-2)
    losses = _steps(model, optimizer, [0] * 60, device="cuda")
    assert all(math.isfinite(loss) for loss in losses)
    assert losses[-1] < 0.5 * losses[0]


@pytest.mark.gpu
@pytest.mark.skipif(not _sm90(), reason="the kernels need an sm_90 device")
@pytest.mark.parametrize("ns_schedule", ["cert6", "cert7", "cert8"])
def test_one_kernel_step_agrees_with_the_torch_step(ns_schedule: str) -> None:
    """One step on the kernels and on the torch path, from the same fp32 weights.

    The momentum and the vector stages have a bit contract, thus the momenta and the
    vectors have the same bits. The fp16 NS has an error contract of 1.5e-3 against
    the fp64 iteration, thus the change of each matrix agrees within 1e-2. The NS plan
    has the schedule of the option and the split in each step.
    """
    kernel_model = _model(7, device="cuda")
    torch_model = copy.deepcopy(kernel_model)
    start = [p.detach().clone() for p in kernel_model.parameters()]
    options = dict(lr=3e-3, weight_decay=0.01, ns_schedule=ns_schedule)
    kernel_opt = Mockingbird(kernel_model.parameters(), backend="kernels", **options)
    torch_opt = Mockingbird(torch_model.parameters(), backend="torch", **options)
    for model, optimizer in ((kernel_model, kernel_opt), (torch_model, torch_opt)):
        optimizer.zero_grad()
        _loss(model, 0, "cuda").backward()
        optimizer.step()
    for _, plans in kernel_opt._plans.values():
        assert plans.ns.schedule == CERTIFIED[ns_schedule]
        assert plans.ns.residual_steps == len(CERTIFIED[ns_schedule])
    pairs = zip(kernel_model.parameters(), torch_model.parameters(), start, strict=True)
    for a, b, s in pairs:
        if a.ndim < 2:
            assert torch.equal(a, b)
            continue
        assert torch.equal(
            kernel_opt.state[a]["momentum_buffer"],
            torch_opt.state[b]["momentum_buffer"],
        )
        change_a, change_b = a.detach() - s, b.detach() - s
        diff = float((change_a - change_b).norm() / change_b.norm())
        assert diff < 1e-2, tuple(a.shape)


@pytest.mark.gpu
@pytest.mark.skipif(not _sm90(), reason="the kernels need an sm_90 device")
def test_the_kernel_path_takes_bf16_params() -> None:
    """Ten kernel steps on a bf16 model: no warning, finite weights, a lower loss."""
    model = _model(8, device="cuda", dtype=torch.bfloat16)
    optimizer = Mockingbird(model.parameters(), lr=1e-2, backend="kernels")
    losses = _steps(model, optimizer, [0] * 10, device="cuda")
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert losses[-1] < losses[0]
