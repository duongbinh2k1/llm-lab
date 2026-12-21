import math
from itertools import pairwise

import numpy as np
import pytest
from optim import SGD, AdamW, clip_grad_norm, warmup_cosine_lr

SCALES = np.array([1.0, 3.0, 10.0])


def toy_params():
    return [np.array([1.0, -2.0, 0.5]), np.array([[0.3, -0.1], [0.2, 0.4]])]


def toy_grads(p, q):
    """Gradient of sum(SCALES * p**2) + sum(q**3) + p[0] * q[1, 1]."""
    gp = 2 * SCALES * p
    gp[0] += q[1, 1]
    gq = 3 * q**2
    gq[1, 1] += p[0]
    return [gp, gq]


def run(optimizer_factory, steps=3):
    params = toy_params()
    optimizer = optimizer_factory(params)
    for _ in range(steps):
        optimizer.step(toy_grads(*params))
    return params


# Expected values: the same 3 steps with torch.optim (float64).
TORCH_SGD_MOMENTUM = (
    [0.39988706999999996, 0.5560000000000003, -0.40499999999999997],
    [[0.22972199826473041, -0.10863589922376084], [0.167992882150826, 0.04621878003290601]],
)
TORCH_ADAMW = (
    [0.6995457990364884, -1.694944513874826, 0.20371238011468187],
    [[0.030271197331348365, -0.3754655238128014], [-0.047919071166296796, 0.10380893777144125]],
)
TORCH_ADAM = (
    [0.7022170465616139, -1.7006233915360325, 0.20487124969906326],
    [[0.03074753723044521, -0.37602482441613716], [-0.047708644474334164, 0.10466619494765467]],
)


def assert_trajectory(params, expected, name):
    for got, want in zip(params, expected, strict=True):
        assert np.allclose(got, want, rtol=1e-9, atol=1e-12), f"{name}: got {got.tolist()}, torch gives {want}"


def test_sgd_momentum_matches_torch():
    assert_trajectory(run(lambda ps: SGD(ps, lr=0.05, momentum=0.9)), TORCH_SGD_MOMENTUM, "SGD(lr=0.05, momentum=0.9)")


def test_adamw_matches_torch():
    assert_trajectory(
        run(lambda ps: AdamW(ps, lr=0.1, weight_decay=0.01)), TORCH_ADAMW, "AdamW(lr=0.1, weight_decay=0.01)"
    )
    assert_trajectory(run(lambda ps: AdamW(ps, lr=0.1)), TORCH_ADAM, "AdamW(lr=0.1, weight_decay=0)")


def test_optimizers_update_the_given_arrays_in_place():
    for factory in (lambda ps: SGD(ps, lr=0.1), lambda ps: AdamW(ps, lr=0.1)):
        params = toy_params()
        ids = [id(p) for p in params]
        optimizer = factory(params)
        optimizer.step(toy_grads(*params))
        assert [id(p) for p in params] == ids and not np.allclose(params[0], toy_params()[0]), (
            "step() changes the parameter arrays themselves, like torch.optim"
        )


def test_plain_sgd_is_gradient_descent():
    p = np.array([2.0, -1.0])
    SGD([p], lr=0.25).step([np.array([4.0, 8.0])])
    assert p.tolist() == [1.0, -3.0]


def test_momentum_on_a_constant_gradient_approaches_lr_over_one_minus_beta():
    p = np.zeros(1)
    optimizer = SGD([p], lr=0.01, momentum=0.9)
    previous = 0.0
    for _ in range(200):
        optimizer.step([np.ones(1)])
        step, previous = previous - p[0], p[0]
    assert step == pytest.approx(0.1, rel=1e-6), "with a constant gradient the velocity tends to g / (1 - momentum)"


def test_adam_first_step_is_lr_whatever_the_gradient_scale():
    for scale in (1e-3, 1.0, 1e6):  # far below eps = 1e-8 the eps term would dominate
        p = np.zeros(2)
        AdamW([p], lr=0.01).step([np.array([3.0, -0.5]) * scale])
        assert np.allclose(p, [-0.01, 0.01], rtol=1e-4), (
            f"gradient scale {scale}: bias-corrected m / sqrt(v) is ±1 on the first step, got {p.tolist()}"
        )


def test_adam_ignores_a_rescaled_loss():
    a, b = toy_params(), toy_params()
    opt_a, opt_b = AdamW(a, lr=0.05), AdamW(b, lr=0.05)
    for _ in range(20):
        opt_a.step(toy_grads(*a))
        opt_b.step([g * 1000.0 for g in toy_grads(*b)])
    assert all(np.allclose(x, y, rtol=1e-6) for x, y in zip(a, b, strict=True)), "Adam is invariant to the loss scale"


def test_adamw_weight_decay_is_decoupled():
    p = np.array([2.0])
    optimizer = AdamW([p], lr=0.1, weight_decay=0.5)
    for _ in range(3):
        optimizer.step([np.zeros(1)])
    assert p[0] == pytest.approx(2.0 * 0.95**3), (
        "with a zero gradient, AdamW only shrinks p by (1 - lr * weight_decay) per step; "
        "adding weight_decay * p to the gradient (Adam's L2) moves p by about lr per step instead"
    )


def test_momentum_beats_plain_gradient_descent_on_a_narrow_valley():
    curvature = np.logspace(0, 2, 20)  # condition number 100

    def steps_to_converge(lr, momentum):
        x = np.ones(20)
        optimizer = SGD([x], lr=lr, momentum=momentum)
        for t in range(1, 5000):
            optimizer.step([curvature * x])
            if np.linalg.norm(x) < 1e-6 * math.sqrt(20):
                return t
        return 5000

    plain = steps_to_converge(2 / (curvature.max() + curvature.min()), 0.0)
    heavy = steps_to_converge(4 / (math.sqrt(curvature.max()) + 1) ** 2, ((10 - 1) / (10 + 1)) ** 2)
    assert heavy < plain / 4, f"momentum should need far fewer steps here: {heavy} vs {plain}"


def test_optimizers_reject_bad_hyperparameters():
    for factory in (
        lambda: SGD([np.zeros(1)], lr=0.0),
        lambda: SGD([np.zeros(1)], lr=0.1, momentum=1.0),
        lambda: AdamW([np.zeros(1)], lr=-1.0),
        lambda: AdamW([np.zeros(1)], lr=0.1, betas=(0.9, 1.0)),
    ):
        with pytest.raises(ValueError):
            factory()


def test_clip_grad_norm_scales_all_gradients_together():
    grads = [np.array([3.0, 4.0]), np.array([[12.0]])]
    clipped, total = clip_grad_norm(grads, 6.5)
    assert total == pytest.approx(13.0), "global norm: sqrt(9 + 16 + 144)"
    assert np.allclose(clipped[0], [1.5, 2.0]) and np.allclose(clipped[1], [[6.0]]), (
        "every gradient is multiplied by the same factor 6.5 / 13, so the direction is kept"
    )
    assert grads[0].tolist() == [3.0, 4.0], "the input gradients are not modified"


def test_clip_grad_norm_leaves_small_gradients_alone():
    grads = [np.array([0.3, -0.4])]
    clipped, total = clip_grad_norm(grads, 1.0)
    assert total == pytest.approx(0.5) and np.allclose(clipped[0], grads[0])
    assert not np.shares_memory(clipped[0], grads[0]), "always return new arrays, even when nothing is clipped"
    with pytest.raises(ValueError):
        clip_grad_norm(grads, 0.0)


def test_clip_grad_norm_of_zero_gradients():
    clipped, total = clip_grad_norm([np.zeros(3)], 1.0)
    assert total == 0.0 and np.array_equal(clipped[0], np.zeros(3)), "zero gradients: norm 0, nothing to scale"


def test_clip_grad_norm_does_not_overflow_in_float16():
    grads = [np.full(4, 300.0, dtype=np.float16)]  # sum of squares 360000 > float16 max 65504
    clipped, total = clip_grad_norm(grads, 1.0)
    assert total == pytest.approx(600.0), "accumulate the squares in float64: float16 overflows to inf"
    assert np.allclose(clipped[0].astype(np.float64), 0.5, rtol=1e-3)


def test_warmup_cosine_schedule():
    def lr(step):
        return warmup_cosine_lr(step, peak_lr=1.0, warmup_steps=4, total_steps=14, min_lr=0.1)

    assert [lr(s) for s in range(4)] == pytest.approx([0.25, 0.5, 0.75, 1.0]), "linear warmup reaching peak at step 3"
    assert lr(4) == pytest.approx(1.0), "cosine starts at the peak"
    assert lr(9) == pytest.approx(0.55), "halfway through the decay: (peak + min) / 2"
    assert lr(14) == pytest.approx(0.1) and lr(100) == pytest.approx(0.1), "flat at min_lr after total_steps"
    decay = [lr(s) for s in range(4, 15)]
    assert all(a >= b for a, b in pairwise(decay)), "the decay never goes up"


def test_warmup_cosine_rejects_bad_arguments():
    for kwargs in ({"warmup_steps": 10, "total_steps": 10}, {"warmup_steps": -1, "total_steps": 10}):
        with pytest.raises(ValueError):
            warmup_cosine_lr(0, peak_lr=1.0, **kwargs)
    with pytest.raises(ValueError):
        warmup_cosine_lr(-1, peak_lr=1.0, warmup_steps=0, total_steps=10)
