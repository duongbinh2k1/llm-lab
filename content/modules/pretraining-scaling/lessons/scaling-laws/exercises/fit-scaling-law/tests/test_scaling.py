from itertools import pairwise, product

import numpy as np
import pytest
from scaling import (
    Allocation,
    ScalingFit,
    ScalingParams,
    bootstrap_fits,
    cheapest_model,
    fit_given_exponents,
    fit_scaling_law,
    nnls,
    optimal_allocation,
    percentile_interval,
    predict_loss,
    tokens_for_loss,
)
from scipy.optimize import minimize_scalar
from scipy.optimize import nnls as scipy_nnls

HOFFMANN = ScalingParams(1.6934, 406.4, 410.7, 0.3392, 0.2849)
BESIROGLU = ScalingParams(1.8172, 482.01, 2085.43, 0.3478, 0.3658)
TRUTH = ScalingParams(1.8, 500.0, 2000.0, 0.34, 0.36)
GRID = np.round(np.arange(0.20, 0.601, 0.02), 2)


def isoflop_runs(params, budgets=(1e18, 1e19, 1e20), noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n, d = [], []
    for c in budgets:
        n0 = optimal_allocation(params, c).n_params
        for m in np.geomspace(0.25, 4, 5):
            n.append(n0 * m)
            d.append(c / 6 / (n0 * m))
    n, d = np.array(n), np.array(d)
    loss = predict_loss(params, n, d) * np.exp(rng.normal(0, noise, n.size)) if noise else predict_loss(params, n, d)
    return n, d, loss


def assert_same_fit(got, want):
    """Same grid point; the refitted floats may differ in the last bits between BLAS kernels."""
    assert (got.params.alpha, got.params.beta) == (want.params.alpha, want.params.beta)
    for name in ("E", "A", "B"):
        assert getattr(got.params, name) == pytest.approx(getattr(want.params, name), rel=1e-6)
    assert got.sse == pytest.approx(want.sse, rel=1e-6, abs=1e-18)


# ------------------------------------------------------------------ the law and its optimum
def test_params_validation():
    with pytest.raises(ValueError):
        ScalingParams(-1.0, 1.0, 1.0, 0.3, 0.3)
    with pytest.raises(ValueError):
        ScalingParams(1.0, 1.0, 1.0, 0.0, 0.3)


def test_predict_loss_values_and_broadcast():
    p = ScalingParams(1.0, 2.0, 3.0, 0.5, 1.0)
    assert float(predict_loss(p, 4.0, 3.0)) == pytest.approx(1.0 + 2.0 / 2.0 + 3.0 / 3.0)
    out = predict_loss(p, np.array([1.0, 4.0]), np.array([[1.0], [3.0]]))
    assert out.shape == (2, 2)
    assert out[1, 1] == pytest.approx(3.0)
    with pytest.raises(ValueError):
        predict_loss(p, 0.0, 1.0)
    with pytest.raises(ValueError):
        predict_loss(p, 1.0, np.array([1.0, -2.0]))


def test_allocation_spends_the_budget():
    for c in (1e18, 5.76e23, 3.8e25):
        a = optimal_allocation(BESIROGLU, c)
        assert isinstance(a, Allocation)
        assert 6 * a.n_params * a.n_tokens == pytest.approx(c, rel=1e-12)
        assert a.flops == pytest.approx(c, rel=1e-12)


def test_allocation_matches_numerical_minimum():
    for params, c in ((HOFFMANN, 1e22), (BESIROGLU, 1e24), (TRUTH, 3e20)):
        res = minimize_scalar(
            lambda logn, params=params, c=c: float(predict_loss(params, np.exp(logn), c / 6 / np.exp(logn))),
            bounds=(np.log(1e6), np.log(1e13)),
            method="bounded",
            options={"xatol": 1e-10},
        )
        assert optimal_allocation(params, c).n_params == pytest.approx(np.exp(res.x), rel=1e-4)


def test_allocation_exponents():
    a1, a2 = optimal_allocation(BESIROGLU, 1e20), optimal_allocation(BESIROGLU, 1e24)
    a = BESIROGLU.beta / (BESIROGLU.alpha + BESIROGLU.beta)
    assert np.log(a2.n_params / a1.n_params) / np.log(1e4) == pytest.approx(a, rel=1e-12)
    assert np.log(a2.n_tokens / a1.n_tokens) / np.log(1e4) == pytest.approx(1 - a, rel=1e-12)


def test_hoffmann_constants_reproduce_their_table():
    # Hoffmann et al. 2022, Table A3, approach 3: 67B parameters for 1.71e24 FLOPs and 4.1T tokens
    a = optimal_allocation(HOFFMANN, 1.71e24)
    assert a.n_params == pytest.approx(67e9, rel=0.02)
    assert a.n_tokens == pytest.approx(4.1e12, rel=0.06)


def test_rounded_constants_move_the_optimum():
    rounded = ScalingParams(1.69, 406.4, 410.7, 0.34, 0.28)
    assert optimal_allocation(rounded, 1.71e24).n_params < 0.85 * optimal_allocation(HOFFMANN, 1.71e24).n_params


def test_allocation_errors():
    with pytest.raises(ValueError):
        optimal_allocation(BESIROGLU, 0.0)
    with pytest.raises(ValueError):
        optimal_allocation(ScalingParams(1.0, 0.0, 1.0, 0.3, 0.3), 1e20)


# ------------------------------------------------------------------ NNLS
def test_nnls_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = rng.normal(size=(12, 3))
        y = rng.normal(size=12)
        coef, sse = nnls(x, y)
        ref, rnorm = scipy_nnls(x, y)
        np.testing.assert_allclose(coef, ref, atol=1e-8)
        assert sse == pytest.approx(rnorm**2, rel=1e-8, abs=1e-12)


def test_nnls_kkt_conditions():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(20, 4)), rng.normal(size=20)
    coef, _ = nnls(x, y)
    grad = x.T @ (x @ coef - y)
    assert (coef >= 0).all()
    assert grad[coef > 0] == pytest.approx(0.0, abs=1e-9)
    assert (grad[coef == 0] >= -1e-9).all()


def test_nnls_zero_solution_and_errors():
    x = np.array([[1.0, 2.0], [1.0, 1.0], [2.0, 1.0]])
    coef, sse = nnls(x, -np.ones(3))
    np.testing.assert_array_equal(coef, [0.0, 0.0])
    assert sse == 3.0
    with pytest.raises(ValueError):
        nnls(np.ones((3, 9)), np.ones(3))
    with pytest.raises(ValueError):
        nnls(np.ones((3, 2)), np.ones(4))


# ------------------------------------------------------------------ fitting
def test_given_exponents_recover_linear_coefficients():
    n, d, loss = isoflop_runs(TRUTH)
    fit = fit_given_exponents(n, d, loss, TRUTH.alpha, TRUTH.beta)
    assert isinstance(fit, ScalingFit)
    assert (fit.params.E, fit.params.A, fit.params.B) == pytest.approx((1.8, 500.0, 2000.0), rel=1e-7)
    assert fit.sse < 1e-18


def test_given_exponents_respects_non_negativity():
    n, d, _ = isoflop_runs(TRUTH)
    loss = 3.0 - 1e3 * d**-0.4  # loss that grows with D: a free fit would give B < 0
    fit = fit_given_exponents(n, d, loss, 0.3, 0.4)
    assert min(fit.params.E, fit.params.A, fit.params.B) >= 0
    assert fit.params.B == 0.0  # the data term would need a negative coefficient


def test_grid_fit_recovers_truth_on_grid():
    truth = ScalingParams(1.8, 500.0, 2000.0, 0.34, 0.36)
    n, d, loss = isoflop_runs(truth)
    fit = fit_scaling_law(n, d, loss, GRID, GRID)
    assert (fit.params.alpha, fit.params.beta) == (0.34, 0.36)
    assert fit.params.E == pytest.approx(1.8, rel=1e-7)


def test_grid_fit_is_the_brute_force_minimum():
    n, d, loss = isoflop_runs(BESIROGLU, noise=0.01, seed=3)
    grid_a, grid_b = np.array([0.3, 0.35, 0.4]), np.array([0.3, 0.37, 0.45])
    fits = {(a, b): fit_given_exponents(n, d, loss, a, b) for a, b in product(grid_a, grid_b)}
    best = min(fits.values(), key=lambda f: f.sse)
    got = fit_scaling_law(n, d, loss, grid_a, grid_b)
    assert_same_fit(got, best)


def test_grid_with_repeated_values():
    n, d, loss = isoflop_runs(TRUTH)
    fit = fit_scaling_law(n, d, loss, np.array([0.34, 0.34]), np.array([0.36, 0.36]))
    assert_same_fit(fit, fit_given_exponents(n, d, loss, 0.34, 0.36))


def test_noisy_fit_predicts_the_optimum():
    n, d, loss = isoflop_runs(TRUTH, noise=0.003, seed=0)
    fit = fit_scaling_law(n, d, loss, GRID, GRID)
    a_fit = optimal_allocation(fit.params, 1e22).n_params
    assert a_fit == pytest.approx(optimal_allocation(TRUTH, 1e22).n_params, rel=0.35)


def test_fit_validation():
    n, d, loss = isoflop_runs(TRUTH)
    with pytest.raises(ValueError):
        fit_scaling_law(n[:2], d[:2], loss[:2], GRID, GRID)
    with pytest.raises(ValueError):
        fit_scaling_law(n, d[:-1], loss, GRID, GRID)
    with pytest.raises(ValueError):
        fit_scaling_law(n, d, loss, np.array([]), GRID)
    with pytest.raises(ValueError):
        fit_scaling_law(n, d, -loss, GRID, GRID)


def test_fit_does_not_mutate_inputs():
    n, d, loss = isoflop_runs(TRUTH, noise=0.01)
    copies = n.copy(), d.copy(), loss.copy()
    fit_scaling_law(n, d, loss, GRID[:5], GRID[:5])
    for a, b in zip((n, d, loss), copies):
        np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------------ bootstrap
def test_bootstrap_procedure():
    n, d, loss = isoflop_runs(TRUTH, noise=0.01, seed=1)
    grid = np.array([0.3, 0.34, 0.38])
    fits = bootstrap_fits(n, d, loss, grid, grid, 3, np.random.default_rng(7))
    rng = np.random.default_rng(7)
    for fit in fits:
        idx = rng.integers(0, n.size, size=n.size)
        assert_same_fit(fit, fit_scaling_law(n[idx], d[idx], loss[idx], grid, grid))
    with pytest.raises(ValueError):
        bootstrap_fits(n, d, loss, grid, grid, 0, np.random.default_rng(0))


def test_bootstrap_interval_covers_truth_exponent_ratio():
    n, d, loss = isoflop_runs(TRUTH, noise=0.004, seed=2)
    fits = bootstrap_fits(n, d, loss, GRID, GRID, 20, np.random.default_rng(0))
    ratios = [f.params.beta / (f.params.alpha + f.params.beta) for f in fits]
    lo, hi = percentile_interval(np.array(ratios), 0.9)
    assert lo - 0.03 <= TRUTH.beta / (TRUTH.alpha + TRUTH.beta) <= hi + 0.03


def test_percentile_interval():
    v = np.arange(101.0)
    assert percentile_interval(v, 0.8) == pytest.approx((10.0, 90.0))
    with pytest.raises(ValueError):
        percentile_interval(v, 1.0)
    with pytest.raises(ValueError):
        percentile_interval(np.array([]), 0.5)


# ------------------------------------------------------------------ inference-aware sizing
def test_tokens_for_loss_inverts_the_law():
    d = tokens_for_loss(BESIROGLU, 7e9, 2.1)
    assert float(predict_loss(BESIROGLU, 7e9, d)) == pytest.approx(2.1, rel=1e-12)
    assert tokens_for_loss(BESIROGLU, 1e8, 1.9) == float("inf")
    with pytest.raises(ValueError):
        tokens_for_loss(BESIROGLU, 0.0, 2.0)


def test_cheapest_without_inference_is_the_compute_optimum():
    opt = optimal_allocation(HOFFMANN, 1e23)
    target = float(predict_loss(HOFFMANN, opt.n_params, opt.n_tokens))
    best = cheapest_model(HOFFMANN, target, 0.0, np.geomspace(1e9, 1e11, 20_001))
    assert best.n_params == pytest.approx(opt.n_params, rel=1e-3)
    assert best.flops == pytest.approx(1e23, rel=1e-6)


def test_cheapest_matches_brute_force():
    grid = np.geomspace(5e8, 5e10, 301)
    target, inference = 2.05, 2e12
    costs = []
    for n in grid:
        d = tokens_for_loss(BESIROGLU, n, target)
        costs.append(6 * n * d + 2 * n * inference if np.isfinite(d) else np.inf)
    i = int(np.argmin(costs))
    best = cheapest_model(BESIROGLU, target, inference, grid)
    assert best.n_params == grid[i]
    assert best.flops == pytest.approx(costs[i], rel=1e-12)


def test_inference_demand_shrinks_the_model():
    target = 2.0
    grid = np.geomspace(1e9, 2e11, 4001)
    sizes = [cheapest_model(BESIROGLU, target, inf, grid) for inf in (0.0, 1e12, 1e13, 1e14)]
    assert all(a.n_params > b.n_params for a, b in pairwise(sizes))
    assert all(a.n_tokens < b.n_tokens for a, b in pairwise(sizes))


def test_cheapest_errors():
    with pytest.raises(ValueError):
        cheapest_model(BESIROGLU, 1.5, 0.0, np.geomspace(1e9, 1e10, 5))  # below the floor E
    with pytest.raises(ValueError):
        cheapest_model(BESIROGLU, 2.0, -1.0, np.geomspace(1e9, 1e10, 5))
    with pytest.raises(ValueError):
        cheapest_model(BESIROGLU, 2.0, 0.0, np.array([0.0, 1e9]))


def test_optimum_beats_other_splits_of_the_same_budget():
    c = 1e21
    best = optimal_allocation(TRUTH, c)
    l_best = float(predict_loss(TRUTH, best.n_params, best.n_tokens))
    for m in (0.5, 0.8, 1.25, 2.0):
        n = best.n_params * m
        assert float(predict_loss(TRUTH, n, c / 6 / n)) > l_best


def test_besiroglu_tokens_per_parameter():
    a = optimal_allocation(BESIROGLU, 1e24)
    assert a.n_tokens / a.n_params == pytest.approx(18.14, abs=0.01)


def test_nnls_recovers_a_non_negative_solution():
    rng = np.random.default_rng(5)
    x = rng.uniform(0.5, 2.0, size=(15, 3))
    coef, sse = nnls(x, x @ np.array([0.5, 0.0, 2.0]))
    np.testing.assert_allclose(coef, [0.5, 0.0, 2.0], atol=1e-10)
    assert sse < 1e-20


def test_fit_given_exponents_validation():
    n, d, loss = isoflop_runs(TRUTH)
    with pytest.raises(ValueError):
        fit_given_exponents(n, d, loss[:-1], 0.3, 0.3)
    with pytest.raises(ValueError):
        fit_given_exponents(n.reshape(3, 5), d.reshape(3, 5), loss.reshape(3, 5), 0.3, 0.3)


def test_tokens_for_loss_decreases_with_model_size():
    sizes = np.geomspace(2e9, 2e11, 6)
    tokens = [tokens_for_loss(BESIROGLU, n, 2.2) for n in sizes]
    assert all(a > b for a, b in pairwise(tokens))


def test_cheapest_skips_infeasible_sizes():
    grid = np.array([1e6, 3e9, 1e10])  # 1e6 can never reach 2.2
    assert cheapest_model(BESIROGLU, 2.2, 1e12, grid) == cheapest_model(BESIROGLU, 2.2, 1e12, grid[1:])


def test_bootstrap_returns_fits():
    n, d, loss = isoflop_runs(TRUTH, noise=0.01, seed=4)
    fits = bootstrap_fits(n, d, loss, GRID[:4], GRID[:4], 4, np.random.default_rng(1))
    assert len(fits) == 4 and all(isinstance(f, ScalingFit) for f in fits)


def test_sse_is_the_squared_error_of_the_loss_itself():
    n, d, loss = isoflop_runs(BESIROGLU, noise=0.01, seed=6)
    fit = fit_scaling_law(n, d, loss, GRID, GRID)
    resid = loss - predict_loss(fit.params, n, d)
    assert fit.sse == pytest.approx(float(resid @ resid), rel=1e-9)


def test_grid_order_and_ties_with_constant_sse(monkeypatch):
    import scaling

    calls = []

    def fake(N, D, L, alpha, beta):
        calls.append((alpha, beta))
        return ScalingFit(ScalingParams(1.0, 1.0, 1.0, alpha, beta), 1.0)

    monkeypatch.setattr(scaling, "fit_given_exponents", fake)
    n, d, loss = isoflop_runs(TRUTH)
    fit = scaling.fit_scaling_law(n, d, loss, np.array([0.5, 0.3]), np.array([0.4, 0.2]))
    assert calls == [(0.5, 0.4), (0.5, 0.2), (0.3, 0.4), (0.3, 0.2)]
    assert (fit.params.alpha, fit.params.beta) == (0.5, 0.4)


def test_cheapest_tie_between_different_sizes():
    p = ScalingParams(0.0, 1.0, 1.0, 1.0, 1.0)  # loss 1/N + 1/D; for target 1.5, N = 1 and N = 2 both cost 12
    assert cheapest_model(p, 1.5, 0.0, np.array([1.0, 2.0])).n_params == 1.0
    assert cheapest_model(p, 1.5, 0.0, np.array([2.0, 1.0])).n_params == 2.0


def test_nnls_ties_keep_the_first_subset():
    x = np.array([[1.0, 1.0], [0.0, 0.0]])
    coef, sse = nnls(x, np.array([1.0, 1.0]))  # {0}, {1} and {0, 1} all leave SSE = 1
    np.testing.assert_allclose(coef, [1.0, 0.0], atol=1e-12)
    assert sse == pytest.approx(1.0)


def test_other_inputs_are_not_mutated():
    values = np.array([3.0, 1.0, 2.0])
    x, y = np.array([[1.0, 2.0], [3.0, 1.0], [1.0, 1.0]]), np.array([2.0, -1.0, 4.0])
    grid = np.array([1e10, 3e9])
    before = values.copy(), x.copy(), y.copy(), grid.copy()
    percentile_interval(values, 0.5)
    nnls(x, y)
    cheapest_model(BESIROGLU, 2.2, 0.0, grid)
    for now, old in zip((values, x, y, grid), before):
        np.testing.assert_array_equal(now, old)


def test_boundaries():
    n, d, loss = isoflop_runs(TRUTH)
    with pytest.raises(ValueError):
        fit_scaling_law(n, d, loss, GRID, np.array([]))
    with pytest.raises(ValueError):
        percentile_interval(np.arange(3.0), 0.0)
    with pytest.raises(ValueError):
        optimal_allocation(ScalingParams(1.0, 1.0, 0.0, 0.3, 0.3), 1e20)
    with pytest.raises(ValueError):
        nnls(np.ones(3), np.ones(3))
    coef, _ = nnls(np.eye(8), np.arange(1.0, 9.0))  # p = 8 is allowed
    np.testing.assert_allclose(coef, np.arange(1.0, 9.0))
    p = ScalingParams(1.0, 2.0, 3.0, 0.5, 1.0)
    assert tokens_for_loss(p, 4.0, 2.0) == float("inf")  # target exactly on the floor: gap == 0
