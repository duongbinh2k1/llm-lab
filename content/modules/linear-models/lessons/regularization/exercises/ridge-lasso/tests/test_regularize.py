import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
from regularize import (
    LassoFit,
    effective_dof,
    lasso_cd,
    lasso_lambda_max,
    lasso_path,
    ridge_path,
    soft_threshold,
)

BANNED = {"lstsq", "inv", "pinv", "solve"}


def make_data(seed=0, n=80, p=6, noise=0.5, active=None):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)) * rng.uniform(0.5, 2.0, p) + rng.normal(0, 3, p)
    coef = rng.normal(0, 2, p)
    if active is not None:
        coef[active:] = 0.0
    return X, X @ coef + 1.0 + rng.normal(0, noise, n)


def ridge_direct(X, y, lam):
    """Solve the ridge normal equations with an unpenalized intercept (fine for these small, well-posed tests)."""
    design = np.column_stack([np.ones(len(y)), X])
    penalty = lam * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return beta[1:], beta[0]


def lasso_objective(X, y, coef, intercept, lam):
    r = y - X @ coef - intercept
    return r @ r / (2 * len(y)) + lam * np.abs(coef).sum()


def assert_lasso_kkt(X, y, fit, lam, atol=1e-7):
    """Optimality: |x_jᵀ r| / n <= lam where w_j = 0, and x_jᵀ r / n = lam * sign(w_j) where w_j != 0."""
    xc = X - X.mean(axis=0)
    r = y - X @ fit.coef - fit.intercept
    assert abs(r.mean()) < 1e-9
    corr = xc.T @ r / len(y)
    zero = fit.coef == 0
    assert np.all(np.abs(corr[zero]) <= lam + atol)
    np.testing.assert_allclose(corr[~zero], lam * np.sign(fit.coef[~zero]), atol=atol)


class TestRidgePath:
    def test_matches_the_direct_solution_for_every_lambda(self):
        X, y = make_data()
        lambdas = [0.0, 0.5, 3.0, 100.0]
        coefs, intercepts = ridge_path(X, y, lambdas)
        assert coefs.shape == (4, 6) and intercepts.shape == (4,)
        for lam, coef, intercept in zip(lambdas, coefs, intercepts, strict=True):
            want_coef, want_intercept = ridge_direct(X, y, lam)
            np.testing.assert_allclose(coef, want_coef, rtol=1e-8, atol=1e-10)
            assert intercept == pytest.approx(want_intercept, rel=1e-8)

    def test_lambda_zero_on_rank_deficient_data_is_the_minimum_norm_solution(self):
        X, y = make_data(1, p=3)
        X = np.column_stack([X, X[:, 0] + X[:, 1]])
        coefs, intercepts = ridge_path(X, y, [0.0])
        xc, yc = X - X.mean(axis=0), y - y.mean()
        np.testing.assert_allclose(coefs[0], np.linalg.pinv(xc) @ yc, atol=1e-9)
        assert intercepts[0] == pytest.approx(y.mean() - X.mean(axis=0) @ coefs[0])

    def test_shrinks_monotonically_toward_zero_without_shrinking_the_intercept(self):
        X, y = make_data(2)
        coefs, intercepts = ridge_path(X, y, np.geomspace(1e-3, 1e8, 30))
        norms = np.linalg.norm(coefs, axis=1)
        assert np.all(np.diff(norms) < 0)
        assert norms[-1] < 1e-4 * norms[0]
        assert intercepts[-1] == pytest.approx(y.mean(), rel=1e-4)

    def test_tames_two_almost_identical_features(self):
        rng = np.random.default_rng(3)
        x1 = rng.normal(size=50)
        X = np.column_stack([x1, x1 + rng.normal(0, 0.01, 50)])
        y = X.sum(axis=1) + rng.normal(0, 1, 50)
        coefs, _ = ridge_path(X, y, [0.0, 1.0])
        assert np.abs(coefs[0]).max() > 10, "least squares splits the effect wildly between the twins"
        np.testing.assert_allclose(coefs[1], [1.0, 1.0], atol=0.3)

    @pytest.mark.parametrize("lambdas", [[-1.0], [], [[1.0]], [np.nan], [np.inf]])
    def test_rejects_bad_lambdas(self, lambdas):
        X, y = make_data(4)
        with pytest.raises(ValueError):
            ridge_path(X, y, lambdas)

    def test_does_not_modify_its_inputs(self):
        X, y = make_data(5)
        lambdas = np.array([0.1, 1.0])
        copies = X.copy(), y.copy(), lambdas.copy()
        ridge_path(X, y, lambdas)
        for original, copy in zip((X, y, lambdas), copies, strict=True):
            np.testing.assert_array_equal(original, copy)


class TestEffectiveDof:
    def test_counts_rank_at_zero_and_vanishes_at_infinity(self):
        X, _ = make_data(6, p=4)
        X = np.column_stack([X, 2 * X[:, 0]])
        dof = effective_dof(X, [0.0, 1e12])
        assert dof[0] == pytest.approx(4.0)
        assert dof[1] == pytest.approx(0.0, abs=1e-6)

    def test_equals_the_trace_of_the_hat_matrix(self):
        X, _ = make_data(7)
        xc = X - X.mean(axis=0)
        for lam in (0.3, 10.0, 250.0):
            hat = xc @ np.linalg.solve(xc.T @ xc + lam * np.eye(6), xc.T)
            assert effective_dof(X, [lam])[0] == pytest.approx(np.trace(hat), rel=1e-9)

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            effective_dof(np.ones(5), [1.0])
        with pytest.raises(ValueError):
            effective_dof(np.ones((5, 2)), [-1.0])
        with pytest.raises(ValueError):
            effective_dof(np.array([[1.0, np.inf], [2.0, 3.0]]), [1.0])
        with pytest.raises(ValueError):
            effective_dof(np.ones((1, 2)), [1.0])


class TestSoftThreshold:
    def test_values(self):
        np.testing.assert_allclose(soft_threshold([-3.0, -0.5, 0.0, 0.5, 3.0], 1.0), [-2.0, 0.0, 0.0, 0.0, 2.0])

    def test_zero_threshold_is_identity_and_negative_is_rejected(self):
        z = np.array([-1.5, 0.2, 4.0])
        np.testing.assert_array_equal(soft_threshold(z, 0.0), z)
        with pytest.raises(ValueError):
            soft_threshold(z, -0.1)


class TestLassoCd:
    def test_satisfies_the_optimality_conditions(self):
        X, y = make_data(8, p=10, active=4)
        lam = 0.3
        fit = lasso_cd(X, y, lam)
        assert isinstance(fit, LassoFit)
        assert isinstance(fit.intercept, float)
        assert 0 < np.count_nonzero(fit.coef) < 10
        assert_lasso_kkt(X, y, fit, lam)

    def test_orthogonal_design_is_soft_thresholded_least_squares(self):
        # centered, orthogonal columns with x_jᵀx_j / n = 1: each coordinate decouples into one soft threshold
        rng = np.random.default_rng(9)
        z = rng.normal(size=(64, 5))
        q, _ = np.linalg.qr(z - z.mean(axis=0))
        X = 8.0 * q
        y = X @ np.array([2.0, -1.0, 0.4, -0.1, 0.0]) + 3.0 + rng.normal(0, 0.05, 64)
        ols = X.T @ (y - y.mean()) / 64
        fit = lasso_cd(X, y, lam=0.25)
        np.testing.assert_allclose(fit.coef, np.sign(ols) * np.maximum(np.abs(ols) - 0.25, 0), atol=1e-12)
        assert fit.n_iter <= 2

    def test_beats_nearby_points_on_the_objective(self):
        X, y = make_data(10, p=8, active=3)
        lam = 0.2
        fit = lasso_cd(X, y, lam)
        best = lasso_objective(X, y, fit.coef, fit.intercept, lam)
        rng = np.random.default_rng(11)
        for _ in range(200):
            coef = fit.coef + rng.normal(0, 1e-3, 8)
            intercept = y.mean() - X.mean(axis=0) @ coef
            assert lasso_objective(X, y, coef, intercept, lam) >= best - 1e-12

    def test_lambda_max_gives_all_zeros_and_just_below_does_not(self):
        X, y = make_data(12, p=5)
        lam_max = lasso_lambda_max(X, y)
        assert lam_max == pytest.approx(np.abs((X - X.mean(axis=0)).T @ (y - y.mean())).max() / len(y))
        at = lasso_cd(X, y, lam_max)
        np.testing.assert_array_equal(at.coef, 0.0)
        assert at.intercept == pytest.approx(y.mean())
        assert np.count_nonzero(lasso_cd(X, y, 0.95 * lam_max).coef) >= 1

    def test_lambda_zero_is_least_squares(self):
        X, y = make_data(13, p=4)
        fit = lasso_cd(X, y, 0.0, tol=1e-13)
        coef, intercept = ridge_direct(X, y, 0.0)
        np.testing.assert_allclose(fit.coef, coef, rtol=1e-7)
        assert fit.intercept == pytest.approx(intercept, rel=1e-7)

    def test_follows_the_specified_sweep(self):
        X, y = make_data(14, n=30, p=3)
        lam = 0.4
        n = len(y)
        xc, yc = X - X.mean(axis=0), y - y.mean()
        w = np.array([0.3, -0.2, 0.1])
        start = w.copy()
        for j in range(3):  # one cyclic sweep, each update seeing the ones before it
            r_j = yc - xc @ w + xc[:, j] * w[j]
            z = xc[:, j] @ r_j / n
            w[j] = np.sign(z) * max(abs(z) - lam, 0.0) / (xc[:, j] @ xc[:, j] / n)
        fit = lasso_cd(X, y, lam, coef0=start, max_iter=1, tol=1e9)  # a huge tol stops after the first sweep
        assert fit.n_iter == 1
        np.testing.assert_allclose(fit.coef, w, rtol=1e-12)
        assert fit.intercept == pytest.approx(y.mean() - X.mean(axis=0) @ w)

    def test_gives_up_after_max_iter_sweeps(self):
        X, y = make_data(14, n=30, p=3)
        with pytest.raises(RuntimeError):
            lasso_cd(X, y, 0.4, max_iter=1)

    def test_warm_start_at_the_solution_stops_after_one_sweep(self):
        X, y = make_data(15, p=6, active=3)
        fit = lasso_cd(X, y, 0.1)
        again = lasso_cd(X, y, 0.1, coef0=fit.coef)
        assert again.n_iter == 1
        np.testing.assert_allclose(again.coef, fit.coef, atol=1e-10)

    def test_a_constant_column_gets_a_zero_weight(self):
        X, y = make_data(16, p=4)
        X[:, 2] = 0.1  # centering leaves rounding noise like 1e-17, not exact zeros
        fit = lasso_cd(X, y, 0.05, coef0=[0.0, 0.0, 7.0, 0.0])
        assert fit.coef[2] == 0.0
        assert_lasso_kkt(np.delete(X, 2, axis=1), y, LassoFit(np.delete(fit.coef, 2), fit.intercept, 0), 0.05)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"lam": -0.1},
            {"lam": 0.1, "tol": 0.0},
            {"lam": 0.1, "max_iter": 0},
            {"lam": 0.1, "coef0": [0.0]},
            {"lam": 0.1, "coef0": [0.0, np.nan, 0.0]},
        ],
    )
    def test_rejects_bad_settings(self, kwargs):
        X, y = make_data(17, p=3)
        with pytest.raises(ValueError):
            lasso_cd(X, y, **kwargs)

    def test_does_not_modify_its_inputs(self):
        X, y = make_data(18, p=4)
        coef0 = np.array([0.5, -0.5, 0.0, 1.0])
        copies = X.copy(), y.copy(), coef0.copy()
        lasso_cd(X, y, 0.1, coef0=coef0)
        for original, copy in zip((X, y, coef0), copies, strict=True):
            np.testing.assert_array_equal(original, copy)


class TestLassoPath:
    def test_grid_starts_at_lambda_max_and_ends_at_eps(self):
        X, y = make_data(19, p=6)
        lambdas, coefs, intercepts = lasso_path(X, y, n_lambdas=12, eps=1e-2)
        assert coefs.shape == (12, 6) and intercepts.shape == (12,)
        np.testing.assert_allclose(lambdas, lasso_lambda_max(X, y) * np.geomspace(1, 1e-2, 12))
        np.testing.assert_array_equal(coefs[0], 0.0)

    def test_every_point_is_optimal(self):
        X, y = make_data(20, p=10, active=3)
        lambdas, coefs, intercepts = lasso_path(X, y, n_lambdas=15, eps=1e-3)
        for lam, coef, intercept in zip(lambdas, coefs, intercepts, strict=True):
            assert_lasso_kkt(X, y, LassoFit(coef, intercept, 0), lam)

    def test_finds_the_true_features_first(self):
        rng = np.random.default_rng(21)
        X = rng.normal(size=(100, 50))
        coef = np.zeros(50)
        coef[:5] = [3, -2, 1.5, 1, -1]
        y = X @ coef + rng.normal(0, 1, 100)
        _, coefs, _ = lasso_path(X, y, n_lambdas=40, eps=1e-2)
        first_five = next(c for c in coefs if np.count_nonzero(c) >= 5)
        assert set(np.flatnonzero(first_five)) == set(range(5))
        assert np.count_nonzero(coefs[-1]) > 5

    def test_rejects_bad_settings_and_nothing_to_fit(self):
        X, y = make_data(22, p=3)
        for kwargs in ({"n_lambdas": 0}, {"eps": 0.0}, {"eps": 1.0}):
            with pytest.raises(ValueError):
                lasso_path(X, y, **kwargs)
        with pytest.raises(ValueError):
            lasso_path(X, np.full(len(y), 2.0))


def test_uses_none_of_the_banned_solvers():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "regularize.py").read_text(encoding="utf-8"))
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.ImportFrom):
            used.update(alias.name for alias in node.names)
    assert not BANNED & used, f"do not use {sorted(BANNED & used)}"


def test_path_warm_starts_each_point_from_the_previous(monkeypatch):
    import regularize

    real = regularize.lasso_cd
    signature = inspect.signature(real)
    calls = []

    def spy(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        start = bound.arguments["coef0"]
        fit = real(*args, **kwargs)
        calls.append((None if start is None else np.array(start, dtype=float), fit.coef.copy()))
        return fit

    monkeypatch.setattr(regularize, "lasso_cd", spy)
    X, y = make_data(23, p=5)
    regularize.lasso_path(X, y, n_lambdas=6)
    assert len(calls) == 6
    previous = np.zeros(5)
    for start, coef in calls:
        np.testing.assert_array_equal(np.zeros(5) if start is None else start, previous)
        previous = coef
