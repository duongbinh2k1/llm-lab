import ast
from pathlib import Path

import numpy as np
import pytest
from linreg import LinearFit, fit_gd, fit_power_law, fit_qr, r2_score, standard_errors
from scipy import stats

BANNED = {"lstsq", "inv", "solve", "pinv", "polyfit"}


def make_data(seed=0, n=60, p=3, noise=0.5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)) * rng.uniform(0.5, 3.0, p) + rng.normal(0, 4, p)
    coef = rng.normal(0, 2, p)
    y = X @ coef + 1.5 + rng.normal(0, noise, n)
    return X, y


def reference(X, y):
    design = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    return beta[1:], beta[0]


class TestFitQr:
    def test_matches_lstsq(self):
        X, y = make_data()
        fit = fit_qr(X, y)
        coef, intercept = reference(X, y)
        assert isinstance(fit, LinearFit)
        np.testing.assert_allclose(fit.coef, coef, rtol=1e-10, atol=1e-12)
        assert fit.intercept == pytest.approx(intercept, rel=1e-10)
        assert isinstance(fit.intercept, float)

    def test_hand_computed_example(self):
        fit = fit_qr([[1], [2], [3], [4], [5]], [1, 3, 2, 5, 4])
        assert fit.coef == pytest.approx([0.8])
        assert fit.intercept == pytest.approx(0.6)

    def test_residuals_are_orthogonal_to_the_columns(self):
        X, y = make_data(1, n=40, p=4)
        r = y - fit_qr(X, y).predict(X)
        assert abs(r.sum()) < 1e-9
        np.testing.assert_allclose(X.T @ r, 0, atol=1e-8)

    def test_recovers_an_exact_line(self):
        X = np.arange(10.0)[:, None]
        fit = fit_qr(X, 3 - 2 * X[:, 0])
        assert fit.coef == pytest.approx([-2.0])
        assert fit.intercept == pytest.approx(3.0)

    def test_stays_accurate_on_an_ill_conditioned_polynomial(self):
        # cond(X) ≈ 7e8, cond(X.T X) ≈ 7e17: the normal equations lose every digit here
        x = np.linspace(0, 1, 50)
        X = np.vander(x, 13, increasing=True)[:, 1:]
        y = 1.0 + X.sum(axis=1)
        fit = fit_qr(X, y)
        np.testing.assert_allclose(fit.coef, 1.0, atol=1e-5)
        assert fit.intercept == pytest.approx(1.0, abs=1e-7)

    def test_rejects_dependent_columns(self):
        X, y = make_data(2)
        with pytest.raises(ValueError):
            fit_qr(np.column_stack([X, 2 * X[:, 0] - X[:, 1]]), y)

    def test_a_constant_column_duplicates_the_intercept(self):
        X, y = make_data(3)
        with pytest.raises(ValueError):
            fit_qr(np.column_stack([X, np.full(len(y), 7.0)]), y)

    def test_rank_check_is_relative_to_the_scale_of_x(self):
        X, y = make_data(20)
        coef, intercept = reference(X, y)
        fit = fit_qr(X * 1e-12, y)
        np.testing.assert_allclose(fit.coef, coef * 1e12, rtol=1e-8)
        assert fit.intercept == pytest.approx(intercept, rel=1e-8)

    def test_rejects_too_few_rows(self):
        with pytest.raises(ValueError):
            fit_qr(np.eye(3), [1.0, 2.0, 3.0])

    @pytest.mark.parametrize(
        ("X", "y"),
        [
            (np.arange(5.0), np.arange(5.0)),
            (np.ones((5, 1)), np.ones((5, 1))),
            (np.ones((5, 1)), np.ones(4)),
            (np.array([[1.0], [np.nan], [3.0], [4.0]]), np.arange(4.0)),
            (np.arange(4.0)[:, None], np.array([1.0, np.inf, 2.0, 3.0])),
        ],
    )
    def test_rejects_bad_shapes_and_values(self, X, y):
        with pytest.raises(ValueError):
            fit_qr(X, y)

    def test_does_not_modify_its_inputs(self):
        X, y = make_data(4)
        X0, y0 = X.copy(), y.copy()
        fit_qr(X, y)
        np.testing.assert_array_equal(X, X0)
        np.testing.assert_array_equal(y, y0)


class TestFitGd:
    def test_follows_the_specified_steps(self):
        X, y = make_data(5, n=20, p=2)
        mean, std = X.mean(axis=0), X.std(axis=0)
        z = (X - mean) / std
        w, b = np.zeros(2), 0.0
        for _ in range(3):
            r = z @ w + b - y
            w, b = w - 0.1 * 2 / 20 * (z.T @ r), b - 0.1 * 2 / 20 * r.sum()
        fit = fit_gd(X, y, lr=0.1, steps=3)
        np.testing.assert_allclose(fit.coef, w / std, rtol=1e-12)
        assert fit.intercept == pytest.approx(b - mean @ (w / std), rel=1e-12)

    def test_converges_to_least_squares(self):
        X, y = make_data(6)
        fit = fit_gd(X, y, lr=0.2, steps=2000)
        coef, intercept = reference(X, y)
        np.testing.assert_allclose(fit.coef, coef, rtol=1e-8)
        assert fit.intercept == pytest.approx(intercept, rel=1e-8)

    def test_wildly_different_scales_converge_after_standardizing(self):
        rng = np.random.default_rng(0)
        X = np.column_stack([rng.normal(0, 1, 200), rng.normal(0, 1000, 200)])
        y = X @ [2.0, 0.003] + 1 + rng.normal(0, 0.1, 200)
        fit = fit_gd(X, y, lr=0.4, steps=50)
        coef, intercept = reference(X, y)
        np.testing.assert_allclose(fit.coef, coef, rtol=1e-9)
        assert fit.intercept == pytest.approx(intercept, rel=1e-9)

    def test_zero_steps_predicts_zero(self):
        X, y = make_data(7)
        fit = fit_gd(X, y, lr=0.1, steps=0)
        np.testing.assert_array_equal(fit.coef, 0.0)
        assert fit.intercept == 0.0

    @pytest.mark.parametrize(("lr", "steps"), [(0.0, 10), (-0.1, 10), (0.1, -1)])
    def test_rejects_bad_settings(self, lr, steps):
        X, y = make_data(8)
        with pytest.raises(ValueError):
            fit_gd(X, y, lr=lr, steps=steps)

    def test_rejects_a_constant_column(self):
        X, y = make_data(9)
        X[:, 1] = 0.1  # its std is a rounding error like 1e-17, not exactly 0
        with pytest.raises(ValueError):
            fit_gd(X, y, lr=0.1, steps=10)


class TestR2:
    def test_hand_computed(self):
        assert r2_score([1, 3, 2, 5, 4], [1.4, 2.2, 3.0, 3.8, 4.6]) == pytest.approx(0.64)

    def test_perfect_and_mean_predictions(self):
        y = np.array([2.0, 5.0, 1.0, 7.0])
        assert r2_score(y, y) == 1.0
        assert r2_score(y, np.full(4, y.mean())) == pytest.approx(0.0, abs=1e-15)

    def test_can_be_negative(self):
        assert r2_score([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-3.0)

    def test_rejects_constant_targets_and_mismatched_shapes(self):
        with pytest.raises(ValueError):
            r2_score([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            r2_score([1.0, 2.0, 3.0], [1.0, 2.0])
        with pytest.raises(ValueError):
            r2_score([[1.0, 2.0], [3.0, 5.0]], [[1.0, 2.0], [3.0, 4.0]])


class TestStandardErrors:
    def test_hand_computed_example(self):
        # RSS = 3.6 on 5 - 1 - 1 = 3 degrees of freedom, Sxx = 10: SE = sqrt(1.2 / 10)
        se = standard_errors([[1], [2], [3], [4], [5]], [1, 3, 2, 5, 4])
        assert se == pytest.approx([np.sqrt(0.12)])

    def test_matches_the_textbook_formula(self):
        X, y = make_data(10, n=50, p=4)
        design = np.column_stack([np.ones(50), X])
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        resid = y - design @ beta
        cov = resid @ resid / (50 - 5) * np.linalg.inv(design.T @ design)
        np.testing.assert_allclose(standard_errors(X, y), np.sqrt(np.diag(cov))[1:], rtol=1e-9)

    def test_t_intervals_cover_at_the_nominal_rate(self):
        rng = np.random.default_rng(11)
        n, p = 30, 3
        X = rng.normal(size=(n, p))
        beta = np.array([1.0, -2.0, 0.5])
        t = stats.t.ppf(0.975, n - p - 1)
        trials = 1500
        covered = 0
        for _ in range(trials):
            y = X @ beta + 2 + rng.normal(size=n)
            fit = fit_qr(X, y)
            covered += abs(fit.coef[0] - beta[0]) <= t * standard_errors(X, y)[0]
        assert 0.93 <= covered / trials <= 0.97  # the binomial noise of 1500 trials is about ±0.6 %

    def test_rejects_no_degrees_of_freedom_left(self):
        with pytest.raises(ValueError):
            standard_errors([[1.0], [2.0]], [1.0, 3.0])
        with pytest.raises(ValueError):
            standard_errors([[1.0, 0.0], [2.0, 1.0], [3.0, 5.0]], [1.0, 3.0, 2.0])


class TestPowerLaw:
    def test_recovers_an_exact_power_law(self):
        n = np.geomspace(1e6, 1e9, 7)
        a, alpha = fit_power_law(n, 406.4 * n**-0.34)
        assert a == pytest.approx(406.4, rel=1e-9)
        assert alpha == pytest.approx(0.34, rel=1e-9)
        assert isinstance(a, float) and isinstance(alpha, float)

    def test_is_least_squares_in_log_space(self):
        rng = np.random.default_rng(12)
        n = np.geomspace(1e3, 1e7, 12)
        loss = 30 * n**-0.2 * np.exp(rng.normal(0, 0.05, 12))
        slope, intercept = np.polyfit(np.log(n), np.log(loss), 1)
        a, alpha = fit_power_law(n, loss)
        assert alpha == pytest.approx(-slope, rel=1e-9)
        assert a == pytest.approx(np.exp(intercept), rel=1e-9)

    @pytest.mark.parametrize(
        ("n", "loss"),
        [([1.0, 0.0, 3.0], [1.0, 1.0, 1.0]), ([1.0, 2.0, 3.0], [1.0, -1.0, 1.0]), ([1.0, 2.0], [1.0, 2.0, 3.0])],
    )
    def test_rejects_bad_input(self, n, loss):
        with pytest.raises(ValueError):
            fit_power_law(n, loss)


def test_uses_none_of_the_banned_solvers():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "linreg.py").read_text(encoding="utf-8"))
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.ImportFrom):
            used.update(alias.name for alias in node.names)
    assert not BANNED & used, f"do not use {sorted(BANNED & used)}"
