import ast
import itertools
import warnings
from pathlib import Path

import numpy as np
import pytest
from logistic import LogisticFit, bce_with_logits, fit_logistic, fit_softmax, sigmoid, softmax_loss_grad
from scipy import optimize


def logistic_data(seed=0, n=500, coef=(1.5, -2.0, 0.5), intercept=-0.5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(coef)))
    p = 1 / (1 + np.exp(-(X @ np.array(coef) + intercept)))
    return X, (rng.random(n) < p).astype(int)


def softmax_data(seed=0, n=300, p=4, k=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    logits = X @ rng.normal(0, 1.5, (p, k)) + rng.normal(0, 0.5, k)
    u = rng.random((n, 1))
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    return X, (u > np.cumsum(probs, axis=1)).sum(axis=1)


def reference_logistic(X, y, l2=0.0):
    X1 = np.column_stack([np.ones(len(y)), X])

    def loss(w):
        z = X1 @ w
        return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * l2 * np.sum(w[1:] ** 2)

    def grad(w):
        p = 1 / (1 + np.exp(-(X1 @ w)))
        g = X1.T @ (p - y) / len(y)
        g[1:] += l2 * w[1:]
        return g

    return optimize.minimize(loss, np.zeros(X1.shape[1]), jac=grad, method="BFGS", options={"gtol": 1e-12}).x


class TestSigmoid:
    def test_values(self):
        np.testing.assert_allclose(sigmoid([0.0, 2.0, -2.0]), [0.5, 1 / (1 + np.exp(-2)), 1 / (1 + np.exp(2))])

    def test_extreme_inputs_without_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = sigmoid(np.array([-1000.0, -np.inf, 1000.0, np.inf]))
        np.testing.assert_array_equal(out, [0.0, 0.0, 1.0, 1.0])

    def test_keeps_tiny_probabilities(self):
        assert sigmoid(-700.0) == pytest.approx(np.exp(-700.0), rel=1e-12, abs=0)
        assert sigmoid(-30.0) == pytest.approx(np.exp(-30.0) / (1 + np.exp(-30.0)), rel=1e-12, abs=0)

    def test_symmetry(self):
        z = np.linspace(-30, 30, 61)
        np.testing.assert_allclose(sigmoid(z) + sigmoid(-z), 1.0, rtol=1e-15)


class TestBce:
    def test_matches_the_naive_formula_on_moderate_logits(self):
        rng = np.random.default_rng(1)
        z = rng.normal(0, 3, 50)
        y = (rng.random(50) < 0.5).astype(float)
        p = 1 / (1 + np.exp(-z))
        naive = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        assert bce_with_logits(z, y) == pytest.approx(naive, rel=1e-12)

    def test_extreme_logits_stay_finite_and_exact(self):
        z = np.array([-800.0, -40.0, 0.0, 40.0, 800.0])
        y = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loss = bce_with_logits(z, y)
        assert loss == pytest.approx((800 + 40 + np.log(2) + 40 + 800) / 5, rel=1e-12)

    def test_confident_and_right_is_almost_free(self):
        loss = bce_with_logits(np.array([50.0, -50.0]), np.array([1.0, 0.0]))
        assert loss == pytest.approx(np.log1p(np.exp(-50.0)), rel=1e-9, abs=0), (
            "log(1 + e^z) - z cancels when z is large"
        )
        assert bce_with_logits(np.array([20.0]), np.array([1.0])) == pytest.approx(np.log1p(np.exp(-20.0)), rel=1e-12)

    def test_returns_a_float_and_rejects_bad_shapes(self):
        assert isinstance(bce_with_logits(np.zeros(3), np.ones(3)), float)
        with pytest.raises(ValueError):
            bce_with_logits(np.zeros(3), np.ones(2))
        with pytest.raises(ValueError):
            bce_with_logits(np.zeros(0), np.zeros(0))


class TestFitLogistic:
    def test_matches_a_generic_optimizer(self):
        X, y = logistic_data()
        fit = fit_logistic(X, y)
        w = reference_logistic(X, y)
        assert isinstance(fit, LogisticFit)
        assert fit.intercept == pytest.approx(w[0], abs=1e-6)
        np.testing.assert_allclose(fit.coef, w[1:], atol=1e-6)

    def test_gradient_is_zero_at_the_solution(self):
        X, y = logistic_data(2)
        fit = fit_logistic(X, y, tol=1e-10)
        p = sigmoid(fit.decision_function(X))
        assert abs(np.mean(p - y)) < 1e-9, "with an intercept, the mean predicted probability equals the base rate"
        np.testing.assert_allclose(X.T @ (p - y) / len(y), 0, atol=1e-9)

    def test_newton_needs_few_steps(self):
        X, y = logistic_data(3)
        assert 1 <= fit_logistic(X, y).n_iter <= 10

    def test_l2_matches_the_penalized_optimum_and_spares_the_intercept(self):
        X, y = logistic_data(4, intercept=2.0)
        fit = fit_logistic(X, y, l2=0.5)
        w = reference_logistic(X, y, l2=0.5)
        assert fit.intercept == pytest.approx(w[0], abs=1e-6)
        np.testing.assert_allclose(fit.coef, w[1:], atol=1e-6)
        assert fit.intercept > 1.0, "the intercept is not shrunk toward 0"

    def test_separable_data_needs_l2_and_weights_grow_as_it_shrinks(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(100, 2))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        norms = [np.linalg.norm(fit_logistic(X, y, l2=l2).coef) for l2 in (1e-1, 1e-2, 1e-3, 1e-4)]
        assert all(a < b for a, b in itertools.pairwise(norms))
        assert norms[-1] > 10 * norms[0]

    def test_backtracking_keeps_newton_from_diverging(self):
        # heavy-tailed features: the full Newton step overshoots, and without the line search the iterates run off
        X = np.array(
            [[48.031, 0.804], [1.816, 27.776], [0.012, 0.001], [33.377, 0.124], [0.0, 1.482], [0.001, 0.242],
             [0.069, 0.004], [26.322, 0.007], [0.141, 0.281], [2.551, 1.948], [4.824, 2.172], [0.022, 0.108],
             [0.002, 0.531], [0.0, 0.679]]
        )  # fmt: skip
        y = np.array([1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0])
        fit = fit_logistic(X, y, l2=1e-3)
        w = reference_logistic(X, y, l2=1e-3)
        assert fit.intercept == pytest.approx(w[0], abs=1e-6)
        np.testing.assert_allclose(fit.coef, w[1:], atol=1e-6)

    def test_max_iter_counts_steps_exactly(self):
        X, y = logistic_data(3)
        steps = fit_logistic(X, y).n_iter
        assert fit_logistic(X, y, max_iter=steps).n_iter == steps
        with pytest.raises(RuntimeError):
            fit_logistic(X, y, max_iter=steps - 1)

    def test_already_optimal_returns_without_a_step(self):
        X = np.array([[-1.0], [1.0], [-1.0], [1.0]])
        fit = fit_logistic(X, [0, 0, 1, 1])
        assert fit.n_iter == 0
        assert fit.coef == pytest.approx([0.0])
        assert fit.intercept == 0.0

    def test_gives_up_when_out_of_iterations(self):
        X, y = logistic_data(6)
        with pytest.raises(RuntimeError) as info:
            fit_logistic(X, y, max_iter=1)
        assert not isinstance(info.value, NotImplementedError)

    def test_singular_hessian_is_a_runtime_error(self):
        X, y = logistic_data(7)
        with pytest.raises(RuntimeError) as info:
            fit_logistic(np.column_stack([X, X[:, 0]]), y)
        assert not isinstance(info.value, NotImplementedError)

    @pytest.mark.parametrize(
        ("X", "y", "kwargs"),
        [
            (np.zeros((4, 1)), [0, 1, 2, 0], {}),
            (np.zeros((4, 1)), [0.5, 1, 0, 0], {}),
            (np.zeros((4, 1)), [0, 1, 0], {}),
            (np.zeros(4), [0, 1, 0, 1], {}),
            (np.zeros((4, 1)), [0, 1, 0, 1], {"l2": -1.0}),
            (np.zeros((4, 1)), [0, 1, 0, 1], {"tol": 0.0}),
            (np.zeros((4, 1)), [0, 1, 0, 1], {"tol": -1.0}),
            (np.zeros((4, 1)), [0, 1, 0, 1], {"max_iter": 0}),
        ],
    )
    def test_rejects_bad_input(self, X, y, kwargs):
        with pytest.raises(ValueError):
            fit_logistic(X, y, **kwargs)

    def test_does_not_modify_its_inputs(self):
        X, y = logistic_data(8)
        X0, y0 = X.copy(), y.copy()
        fit_logistic(X, y, l2=0.1)
        np.testing.assert_array_equal(X, X0)
        np.testing.assert_array_equal(y, y0)


class TestSoftmaxLossGrad:
    def test_uniform_weights_give_log_k(self):
        X, y = softmax_data(k=5)
        loss, _ = softmax_loss_grad(np.zeros((X.shape[1] + 1, 5)), X, y)
        assert loss == pytest.approx(np.log(5))

    def test_gradient_matches_finite_differences(self):
        X, y = softmax_data(1, n=40, p=3, k=4)
        rng = np.random.default_rng(9)
        W = rng.normal(0, 0.7, (4, 4))
        _, grad = softmax_loss_grad(W, X, y, l2=0.3)
        h = 1e-6
        numeric = np.zeros_like(W)
        for idx in np.ndindex(*W.shape):
            up, down = W.copy(), W.copy()
            up[idx] += h
            down[idx] -= h
            numeric[idx] = (softmax_loss_grad(up, X, y, 0.3)[0] - softmax_loss_grad(down, X, y, 0.3)[0]) / (2 * h)
        np.testing.assert_allclose(grad, numeric, atol=1e-7)

    def test_two_classes_reduce_to_logistic(self):
        X, y = logistic_data(10, n=60)
        rng = np.random.default_rng(11)
        W = rng.normal(size=(4, 2))
        z = np.column_stack([np.ones(60), X]) @ (W[:, 1] - W[:, 0])
        assert softmax_loss_grad(W, X, y)[0] == pytest.approx(bce_with_logits(z, y.astype(float)), rel=1e-12)

    def test_huge_logits_stay_finite(self):
        X = np.array([[1.0], [-1.0]])
        W = np.array([[0.0, 0.0], [1000.0, -1000.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loss, grad = softmax_loss_grad(W, X, np.array([1, 1]))
        assert loss == pytest.approx(1000.0)  # half the samples pay 2000 nats
        assert np.isfinite(grad).all()

    def test_shifts_each_row_by_its_own_max(self):
        X = np.array([[1.0], [-1.0]])
        W = np.array([[0.0, 0.0], [1000.0, 999.0]])  # logits [1000, 999] and [-1000, -999]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loss, grad = softmax_loss_grad(W, X, np.array([0, 1]))
        assert loss == pytest.approx(np.log1p(np.exp(-1.0)))
        assert np.isfinite(grad).all()

    def test_penalty_skips_the_intercept_row(self):
        X, y = softmax_data(12, k=3)
        W = np.zeros((X.shape[1] + 1, 3))
        W[0] = [5.0, -1.0, 2.0]
        assert softmax_loss_grad(W, X, y, l2=10.0)[0] == pytest.approx(softmax_loss_grad(W, X, y)[0])

    @pytest.mark.parametrize(("w_shape", "y"), [((3, 3), [0, 1, 2, 0]), ((4, 3), [0, 1, 3, 0]), ((4, 3), [0, 1, 2])])
    def test_rejects_bad_shapes_and_labels(self, w_shape, y):
        with pytest.raises(ValueError):
            softmax_loss_grad(np.zeros(w_shape), np.zeros((4, 3)), np.array(y))


class TestFitSoftmax:
    def test_reaches_a_stationary_point(self):
        X, y = softmax_data(13)
        W = fit_softmax(X, y, n_classes=3, lr=1.0, steps=3000, l2=0.01)
        _, grad = softmax_loss_grad(W, X, y, 0.01)
        assert np.abs(grad).max() < 1e-6

    def test_follows_plain_gradient_descent(self):
        X, y = softmax_data(14, n=50)
        W = np.zeros((5, 3))
        for _ in range(4):
            W = W - 0.5 * softmax_loss_grad(W, X, y, 0.1)[1]
        np.testing.assert_allclose(fit_softmax(X, y, 3, lr=0.5, steps=4, l2=0.1), W, rtol=1e-12)

    def test_columns_sum_to_zero_from_a_zero_start(self):
        # each gradient row sums to zero over classes, so gradient descent from W = 0 stays on that subspace
        X, y = softmax_data(15)
        W = fit_softmax(X, y, n_classes=3, lr=0.5, steps=200)
        np.testing.assert_allclose(W.sum(axis=1), 0, atol=1e-12)

    def test_beats_the_majority_class(self):
        X, y = softmax_data(16, n=600)
        W = fit_softmax(X[:400], y[:400], n_classes=3, lr=1.0, steps=500)
        pred = np.argmax(np.column_stack([np.ones(200), X[400:]]) @ W, axis=1)
        assert np.mean(pred == y[400:]) > np.bincount(y[400:]).max() / 200 + 0.15

    def test_zero_steps_and_bad_settings(self):
        X, y = softmax_data(17, n=20)
        np.testing.assert_array_equal(fit_softmax(X, y, 3, lr=0.1, steps=0), np.zeros((5, 3)))
        for kwargs in ({"lr": 0.0, "steps": 1}, {"lr": 0.1, "steps": -1}, {"lr": 0.1, "steps": 1, "l2": -1.0}):
            with pytest.raises(ValueError):
                fit_softmax(X, y, 3, **kwargs)
        with pytest.raises(ValueError):
            fit_softmax(X, y, 1, lr=0.1, steps=1)
        with pytest.raises(ValueError):
            fit_softmax(X, y, 2, lr=0.1, steps=0)  # labels go up to 2


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "logistic.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "dataclasses", "numpy", "typing"}, f"do not import {sorted(modules)}"
