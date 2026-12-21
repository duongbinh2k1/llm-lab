import tracemalloc

import numpy as np
import pytest
from backprop import (
    cross_entropy,
    linear,
    linear_backward,
    mlp_loss_and_grads,
    relu_backward,
    softmax,
    softmax_backward,
)


def numerical_grad(f, x, h=1e-6):
    """Central differences of the scalar function f with respect to every entry of x (changed in place, restored)."""
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + h
        up = f()
        x[i] = old - h
        down = f()
        x[i] = old
        grad[i] = (up - down) / (2 * h)
    return grad


def assert_close(got, expected, name):
    assert got.shape == expected.shape, f"{name}: shape {got.shape}, expected {expected.shape} (the input's shape)"
    err = np.abs(got - expected).max() / max(np.abs(expected).max(), 1e-12)
    assert err < 1e-6, f"{name}: relative error {err:.1e} against finite differences"


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_linear_backward_matches_finite_differences(rng):
    x, w, b = rng.normal(size=(5, 4)), rng.normal(size=(3, 4)), rng.normal(size=3)
    c = rng.normal(size=(5, 3))  # loss = sum(c * y), so dL/dy = c

    def loss():
        return float((c * linear(x, w, b)).sum())

    dx, dw, db = linear_backward(c, x, w)
    assert_close(dx, numerical_grad(loss, x), "dx")
    assert_close(dw, numerical_grad(loss, w), "dw")
    assert_close(db, numerical_grad(loss, b), "db")


def test_linear_backward_sums_over_every_leading_dim(rng):
    x, w, b = rng.normal(size=(2, 3, 4)), rng.normal(size=(5, 4)), rng.normal(size=5)
    c = rng.normal(size=(2, 3, 5))

    def loss():
        return float((c * linear(x, w, b)).sum())

    dx, dw, db = linear_backward(c, x, w)
    assert_close(dx, numerical_grad(loss, x), "dx with (batch, seq, in) input")
    assert_close(dw, numerical_grad(loss, w), "dw with (batch, seq, in) input: sum over batch and seq")
    assert_close(db, numerical_grad(loss, b), "db with (batch, seq, in) input: b was broadcast over batch and seq")


def test_relu_backward(rng):
    x = np.array([-2.0, -0.5, 0.0, 0.5, 3.0])
    dy = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert relu_backward(dy, x).tolist() == [0.0, 0.0, 0.0, 4.0, 5.0], "gradient passes only where x > 0"


@pytest.mark.parametrize("shape", [(3, 6), (2, 3, 6)])
def test_softmax_backward_matches_finite_differences(rng, shape):
    z = rng.normal(size=shape)
    c = rng.normal(size=shape)

    def loss():
        return float((c * softmax(z)).sum())

    assert_close(softmax_backward(softmax(z), c), numerical_grad(loss, z), f"softmax_backward on {shape}, last axis")


def test_softmax_backward_builds_no_jacobian(rng):
    p = softmax(rng.normal(size=(2, 5000)))
    dp = rng.normal(size=p.shape)
    tracemalloc.start()
    softmax_backward(p, dp)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 5 * p.nbytes, (
        f"peak {peak / 1e6:.0f} MB for a {p.nbytes / 1e6:.1f} MB input: a (5000, 5000) Jacobian per row is 200 MB"
    )


def test_cross_entropy_value_and_gradient(rng):
    logits = rng.normal(size=(4, 5))
    targets = np.array([0, 3, 3, 1])

    def loss():
        return cross_entropy(logits, targets)[0]

    value, dlogits = cross_entropy(logits, targets)
    log_probs = np.log(softmax(logits))
    assert value == pytest.approx(-log_probs[np.arange(4), targets].mean()), "mean of -log p[target]"
    assert_close(dlogits, numerical_grad(loss, logits), "dlogits")


def test_cross_entropy_gradient_rows_sum_to_zero_and_by_hand():
    value, dlogits = cross_entropy(np.zeros((2, 4)), np.array([1, 2]))
    assert value == pytest.approx(np.log(4)), "uniform logits over 4 classes: loss ln 4"
    expected = np.array([[0.25, -0.75, 0.25, 0.25], [0.25, 0.25, -0.75, 0.25]]) / 2
    assert np.allclose(dlogits, expected), f"(softmax - onehot) / batch, got {dlogits.tolist()}"


def test_cross_entropy_is_stable_for_huge_logits():
    logits = np.array([[1000.0, 0.0, -1000.0], [-1000.0, 1000.0, 0.0]])
    value, dlogits = cross_entropy(logits, np.array([2, 1]))
    assert np.isfinite(value) and np.all(np.isfinite(dlogits)), "subtract the row max: exp(1000) overflows"
    assert value == pytest.approx(1000.0), "first row puts -2000 on its target: loss (2000 + 0) / 2"


def test_cross_entropy_rejects_bad_shapes():
    with pytest.raises(ValueError):
        cross_entropy(np.zeros((2, 3)), np.array([0, 1, 2]))
    for logits, targets in (
        (np.zeros(3), np.array([0])),
        (np.zeros((2, 3, 4)), np.array([0, 1])),
        (np.zeros((2, 3)), np.zeros((2, 1), dtype=int)),
    ):
        with pytest.raises(ValueError):
            cross_entropy(logits, targets)


def make_mlp(rng, d_in=4, d_hidden=6, classes=3):
    return {
        "w1": rng.normal(size=(d_hidden, d_in)),
        "b1": rng.normal(size=d_hidden) * 0.1,
        "w2": rng.normal(size=(classes, d_hidden)),
        "b2": rng.normal(size=classes) * 0.1,
    }


def test_mlp_gradients_match_finite_differences(rng):
    params = make_mlp(rng)
    x = rng.normal(size=(7, 4))
    targets = rng.integers(0, 3, size=7)
    _, grads = mlp_loss_and_grads(params, x, targets)
    assert set(grads) == set(params), "one gradient per parameter, same keys"
    for name, p in params.items():
        assert_close(grads[name], numerical_grad(lambda: mlp_loss_and_grads(params, x, targets)[0], p), name)


def test_mlp_gradient_descent_reduces_the_loss(rng):
    params = make_mlp(rng)
    x = rng.normal(size=(32, 4))
    targets = (x[:, 0] > 0).astype(int) + (x[:, 1] > 0)  # 3 classes
    first, _ = mlp_loss_and_grads(params, x, targets)
    for _ in range(200):
        _, grads = mlp_loss_and_grads(params, x, targets)
        params = {k: v - 0.1 * grads[k] for k, v in params.items()}
    last, _ = mlp_loss_and_grads(params, x, targets)
    assert last < 0.5 * first, f"200 steps of gradient descent should halve the loss: {first:.3f} -> {last:.3f}"


def test_mlp_does_not_change_its_inputs(rng):
    params = make_mlp(rng)
    copies = {k: v.copy() for k, v in params.items()}
    x = rng.normal(size=(5, 4))
    x_copy = x.copy()
    mlp_loss_and_grads(params, x, np.array([0, 1, 2, 0, 1]))
    assert all(np.array_equal(params[k], copies[k]) for k in params) and np.array_equal(x, x_copy)
