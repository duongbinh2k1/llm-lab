import math

import numpy as np
from softmax import logsumexp, softmax


def reference_softmax(row):
    """Exact softmax of a short list, computed in Python floats with the max trick."""
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    return [v / sum(exps) for v in exps]


def test_softmax_matches_hand_computed_values():
    got = softmax(np.array([1.0, 2.0, 3.0]))
    expected = [0.09003057, 0.24472847, 0.66524096]
    assert np.allclose(got, expected, atol=1e-7), f"softmax([1, 2, 3]) should be ≈ {expected}, got {got}"


def test_softmax_survives_large_logits():
    got = softmax(np.array([1000.0, 1001.0]))
    assert np.all(np.isfinite(got)), f"softmax([1000, 1001]) must not contain inf/nan, got {got}"
    assert np.allclose(got, [0.26894142, 0.73105858]), f"softmax([1000, 1001]) should equal softmax([0, 1]), got {got}"


def test_softmax_survives_very_negative_logits():
    got = softmax(np.array([-1000.0, -1001.0]))
    assert np.all(np.isfinite(got)), f"softmax([-1000, -1001]) must not be nan (0/0), got {got}"
    assert np.allclose(got, [0.73105858, 0.26894142]), f"expected ≈ [0.7311, 0.2689], got {got}"


def test_softmax_rows_of_a_batch_sum_to_one():
    logits = np.random.default_rng(0).normal(scale=300.0, size=(8, 50))
    sums = softmax(logits, axis=-1).sum(axis=-1)
    assert np.allclose(sums, 1.0), f"each row of a (8, 50) batch must sum to 1, got row sums {sums}"


def test_softmax_normalizes_each_row_on_its_own():
    """Rows far apart in scale: a max taken over the whole batch would turn the second row into 0 / 0."""
    got = softmax(np.array([[1000.0, 1001.0], [-1000.0, -999.0]]))
    expected = [[0.26894142, 0.73105858], [0.26894142, 0.73105858]]
    assert np.allclose(got, expected), (
        f"each row must be softmaxed with its own max; expected {expected}, got {got.tolist()}"
    )


def test_softmax_respects_the_axis_argument():
    logits = np.array([[1.0, 2.0], [3.0, 5.0]])
    got = softmax(logits, axis=0)
    expected = np.array([reference_softmax([1.0, 3.0]), reference_softmax([2.0, 5.0])]).T
    assert np.allclose(got, expected), f"softmax(x, axis=0) must normalize columns; expected {expected}, got {got}"


def test_softmax_keeps_float32():
    got = softmax(np.array([1.0, 2.0], dtype=np.float32))
    assert got.dtype == np.float32, f"float32 in must give float32 out, got {got.dtype}"


def test_softmax_does_not_modify_its_input():
    logits = np.array([[1000.0, 1001.0]])
    softmax(logits)
    assert np.array_equal(logits, [[1000.0, 1001.0]]), f"the input array was modified in place: {logits}"


def test_logsumexp_survives_large_logits():
    got = logsumexp(np.array([1000.0, 1001.0]))
    expected = 1001.0 + math.log(1.0 + math.exp(-1.0))
    assert np.isclose(got, expected), f"logsumexp([1000, 1001]) should be ≈ {expected:.4f}, got {got}"


def test_logsumexp_removes_the_reduced_axis():
    got = logsumexp(np.zeros((4, 5)), axis=-1)
    assert got.shape == (4,), f"logsumexp of shape (4, 5) along axis -1 should have shape (4,), got {got.shape}"
    assert np.allclose(got, math.log(5)), f"logsumexp of five zeros is log(5) ≈ {math.log(5):.4f}, got {got}"


def test_logsumexp_handles_rows_on_very_different_scales():
    got = logsumexp(np.array([[1000.0, 1001.0], [-1000.0, -999.0]]), axis=-1)
    offset = math.log(1.0 + math.exp(-1.0))
    expected = [1001.0 + offset, -999.0 + offset]
    assert np.allclose(got, expected), f"each row needs its own max; expected {expected}, got {got.tolist()}"


def test_logsumexp_respects_the_axis_argument():
    logits = np.array([[1.0, 2.0], [3.0, 5.0]])
    got = logsumexp(logits, axis=0)
    expected = [math.log(math.exp(1.0) + math.exp(3.0)), math.log(math.exp(2.0) + math.exp(5.0))]
    assert np.allclose(got, expected), f"logsumexp(x, axis=0) must reduce columns; expected {expected}, got {got}"


def test_log_softmax_identity_holds():
    logits = np.random.default_rng(1).normal(scale=50.0, size=(3, 7))
    log_probs = logits - logsumexp(logits, axis=-1)[:, None]
    assert np.allclose(np.exp(log_probs), softmax(logits)), "x - logsumexp(x) must equal log(softmax(x))"
