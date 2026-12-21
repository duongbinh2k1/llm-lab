import math
import warnings

import numpy as np
import pytest
from info import bits_per_byte, cross_entropy, entropy, kl_divergence, kl_from_logits, perplexity


@pytest.fixture(autouse=True)
def no_numpy_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def test_entropy_by_hand():
    assert entropy(np.array([0.5, 0.5])) == pytest.approx(math.log(2))
    assert entropy(np.array([0.25] * 4)) == pytest.approx(math.log(4)), "uniform over V outcomes: log V"
    assert entropy(np.array([1.0, 0.0, 0.0])) == 0.0, "a certain outcome has no surprise; 0 · log 0 counts as 0"


def test_entropy_along_the_last_axis():
    p = np.array([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
    expected = [math.log(2), -(0.2 * math.log(0.2) + 0.3 * math.log(0.3) + 0.5 * math.log(0.5))]
    assert np.allclose(entropy(p), expected)


def test_cross_entropy_and_kl_by_hand():
    p, q = np.array([0.5, 0.5]), np.array([0.9, 0.1])
    assert cross_entropy(p, q) == pytest.approx(-(0.5 * math.log(0.9) + 0.5 * math.log(0.1)))
    assert kl_divergence(p, q) == pytest.approx(0.5108256, rel=1e-6)
    assert kl_divergence(q, p) == pytest.approx(0.3680642, rel=1e-6), "KL is not symmetric"


def test_cross_entropy_is_entropy_plus_kl():
    rng = np.random.default_rng(0)
    p, q = rng.dirichlet(np.ones(50), size=20), rng.dirichlet(np.ones(50), size=20)
    assert np.allclose(cross_entropy(p, q), entropy(p) + kl_divergence(p, q))
    assert np.all(kl_divergence(p, q) > 0) and np.all(cross_entropy(p, q) >= entropy(p)), "Gibbs' inequality"
    assert np.allclose(kl_divergence(p, p), 0.0)


def test_zero_mass_where_p_has_mass_is_infinite():
    p, q = np.array([0.5, 0.5, 0.0]), np.array([1.0, 0.0, 0.0])
    assert cross_entropy(p, q) == np.inf and kl_divergence(p, q) == np.inf
    assert kl_divergence(q, p) == pytest.approx(math.log(2)), "q's zero entries cost nothing in KL(q ‖ p)"
    assert np.isfinite(cross_entropy(q, p))


def test_mixed_rows_keep_finite_values_finite():
    p = np.array([[0.5, 0.5], [0.5, 0.5]])
    q = np.array([[1.0, 0.0], [0.5, 0.5]])
    assert kl_divergence(p, q).tolist() == [np.inf, 0.0]
    assert cross_entropy(p, q).tolist() == [np.inf, pytest.approx(math.log(2))]


def test_kl_is_never_negative_for_nearly_equal_distributions():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(2000, 30))
    b = a + 1e-8 * rng.normal(size=a.shape)
    assert np.all(kl_from_logits(a, b) >= 0.0), "rounding can make Σ p (log p - log q) slightly negative: clamp at 0"
    pa = np.exp(a) / np.exp(a).sum(-1, keepdims=True)
    pb = np.exp(b) / np.exp(b).sum(-1, keepdims=True)
    assert np.all(kl_divergence(pa, pb) >= 0.0)


def test_kl_with_a_subnormal_probability_is_finite():
    p, q = np.array([0.5, 0.5]), np.array([1.0 - 1e-310, 1e-310])
    assert kl_divergence(p, q) == pytest.approx(0.5 * math.log(0.5) + 0.5 * (math.log(0.5) - math.log(1e-310)))


def test_rejects_non_distributions():
    good = np.array([0.5, 0.5])
    checks = (
        entropy,
        lambda x: cross_entropy(x, good),
        lambda x: cross_entropy(good, x),
        lambda x: kl_divergence(x, good),
        lambda x: kl_divergence(good, x),
    )
    for bad in (np.array([0.5, 0.6]), np.array([1.2, -0.2])):
        for check in checks:
            with pytest.raises(ValueError):
                check(bad)


def test_kl_from_logits_matches_probabilities():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(5, 30)), rng.normal(size=(5, 30))
    pa = np.exp(a) / np.exp(a).sum(-1, keepdims=True)
    pb = np.exp(b) / np.exp(b).sum(-1, keepdims=True)
    assert np.allclose(kl_from_logits(a, b), kl_divergence(pa, pb))


def test_kl_from_logits_is_stable_and_shift_invariant():
    a = np.array([1000.0, 0.0, -1000.0])
    b = np.array([0.0, 1000.0, -5000.0])
    got = kl_from_logits(a, b)
    assert np.isfinite(got) and got == pytest.approx(1000.0, rel=1e-9), "exp(1000) overflows: work in log space"
    assert kl_from_logits(a + 1e4, a) == pytest.approx(0.0, abs=1e-12), "logits are defined up to a constant"
    assert kl_from_logits(a, a) >= 0.0


def test_kl_from_logits_with_masked_tokens():
    assert kl_from_logits(np.array([0.0, -np.inf]), np.array([0.0, 0.0])) == pytest.approx(math.log(2))
    assert kl_from_logits(np.array([0.0, 0.0]), np.array([0.0, -np.inf])) == np.inf
    assert kl_from_logits(np.array([0.0, -np.inf]), np.array([1.0, -np.inf])) == pytest.approx(0.0, abs=1e-15)
    with pytest.raises(ValueError):
        kl_from_logits(np.array([-np.inf, -np.inf]), np.array([0.0, 0.0]))


def test_perplexity():
    assert perplexity(np.log(np.full(10, 0.25))) == pytest.approx(4.0), "uniform over 4 tokens: perplexity 4"
    assert perplexity(np.log(np.array([0.5, 0.125]))) == pytest.approx(4.0), "geometric mean of 1/p: sqrt(2 · 8)"
    for bad in (np.array([]), np.array([-1.0, 0.5])):
        with pytest.raises(ValueError):
            perplexity(bad)


def test_bits_per_byte():
    assert bits_per_byte(1000 * math.log(2), 1000) == pytest.approx(1.0)
    assert bits_per_byte(2.8 * 999, 1160) == pytest.approx(2.8 * 999 / math.log(2) / 1160)
    with pytest.raises(ValueError):
        bits_per_byte(1.0, 0)
