import warnings

import numpy as np
import pytest
from samplers import gumbel_max, sample_categorical, speculative_accept

# 99.99th percentile of the chi-square distribution, by degrees of freedom
CHI2_9999 = {1: 15.14, 2: 18.42, 3: 21.11, 4: 23.51, 5: 25.74, 6: 27.86}


def assert_matches(samples, probs, label):
    """Pearson chi-square goodness of fit: fails a correct sampler about once in ten thousand seeds."""
    probs = np.asarray(probs, dtype=np.float64) / np.sum(probs)
    n = samples.size
    observed = np.bincount(samples, minlength=probs.size)
    assert observed.size == probs.size, f"{label}: sampled an index outside the vocabulary"
    assert np.all(observed[probs == 0] == 0), f"{label}: sampled an outcome of probability 0"
    support = probs > 0
    expected = n * probs[support]
    chi2 = float(((observed[support] - expected) ** 2 / expected).sum())
    df = int(support.sum()) - 1
    assert chi2 < CHI2_9999[df], (
        f"{label}: chi-square {chi2:.1f} with {df} degrees of freedom; frequencies {observed / n}"
    )


@pytest.fixture(autouse=True)
def no_numpy_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


P = np.array([0.5, 0.3, 0.2])
Q = np.array([0.2, 0.3, 0.5])


def test_categorical_matches_probabilities():
    probs = np.array([0.05, 0.4, 0.0, 0.25, 0.3, 0.0])
    samples = sample_categorical(probs, np.random.default_rng(0), 200_000)
    assert samples.shape == (200_000,)
    assert_matches(samples, probs, "sample_categorical")


def test_categorical_accepts_unnormalized_weights():
    assert_matches(
        sample_categorical(np.array([2.0, 6.0, 2.0]), np.random.default_rng(1), 100_000), [0.2, 0.6, 0.2], "weights"
    )


class ConstantRng:
    """Stands in for np.random.Generator and returns the same uniform number every time."""

    def __init__(self, value):
        self.value = value

    def random(self, size=None, dtype=None, out=None):
        return np.full(size, self.value)

    def uniform(self, low=0.0, high=1.0, size=None):
        return np.full(size, low + (high - low) * self.value)


LARGEST_U = np.nextafter(1.0, 0.0)  # the largest number rng.random() can return


def test_categorical_edges_of_the_unit_interval():
    probs = np.array([0.0, 0.5, 0.0, 0.5, 0.0])
    assert sample_categorical(probs, ConstantRng(0.0), 3).tolist() == [1, 1, 1], "u = 0 must skip leading zeros"
    assert sample_categorical(probs, ConstantRng(0.5), 1).tolist() == [3], "u on a cdf step belongs to the next outcome"
    assert sample_categorical(probs, ConstantRng(LARGEST_U), 1).tolist() == [3]


def test_categorical_never_samples_a_trailing_zero():
    probs = np.array([0.1] * 10 + [0.0])  # the float sum of ten 0.1 is 0.9999999999999999, exactly LARGEST_U
    assert sample_categorical(probs, ConstantRng(LARGEST_U), 1).tolist() == [9]


def test_categorical_survives_a_cdf_that_rounds_below_one():
    probs = np.random.default_rng(2).dirichlet(np.ones(50_000)).astype(np.float32)  # sums to 0.99999923 in float32
    assert sample_categorical(probs, ConstantRng(LARGEST_U), 1).tolist() == [49_999]
    samples = sample_categorical(probs, np.random.default_rng(3), 1000)
    assert samples.min() >= 0 and samples.max() < 50_000


def test_every_sampler_is_reproducible_from_its_rng():
    probs = np.random.default_rng(4).dirichlet(np.ones(1000))
    logits = np.log(probs)
    q = np.random.default_rng(12).dirichlet(np.ones(1000))
    drafts = sample_categorical(q, np.random.default_rng(13), 1000)
    runs = []
    for _ in range(2):
        np.random.seed(None)  # a sampler that uses the global numpy state gives different results each time
        runs.append(
            (
                sample_categorical(probs, np.random.default_rng(5), 1000),
                gumbel_max(logits, np.random.default_rng(5), 1000),
                *speculative_accept(probs, q, drafts, np.random.default_rng(5)),
            )
        )
    for name, a, b in zip(("sample_categorical", "gumbel_max", "tokens", "accepted"), *runs, strict=True):
        assert np.array_equal(a, b), f"{name}: the same seed must give the same samples; take randomness only from rng"


def test_categorical_rejects_bad_input():
    for bad in (np.array([]), np.array([0.5, -0.1]), np.zeros(3), np.ones((2, 2))):
        with pytest.raises(ValueError):
            sample_categorical(bad, np.random.default_rng(0), 10)


def test_gumbel_max_matches_softmax():
    logits = np.array([1.0, 2.0, 0.5, -1.0, 3.0])
    probs = np.exp(logits) / np.exp(logits).sum()
    samples = gumbel_max(logits, np.random.default_rng(6), 200_000)
    assert samples.shape == (200_000,)
    assert_matches(samples, probs, "gumbel_max")


def test_gumbel_max_is_stable_and_respects_masks():
    logits = np.array([1000.0, 1000.0 + np.log(3.0), -np.inf])  # softmax = (0.25, 0.75, 0)
    assert_matches(gumbel_max(logits, np.random.default_rng(7), 100_000), [0.25, 0.75, 0.0], "large logits")
    with pytest.raises(ValueError):
        gumbel_max(np.array([-np.inf, -np.inf]), np.random.default_rng(0), 1)


def test_speculative_output_is_distributed_as_p():
    rng = np.random.default_rng(8)
    drafts = sample_categorical(Q, rng, 300_000)
    tokens, accepted = speculative_accept(P, Q, drafts, rng)
    assert_matches(tokens, P, "speculative tokens")
    assert accepted.mean() == pytest.approx(0.7, abs=0.005), "acceptance rate is Σ min(p, q) = 0.7"
    assert np.all(tokens[accepted] == drafts[accepted])
    assert np.all(tokens[~accepted] == 0), "the residual max(0, p - q) puts all its mass on token 0"


def test_speculative_random_distributions():
    rng = np.random.default_rng(9)
    for _ in range(3):
        p, q = rng.dirichlet(np.ones(6)), rng.dirichlet(np.ones(6))
        drafts = sample_categorical(q, rng, 200_000)
        tokens, accepted = speculative_accept(p, q, drafts, rng)
        assert_matches(tokens, p, "speculative, random p and q")
        assert accepted.mean() == pytest.approx(np.minimum(p, q).sum(), abs=0.006)


def test_speculative_identical_models_accept_everything():
    rng = np.random.default_rng(10)
    drafts = sample_categorical(P, rng, 10_000)
    tokens, accepted = speculative_accept(P, P, drafts, rng)
    assert accepted.all() and np.array_equal(tokens, drafts)


def test_speculative_does_not_modify_drafts_and_validates():
    rng = np.random.default_rng(11)
    drafts = sample_categorical(Q, rng, 1000)
    before = drafts.copy()
    speculative_accept(P, Q, drafts, rng)
    assert np.array_equal(drafts, before)
    with pytest.raises(ValueError):
        speculative_accept(P, np.array([0.5, 0.5, 0.0]), np.array([2]), rng)
    with pytest.raises(ValueError):
        speculative_accept(P, np.array([0.5, 0.5]), np.array([0]), rng)
    for bad_drafts in (np.array([-1]), np.array([3]), np.array([0.0])):
        with pytest.raises(ValueError):
            speculative_accept(P, Q, bad_drafts, rng)
