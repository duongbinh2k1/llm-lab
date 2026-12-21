import time
import warnings

import numpy as np
import pytest
from bigram import choose_smoothing, count_bigrams, fit_bigram, nll_per_token


def markov_chain(transitions, n, seed):
    """Sample n tokens from a first-order Markov chain, starting at token 0."""
    rng = np.random.default_rng(seed)
    cumulative = transitions.cumsum(axis=1)
    u = rng.random(n)
    out = np.empty(n, dtype=np.int64)
    out[0] = 0
    for t in range(1, n):
        out[t] = min(np.searchsorted(cumulative[out[t - 1]], u[t]), len(transitions) - 1)
    return out


@pytest.fixture(scope="module")
def chain():
    rng = np.random.default_rng(0)
    transitions = rng.dirichlet(np.full(8, 0.3), size=8)
    return transitions, markov_chain(transitions, 60_000, seed=1)


def test_count_bigrams_accepts_unsigned_tokens():
    counts = count_bigrams(np.array([0, 1, 1], dtype=np.uint64), 2)
    assert counts.tolist() == [[0, 1], [0, 1]] and counts.dtype == np.int64


def test_count_bigrams_by_hand():
    counts = count_bigrams(np.array([0, 1, 1, 2, 0, 1]), 3)
    assert counts.tolist() == [[0, 2, 0], [0, 1, 1], [1, 0, 0]], "counts[a, b] = times b directly follows a"
    assert counts.dtype == np.int64


def test_count_bigrams_rejects_bad_tokens():
    for tokens in (np.array([0, 3]), np.array([-1, 0]), np.array([[0, 1]]), np.array([0.0, 1.0])):
        with pytest.raises(ValueError):
            count_bigrams(tokens, 3)


def best_time(f, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return min(times)


def test_count_bigrams_is_vectorized():
    tokens = np.random.default_rng(2).integers(0, 1000, size=5_000_000)
    baseline = best_time(lambda: np.bincount(tokens[:-1] * 1000 + tokens[1:], minlength=1_000_000))
    counts = count_bigrams(tokens, 1000)
    assert counts.sum() == tokens.size - 1
    mine = best_time(lambda: count_bigrams(tokens, 1000), repeats=2)
    assert mine < 15 * baseline, (
        f"{mine * 1e3:.0f} ms vs {baseline * 1e3:.0f} ms for one np.bincount: count without a Python loop"
    )


def test_fit_bigram_is_the_mle():
    probs = fit_bigram(np.array([[3, 1, 0], [0, 0, 0], [2, 2, 4]]))
    assert np.allclose(probs, [[0.75, 0.25, 0.0], [1 / 3, 1 / 3, 1 / 3], [0.25, 0.25, 0.5]]), (
        "row-normalized counts; a row never observed becomes uniform"
    )


def test_fit_bigram_add_k():
    probs = fit_bigram(np.array([[3, 1, 0], [0, 0, 0]]), k=1.0)
    assert np.allclose(probs, [[4 / 7, 2 / 7, 1 / 7], [1 / 3, 1 / 3, 1 / 3]])
    with pytest.raises(ValueError):
        fit_bigram(np.zeros((2, 2)), k=-0.1)


def test_fit_bigram_does_not_warn_or_change_counts():
    counts = np.array([[0, 0], [1, 1]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        probs = fit_bigram(counts)
    assert np.all(np.isfinite(probs)) and counts.tolist() == [[0, 0], [1, 1]]


def test_mle_recovers_the_true_transitions(chain):
    transitions, tokens = chain
    probs = fit_bigram(count_bigrams(tokens, 8))
    assert np.abs(probs - transitions).max() < 0.03, "with 60 000 tokens the counts are close to the true probabilities"
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_nll_by_hand():
    probs = np.array([[0.5, 0.5], [0.25, 0.75]])
    # transitions 0→1, 1→1, 1→1, 1→0, 0→0: not symmetric, so swapped indices give a different answer
    expected = -(np.log(0.5) + 2 * np.log(0.75) + np.log(0.25) + np.log(0.5)) / 5
    assert nll_per_token(probs, np.array([0, 1, 1, 1, 0, 0])) == pytest.approx(expected)
    for bad in (np.array([0, 2]), np.array([-1, 0]), np.array([0.0, 1.0])):
        with pytest.raises(ValueError):
            nll_per_token(probs, bad)


def test_nll_is_infinite_on_an_impossible_transition_without_warnings():
    probs = np.array([[1.0, 0.0], [0.5, 0.5]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert nll_per_token(probs, np.array([0, 1, 0])) == float("inf")
    with pytest.raises(ValueError):
        nll_per_token(probs, np.array([0]))


def test_true_model_scores_best_on_held_out_data(chain):
    transitions, tokens = chain
    fitted = fit_bigram(count_bigrams(tokens[:50_000], 8), k=0.1)
    valid = tokens[50_000:]
    uniform = np.full((8, 8), 1 / 8)
    true_nll, fitted_nll = nll_per_token(transitions, valid), nll_per_token(fitted, valid)
    assert true_nll <= fitted_nll + 0.01 and fitted_nll < nll_per_token(uniform, valid) - 0.3


def test_choose_smoothing_avoids_zero_and_huge_k():
    rng = np.random.default_rng(3)
    transitions = rng.dirichlet(np.full(30, 0.1), size=30)  # peaky rows: many rare transitions
    tokens = markov_chain(transitions, 6000, seed=4)
    best = choose_smoothing(tokens[:3000], tokens[3000:], 30, [0.0, 0.001, 0.01, 0.1, 1.0, 100.0])
    assert best in (0.001, 0.01, 0.1), (
        f"got {best}: k = 0 gives infinite NLL on unseen transitions, k = 100 flattens every row"
    )


def test_choose_smoothing_breaks_ties_with_the_smallest_k():
    # one training token: no transitions, so every k gives uniform rows and the same validation NLL
    assert choose_smoothing(np.array([0]), np.array([0, 1, 0]), 2, [0.5, 0.1, 0.0, 2.0]) == 0.0
