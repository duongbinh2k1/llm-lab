import ast
import math
from pathlib import Path

import numpy as np
import pytest
from ngram import (
    FALLBACK_DISCOUNT,
    KneserNeyModel,
    OrderChoice,
    choose_order,
    continuation_counts,
    count_ngrams,
    cross_entropy_bits,
    estimate_discount,
    fit_kneser_ney,
    next_token_distribution,
    prob,
)

TOY = [0, 1, 0, 1, 2, 1, 0, 2, 2, 1, 0, 1]  # V = 3


def markov2_source(V=6, seed=0):
    """A random second-order Markov chain: P[a, b] is the distribution of the next token after (a, b)."""
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.full(V, 0.3), size=(V, V))


def sample_markov2(P, n, seed):
    rng = np.random.default_rng([seed, 1])
    V = P.shape[0]
    out = [int(rng.integers(V)), int(rng.integers(V))]
    u = rng.random(n)
    for i in range(n - 2):
        cdf = np.cumsum(P[out[-2], out[-1]])
        out.append(min(int(np.searchsorted(cdf, u[i] * cdf[-1], side="right")), V - 1))
    return np.array(out, dtype=np.int64)


def entropy_rate_bits(P):
    """Exact entropy rate of the chain: stationary distribution of pairs times the entropy of each row."""
    V = P.shape[0]
    T = np.zeros((V * V, V * V))
    for a in range(V):
        for b in range(V):
            for c in range(V):
                T[a * V + b, b * V + c] = P[a, b, c]
    pi = np.full(V * V, 1.0 / (V * V))
    for _ in range(5000):
        pi = pi @ T
    h = -(P * np.log2(P)).sum(axis=2).reshape(-1)
    return float(pi @ h)


def reference_prob(tokens, order, V, discounts, context, w):
    """Independent top-down recursion with counts computed by plain loops."""
    s = list(tokens)

    def raw(gram):
        k = len(gram)
        return sum(1 for i in range(len(s) - k + 1) if tuple(s[i : i + k]) == gram)

    def cont(gram):
        k = len(gram)
        return len({s[i - 1] for i in range(1, len(s) - k + 1) if tuple(s[i : i + k]) == gram})

    def level(k, h, w):
        if k == 0:
            return 1.0 / V
        stat = raw if k == order else cont
        counts = {x: stat(h + (x,)) for x in range(V)}
        total = sum(counts.values())
        if total == 0:
            return level(k - 1, h[1:], w)
        types = sum(1 for c in counts.values() if c > 0)
        d = discounts[k - 1]
        return max(counts[w] - d, 0) / total + d * types / total * level(k - 1, h[1:], w)

    h = tuple(context)[max(0, len(context) - (order - 1)) :]
    return level(len(h) + 1, h, w)


class TestCounts:
    def test_bigram_counts_by_hand(self):
        assert count_ngrams([0, 1, 0, 1, 2], 2) == {(0, 1): 2, (1, 0): 1, (1, 2): 1}

    def test_unigrams_and_keys_are_python_ints(self):
        counts = count_ngrams(np.array(TOY), 1)
        assert counts == {(0,): 4, (1,): 5, (2,): 3}
        assert all(type(x) is int for key in counts for x in key)

    def test_too_short_gives_empty(self):
        assert count_ngrams([1, 2], 3) == {}

    def test_total_number_of_ngrams(self):
        tokens = np.random.default_rng(0).integers(0, 4, 500)
        for n in (1, 2, 3, 5):
            assert sum(count_ngrams(tokens, n).values()) == 500 - n + 1

    def test_invalid_n_and_tokens(self):
        with pytest.raises(ValueError):
            count_ngrams([1, 2, 3], 0)
        with pytest.raises(ValueError):
            count_ngrams([0.5, 1.0], 1)
        with pytest.raises(ValueError):
            count_ngrams([[1, 2], [3, 4]], 1)
        with pytest.raises(ValueError):
            continuation_counts([1, 2, 3], 0)

    def test_continuation_counts_by_hand(self):
        # "b" follows a and c: 2 left contexts; "c" follows only b, though twice
        tokens = [0, 1, 2, 1, 2, 1]  # a b c b c b
        assert continuation_counts(tokens, 1) == {(1,): 2, (2,): 1}
        # "b c" follows a and c; "c b" follows only b
        assert continuation_counts(tokens, 2) == {(1, 2): 2, (2, 1): 1}

    def test_continuation_counts_match_brute_force(self):
        tokens = np.random.default_rng(1).integers(0, 5, 300).tolist()
        cont = continuation_counts(tokens, 2)
        for gram in count_ngrams(tokens, 2):
            left = {tokens[i - 1] for i in range(1, len(tokens) - 1) if tuple(tokens[i : i + 2]) == gram}
            assert cont.get(gram, 0) == len(left)

    def test_estimate_discount(self):
        assert estimate_discount([1, 1, 1, 2, 5, 9]) == pytest.approx(3 / (3 + 2))
        assert estimate_discount([1, 3, 4]) == FALLBACK_DISCOUNT
        assert estimate_discount([2, 2]) == FALLBACK_DISCOUNT
        assert estimate_discount(iter([1, 2])) == pytest.approx(1 / 3)


class TestFit:
    def test_levels_use_continuation_below_top(self):
        model = fit_kneser_ney(TOY, 3, 3)
        assert isinstance(model, KneserNeyModel) and model.order == 3 and len(model.levels) == 3
        cont1 = continuation_counts(TOY, 1)
        root = model.levels[0][()]
        assert root.counts == {g[0]: c for g, c in cont1.items()}
        assert root.total == sum(cont1.values()) and root.types == len(cont1)
        top = model.levels[2][(0, 1)]
        assert top.counts == {0: 1, 2: 1} and top.total == 2 and top.types == 2

    def test_estimated_discounts(self):
        model = fit_kneser_ney(TOY, 3, 3)
        expected = (
            estimate_discount(continuation_counts(TOY, 1).values()),
            estimate_discount(continuation_counts(TOY, 2).values()),
            estimate_discount(count_ngrams(TOY, 3).values()),
        )
        assert model.discounts == pytest.approx(expected)

    def test_given_discounts_are_kept(self):
        assert fit_kneser_ney(TOY, 2, 3, discounts=[0.3, 0.9]).discounts == (0.3, 0.9)

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            fit_kneser_ney(TOY, 0, 3)
        with pytest.raises(ValueError):
            fit_kneser_ney(TOY, 2, 2)  # token 2 outside [0, 2)
        with pytest.raises(ValueError):
            fit_kneser_ney(TOY, 2, 3, discounts=[0.5])
        with pytest.raises(ValueError):
            fit_kneser_ney(TOY, 2, 3, discounts=[0.0, 0.5])
        with pytest.raises(ValueError):
            fit_kneser_ney(TOY, 2, 3, discounts=[0.5, 1.2])

    def test_does_not_mutate_input(self):
        tokens = np.array(TOY)
        before = tokens.copy()
        model = fit_kneser_ney(tokens, 3, 3)
        cross_entropy_bits(model, tokens)
        assert np.array_equal(tokens, before)


class TestProbabilities:
    def test_unigram_level_by_hand(self):
        # order 1: P(w) = max(c - D, 0) / N + D * types / N / V with raw counts 4, 5, 3 of 12 tokens
        model = fit_kneser_ney(TOY, 1, 4, discounts=[0.5])
        assert prob(model, [], 1) == pytest.approx(4.5 / 12 + 0.5 * 3 / 12 / 4)
        assert prob(model, [], 3) == pytest.approx(0.5 * 3 / 12 / 4)

    def test_bigram_by_hand(self):
        # level 1 continuation counts: 0 after {1} -> 1, 1 after {0, 2} -> 2, 2 after {0, 1, 2} -> 3; total 6
        model = fit_kneser_ney(TOY, 2, 3, discounts=[0.5, 0.5])
        p1 = [(c - 0.5) / 6 + 0.5 * 3 / 6 / 3 for c in (1, 2, 3)]  # 1/6, 1/3, 1/2
        assert sum(p1) == pytest.approx(1.0)
        # after 1: next tokens 0 (x3), 2 (x1); total 4, two types
        assert prob(model, [1], 0) == pytest.approx((3 - 0.5) / 4 + 0.5 * 2 / 4 * p1[0])
        assert prob(model, [1], 1) == pytest.approx(0.5 * 2 / 4 * p1[1])
        assert prob(model, [1], 2) == pytest.approx((1 - 0.5) / 4 + 0.5 * 2 / 4 * p1[2])

    @pytest.mark.parametrize("order", [1, 2, 3, 4])
    def test_matches_reference_recursion(self, order):
        tokens = np.random.default_rng([2, order]).integers(0, 4, 60).tolist()
        model = fit_kneser_ney(tokens, order, 4)
        rng = np.random.default_rng([3, order])
        for _ in range(12):
            context = rng.integers(0, 4, int(rng.integers(0, 5))).tolist()
            w = int(rng.integers(0, 4))
            expected = reference_prob(tokens, order, 4, model.discounts, context, w)
            assert prob(model, context, w) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize("order", [1, 2, 3, 5])
    def test_distribution_sums_to_one_and_matches_prob(self, order):
        tokens = sample_markov2(markov2_source(), 800, seed=order)
        model = fit_kneser_ney(tokens, order, 6)
        rng = np.random.default_rng([4, order])
        for _ in range(10):
            context = rng.integers(0, 6, int(rng.integers(0, 7))).tolist()
            dist = next_token_distribution(model, context)
            assert dist.dtype == np.float64 and dist.shape == (6,)
            assert dist.sum() == pytest.approx(1.0, abs=1e-12)
            assert (dist > 0).all()
            assert dist == pytest.approx([prob(model, context, w) for w in range(6)], rel=1e-12)

    def test_unseen_tokens_and_vocabulary_beyond_training_get_mass(self):
        model = fit_kneser_ney([0, 1, 0, 1, 0, 1], 3, 10)
        dist = next_token_distribution(model, [0, 1])
        assert dist.sum() == pytest.approx(1.0) and dist[9] > 0

    def test_only_last_order_minus_one_tokens_matter(self):
        model = fit_kneser_ney(TOY, 3, 3)
        assert prob(model, [2, 2, 2, 0, 1], 0) == prob(model, [0, 1], 0)
        assert np.array_equal(next_token_distribution(model, [1, 1, 0, 1]), next_token_distribution(model, [0, 1]))

    def test_unseen_context_backs_off(self):
        model = fit_kneser_ney(TOY, 3, 3)
        assert (2, 0) not in model.levels[2]
        assert prob(model, [2, 0], 1) == pytest.approx(prob(model, [0], 1))

    def test_continuation_counts_change_the_lower_order(self):
        # token 5 is frequent but always follows 4; token 3 is rarer but follows many different tokens
        tokens = [4, 5] * 40 + [0, 3, 1, 3, 2, 3, 6, 3, 7, 3]
        model = fit_kneser_ney(tokens, 2, 8)
        # 3 is never followed by 3 or 5 in training, so the lower (continuation) level decides between them
        assert prob(model, [3], 5) < prob(model, [3], 3)
        unigram_counts = count_ngrams(tokens, 1)
        assert unigram_counts[(5,)] > unigram_counts[(3,)]

    def test_invalid_token_or_context(self):
        model = fit_kneser_ney(TOY, 2, 3)
        with pytest.raises(ValueError):
            prob(model, [0], 3)
        with pytest.raises(ValueError):
            prob(model, [5], 0)
        with pytest.raises(ValueError):
            next_token_distribution(model, [-1])

    def test_token_must_be_an_integer(self):
        model = fit_kneser_ney(TOY, 2, 3)
        assert prob(model, [0], np.int64(1)) == pytest.approx(prob(model, [0], 1))
        for bad in (True, 1.0):
            with pytest.raises(ValueError):
                prob(model, [0], bad)


class TestEvaluation:
    def test_cross_entropy_is_mean_of_surprisals(self):
        model = fit_kneser_ney(TOY, 3, 3)
        held = [2, 0, 1, 1, 0, 2]
        expected = np.mean([-math.log2(prob(model, held[max(0, i - 2) : i], held[i])) for i in range(len(held))])
        assert cross_entropy_bits(model, held) == pytest.approx(expected, rel=1e-12)

    def test_first_position_uses_empty_context(self):
        model = fit_kneser_ney(TOY, 2, 3)
        assert cross_entropy_bits(model, [2]) == pytest.approx(-math.log2(prob(model, [], 2)))

    def test_uniform_model_gives_log2_v(self):
        model = fit_kneser_ney([0], 1, 8, discounts=[1.0])
        assert cross_entropy_bits(model, [3, 5, 7, 1]) == pytest.approx(3.0)

    def test_empty_or_invalid_sequence(self):
        model = fit_kneser_ney(TOY, 2, 3)
        with pytest.raises(ValueError):
            cross_entropy_bits(model, [])
        with pytest.raises(ValueError):
            cross_entropy_bits(model, [0, 3])

    def test_approaches_entropy_rate_of_the_source(self):
        P = markov2_source()
        rate = entropy_rate_bits(P)
        train, valid = sample_markov2(P, 20000, seed=10), sample_markov2(P, 4000, seed=11)
        bits = {n: cross_entropy_bits(fit_kneser_ney(train, n, 6), valid) for n in (1, 2, 3)}
        assert bits[1] > bits[2] > bits[3]
        assert rate - 0.03 < bits[3] < rate + 0.08

    def test_held_out_is_worse_than_train_for_high_order(self):
        P = markov2_source(seed=5)
        train, valid = sample_markov2(P, 3000, seed=12), sample_markov2(P, 3000, seed=13)
        model = fit_kneser_ney(train, 6, 6)
        assert cross_entropy_bits(model, train) < cross_entropy_bits(model, valid) - 0.3


class TestChooseOrder:
    def test_picks_the_source_order(self):
        P = markov2_source(seed=7)
        train, valid = sample_markov2(P, 20000, seed=14), sample_markov2(P, 3000, seed=15)
        choice = choose_order(train, valid, 6, [1, 2, 3, 6])
        assert isinstance(choice, OrderChoice)
        assert choice.order == 3
        assert len(choice.bits) == 4
        assert choice.bits[0] > choice.bits[1] > choice.bits[2]
        assert choice.bits[2] < choice.bits[3]

    def test_bits_follow_the_candidate_order_and_ties_pick_smallest(self):
        train, valid = TOY, [0, 1, 2, 1, 0]
        choice = choose_order(train, valid, 3, [3, 2, 2])
        assert choice.bits[0] == pytest.approx(cross_entropy_bits(fit_kneser_ney(train, 3, 3), valid))
        assert choice.bits[1] == choice.bits[2]
        same = choose_order(train, valid, 3, [2, 2])
        assert same.order == 2
        # a one-token validation set only uses the empty context: orders 2, 3 and 4 give the same bits
        tied = choose_order(train, [1], 3, [4, 3, 2])
        assert tied.bits[0] == tied.bits[1] == tied.bits[2]
        assert tied.order == 2

    def test_empty_candidates(self):
        with pytest.raises(ValueError):
            choose_order(TOY, TOY, 3, [])


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "ngram.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "collections", "dataclasses", "math", "numpy", "typing"}, sorted(modules)
