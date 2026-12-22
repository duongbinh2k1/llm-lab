import ast
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from embeddings import (
    SGNSResult,
    analogy,
    cooccurrence_counts,
    negative_sampling_probs,
    ppmi,
    sgns_expected_loss_and_grads,
    sgns_loss_and_grads,
    svd_embeddings,
)


def strict():
    """Turn NumPy overflow, invalid-value and divide-by-zero warnings into errors inside the block."""
    return np.errstate(over="raise", invalid="raise", divide="raise")


def brute_cooccurrence(tokens, V, window):
    m = np.zeros((V, V), dtype=np.int64)
    for i, w in enumerate(tokens):
        for j, c in enumerate(tokens):
            if 1 <= abs(i - j) <= window:
                m[w, c] += 1
    return m


def brute_ppmi(m, alpha):
    m = np.asarray(m, dtype=float)
    N = m.sum()
    rows, cols = m.sum(axis=1), m.sum(axis=0)
    smooth = cols**alpha / (cols**alpha).sum()
    out = np.zeros_like(m)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j] > 0:
                out[i, j] = max(0.0, math.log((m[i, j] / N) / ((rows[i] / N) * smooth[j])))
    return out


def sigma(x):
    return 1.0 / (1.0 + math.exp(-x))


def random_problem(seed, V=7, d=4, B=6, K=3):
    rng = np.random.default_rng([seed, 0])
    W, C = rng.normal(0, 0.5, (V, d)), rng.normal(0, 0.5, (V, d))
    centers = rng.integers(0, V, B)
    contexts = rng.integers(0, V, B)
    negatives = rng.integers(0, V, (B, K))
    return W, C, centers, contexts, negatives


def numeric_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for idx in np.ndindex(*x.shape):
        old = x[idx]
        x[idx] = old + eps
        up = f()
        x[idx] = old - eps
        down = f()
        x[idx] = old
        g[idx] = (up - down) / (2 * eps)
    return g


class TestCooccurrence:
    def test_hand_example(self):
        # a b a c with window 1: pairs (a,b) (b,a) (b,a) (a,b) (a,c) (c,a)
        m = cooccurrence_counts([0, 1, 0, 2], 3, 1)
        assert m.tolist() == [[0, 2, 1], [2, 0, 0], [1, 0, 0]]
        assert m.dtype == np.int64

    def test_window_two_counts_distance_two(self):
        m = cooccurrence_counts([0, 1, 0, 2], 3, 2)
        assert m[0, 0] == 2  # positions 0 and 2, counted in both orders
        assert m[1, 2] == 1 and m[2, 1] == 1

    def test_matches_brute_force_and_is_symmetric(self):
        tokens = np.random.default_rng(1).integers(0, 6, 80)
        for window in (1, 3, 5):
            m = cooccurrence_counts(tokens, 6, window)
            assert np.array_equal(m, brute_cooccurrence(tokens.tolist(), 6, window))
            assert np.array_equal(m, m.T)

    def test_total_number_of_pairs(self):
        tokens = np.random.default_rng(2).integers(0, 50, 1000)
        assert cooccurrence_counts(tokens, 50, 4).sum() == 2 * sum(1000 - o for o in range(1, 5))

    def test_window_longer_than_text(self):
        assert np.array_equal(cooccurrence_counts([1, 2], 3, 10), brute_cooccurrence([1, 2], 3, 10))

    def test_invalid_inputs(self):
        with pytest.raises(ValueError):
            cooccurrence_counts([0, 1], 2, 0)
        with pytest.raises(ValueError):
            cooccurrence_counts([0, 2], 2, 1)
        with pytest.raises(ValueError):
            cooccurrence_counts([0.0, 1.0], 2, 1)
        with pytest.raises(ValueError):
            cooccurrence_counts([[0, 1]], 2, 1)


class TestPPMI:
    def test_hand_example_without_smoothing(self):
        m = np.array([[2.0, 0.0], [1.0, 1.0]])
        # N = 4; P(w0) = 1/2, P(c0) = 3/4: PMI(w0, c0) = log((2/4) / (1/2 * 3/4)) = log(4/3)
        out = ppmi(m, alpha=1.0)
        assert out[0, 0] == pytest.approx(math.log(4 / 3))
        assert out[0, 1] == 0.0
        assert out[1, 0] == 0.0  # log((1/4) / (1/2 * 3/4)) < 0 is clipped
        assert out[1, 1] == pytest.approx(math.log((1 / 4) / (1 / 2 * 1 / 4)))

    @pytest.mark.parametrize("alpha", [1.0, 0.75, 0.5])
    def test_matches_brute_force(self, alpha):
        m = np.random.default_rng([3, int(alpha * 100)]).poisson(1.5, (6, 8))
        with strict():
            out = ppmi(m, alpha)
        assert out == pytest.approx(brute_ppmi(m, alpha), abs=1e-12)

    def test_zero_rows_and_columns_give_zero_without_warnings(self):
        m = np.array([[3, 0, 1], [0, 0, 0], [1, 0, 5]])
        with strict(), warnings.catch_warnings():
            warnings.simplefilter("error")
            out = ppmi(m)
        assert (out[1] == 0).all() and (out[:, 1] == 0).all()
        assert (out >= 0).all()

    def test_smoothing_lowers_pmi_of_rare_contexts(self):
        m = np.array([[50, 1], [50, 0], [0, 0]]) + np.array([[0, 0], [0, 0], [10, 0]])
        assert ppmi(m, 0.75)[0, 1] < ppmi(m, 1.0)[0, 1]

    def test_invalid_inputs_and_no_mutation(self):
        m = np.array([[1.0, 2.0], [3.0, 4.0]])
        before = m.copy()
        ppmi(m)
        assert np.array_equal(m, before)
        with pytest.raises(ValueError):
            ppmi([[1, -1], [0, 2]])
        with pytest.raises(ValueError):
            ppmi(np.zeros((2, 2)))
        with pytest.raises(ValueError):
            ppmi(m, alpha=0.0)
        with pytest.raises(ValueError):
            ppmi([1, 2, 3])


class TestSVD:
    def test_matches_numpy_svd_up_to_sign(self):
        m = np.random.default_rng(4).normal(size=(9, 6))
        e = svd_embeddings(m, 3, power=1.0)
        u, s, _ = np.linalg.svd(m, full_matrices=False)
        for j in range(3):
            col = u[:, j] * s[j]
            assert np.allclose(e[:, j], col) or np.allclose(e[:, j], -col)

    def test_sign_convention(self):
        m = np.random.default_rng(5).normal(size=(8, 8))
        for flip in (1.0, -1.0):
            e = svd_embeddings(flip * m, 4)
            for j in range(4):
                assert e[np.argmax(np.abs(e[:, j])), j] > 0

    def test_power_half_factorises_psd_matrix(self):
        a = np.random.default_rng(6).normal(size=(6, 6))
        psd = a @ a.T
        e = svd_embeddings(psd, 6, power=0.5)
        assert e @ e.T == pytest.approx(psd, abs=1e-9)

    def test_power_zero_gives_orthonormal_columns(self):
        e = svd_embeddings(np.random.default_rng(7).normal(size=(10, 5)), 3, power=0.0)
        assert e.T @ e == pytest.approx(np.eye(3), abs=1e-12)

    def test_truncation_is_best_low_rank(self):
        m = np.random.default_rng(8).normal(size=(7, 7))
        m = m + m.T
        s = np.linalg.svd(m, compute_uv=False)
        e = svd_embeddings(m, 2, power=1.0)
        assert np.linalg.norm(e, "fro") == pytest.approx(np.sqrt((s[:2] ** 2).sum()))

    def test_invalid_dim(self):
        with pytest.raises(ValueError):
            svd_embeddings(np.ones((3, 4)), 0)
        with pytest.raises(ValueError):
            svd_embeddings(np.ones((3, 4)), 4)
        with pytest.raises(ValueError):
            svd_embeddings(np.ones(3), 1)


class TestNegativeSampling:
    def test_three_quarter_power(self):
        assert negative_sampling_probs([1, 16]) == pytest.approx([1 / 9, 8 / 9])

    def test_power_one_is_unigram_and_zeros_stay_zero(self):
        assert negative_sampling_probs([2, 0, 6], power=1.0) == pytest.approx([0.25, 0.0, 0.75])
        assert negative_sampling_probs([2, 0, 6])[1] == 0.0

    def test_power_zero_keeps_zero_counts_at_zero(self):
        assert negative_sampling_probs([3, 0, 9, 1], power=0.0) == pytest.approx([1 / 3, 0.0, 1 / 3, 1 / 3])

    def test_flattens_the_distribution(self):
        counts = np.array([1000, 100, 10, 1])
        assert negative_sampling_probs(counts)[3] > negative_sampling_probs(counts, 1.0)[3]

    def test_invalid(self):
        with pytest.raises(ValueError):
            negative_sampling_probs([0, 0])
        with pytest.raises(ValueError):
            negative_sampling_probs([1, -1])
        with pytest.raises(ValueError):
            negative_sampling_probs([1, 2], power=-1)


class TestSampledSGNS:
    def test_loss_matches_loop(self):
        W, C, ctr, ctx, neg = random_problem(0)
        res = sgns_loss_and_grads(W, C, ctr, ctx, neg)
        assert isinstance(res, SGNSResult)
        total = 0.0
        for b in range(len(ctr)):
            total -= math.log(sigma(W[ctr[b]] @ C[ctx[b]]))
            total -= sum(math.log(sigma(-W[ctr[b]] @ C[n])) for n in neg[b])
        assert res.loss == pytest.approx(total / len(ctr), rel=1e-12)

    @pytest.mark.parametrize("seed", [1, 2])
    def test_gradients_match_finite_differences(self, seed):
        W, C, ctr, ctx, neg = random_problem(seed, V=5, B=8)  # V small: rows repeat
        res = sgns_loss_and_grads(W, C, ctr, ctx, neg)
        gw = numeric_grad(lambda: sgns_loss_and_grads(W, C, ctr, ctx, neg).loss, W)
        gc = numeric_grad(lambda: sgns_loss_and_grads(W, C, ctr, ctx, neg).loss, C)
        assert res.grad_w == pytest.approx(gw, abs=1e-7)
        assert res.grad_c == pytest.approx(gc, abs=1e-7)

    def test_repeated_rows_accumulate(self):
        W, C, _, _, _ = random_problem(3)
        ctr, ctx, neg = np.array([2, 2, 2]), np.array([4, 4, 4]), np.array([[1], [1], [1]])
        res = sgns_loss_and_grads(W, C, ctr, ctx, neg)
        single = sgns_loss_and_grads(W, C, ctr[:1], ctx[:1], neg[:1])
        # the mean over three identical pairs equals one pair
        assert res.grad_w == pytest.approx(single.grad_w, abs=1e-14)
        assert res.grad_c == pytest.approx(single.grad_c, abs=1e-14)
        assert np.count_nonzero(np.abs(res.grad_w).sum(axis=1)) == 1

    def test_stable_for_large_scores(self):
        W = np.array([[40.0], [40.0]])
        C = np.array([[-40.0], [40.0]])
        with strict():
            res = sgns_loss_and_grads(W, C, [0], [0], [[1]])
        assert res.loss == pytest.approx(3200.0, rel=1e-9)
        assert np.isfinite(res.grad_w).all()

    def test_invalid_inputs_and_no_mutation(self):
        W, C, ctr, ctx, neg = random_problem(4)
        before = (W.copy(), C.copy(), neg.copy())
        sgns_loss_and_grads(W, C, ctr, ctx, neg)
        assert np.array_equal(W, before[0]) and np.array_equal(C, before[1]) and np.array_equal(neg, before[2])
        with pytest.raises(ValueError):
            sgns_loss_and_grads(W, C[:, :2], ctr, ctx, neg)
        with pytest.raises(ValueError):
            sgns_loss_and_grads(W, C, ctr, ctx[:-1], neg)
        with pytest.raises(ValueError):
            sgns_loss_and_grads(W, C, ctr, ctx, neg[:, 0])
        with pytest.raises(ValueError):
            sgns_loss_and_grads(W, C, ctr + 100, ctx, neg)


class TestExpectedSGNS:
    def test_loss_matches_formula(self):
        rng = np.random.default_rng(9)
        W, C = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
        m = rng.integers(1, 9, (4, 4)).astype(float)
        N = m.sum()
        rows, cols = m.sum(axis=1), m.sum(axis=0)
        total = 0.0
        for i in range(4):
            for j in range(4):
                x = W[i] @ C[j]
                total += m[i, j] * math.log(sigma(x)) + 2 * rows[i] * cols[j] / N * math.log(sigma(-x))
        assert sgns_expected_loss_and_grads(W, C, m, 2).loss == pytest.approx(-total / N, rel=1e-12)

    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(10)
        W, C = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
        m = rng.integers(0, 6, (5, 5)) + np.eye(5, dtype=int)
        res = sgns_expected_loss_and_grads(W, C, m, 3)
        assert res.grad_w == pytest.approx(
            numeric_grad(lambda: sgns_expected_loss_and_grads(W, C, m, 3).loss, W), abs=1e-7
        )
        assert res.grad_c == pytest.approx(
            numeric_grad(lambda: sgns_expected_loss_and_grads(W, C, m, 3).loss, C), abs=1e-7
        )

    def test_optimum_is_shifted_pmi(self):
        # Levy and Goldberg (2014): with enough dimensions, SGNS converges to W C^T = PMI - log k
        rng = np.random.default_rng(11)
        V, k = 5, 4
        m = rng.integers(2, 30, (V, V)).astype(float)
        N = m.sum()
        target = np.log(m * N / np.outer(m.sum(axis=1), m.sum(axis=0))) - math.log(k)
        W, C = rng.normal(0, 0.1, (V, V)), rng.normal(0, 0.1, (V, V))
        for _ in range(3000):
            res = sgns_expected_loss_and_grads(W, C, m, k)
            W, C = W - 2.0 * res.grad_w, C - 2.0 * res.grad_c
        assert W @ C.T == pytest.approx(target, abs=0.02)

    def test_invalid(self):
        W = np.zeros((3, 2))
        with pytest.raises(ValueError):
            sgns_expected_loss_and_grads(W, W, np.ones((3, 3)), 0)
        with pytest.raises(ValueError):
            sgns_expected_loss_and_grads(W, W, np.ones((2, 2)), 1)
        with pytest.raises(ValueError):
            sgns_expected_loss_and_grads(W, W, -np.ones((3, 3)), 1)


class TestAnalogy:
    def planted(self):
        # four "concepts" on axes 0-1 plus a "gender" offset on axis 2, and two distractors
        king, queen = [1.0, 0.0, 0.3], [1.0, 0.0, -0.3]
        man, woman = [0.0, 1.0, 0.3], [0.0, 1.0, -0.3]
        return np.array([king, queen, man, woman, [0.7, 0.7, 0.0], [-1.0, 0.2, 0.1]])

    def test_solves_planted_analogy(self):
        e = self.planted()
        assert analogy(e, 2, 3, 0) == 1  # man : woman :: king : queen
        assert analogy(e, 0, 1, 2) == 3

    def test_without_exclusion_returns_an_input(self):
        # a small offset and a noisy queen: the nearest vector to king - man + woman is king itself
        e = np.array([[1.0, 0.0, 0.1], [0.9, 0.3, -0.1], [0.0, 1.0, 0.1], [0.0, 1.0, -0.1], [-1.0, 0.2, 0.1]])
        assert analogy(e, 2, 3, 0, exclude_inputs=False) == 0
        assert analogy(e, 2, 3, 0) == 1

    def test_uses_cosine_not_raw_dot_product(self):
        e = self.planted()
        scaled = e * np.array([[1.0], [1.0], [5.0], [0.2], [9.0], [3.0]])
        assert analogy(scaled, 2, 3, 0) == analogy(e, 2, 3, 0) == 1

    def test_matches_brute_force_with_ties_to_smallest(self):
        rng = np.random.default_rng(12)
        e = rng.normal(size=(30, 5))
        n = e / np.linalg.norm(e, axis=1, keepdims=True)
        for a, b, c in [(0, 1, 2), (3, 4, 5), (7, 2, 9)]:
            scores = [(-(n[x] @ (n[b] - n[a] + n[c])), x) for x in range(30) if x not in (a, b, c)]
            assert analogy(e, a, b, c) == min(scores)[1]
        tied = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [2.0, 2.0]])
        assert analogy(tied, 0, 1, 2) == 3

    def test_analogy_and_svd_do_not_mutate_inputs(self):
        e = np.random.default_rng(13).normal(size=(8, 3))
        before = e.copy()
        analogy(e, 0, 1, 2)
        analogy(e, 0, 1, 2, exclude_inputs=False)
        svd_embeddings(e, 2)
        assert np.array_equal(e, before)

    def test_invalid(self):
        with pytest.raises(ValueError):
            analogy(np.ones((5, 2)) * np.array([[1.0], [0.0], [1.0], [1.0], [1.0]]), 0, 2, 3)
        with pytest.raises(ValueError):
            analogy(np.eye(3), 0, 1, 2)
        with pytest.raises(ValueError):
            analogy(np.eye(5), 0, 1, 7)


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "embeddings.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "dataclasses", "math", "numpy", "typing"}, sorted(modules)
