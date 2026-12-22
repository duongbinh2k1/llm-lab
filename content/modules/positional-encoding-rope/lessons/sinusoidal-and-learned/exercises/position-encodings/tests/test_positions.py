import ast
import math
from pathlib import Path

import numpy as np
import pytest
from positions import (
    alibi_bias,
    alibi_slopes,
    attention,
    offset_matrix,
    permutation_gap,
    sinusoidal_frequencies,
    sinusoidal_table,
    t5_relative_bucket,
)

# Reference buckets computed once with the T5 `_relative_position_bucket` of Hugging Face transformers (torch 2.16).
RELS = [-1000, -300, -128, -127, -100, -64, -45, -32, -24, -23, -20, -19, -18, -16, -15, -8, -7, -1, 0, 1, 7, 8, 9,
        15, 16, 31, 32, 63, 64, 100, 127, 128, 500]  # fmt: skip
BI = [15, 15, 15, 15, 15, 14, 12, 12, 11, 11, 10, 10, 10, 10, 9, 8, 7, 1, 0, 17, 23, 24, 24, 25, 26, 27, 28, 29, 30,
      31, 31, 31, 31]  # fmt: skip
UNI = [31, 31, 31, 31, 30, 26, 23, 21, 19, 18, 17, 17, 16, 16, 15, 8, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0]  # fmt: skip
BI64_256 = [31, 31, 28, 27, 26, 24, 21, 20, 18, 18, 17, 16, 16, 16, 15, 8, 7, 1, 0, 33, 39, 40, 41, 47, 48, 51, 52, 55,
            56, 58, 59, 60, 63]  # fmt: skip


def reference_slopes(n):
    """The get_slopes function of the ALiBi reference code (Press et al.), rewritten."""

    def power_of_two(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [start * start**i for i in range(n)]

    if math.log2(n).is_integer():
        return power_of_two(n)
    closest = 2 ** math.floor(math.log2(n))
    return power_of_two(closest) + reference_slopes(2 * closest)[0::2][: n - closest]


def reference_attention(x, wq, wk, wv, mask=None, bias=None):
    out = np.zeros((x.shape[0], wv.shape[1]))
    for i in range(x.shape[0]):
        q = x[i] @ wq
        scores = []
        for j in range(x.shape[0]):
            s = float(q @ (x[j] @ wk)) / math.sqrt(wq.shape[1])
            if bias is not None:
                s += bias[i][j]
            if mask is not None and not mask[i][j]:
                s = -math.inf
            scores.append(s)
        m = max(scores)
        w = [math.exp(s - m) for s in scores]
        total = sum(w)
        for j in range(x.shape[0]):
            out[i] += w[j] / total * (x[j] @ wv)
    return out


def weights(seed=0, n=6, d=8, dk=4, dv=5):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, d)), rng.standard_normal((d, dk)), rng.standard_normal((d, dk)),
            rng.standard_normal((d, dv)))  # fmt: skip


class TestSinusoidal:
    def test_frequencies_values(self):
        np.testing.assert_allclose(sinusoidal_frequencies(8), [1.0, 0.1, 0.01, 0.001], rtol=1e-14)
        f = sinusoidal_frequencies(512)
        assert f.shape == (256,) and f.dtype == np.float64
        assert f[0] == 1.0 and math.isclose(f[-1], 10000 ** (-510 / 512), rel_tol=1e-13)

    def test_frequencies_custom_base(self):
        np.testing.assert_allclose(sinusoidal_frequencies(4, base=100.0), [1.0, 0.1], rtol=1e-14)

    def test_frequencies_errors(self):
        for d, base in [(7, 10000.0), (0, 10000.0), (8, 1.0), (8, 0.5)]:
            with pytest.raises(ValueError):
                sinusoidal_frequencies(d, base)

    def test_table_matches_loop(self):
        n, d = 50, 16
        table = sinusoidal_table(n, d)
        assert table.shape == (n, d) and table.dtype == np.float64
        for p in range(n):
            for i in range(d // 2):
                w = 10000 ** (-2 * i / d)
                assert math.isclose(table[p, 2 * i], math.sin(p * w), abs_tol=1e-13)
                assert math.isclose(table[p, 2 * i + 1], math.cos(p * w), abs_tol=1e-13)

    def test_table_known_rows(self):
        table = sinusoidal_table(2, 512)
        np.testing.assert_array_equal(table[0, 0::2], 0.0)
        np.testing.assert_array_equal(table[0, 1::2], 1.0)
        np.testing.assert_allclose(table[1, :4], [0.841470984808, 0.540302305868, 0.821856, 0.569695], atol=1e-6)

    def test_table_norm(self):
        np.testing.assert_allclose(np.linalg.norm(sinusoidal_table(300, 64), axis=1), math.sqrt(32), rtol=1e-12)

    def test_table_error(self):
        with pytest.raises(ValueError):
            sinusoidal_table(0, 8)
        with pytest.raises(ValueError):
            sinusoidal_table(4, 5)


class TestOffsetMatrix:
    def test_shifts_table(self):
        d = 64
        table = sinusoidal_table(1200, d)
        for k in (0, 1, 7, 300, -5):
            m = offset_matrix(k, d)
            lo, hi = max(0, -k), 1200 - max(0, k)
            np.testing.assert_allclose(table[lo:hi] @ m.T, table[lo + k : hi + k], atol=1e-11)

    def test_errors(self):
        for args in [(1, 7), (1, 0), (1, 8, 1.0)]:
            with pytest.raises(ValueError):
                offset_matrix(*args)

    def test_block_entries(self):
        m = offset_matrix(3, 4, base=100.0)
        c0, s0, c1, s1 = math.cos(3), math.sin(3), math.cos(0.3), math.sin(0.3)
        expected = [[c0, s0, 0, 0], [-s0, c0, 0, 0], [0, 0, c1, s1], [0, 0, -s1, c1]]
        np.testing.assert_allclose(m, expected, atol=1e-15)

    def test_orthogonal_and_group(self):
        a, b = offset_matrix(5, 32), offset_matrix(11, 32)
        np.testing.assert_allclose(a @ a.T, np.eye(32), atol=1e-13)
        np.testing.assert_allclose(a @ b, offset_matrix(16, 32), atol=1e-12)
        np.testing.assert_allclose(offset_matrix(0, 32), np.eye(32), atol=0)
        np.testing.assert_allclose(offset_matrix(-5, 32), a.T, atol=1e-15)

    def test_dot_depends_only_on_offset(self):
        d = 512
        table = sinusoidal_table(2048, d)
        expected = np.cos(37 * sinusoidal_frequencies(d)).sum()
        dots = np.einsum("pd,pd->p", table[:2000], table[37:2037])
        np.testing.assert_allclose(dots, expected, atol=1e-9)
        assert math.isclose(table[0] @ table[1], 249.1021, abs_tol=1e-4)


class TestAttention:
    def test_matches_reference(self):
        x, wq, wk, wv = weights()
        np.testing.assert_allclose(attention(x, wq, wk, wv), reference_attention(x, wq, wk, wv), atol=1e-12)

    def test_causal_matches_reference(self):
        x, wq, wk, wv = weights(1)
        mask = np.tril(np.ones((6, 6), dtype=bool))
        out = attention(x, wq, wk, wv, causal=True)
        np.testing.assert_allclose(out, reference_attention(x, wq, wk, wv, mask=mask), atol=1e-12)
        np.testing.assert_allclose(out[0], x[0] @ wv, atol=1e-13)

    def test_bias_with_alibi(self):
        x, wq, wk, wv = weights(2)
        bias = alibi_bias(1, 6, 6)[0]
        out = attention(x, wq, wk, wv, bias=bias)
        mask = np.isfinite(bias)
        ref = reference_attention(x, wq, wk, wv, mask=mask, bias=np.where(mask, bias, 0.0))
        np.testing.assert_allclose(out, ref, atol=1e-12)

    def test_large_scores_stable(self):
        x, wq, wk, wv = weights(3)
        with np.errstate(over="raise", invalid="raise"):
            out = attention(x * 300, wq, wk, wv)
        assert np.isfinite(out).all()

    def test_errors(self):
        x, wq, wk, wv = weights()
        with pytest.raises(ValueError):
            attention(x, wq[:5], wk, wv)
        with pytest.raises(ValueError):
            attention(x, wq, wk[:, :3], wv)
        with pytest.raises(ValueError):
            attention(np.full((6, 8), np.nan), wq, wk, wv)
        with pytest.raises(ValueError):
            attention(x, wq, wk, wv, bias=np.zeros((5, 6)))
        with pytest.raises(ValueError):
            attention(x[0], wq, wk, wv)

    def test_bias_validation(self):
        x, wq, wk, wv = weights()
        for shape in [(6,), (1, 6), (6, 1)]:  # would broadcast silently
            with pytest.raises(ValueError):
                attention(x, wq, wk, wv, bias=np.zeros(shape))
        bias = np.zeros((6, 6))
        bias[2, 1] = np.nan
        with pytest.raises(ValueError):
            attention(x, wq, wk, wv, bias=bias)

    def test_non_finite_weights_rejected(self):
        for which in (1, 2, 3):
            args = list(weights())
            bad = args[which].copy()
            bad[0, 0] = np.inf
            args[which] = bad
            with pytest.raises(ValueError):
                attention(*args)

    def test_row_without_visible_key_rejected(self):
        x, wq, wk, wv = weights()
        bias = np.zeros((6, 6))
        bias[3, :] = -np.inf
        with pytest.raises(ValueError, match="visible"):
            attention(x, wq, wk, wv, bias=bias)
        bias = np.zeros((6, 6))
        bias[0, 0] = -np.inf  # row 0 keeps keys 1..5 without the mask, none with it
        assert np.isfinite(attention(x, wq, wk, wv, bias=bias)).all()
        with pytest.raises(ValueError, match="visible"):
            attention(x, wq, wk, wv, causal=True, bias=bias)


class TestPermutation:
    def test_equivariant_without_mask(self):
        x, wq, wk, wv = weights(4)
        for seed in range(3):
            perm = np.random.default_rng([4, seed]).permutation(6)
            assert permutation_gap(x, perm, wq, wk, wv) < 1e-12

    def test_causal_mask_breaks_equivariance(self):
        x, wq, wk, wv = weights(4)
        assert permutation_gap(x, [5, 3, 2, 0, 1, 4], wq, wk, wv, causal=True) > 1e-2
        assert permutation_gap(x, np.arange(6), wq, wk, wv, causal=True) == 0.0

    def test_gap_value_matches_independent(self):
        x, wq, wk, wv = weights(5)
        perm = [1, 0, 2, 3, 4, 5]
        mask = np.tril(np.ones((6, 6), dtype=bool))
        a = reference_attention(x[perm], wq, wk, wv, mask=mask)
        b = reference_attention(x, wq, wk, wv, mask=mask)[perm]
        assert math.isclose(permutation_gap(x, perm, wq, wk, wv, causal=True), np.abs(a - b).max(), abs_tol=1e-12)

    def test_bad_permutation(self):
        x, wq, wk, wv = weights()
        bad = [
            [0, 1, 2, 3, 4],
            [0, 0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4, 6],
            [0, 1, 2, 3, 4, 5, 0],
            [1.0, 0.0, 2.0, 3.0, 4.0, 5.0],
        ]
        for perm in bad:
            with pytest.raises(ValueError):
                permutation_gap(x, perm, wq, wk, wv)


class TestAlibi:
    def test_eight_heads(self):
        np.testing.assert_allclose(alibi_slopes(8), [2.0**-i for i in range(1, 9)], rtol=1e-15)

    @pytest.mark.parametrize("ns", [(1, 2, 16, 32, 64), (3, 5, 6, 12, 20, 40)])
    def test_matches_reference(self, ns):
        for n in ns:
            got = alibi_slopes(n)
            assert got.shape == (n,) and got.dtype == np.float64
            np.testing.assert_allclose(got, reference_slopes(n), rtol=1e-14)

    def test_twelve_heads_explicit(self):
        expected = [2.0**-i for i in range(1, 9)] + [2.0**-0.5, 2.0**-1.5, 2.0**-2.5, 2.0**-3.5]
        np.testing.assert_allclose(alibi_slopes(12), expected, rtol=1e-14)

    def test_bias_small_case(self):
        b = alibi_bias(2, 3, 3)
        inf = -np.inf
        expected_head0 = [[0, inf, inf], [-0.0625, 0, inf], [-0.125, -0.0625, 0]]
        np.testing.assert_array_equal(b[0], expected_head0)
        np.testing.assert_array_equal(b[1, 2], [-2 / 256, -1 / 256, 0.0])

    def test_bias_last_queries(self):
        full = alibi_bias(4, 10, 10)
        part = alibi_bias(4, 3, 10)
        assert part.shape == (4, 3, 10)
        np.testing.assert_array_equal(part, full[:, 7:, :])
        np.testing.assert_array_equal(alibi_bias(4, 1, 10)[:, 0, :], full[:, 9, :])

    def test_bias_structure(self):
        assert alibi_bias(3, 4, 6).dtype == np.float64
        b = alibi_bias(8, 16, 16)
        upper = np.triu(np.ones((16, 16), dtype=bool), k=1)
        assert np.isneginf(b[:, upper]).all()
        assert np.isfinite(b[:, ~upper]).all()
        np.testing.assert_array_equal(np.diagonal(b, axis1=1, axis2=2), 0.0)
        np.testing.assert_allclose(b[7, 15, 0], -15 / 256, rtol=1e-15)

    @pytest.mark.parametrize("args", [(0, 2, 2), (2, 0, 2), (2, 3, 2)])
    def test_errors(self, args):
        with pytest.raises(ValueError):
            alibi_bias(*args)
        with pytest.raises(ValueError):
            alibi_slopes(0)


class TestT5Buckets:
    def test_bidirectional_reference(self):
        np.testing.assert_array_equal(t5_relative_bucket(np.array(RELS)), BI)

    def test_unidirectional_reference(self):
        np.testing.assert_array_equal(t5_relative_bucket(np.array(RELS), bidirectional=False), UNI)

    def test_custom_parameters(self):
        got = t5_relative_bucket(np.array(RELS), True, 64, 256)
        np.testing.assert_array_equal(got, BI64_256)

    def test_matrix_and_dtype(self):
        q = np.arange(5)[:, None]
        k = np.arange(7)[None, :]
        got = t5_relative_bucket(k - q, bidirectional=False)
        assert got.shape == (5, 7) and got.dtype == np.int64
        np.testing.assert_array_equal(got[4, :5], [4, 3, 2, 1, 0])
        assert t5_relative_bucket(np.array(-30), bidirectional=False).shape == ()

    def test_boundaries_and_monotone(self):
        dist = np.arange(0, 400)
        b = t5_relative_bucket(-dist, bidirectional=False)
        assert (np.diff(b) >= 0).all() and b.max() == 31
        starts = {int(v): int(dist[np.argmax(b == v)]) for v in (16, 17, 20, 30, 31)}
        assert starts == {16: 16, 17: 19, 20: 27, 30: 99, 31: 113}

    def test_errors(self):
        with pytest.raises(ValueError):
            t5_relative_bucket(np.array([1.5, 2.0]))
        with pytest.raises(ValueError):
            t5_relative_bucket(np.array([1, 2]), num_buckets=2)
        with pytest.raises(ValueError):
            t5_relative_bucket(np.array([1, 2]), bidirectional=False, num_buckets=3)
        with pytest.raises(ValueError):
            t5_relative_bucket(np.array([], dtype=np.int64))
        with pytest.raises(ValueError):
            t5_relative_bucket(np.array([1, 2]), max_distance=8)


def test_inputs_not_mutated():
    x, wq, wk, wv = weights(6)
    copies = [a.copy() for a in (x, wq, wk, wv)]
    perm = np.array([2, 1, 0, 3, 4, 5])
    perm_copy = perm.copy()
    rel = np.array([-3, 0, 4])
    bias = alibi_bias(1, 6, 6)[0]
    bias_copy = bias.copy()
    attention(x, wq, wk, wv, causal=True, bias=bias)
    permutation_gap(x, perm, wq, wk, wv)
    t5_relative_bucket(rel)
    for a, c in zip((x, wq, wk, wv), copies):
        np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(perm, perm_copy)
    np.testing.assert_array_equal(rel, [-3, 0, 4])
    np.testing.assert_array_equal(bias, bias_copy)


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "positions.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "dataclasses", "math", "numpy", "typing"}, f"do not import {sorted(modules)}"
