import ast
import math
from pathlib import Path

import attention
import numpy as np
from attention import scaled_dot_product_attention, softmax

RNG = np.random.default_rng(2024)


def reference(q, k, v, mask=None):
    """Loops over every leading index and every query: slow, but obviously right."""
    lead = np.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])
    n_q, n_k, d_v = q.shape[-2], k.shape[-2], v.shape[-1]
    qb = np.broadcast_to(q, (*lead, n_q, q.shape[-1]))
    kb = np.broadcast_to(k, (*lead, n_k, k.shape[-1]))
    vb = np.broadcast_to(v, (*lead, n_k, d_v))
    mb = None if mask is None else np.broadcast_to(mask, (*lead, n_q, n_k))
    out = np.zeros((*lead, n_q, d_v))
    weights = np.zeros((*lead, n_q, n_k))
    for idx in np.ndindex(*lead):
        for i in range(n_q):
            s = np.array([float(qb[idx][i] @ kb[idx][j]) / math.sqrt(q.shape[-1]) for j in range(n_k)])
            if mb is not None:
                s = np.where(mb[idx][i], s, -np.inf)
            if not np.isfinite(s).any():
                continue  # no visible key: weights and output stay 0
            w = np.exp(s - s.max())
            w /= w.sum()
            weights[idx][i] = w
            out[idx][i] = w @ vb[idx]
    return out, weights


def test_worked_example_of_the_lesson():
    q = np.array([[1.0, 1.0]])
    k = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    v = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    out, w = scaled_dot_product_attention(q, k, v)
    np.testing.assert_allclose(w, [[0.19777581, 0.40111209, 0.40111209]], rtol=1e-6)
    np.testing.assert_allclose(out, [[1.0, 1.20333628]], rtol=1e-6)


def test_softmax_is_stable_and_runs_along_the_given_axis():
    x = np.array([[1000.0, 1001.0, -np.inf], [1.0, 1.0, 1.0]])
    got = softmax(x)
    np.testing.assert_allclose(got, [[1 / (1 + math.e), math.e / (1 + math.e), 0.0], [1 / 3, 1 / 3, 1 / 3]])
    assert got[0, 2] == 0.0
    np.testing.assert_allclose(softmax(x[1:].T, axis=0), np.full((3, 1), 1 / 3))


def test_softmax_does_not_modify_its_input():
    x = RNG.standard_normal((3, 4))
    before = x.copy()
    softmax(x)
    np.testing.assert_array_equal(x, before)


def test_matches_the_reference_on_batches_of_heads():
    q = RNG.standard_normal((2, 3, 5, 8))
    k = RNG.standard_normal((2, 3, 7, 8))
    v = RNG.standard_normal((2, 3, 7, 6))
    out, w = scaled_dot_product_attention(q, k, v)
    ref_out, ref_w = reference(q, k, v)
    assert out.shape == (2, 3, 5, 6), f"output shape should be (..., n_q, d_v) = (2, 3, 5, 6), got {out.shape}"
    assert w.shape == (2, 3, 5, 7), f"weights shape should be (..., n_q, n_k) = (2, 3, 5, 7), got {w.shape}"
    np.testing.assert_allclose(w, ref_w, atol=1e-12)
    np.testing.assert_allclose(out, ref_out, atol=1e-12)


def test_square_shapes_where_k_dot_T_would_not_raise():
    # B == H == N == d: k.T runs without a shape error and gives the wrong numbers.
    q = RNG.standard_normal((4, 4, 4, 4))
    k = RNG.standard_normal((4, 4, 4, 4))
    v = RNG.standard_normal((4, 4, 4, 4))
    out, w = scaled_dot_product_attention(q, k, v)
    ref_out, ref_w = reference(q, k, v)
    np.testing.assert_allclose(w, ref_w, atol=1e-12, err_msg="transpose only the last two axes of k")
    np.testing.assert_allclose(out, ref_out, atol=1e-12)


def test_weights_are_a_distribution_over_keys():
    q = RNG.standard_normal((3, 4, 9))
    k = RNG.standard_normal((3, 5, 9))
    _, w = scaled_dot_product_attention(q, k, RNG.standard_normal((3, 5, 2)))
    np.testing.assert_allclose(
        w.sum(axis=-1), np.ones((3, 4)), atol=1e-12, err_msg="softmax runs over keys (last axis)"
    )
    assert (w >= 0).all()


def test_large_scores_give_no_nan():
    q = RNG.standard_normal((2, 4, 16)) * 300
    k = RNG.standard_normal((2, 4, 16)) * 300
    v = RNG.standard_normal((2, 4, 3))
    out, w = scaled_dot_product_attention(q, k, v)
    assert np.isfinite(out).all() and np.isfinite(w).all(), "subtract the row max before exp"
    np.testing.assert_allclose(out, reference(q, k, v)[0], atol=1e-9)


def test_mask_gives_exactly_zero_weight_and_broadcasts_over_batch():
    q = RNG.standard_normal((2, 3, 4, 8))
    k = RNG.standard_normal((2, 3, 4, 8))
    v = RNG.standard_normal((2, 3, 4, 5))
    mask = np.tril(np.ones((4, 4), dtype=bool))  # one (n_q, n_k) mask for every batch and head
    out, w = scaled_dot_product_attention(q, k, v, mask)
    assert (w[..., ~mask] == 0).all(), "masked keys must get weight exactly 0 (use -inf, not 0, before softmax)"
    ref_out, ref_w = reference(q, k, v, mask)
    np.testing.assert_allclose(w, ref_w, atol=1e-12)
    np.testing.assert_allclose(out, ref_out, atol=1e-12)


def test_a_query_that_may_see_no_key_gets_zeros_not_nan():
    q, k, v = RNG.standard_normal((2, 3, 4)), RNG.standard_normal((2, 3, 4)), RNG.standard_normal((2, 3, 5))
    mask = np.array([[False, False, False], [True, False, False], [True, True, True]])
    with np.errstate(invalid="ignore", divide="ignore"):
        out, w = scaled_dot_product_attention(q, k, v, mask)
    assert np.isfinite(w).all() and np.isfinite(out).all(), "a fully masked row must not produce NaN"
    np.testing.assert_array_equal(w[:, 0], 0.0)
    np.testing.assert_array_equal(out[:, 0], 0.0)
    ref_out, ref_w = reference(q, k, v, mask)
    np.testing.assert_allclose(w, ref_w, atol=1e-12)
    np.testing.assert_allclose(out, ref_out, atol=1e-12)
    np.testing.assert_array_equal(softmax(np.full((2, 3), -np.inf)), 0.0)


def test_two_dimensional_inputs():
    q, k, v = RNG.standard_normal((3, 4)), RNG.standard_normal((5, 4)), RNG.standard_normal((5, 2))
    out, w = scaled_dot_product_attention(q, k, v)
    ref_out, ref_w = reference(q, k, v)
    np.testing.assert_allclose(out, ref_out, atol=1e-12)
    np.testing.assert_allclose(w, ref_w, atol=1e-12)


def test_inputs_are_not_modified():
    q, k, v = RNG.standard_normal((2, 3, 4)), RNG.standard_normal((2, 5, 4)), RNG.standard_normal((2, 5, 4))
    copies = [a.copy() for a in (q, k, v)]
    scaled_dot_product_attention(q, k, v, np.ones((3, 5), dtype=bool))
    for a, b in zip((q, k, v), copies, strict=True):
        np.testing.assert_array_equal(a, b)


def test_no_python_loops_in_the_module():
    # The whole module, not just the two functions: a loop moved into a helper is still a loop.
    module = ast.parse(Path(attention.__file__).read_text(encoding="utf-8"))
    loops = (ast.For, ast.While, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)
    for node in module.body:
        if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
            continue  # the demo at the bottom of the file may do what it likes
        found = [type(n).__name__ for n in ast.walk(node) if isinstance(n, loops)]
        assert not found, f"broadcast instead of looping; found {found} (line {getattr(node, 'lineno', '?')})"
