import math

import numpy as np
from causal import causal_attention, causal_mask, softmax

RNG = np.random.default_rng(7)


def reference(q, k, v):
    """Query i of the chunk is at absolute position i + n_k - n_q and sees keys 0..that position."""
    n_q, n_k = q.shape[-2], k.shape[-2]
    out = np.zeros((*q.shape[:-1], v.shape[-1]))
    for idx in np.ndindex(*q.shape[:-2]):
        for i in range(n_q):
            visible = i + n_k - n_q + 1
            s = k[idx][:visible] @ q[idx][i] / math.sqrt(q.shape[-1])
            w = np.exp(s - s.max())
            out[idx][i] = (w / w.sum()) @ v[idx][:visible]
    return out


def test_softmax_rows_sum_to_one():
    x = np.array([[1.0, 2.0], [3.0, 5.0]])
    np.testing.assert_allclose(
        softmax(x).sum(axis=-1), [1.0, 1.0], err_msg="divide by the sum kept as a column (keepdims)"
    )
    np.testing.assert_allclose(softmax(x, axis=0).sum(axis=0), [1.0, 1.0])
    np.testing.assert_allclose(softmax(np.zeros((2, 3))), np.full((2, 3), 1 / 3))


def test_square_mask_is_lower_triangular():
    expected = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=bool)
    got = causal_mask(4, 4)
    assert got.dtype == bool, "the mask is boolean: True = may look"
    np.testing.assert_array_equal(got, expected, err_msg="token i sees tokens 0..i (np.tril, not np.triu)")


def test_mask_when_the_queries_are_the_last_positions():
    np.testing.assert_array_equal(causal_mask(2, 5), np.array([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=bool))
    np.testing.assert_array_equal(
        causal_mask(1, 6), np.ones((1, 6), dtype=bool), err_msg="one new query sees every key"
    )


def test_earlier_outputs_ignore_later_tokens():
    x = RNG.standard_normal((2, 6, 8))
    base = causal_attention(x, x, x)
    for j in range(1, 6):
        changed = x.copy()
        changed[:, j] = RNG.standard_normal((2, 8)) * 10
        out = causal_attention(changed, changed, changed)
        np.testing.assert_array_equal(
            out[:, :j], base[:, :j], err_msg=f"changing token {j} changed the output before it: the future leaks"
        )


def test_first_token_only_sees_itself():
    q, k, v = RNG.standard_normal((3, 5, 4)), RNG.standard_normal((3, 5, 4)), RNG.standard_normal((3, 5, 2))
    np.testing.assert_allclose(causal_attention(q, k, v)[:, 0], v[:, 0], atol=1e-12)


def test_matches_the_reference_for_a_full_sequence():
    q, k, v = RNG.standard_normal((2, 3, 7, 8)), RNG.standard_normal((2, 3, 7, 8)), RNG.standard_normal((2, 3, 7, 5))
    np.testing.assert_allclose(causal_attention(q, k, v), reference(q, k, v), atol=1e-12)


def test_matches_the_reference_for_a_chunk_of_new_queries():
    q, k, v = RNG.standard_normal((2, 3, 8)), RNG.standard_normal((2, 7, 8)), RNG.standard_normal((2, 7, 4))
    got = causal_attention(q, k, v)
    assert got.shape == (2, 3, 4)
    np.testing.assert_allclose(got, reference(q, k, v), atol=1e-12)


def test_large_scores_stay_finite():
    x = RNG.standard_normal((5, 16)) * 100
    assert np.isfinite(causal_attention(x, x, x)).all()
