import ast
import math
from pathlib import Path

import gqa
import numpy as np
import pytest
from gqa import grouped_query_attention, repeat_kv, sliding_window_mask

RNG = np.random.default_rng(5)


def reference(q, k, v, mask=None):
    """Plain multi-head attention after copying each KV head to its query heads, one head at a time."""
    n_heads, n_groups = q.shape[-3], k.shape[-3]
    per_group = n_heads // n_groups
    out = np.zeros((*q.shape[:-1], v.shape[-1]))
    for idx in np.ndindex(*q.shape[:-3]):
        for h in range(n_heads):
            g = h // per_group
            s = q[idx][h] @ k[idx][g].T / math.sqrt(q.shape[-1])
            if mask is not None:
                s = np.where(mask, s, -np.inf)
            p = np.exp(s - s.max(axis=-1, keepdims=True))
            out[idx][h] = (p / p.sum(axis=-1, keepdims=True)) @ v[idx][g]
    return out


def causal(n_q, n_k):
    return np.tril(np.ones((n_q, n_k), dtype=bool), k=n_k - n_q)


def test_repeat_kv_keeps_consecutive_heads_together():
    kv = np.arange(3.0).reshape(3, 1, 1)
    np.testing.assert_array_equal(repeat_kv(kv, 2).ravel(), [0, 0, 1, 1, 2, 2], err_msg="np.repeat, not np.tile")
    x = RNG.standard_normal((2, 4, 5, 8))
    assert repeat_kv(x, 3).shape == (2, 12, 5, 8)
    np.testing.assert_array_equal(repeat_kv(x, 1), x)


def test_sliding_window_mask():
    expected = np.array(
        [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1]],
        dtype=bool,
    )
    np.testing.assert_array_equal(sliding_window_mask(5, 5, 2), expected)
    np.testing.assert_array_equal(
        sliding_window_mask(2, 6, 3), np.array([[0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 1, 1]], dtype=bool)
    )
    np.testing.assert_array_equal(sliding_window_mask(4, 7, 100), causal(4, 7), err_msg="a huge window is just causal")


def test_matches_mha_with_copied_kv_heads():
    q = RNG.standard_normal((2, 8, 6, 16))
    k = RNG.standard_normal((2, 2, 6, 16))
    v = RNG.standard_normal((2, 2, 6, 16))
    got = grouped_query_attention(q, k, v)
    assert got.shape == (2, 8, 6, 16)
    np.testing.assert_allclose(got, reference(q, k, v, causal(6, 6)), atol=1e-12)


def test_each_query_head_uses_its_own_group():
    # Every key is the same, so the weights are uniform and each head returns its KV head's constant value.
    q = RNG.standard_normal((6, 3, 4))
    k = np.ones((3, 3, 4))
    v = np.broadcast_to(np.arange(3.0)[:, None, None], (3, 3, 4)).copy()
    out = grouped_query_attention(q, k, v, causal=False)
    np.testing.assert_allclose(out[:, 0, 0], [0, 0, 1, 1, 2, 2], err_msg="query head h uses KV head h // (H // G)")


def test_mha_and_mqa_are_the_two_extremes():
    q = RNG.standard_normal((4, 5, 8))
    k4, v4 = RNG.standard_normal((4, 5, 8)), RNG.standard_normal((4, 5, 8))
    np.testing.assert_allclose(grouped_query_attention(q, k4, v4), reference(q, k4, v4, causal(5, 5)), atol=1e-12)
    k1, v1 = RNG.standard_normal((1, 5, 8)), RNG.standard_normal((1, 5, 8))
    np.testing.assert_allclose(grouped_query_attention(q, k1, v1), reference(q, k1, v1, causal(5, 5)), atol=1e-12)


def test_decode_shape_with_fewer_queries_than_keys():
    q = RNG.standard_normal((8, 1, 16))
    k, v = RNG.standard_normal((2, 9, 16)), RNG.standard_normal((2, 9, 16))
    np.testing.assert_allclose(grouped_query_attention(q, k, v), reference(q, k, v), atol=1e-12)


def test_sliding_window_attention():
    q = RNG.standard_normal((4, 7, 8))
    k, v = RNG.standard_normal((2, 7, 8)), RNG.standard_normal((2, 7, 8))
    # The reference mask is built here, independently of the learner's sliding_window_mask.
    pos = np.arange(7)
    window_3 = (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - 3)
    got = grouped_query_attention(q, k, v, window=3)
    np.testing.assert_allclose(got, reference(q, k, v, window_3), atol=1e-12)
    only_self = grouped_query_attention(q, k, v, window=1)
    expected = np.repeat(v, 2, axis=-3)
    np.testing.assert_allclose(only_self, expected, atol=1e-12, err_msg="window 1: each token sees only itself")


def test_no_mask_when_not_causal():
    q = RNG.standard_normal((4, 3, 8))
    k, v = RNG.standard_normal((2, 5, 8)), RNG.standard_normal((2, 5, 8))
    np.testing.assert_allclose(grouped_query_attention(q, k, v, causal=False), reference(q, k, v), atol=1e-12)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        grouped_query_attention(np.zeros((6, 2, 4)), np.zeros((4, 2, 4)), np.zeros((4, 2, 4)))
    with pytest.raises(ValueError):
        grouped_query_attention(np.zeros((4, 2, 4)), np.zeros((2, 2, 4)), np.zeros((2, 2, 4)), causal=False, window=2)


def test_no_python_loops_in_the_module():
    # Heads and batches go through reshape and broadcasting; a loop moved into a helper is still a loop.
    module = ast.parse(Path(gqa.__file__).read_text(encoding="utf-8"))
    loops = (ast.For, ast.While, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)
    for node in module.body:
        if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
            continue  # the demo at the bottom of the file may do what it likes
        found = [type(n).__name__ for n in ast.walk(node) if isinstance(n, loops)]
        assert not found, f"broadcast instead of looping; found {found} (line {getattr(node, 'lineno', '?')})"
