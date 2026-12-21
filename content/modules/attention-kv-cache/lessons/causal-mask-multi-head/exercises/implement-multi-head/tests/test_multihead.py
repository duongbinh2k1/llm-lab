import ast
import math
from pathlib import Path

import multihead
import numpy as np
import pytest
from multihead import merge_heads, multi_head_attention, split_heads

RNG = np.random.default_rng(11)


def weights(d):
    return [RNG.standard_normal((d, d)) / math.sqrt(d) for _ in range(4)]


def reference(x, w_q, w_k, w_v, w_o, n_heads, causal=True):
    """One head at a time, one sequence at a time, with explicit column slices."""
    x3 = x[None] if x.ndim == 2 else x
    n, d = x3.shape[-2:]
    dh = d // n_heads
    out = np.zeros_like(x3)
    for b in range(x3.shape[0]):
        q, k, v = x3[b] @ w_q, x3[b] @ w_k, x3[b] @ w_v
        heads = []
        for h in range(n_heads):
            cols = slice(h * dh, (h + 1) * dh)
            s = q[:, cols] @ k[:, cols].T / math.sqrt(dh)
            if causal:
                s = np.where(np.tril(np.ones((n, n), dtype=bool)), s, -np.inf)
            p = np.exp(s - s.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            heads.append(p @ v[:, cols])
        out[b] = np.concatenate(heads, axis=1) @ w_o
    return out[0] if x.ndim == 2 else out


def test_split_gives_each_head_its_own_columns_of_every_token():
    x = RNG.standard_normal((2, 5, 12))
    heads = split_heads(x, 3)
    assert heads.shape == (2, 3, 5, 4), f"expected (batch, n_heads, n, d_head) = (2, 3, 5, 4), got {heads.shape}"
    for h in range(3):
        np.testing.assert_array_equal(
            heads[:, h],
            x[:, :, 4 * h : 4 * (h + 1)],
            err_msg="reshape the last axis, then swap axes: do not reshape straight to (B, H, n, d)",
        )


def test_the_lesson_example_without_a_batch_axis():
    x = np.arange(8.0).reshape(2, 4)
    np.testing.assert_array_equal(split_heads(x, 2), [[[0, 1], [4, 5]], [[2, 3], [6, 7]]])


def test_merge_is_the_inverse_of_split():
    x = RNG.standard_normal((3, 2, 6, 16))
    np.testing.assert_array_equal(merge_heads(split_heads(x, 4)), x)
    np.testing.assert_array_equal(merge_heads(split_heads(x, 1)), x)


def test_indivisible_model_width_is_rejected():
    with pytest.raises(ValueError):
        split_heads(np.zeros((2, 10)), 3)


def test_matches_a_head_by_head_reference():
    x = RNG.standard_normal((2, 7, 16))
    w = weights(16)
    got = multi_head_attention(x, *w, n_heads=4)
    assert got.shape == x.shape
    np.testing.assert_allclose(got, reference(x, *w, n_heads=4), atol=1e-12)


def test_without_a_batch_axis_and_without_the_mask():
    x = RNG.standard_normal((6, 8))
    w = weights(8)
    np.testing.assert_allclose(multi_head_attention(x, *w, n_heads=2), reference(x, *w, n_heads=2), atol=1e-12)
    np.testing.assert_allclose(
        multi_head_attention(x, *w, n_heads=2, causal=False), reference(x, *w, n_heads=2, causal=False), atol=1e-12
    )


def test_one_head_is_plain_attention():
    x = RNG.standard_normal((5, 8))
    w = weights(8)
    np.testing.assert_allclose(multi_head_attention(x, *w, n_heads=1), reference(x, *w, n_heads=1), atol=1e-12)


def test_no_token_sees_the_future():
    x = RNG.standard_normal((2, 6, 8))
    w = weights(8)
    base = multi_head_attention(x, *w, n_heads=4)
    for j in range(1, 6):
        changed = x.copy()
        changed[:, j] = RNG.standard_normal((2, 8))
        out = multi_head_attention(changed, *w, n_heads=4)
        np.testing.assert_array_equal(out[:, :j], base[:, :j], err_msg=f"changing token {j} changed earlier outputs")


def test_no_python_loops_in_the_module():
    # Heads and batches go through reshape and broadcasting; a loop moved into a helper is still a loop.
    module = ast.parse(Path(multihead.__file__).read_text(encoding="utf-8"))
    loops = (ast.For, ast.While, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)
    for node in module.body:
        if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
            continue  # the demo at the bottom of the file may do what it likes
        found = [type(n).__name__ for n in ast.walk(node) if isinstance(n, loops)]
        assert not found, f"broadcast instead of looping; found {found} (line {getattr(node, 'lineno', '?')})"
