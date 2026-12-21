import tracemalloc

import numpy as np
import pytest
from tensor_ops import attention_scores, layer_norm, mse, pairwise_sq_dists, split_heads


def test_mse_by_hand():
    got = mse(np.array([[1.1], [1.9], [3.2]]), np.array([1.0, 2.0, 3.0]))
    assert got == pytest.approx(0.02), (
        f"errors 0.1, -0.1, 0.2 give MSE 0.02, got {got}: (n, 1) minus (n,) broadcasts to an (n, n) matrix"
    )


def test_layer_norm_on_a_square_batch():
    """3 rows of 3 features: a mean of shape (3,) broadcasts against the columns instead of the rows."""
    x = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [0.0, 0.0, 6.0]])
    got = layer_norm(x, np.ones(3), np.zeros(3))
    assert np.allclose(got.mean(axis=-1), 0.0, atol=1e-6), f"every row must have mean 0, got {got.mean(axis=-1)}"
    assert np.allclose(got.var(axis=-1), 1.0, atol=1e-3), f"every row must have variance 1, got {got.var(axis=-1)}"
    assert np.allclose(got[0], [-1.2247, 0.0, 1.2247], atol=1e-3), f"row [1, 2, 3] normalizes to ±1.2247, got {got[0]}"


def test_layer_norm_on_a_batch_of_sequences():
    rng = np.random.default_rng(0)
    x = rng.normal(loc=5.0, scale=3.0, size=(2, 7, 16))
    gamma = rng.normal(size=16)
    beta = rng.normal(size=16)
    got = layer_norm(x, gamma, beta)
    assert got.shape == x.shape, f"the shape must not change, got {got.shape}"
    row = x[1, 3]
    expected = (row - row.mean()) / np.sqrt(row.var() + 1e-5) * gamma + beta
    assert np.allclose(got[1, 3], expected), "each token is normalized over its own 16 features"


def test_pairwise_sq_dists_by_hand():
    a = np.array([[0.0, 0.0], [1.0, 1.0]])
    b = np.array([[3.0, 4.0], [1.0, 1.0], [0.0, 1.0]])
    got = pairwise_sq_dists(a, b)
    assert got.shape == (2, 3), f"2 points against 3 points give a (2, 3) matrix, got {got.shape}"
    assert np.allclose(got, [[25.0, 2.0, 1.0], [13.0, 0.0, 1.0]]), f"got {got.tolist()}"


def test_pairwise_sq_dists_is_never_negative():
    """Points far from the origin and very close to each other: in float32 the expansion cancels badly."""
    rng = np.random.default_rng(1)
    a = rng.normal(loc=1000.0, size=(100, 64)).astype(np.float32)
    b = a + rng.normal(scale=1e-3, size=a.shape).astype(np.float32)
    got = pairwise_sq_dists(a, b)
    assert np.all(got >= 0.0), f"squared distances cannot be negative, got minimum {got.min()}: clamp with np.maximum"


def test_pairwise_sq_dists_of_a_point_to_itself_in_float64():
    a = np.random.default_rng(6).normal(loc=1000.0, size=(50, 32))
    got = pairwise_sq_dists(a, a)
    assert np.allclose(np.diag(got), 0.0, atol=1e-5), f"a point is at distance 0 from itself, got up to {np.diag(got).max()}"


def test_pairwise_sq_dists_does_not_build_an_n_by_m_by_d_temporary():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(400, 128))
    b = rng.normal(size=(500, 128))
    tracemalloc.start()
    try:
        got = pairwise_sq_dists(a, b)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    cube = 400 * 500 * 128 * 8
    expected = np.array([((b - row) ** 2).sum(axis=1) for row in a])  # one row at a time: no cube here either
    assert np.allclose(got, expected), "the distances are wrong"
    assert peak < cube / 8, (
        f"peak memory {peak / 1e6:.0f} MB; a (400, 500, 128) difference array alone is {cube / 1e6:.0f} MB: "
        "expand |x - y|^2 instead of broadcasting the difference"
    )


def test_split_heads_keeps_each_token_together():
    tokens = np.arange(3 * 4, dtype=float).reshape(1, 3, 4)  # token t holds 4t ... 4t + 3
    got = split_heads(tokens, 2)
    assert got.shape == (1, 2, 3, 2), f"(1, 3, 4) with 2 heads gives (1, 2, 3, 2), got {got.shape}"
    assert got[0, 0].tolist() == [[0.0, 1.0], [4.0, 5.0], [8.0, 9.0]], (
        f"head 0 holds features 0-1 of each of the 3 tokens, got {got[0, 0].tolist()}"
    )
    assert got[0, 1].tolist() == [[2.0, 3.0], [6.0, 7.0], [10.0, 11.0]], f"head 1 holds features 2-3, got {got[0, 1]}"


def test_split_heads_round_trips():
    x = np.random.default_rng(3).normal(size=(2, 5, 12))
    heads = split_heads(x, 3)
    merged = heads.transpose(0, 2, 1, 3).reshape(2, 5, 12)
    assert np.array_equal(merged, x), "putting the heads back side by side must give the input again"


def test_attention_scores_query_by_key():
    rng = np.random.default_rng(4)
    q = rng.normal(size=(2, 3, 4, 8))  # 4 queries
    k = rng.normal(size=(2, 3, 6, 8))  # 6 keys
    got = attention_scores(q, k)
    assert got.shape == (2, 3, 4, 6), f"4 queries against 6 keys give (..., 4, 6), got {got.shape}"
    assert np.allclose(got[1, 2, 3, 5], q[1, 2, 3] @ k[1, 2, 5] / np.sqrt(8)), "entry [q, k] is q . k / sqrt(d)"


def test_attention_scores_with_equal_lengths():
    """Square score matrices hide a transposed result from the shape check."""
    rng = np.random.default_rng(5)
    q = rng.normal(size=(1, 2, 5, 4))
    k = rng.normal(size=(1, 2, 5, 4))
    expected = q @ k.swapaxes(-1, -2) / 2.0
    assert np.allclose(attention_scores(q, k), expected), "row i must hold query i against every key"
