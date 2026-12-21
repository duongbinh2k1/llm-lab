"""Small tensor operations from a transformer, written with broadcasting and einsum."""

from __future__ import annotations

import numpy as np


def mse(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean squared error between a model's predictions, shape (n, 1), and the targets, shape (n,)."""
    return float(np.mean((pred.reshape(target.shape) - target) ** 2))


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Normalize every row of x (..., d) to mean 0 and variance 1, then scale by gamma (d,) and shift by beta (d,)."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared L2 distance between every row of a (n, d) and every row of b (m, d), as an (n, m) matrix.

    Uses |x - y|^2 = |x|^2 - 2 x.y + |y|^2, so the only large temporary is the (n, m) result itself.
    """
    sq = (a * a).sum(axis=1)[:, None] - 2.0 * (a @ b.T) + (b * b).sum(axis=1)[None, :]
    return np.maximum(sq, 0.0)  # rounding can leave tiny negatives where the true distance is 0


def split_heads(x: np.ndarray, n_heads: int) -> np.ndarray:
    """(batch, seq, d_model) -> (batch, n_heads, seq, head_dim): head h gets features h*head_dim ... of every token."""
    batch, seq, d_model = x.shape
    return x.reshape(batch, seq, n_heads, d_model // n_heads).transpose(0, 2, 1, 3)


def attention_scores(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Scaled dot products of every query with every key: (b, h, sq, d) and (b, h, sk, d) give (b, h, sq, sk)."""
    return np.einsum("bhqd,bhkd->bhqk", q, k) / np.sqrt(q.shape[-1])


if __name__ == "__main__":
    print("mse        :", mse(np.array([[1.1], [1.9], [3.2]]), np.array([1.0, 2.0, 3.0])), "(expected 0.02)")
    x = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [0.0, 0.0, 6.0]])
    print("layer_norm :", layer_norm(x, np.ones(3), np.zeros(3)).round(3).tolist())
    print("row means  :", layer_norm(x, np.ones(3), np.zeros(3)).mean(axis=-1).round(6).tolist(), "(expected 0s)")
    tokens = np.arange(3 * 4, dtype=float).reshape(1, 3, 4)  # 3 tokens, 4 features, 2 heads of 2
    print("head 0     :", split_heads(tokens, 2)[0, 0].tolist(), "(expected features 0-1 of each token)")
    q = np.array([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]])  # 3 queries
    k = np.array([[[[2.0, 0.0], [0.0, 2.0]]]])  # 2 keys
    print("scores     :", attention_scores(q, k).round(3).tolist(), "(expected 3 rows, one per query)")
