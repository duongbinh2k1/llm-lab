import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along `axis`."""
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(n_q: int, n_k: int) -> np.ndarray:
    """(n_q, n_k) bool, True where the query may look at the key; the queries are the last n_q of n_k positions."""
    return np.tril(np.ones((n_q, n_k), dtype=bool), k=n_k - n_q)


def causal_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """softmax(q kᵀ / sqrt(d) + causal mask) v, for shapes (..., n_q, d), (..., n_k, d), (..., n_k, d_v)."""
    n_q, n_k = q.shape[-2], k.shape[-2]
    scores = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    scores = np.where(causal_mask(n_q, n_k), scores, -np.inf)
    return softmax(scores) @ v


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 8))  # 5 tokens; use them as q, k and v
    changed = x.copy()
    changed[-1] = rng.standard_normal(8)  # a different last token
    before = causal_attention(x, x, x)[0]
    after = causal_attention(changed, changed, changed)[0]
    print("output at token 0 changed when token 4 changed:", not np.array_equal(before, after))  # want False
    print(causal_mask(4, 4).astype(int))
