import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along `axis`; -inf entries get weight exactly 0, an all -inf slice all zeros."""
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - np.where(np.isfinite(m), m, 0.0))  # an all -inf slice: exp(-inf - 0) = 0, not NaN
    total = e.sum(axis=axis, keepdims=True)
    return np.divide(e, total, out=np.zeros_like(e), where=total > 0)


def scaled_dot_product_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(softmax(q kᵀ / sqrt(d_k)) v, the weights). Shapes (..., n_q, d_k), (..., n_k, d_k), (..., n_k, d_v)."""
    scores = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    weights = softmax(scores, axis=-1)
    return weights @ v, weights


if __name__ == "__main__":
    q = np.array([[1.0, 1.0]])
    k = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    v = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    out, w = scaled_dot_product_attention(q, k, v)
    print("weights:", w)  # expected ≈ [[0.1978 0.4011 0.4011]]
    print("output :", out)  # expected ≈ [[1.     1.2033]]
