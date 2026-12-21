import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along `axis`; -inf entries get weight exactly 0, an all -inf slice all zeros."""
    raise NotImplementedError  # TODO: subtract the max along `axis` (keepdims=True), exp, normalize


def scaled_dot_product_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(softmax(q kᵀ / sqrt(d_k)) v, the weights). Shapes (..., n_q, d_k), (..., n_k, d_k), (..., n_k, d_v)."""
    raise NotImplementedError  # TODO: scores over the last two axes, mask with -inf, softmax over keys, weights @ v


if __name__ == "__main__":
    q = np.array([[1.0, 1.0]])
    k = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    v = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    out, w = scaled_dot_product_attention(q, k, v)
    print("weights:", w)  # expected ≈ [[0.1978 0.4011 0.4011]]
    print("output :", out)  # expected ≈ [[1.     1.2033]]
