import numpy as np


def logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """log(sum(exp(x))) along `axis`, without overflow. `axis` is removed from the result."""
    m = np.max(x, axis=axis, keepdims=True)
    # A row of all -inf has max -inf, and -inf - (-inf) is nan; its log-sum-exp is -inf, which m already is.
    m = np.where(np.isfinite(m), m, 0)
    total = np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m
    return np.squeeze(total, axis=axis)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax along `axis`. Same shape and dtype as `x`; must not overflow."""
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


if __name__ == "__main__":
    logits = np.array([1000.0, 1001.0], dtype=np.float32)
    print("softmax  :", softmax(logits))  # expected ≈ [0.2689 0.7311]
    print("logsumexp:", logsumexp(logits))  # expected ≈ 1001.3133
