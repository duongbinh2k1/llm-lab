import numpy as np


def logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """log(sum(exp(x))) along `axis`, without overflow. `axis` is removed from the result."""
    # TODO: subtract the max along `axis` before calling exp.
    return np.sum(np.zeros_like(x), axis=axis)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax along `axis`. Same shape and dtype as `x`; must not overflow."""
    # TODO: implement a numerically stable softmax.
    return np.zeros_like(x)


if __name__ == "__main__":
    logits = np.array([1000.0, 1001.0], dtype=np.float32)
    print("softmax  :", softmax(logits))  # expected ≈ [0.2689 0.7311]
    print("logsumexp:", logsumexp(logits))  # expected ≈ 1001.3133
