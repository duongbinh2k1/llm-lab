import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along `axis`."""
    # The max must be per row (along `axis`), not over the whole tensor: a row whose logits are far below
    # the global max would otherwise underflow to all zeros and become 0 / 0 = nan.
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


if __name__ == "__main__":
    print("one sentence:", softmax(np.array([1000.0, 1001.0])))
    batch = np.array([[1000.0, 1001.0], [-1000.0, -999.0]])
    print("batch       :", softmax(batch))  # both rows should be ≈ [0.2689 0.7311]
