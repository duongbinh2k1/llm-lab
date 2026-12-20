import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along `axis`."""
    shifted = x - np.max(x)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


if __name__ == "__main__":
    print("one sentence:", softmax(np.array([1000.0, 1001.0])))
    batch = np.array([[1000.0, 1001.0], [-1000.0, -999.0]])
    print("batch       :", softmax(batch))  # both rows should be ≈ [0.2689 0.7311]
