import math  # noqa: F401 (math.inf, math.log, math.exp are useful)
from collections.abc import Sequence

import numpy as np


def partial_attention(scores: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, float]:
    """(normalized attention output of this chunk, log-sum-exp of its scores); (zeros, -inf) if nothing is visible."""
    raise NotImplementedError  # TODO


def merge_partials(parts: Sequence[tuple[np.ndarray, float]]) -> tuple[np.ndarray, float]:
    """Combine (out, lse) pairs of disjoint chunks into the (out, lse) of their union, from the pairs alone."""
    raise NotImplementedError  # TODO


def split_kv_attention(scores: np.ndarray, values: np.ndarray, n_splits: int) -> np.ndarray:
    """Attention of one query over all keys, computed on `n_splits` consecutive chunks and merged."""
    raise NotImplementedError  # TODO


if __name__ == "__main__":
    scores = np.array([1.0, 3.0, 2.0, 5.0])
    values = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    a = partial_attention(scores[:2], values[:2])
    b = partial_attention(scores[2:], values[2:])
    print("chunk A:", a)  # ≈ (array([0.1192, 0.8808]), 3.1269)
    print("chunk B:", b)  # ≈ (array([1.9526, 0.0474]), 5.0486)
    print("merged :", merge_partials([a, b]))  # ≈ (array([1.7185, 0.1538]), 5.1852)
