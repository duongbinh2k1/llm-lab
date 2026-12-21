import math
from collections.abc import Sequence

import numpy as np


def partial_attention(scores: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, float]:
    """(normalized attention output of this chunk, log-sum-exp of its scores); (zeros, -inf) if nothing is visible."""
    m = float(np.max(scores)) if scores.size else -math.inf
    if m == -math.inf:  # empty or fully masked
        return np.zeros(values.shape[1]), -math.inf
    w = np.exp(scores - m)
    total = float(np.sum(w))
    return (w @ values) / total, m + math.log(total)


def merge_partials(parts: Sequence[tuple[np.ndarray, float]]) -> tuple[np.ndarray, float]:
    """Combine (out, lse) pairs of disjoint chunks into the (out, lse) of their union, from the pairs alone."""
    if not parts:
        raise ValueError("merge_partials needs at least one part")
    visible = [(out, lse) for out, lse in parts if lse != -math.inf]
    if not visible:
        return np.zeros_like(parts[0][0]), -math.inf
    m = max(lse for _, lse in visible)
    lse = m + math.log(sum(math.exp(part_lse - m) for _, part_lse in visible))
    # exp(lse_i - lse) is the share of the softmax mass that chunk i holds; the shares sum to 1.
    out = sum((math.exp(part_lse - lse) * part_out for part_out, part_lse in visible), np.zeros_like(parts[0][0]))
    return out, lse


def split_kv_attention(scores: np.ndarray, values: np.ndarray, n_splits: int) -> np.ndarray:
    """Attention of one query over all keys, computed on `n_splits` consecutive chunks and merged."""
    if n_splits < 1:
        raise ValueError(f"n_splits must be at least 1, got {n_splits}")
    chunks = zip(np.array_split(scores, n_splits), np.array_split(values, n_splits), strict=True)
    out, _ = merge_partials([partial_attention(s, v) for s, v in chunks])
    return out


if __name__ == "__main__":
    scores = np.array([1.0, 3.0, 2.0, 5.0])
    values = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    a = partial_attention(scores[:2], values[:2])
    b = partial_attention(scores[2:], values[2:])
    print("chunk A:", a)  # ≈ (array([0.1192, 0.8808]), 3.1269)
    print("chunk B:", b)  # ≈ (array([1.9526, 0.0474]), 5.0486)
    print("merged :", merge_partials([a, b]))  # ≈ (array([1.7185, 0.1538]), 5.1852)
