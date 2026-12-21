import math
from collections.abc import Iterable

import numpy as np


def _rescale(m: float, block_max: float) -> tuple[float, float]:
    """The new running max, and the factor that moves sums kept relative to `m` over to it."""
    new_m = max(m, block_max)
    return new_m, math.exp(m - new_m) if m != -math.inf else 0.0


def online_stats(blocks: Iterable[np.ndarray]) -> tuple[float, float]:
    """(m, d): the max of all logits and sum(exp(x - m)), reading `blocks` exactly once."""
    m, d = -math.inf, 0.0
    for block in blocks:
        block_max = float(np.max(block)) if block.size else -math.inf
        if block_max == -math.inf:  # empty or fully masked: contributes nothing
            continue
        m, scale = _rescale(m, block_max)
        d = d * scale + float(np.sum(np.exp(block - m)))
    return m, d


def online_softmax(x: np.ndarray, block_size: int) -> np.ndarray:
    """softmax(x), with the statistics computed block by block by `online_stats`."""
    m, d = online_stats(x[i : i + block_size] for i in range(0, len(x), block_size))
    return np.exp(x - m) / d


def attention_row(score_blocks: Iterable[np.ndarray], value_blocks: Iterable[np.ndarray]) -> np.ndarray:
    """sum_j softmax(s)_j * v_j for one query, reading each (scores, values) pair of blocks exactly once."""
    m, d = -math.inf, 0.0
    acc: np.ndarray | None = None
    for scores, values in zip(score_blocks, value_blocks, strict=True):
        if acc is None:
            acc = np.zeros(values.shape[1])
        block_max = float(np.max(scores)) if scores.size else -math.inf
        if block_max == -math.inf:
            continue
        m, scale = _rescale(m, block_max)
        weights = np.exp(scores - m)
        d = d * scale + float(np.sum(weights))
        acc = acc * scale + weights @ values
    if acc is None:
        raise ValueError("attention_row needs at least one block")
    return acc / d


if __name__ == "__main__":
    logits = np.array([1.0, 3.0, 2.0, 1000.0, -1000.0])
    print("stats  :", online_stats(np.array_split(logits, 3)))  # expected ≈ (1000.0, 1.0)
    print("softmax:", online_softmax(np.array([1.0, 3.0, 2.0]), block_size=2))  # ≈ [0.0900 0.6652 0.2447]
