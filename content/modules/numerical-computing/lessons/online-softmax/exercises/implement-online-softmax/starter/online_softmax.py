import math
from collections.abc import Iterable

import numpy as np


def online_stats(blocks: Iterable[np.ndarray]) -> tuple[float, float]:
    """(m, d): the max of all logits and sum(exp(x - m)), reading `blocks` exactly once."""
    m, d = -math.inf, 0.0
    for block in blocks:
        pass  # TODO: update m and d with this block
    return m, d


def online_softmax(x: np.ndarray, block_size: int) -> np.ndarray:
    """softmax(x), with the statistics computed block by block by `online_stats`."""
    # TODO: feed online_stats with x[i : i + block_size] slices, then normalize.
    return np.zeros_like(x)


def attention_row(score_blocks: Iterable[np.ndarray], value_blocks: Iterable[np.ndarray]) -> np.ndarray:
    """sum_j softmax(s)_j * v_j for one query, reading each (scores, values) pair of blocks exactly once."""
    # TODO: like online_stats, plus an unnormalized output rescaled whenever the max grows.
    raise NotImplementedError


if __name__ == "__main__":
    logits = np.array([1.0, 3.0, 2.0, 1000.0, -1000.0])
    print("stats  :", online_stats(np.array_split(logits, 3)))  # expected ≈ (1000.0, 1.0)
    print("softmax:", online_softmax(np.array([1.0, 3.0, 2.0]), block_size=2))  # ≈ [0.0900 0.6652 0.2447]
