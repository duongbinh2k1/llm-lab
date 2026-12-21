"""Loop-free NumPy versions of five operations that are often written as Python loops."""

from __future__ import annotations

import numpy as np


def pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, m) squared Euclidean distances between the rows of a (n, d) and b (m, d), without an (n, m, d) temporary."""
    raise NotImplementedError


def topk(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The k largest values along the last axis and their indices, largest first."""
    raise NotImplementedError


def segment_sum(values: np.ndarray, segment_ids: np.ndarray, num_segments: int) -> np.ndarray:
    """Row sums per segment: out[s] = sum of values[i] over i with segment_ids[i] == s; empty segments are 0."""
    raise NotImplementedError


def padding_mask(lengths: np.ndarray, max_len: int | None = None) -> np.ndarray:
    """(batch, max_len) bool mask, True at the real tokens of each sequence: mask[i, t] = t < lengths[i]."""
    raise NotImplementedError


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Means of every length-window slice of a 1-D array, in O(n) whatever the window, accumulated in float64."""
    raise NotImplementedError
