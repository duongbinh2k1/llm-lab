"""Loop-free NumPy versions of five operations that are often written as Python loops."""

from __future__ import annotations

import numpy as np


def pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, m) squared Euclidean distances between the rows of a (n, d) and b (m, d), without an (n, m, d) temporary."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"expected (n, d) and (m, d) arrays, got {a.shape} and {b.shape}")
    a, b = a.astype(np.float64, copy=False), b.astype(np.float64, copy=False)
    # ‖a − b‖² = ‖a‖² + ‖b‖² − 2 a·b: one matmul instead of n · m · d differences
    dists = a @ b.T
    dists *= -2.0
    dists += np.einsum("ij,ij->i", a, a)[:, None]
    dists += np.einsum("ij,ij->i", b, b)[None, :]
    return np.maximum(dists, 0.0, out=dists)  # cancellation can leave -1e-7 where the true distance is 0


def topk(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The k largest values along the last axis and their indices, largest first."""
    if x.ndim == 0:
        raise ValueError("x must have at least one axis")
    n = x.shape[-1]
    if not 1 <= k <= n:
        raise ValueError(f"k must be in [1, {n}], got {k}")
    part = np.argpartition(x, n - k, axis=-1)[..., n - k :]  # the k largest, in no particular order: O(n)
    part_values = np.take_along_axis(x, part, axis=-1)
    # sort only those k, O(k log k); reverse an ascending sort instead of negating, which wraps for unsigned ints
    order = np.argsort(part_values, axis=-1)[..., ::-1]
    indices = np.take_along_axis(part, order, axis=-1)
    return np.take_along_axis(x, indices, axis=-1), indices


def segment_sum(values: np.ndarray, segment_ids: np.ndarray, num_segments: int) -> np.ndarray:
    """Row sums per segment: out[s] = sum of values[i] over i with segment_ids[i] == s; empty segments are 0."""
    segment_ids = np.asarray(segment_ids)
    if segment_ids.shape != values.shape[:1]:
        raise ValueError(f"need one segment id per row: {segment_ids.shape} ids for {values.shape[0]} rows")
    if segment_ids.size and (segment_ids.min() < 0 or segment_ids.max() >= num_segments):
        raise ValueError(f"segment ids must be in [0, {num_segments})")
    out = np.zeros((num_segments, *values.shape[1:]), dtype=np.result_type(values.dtype, np.float64))
    np.add.at(out, segment_ids, values)  # unbuffered: repeated ids accumulate, unlike out[ids] += values
    return out


def padding_mask(lengths: np.ndarray, max_len: int | None = None) -> np.ndarray:
    """(batch, max_len) bool mask, True at the real tokens of each sequence: mask[i, t] = t < lengths[i]."""
    lengths = np.asarray(lengths)
    if lengths.ndim != 1 or (lengths.size and lengths.min() < 0):
        raise ValueError("lengths must be a 1-D array of non-negative integers")
    if max_len is None:
        max_len = int(lengths.max()) if lengths.size else 0
    if lengths.size and lengths.max() > max_len:
        raise ValueError(f"a length exceeds max_len={max_len}")
    return np.arange(max_len) < lengths[:, None]


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Means of every length-window slice of a 1-D array, in O(n) whatever the window, accumulated in float64."""
    if x.ndim != 1 or not 1 <= window <= x.shape[0]:
        raise ValueError(f"need a 1-D array at least `window` long, got shape {x.shape} and window {window}")
    csum = np.empty(x.shape[0] + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(x, dtype=np.float64, out=csum[1:])
    return (csum[window:] - csum[:-window]) / window
