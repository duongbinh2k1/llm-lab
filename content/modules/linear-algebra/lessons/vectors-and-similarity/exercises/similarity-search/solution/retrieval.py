"""Exact similarity search over embeddings: the core of retrieval before any approximate index."""

from __future__ import annotations

import numpy as np


def normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Scale every row of x to unit L2 norm. A row whose norm is below eps is returned as zeros.

    Float input keeps its dtype; integer input gives float64, like any division in NumPy.
    """
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    tiny = norms < eps
    return np.where(tiny, 0.0, x / np.where(tiny, 1.0, norms))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of every row of a (n, d) with every row of b (m, d), as an (n, m) matrix.

    A zero row has similarity 0 with everything.
    """
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"expected (n, d) and (m, d), got {a.shape} and {b.shape}")
    return normalize_rows(a) @ normalize_rows(b).T


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the k largest scores in every row of an (n, m) matrix, best first: shape (n, k)."""
    n, m = scores.shape
    if not 1 <= k <= m:
        raise ValueError(f"k must be between 1 and {m}, got {k}")
    rows = np.arange(n)[:, None]
    candidates = np.argpartition(-scores, k - 1, axis=1)[:, :k]  # the k best, in no particular order: O(m)
    order = np.argsort(-scores[rows, candidates], axis=1, kind="stable")  # sort only those k
    return candidates[rows, order]


def project_out(x: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Remove from every row of x its component along direction (any non-zero length)."""
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise ValueError("direction must be non-zero")
    unit = direction / norm
    return x - np.outer(x @ unit, unit)
