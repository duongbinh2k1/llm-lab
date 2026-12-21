"""Exact similarity search over embeddings: the core of retrieval before any approximate index."""

from __future__ import annotations

import numpy as np


def normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Scale every row of x to unit L2 norm. A row whose norm is below eps is returned as zeros.

    Float input keeps its dtype; integer input gives float64, like any division in NumPy.
    """
    raise NotImplementedError


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of every row of a (n, d) with every row of b (m, d), as an (n, m) matrix.

    A zero row has similarity 0 with everything.
    """
    raise NotImplementedError


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the k largest scores in every row of an (n, m) matrix, best first: shape (n, k)."""
    raise NotImplementedError


def project_out(x: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Remove from every row of x its component along direction (any non-zero length)."""
    raise NotImplementedError
