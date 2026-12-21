"""Low-rank approximation of weight matrices with the SVD, and the size of a LoRA adapter."""

from __future__ import annotations

import numpy as np


def truncated_svd(w: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Factors a (m, rank) and b (rank, n) whose product a @ b is the best rank-`rank` approximation of w (m, n)."""
    if w.ndim != 2:
        raise ValueError(f"expected a matrix, got shape {w.shape}")
    if not 1 <= rank <= min(w.shape):
        raise ValueError(f"rank must be between 1 and {min(w.shape)}, got {rank}")
    u, s, vt = np.linalg.svd(w, full_matrices=False)  # thin SVD: u is (m, min(m, n)), never (m, m)
    return u[:, :rank] * s[:rank], vt[:rank]


def rank_for_energy(singular_values: np.ndarray, fraction: float) -> int:
    """Smallest rank whose singular values hold at least `fraction` of the total energy (sum of squares)."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    energy = np.cumsum(np.square(singular_values, dtype=np.float64))
    if energy.size == 0 or energy[-1] == 0.0:
        return 0
    # The total is the cumsum's own last entry, so fraction = 1 lands on the last index; np.sum, which adds pairwise,
    # can differ in the last bits and push the target past the end.
    return int(np.searchsorted(energy, fraction * energy[-1]) + 1)  # first index reaching the target, counted from 1


def relative_error(singular_values: np.ndarray, rank: int) -> float:
    """Frobenius error of the best rank-`rank` approximation, relative to the matrix's own norm (Eckart-Young)."""
    s2 = np.square(singular_values, dtype=np.float64)
    total = s2.sum()
    return 0.0 if total == 0.0 else float(np.sqrt(s2[rank:].sum() / total))


def lora_param_count(d_out: int, d_in: int, rank: int) -> int:
    """Trainable parameters of a LoRA adapter on a (d_out, d_in) weight: B is (d_out, rank) and A is (rank, d_in)."""
    return rank * (d_out + d_in)
