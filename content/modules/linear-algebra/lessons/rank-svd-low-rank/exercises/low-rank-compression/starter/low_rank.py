"""Low-rank approximation of weight matrices with the SVD, and the size of a LoRA adapter."""

from __future__ import annotations

import numpy as np


def truncated_svd(w: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Factors a (m, rank) and b (rank, n) whose product a @ b is the best rank-`rank` approximation of w (m, n)."""
    raise NotImplementedError


def rank_for_energy(singular_values: np.ndarray, fraction: float) -> int:
    """Smallest rank whose singular values hold at least `fraction` of the total energy (sum of squares)."""
    raise NotImplementedError


def relative_error(singular_values: np.ndarray, rank: int) -> float:
    """Frobenius error of the best rank-`rank` approximation, relative to the matrix's own norm (Eckart-Young)."""
    raise NotImplementedError


def lora_param_count(d_out: int, d_in: int, rank: int) -> int:
    """Trainable parameters of a LoRA adapter on a (d_out, d_in) weight: B is (d_out, rank) and A is (rank, d_in)."""
    raise NotImplementedError
