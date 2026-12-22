"""PCA through the SVD of the centered data, choosing k by explained variance, and a randomized SVD."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RATIO_TOL = 1e-12  # slack when comparing a cumulative explained-variance ratio with its target
VARIANCE_TOL = 1e-12  # whitening refuses variances <= VARIANCE_TOL * the largest variance


@dataclass(frozen=True)
class PCAModel:
    mean: np.ndarray  # shape (d,)
    components: np.ndarray  # shape (k, d), orthonormal rows
    singular_values: np.ndarray  # shape (k,), decreasing
    explained_variance: np.ndarray  # shape (k,), s² / (n - 1)
    explained_variance_ratio: np.ndarray  # shape (k,), s² / (sum of s² over all min(n, d) components)
    n_samples: int


def as_points(X: object) -> np.ndarray:
    """A float64 copy of a finite (n, d) array with n >= 2 and d >= 1; ValueError otherwise."""
    X = np.array(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError(f"need a 2-D array of shape (n, d) with n >= 2, d >= 1, got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("points must be finite")
    return X


def flip_signs(U: object, Vt: object) -> tuple[np.ndarray, np.ndarray]:
    """Copies of U and Vt with a deterministic sign for each singular pair.

    Row i of Vt is multiplied by the sign of its entry of largest absolute value (the first such entry on ties; sign
    +1 for an all-zero row), and column i of U by the same sign, so U @ diag(s) @ Vt is unchanged.
    """
    raise NotImplementedError


def pca_fit(X: object, n_components: int | None = None) -> PCAModel:
    """PCA from the thin SVD of X minus its column means, signs fixed by flip_signs, keeping n_components.

    n_components defaults to min(n, d). explained_variance = s² / (n - 1); explained_variance_ratio = s² / (sum of
    s² over all min(n, d) singular values). ValueError when n_components is not in [1, min(n, d)] or every column
    is constant.
    """
    raise NotImplementedError


def pca_transform(model: PCAModel, X: object, whiten: bool = False) -> np.ndarray:
    """Scores (n, k) = (X - mean) @ components.T, divided by sqrt(explained_variance) when whiten.

    ValueError when X does not have d columns, or when whitening a component whose variance is
    <= VARIANCE_TOL * explained_variance[0] (numerically zero).
    """
    raise NotImplementedError


def pca_inverse_transform(model: PCAModel, scores: object, whiten: bool = False) -> np.ndarray:
    """Back to the original space: scores @ components + mean, first multiplying by sqrt(explained_variance) when
    whiten. ValueError when scores does not have k columns.
    """
    raise NotImplementedError


def n_components_for_ratio(explained_variance_ratio: object, target: float) -> int:
    """Smallest k whose cumulative ratio reaches target: cumsum(ratio)[k - 1] >= target - RATIO_TOL.

    ValueError when target is not in (0, 1], the ratios are not a non-empty finite 1-D array of values >= 0, or the
    target is never reached (the ratios were truncated).
    """
    raise NotImplementedError


def randomized_svd(
    A: object, k: int, n_oversamples: int = 10, n_iter: int = 2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Approximate top-k SVD (U (m, k), s (k,), Vt (k, n)) by a randomized range finder with power iterations.

    l = min(k + n_oversamples, m, n). Omega = np.random.default_rng(seed).standard_normal((n, l)); Q = qr(A @ Omega).
    Each of n_iter power iterations: Q = qr(A.T @ Q), then Q = qr(A @ Q) (reduced QR, keep Q). Then B = Q.T @ A,
    Ub, s, Vt = svd(B, full_matrices=False), U = Q @ Ub; keep the first k and fix signs with flip_signs.
    ValueError when A is not a finite 2-D array, k is not in [1, min(m, n)], n_oversamples < 0 or n_iter < 0.
    """
    raise NotImplementedError
