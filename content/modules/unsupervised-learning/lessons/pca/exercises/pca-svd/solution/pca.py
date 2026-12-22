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
    U = np.array(U, dtype=np.float64)
    Vt = np.array(Vt, dtype=np.float64)
    pivots = Vt[np.arange(Vt.shape[0]), np.argmax(np.abs(Vt), axis=1)]
    signs = np.where(pivots < 0, -1.0, 1.0)
    return U * signs, Vt * signs[:, None]


def pca_fit(X: object, n_components: int | None = None) -> PCAModel:
    """PCA from the thin SVD of X minus its column means, signs fixed by flip_signs, keeping n_components.

    n_components defaults to min(n, d). explained_variance = s² / (n - 1); explained_variance_ratio = s² / (sum of
    s² over all min(n, d) singular values). ValueError when n_components is not in [1, min(n, d)] or every column
    is constant.
    """
    X = as_points(X)
    n, d = X.shape
    k = min(n, d) if n_components is None else n_components
    if not 1 <= k <= min(n, d):
        raise ValueError(f"n_components must be in [1, {min(n, d)}], got {n_components}")
    if np.all(X == X[0]):
        raise ValueError("every column is constant: there is no variance to explain")
    mean = X.mean(axis=0)
    u, s, vt = np.linalg.svd(X - mean, full_matrices=False)
    total = np.sum(s**2)
    _, vt = flip_signs(u, vt)
    return PCAModel(mean, vt[:k], s[:k], s[:k] ** 2 / (n - 1), s[:k] ** 2 / total, n)


def pca_transform(model: PCAModel, X: object, whiten: bool = False) -> np.ndarray:
    """Scores (n, k) = (X - mean) @ components.T, divided by sqrt(explained_variance) when whiten.

    ValueError when X does not have d columns, or when whitening a component whose variance is
    <= VARIANCE_TOL * explained_variance[0] (numerically zero).
    """
    X = np.array(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != model.mean.shape[0]:
        raise ValueError(f"need data of shape (n, {model.mean.shape[0]}), got {X.shape}")
    scores = (X - model.mean) @ model.components.T
    if not whiten:
        return scores
    if np.any(model.explained_variance <= VARIANCE_TOL * model.explained_variance[0]):
        raise ValueError("cannot whiten a component with zero variance")
    return scores / np.sqrt(model.explained_variance)


def pca_inverse_transform(model: PCAModel, scores: object, whiten: bool = False) -> np.ndarray:
    """Back to the original space: scores @ components + mean, first multiplying by sqrt(explained_variance) when
    whiten. ValueError when scores does not have k columns.
    """
    Z = np.array(scores, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[1] != model.components.shape[0]:
        raise ValueError(f"need scores of shape (n, {model.components.shape[0]}), got {Z.shape}")
    if whiten:
        Z = Z * np.sqrt(model.explained_variance)
    return Z @ model.components + model.mean


def n_components_for_ratio(explained_variance_ratio: object, target: float) -> int:
    """Smallest k whose cumulative ratio reaches target: cumsum(ratio)[k - 1] >= target - RATIO_TOL.

    ValueError when target is not in (0, 1], the ratios are not a non-empty finite 1-D array of values >= 0, or the
    target is never reached (the ratios were truncated).
    """
    ratio = np.array(explained_variance_ratio, dtype=np.float64)
    if not 0 < target <= 1:
        raise ValueError(f"target must be in (0, 1], got {target}")
    if ratio.ndim != 1 or ratio.size == 0 or not np.isfinite(ratio).all() or (ratio < 0).any():
        raise ValueError("ratios must be a non-empty finite 1-D array of values >= 0")
    reached = np.flatnonzero(np.cumsum(ratio) >= target - RATIO_TOL)
    if reached.size == 0:
        raise ValueError(f"the ratios sum to {ratio.sum():.6f} and never reach {target}")
    return int(reached[0]) + 1


def randomized_svd(
    A: object, k: int, n_oversamples: int = 10, n_iter: int = 2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Approximate top-k SVD (U (m, k), s (k,), Vt (k, n)) by a randomized range finder with power iterations.

    l = min(k + n_oversamples, m, n). Omega = np.random.default_rng(seed).standard_normal((n, l)); Q = qr(A @ Omega).
    Each of n_iter power iterations: Q = qr(A.T @ Q), then Q = qr(A @ Q) (reduced QR, keep Q). Then B = Q.T @ A,
    Ub, s, Vt = svd(B, full_matrices=False), U = Q @ Ub; keep the first k and fix signs with flip_signs.
    ValueError when A is not a finite 2-D array, k is not in [1, min(m, n)], n_oversamples < 0 or n_iter < 0.
    """
    A = np.array(A, dtype=np.float64)
    if A.ndim != 2 or A.size == 0 or not np.isfinite(A).all():
        raise ValueError("A must be a finite, non-empty 2-D array")
    m, n = A.shape
    if not 1 <= k <= min(m, n) or n_oversamples < 0 or n_iter < 0:
        raise ValueError(f"need 1 <= k <= {min(m, n)}, n_oversamples >= 0 and n_iter >= 0")
    width = min(k + n_oversamples, m, n)
    omega = np.random.default_rng(seed).standard_normal((n, width))
    q, _ = np.linalg.qr(A @ omega)
    for _ in range(n_iter):
        q, _ = np.linalg.qr(A.T @ q)
        q, _ = np.linalg.qr(A @ q)
    ub, s, vt = np.linalg.svd(q.T @ A, full_matrices=False)
    u, vt = flip_signs(q @ ub[:, :k], vt[:k])
    return u, s[:k], vt
