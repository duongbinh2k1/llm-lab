"""Ridge for many penalties from one SVD, lasso by coordinate descent, and the lasso regularization path."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RANK_TOL = 1e-12  # singular values <= RANK_TOL * s_max count as zero


@dataclass(frozen=True)
class LassoFit:
    coef: np.ndarray  # shape (p,)
    intercept: float
    n_iter: int  # full coordinate sweeps


def as_xy(X: object, y: object) -> tuple[np.ndarray, np.ndarray]:
    """Float64 copies of a finite (n, p) matrix with n >= 2 and a finite length-n vector; ValueError otherwise."""
    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0] or X.shape[0] < 2:
        raise ValueError(f"need X of shape (n, p) and y of shape (n,) with n >= 2, got {X.shape} and {y.shape}")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite")
    return X, y


def as_lambdas(lambdas: object) -> np.ndarray:
    """A non-empty 1-D float64 array of finite penalties >= 0; ValueError otherwise."""
    lam = np.array(lambdas, dtype=np.float64)
    if lam.ndim != 1 or lam.size == 0 or not np.isfinite(lam).all() or (lam < 0).any():
        raise ValueError("lambdas must be a non-empty 1-D array of finite values >= 0")
    return lam


def centered_svd(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(x_mean, U, s, Vt) of the column-centered X, with singular values below RANK_TOL * s_max set to 0."""
    raise NotImplementedError


def ridge_path(X: object, y: object, lambdas: object) -> tuple[np.ndarray, np.ndarray]:
    """Minimizers of ||y - X w - b||² + lam * ||w||² for every lam, from one SVD of the centered X.

    w = V diag(s / (s² + lam)) Uᵀ (y - ȳ), b = ȳ - x̄ · w. A zero singular value contributes nothing, so lam = 0 gives
    the minimum-norm least-squares solution. Returns (coefs of shape (k, p), intercepts of shape (k,)).
    """
    raise NotImplementedError


def effective_dof(X: object, lambdas: object) -> np.ndarray:
    """Effective degrees of freedom of ridge on the centered X: sum of s² / (s² + lam), one value per lam."""
    raise NotImplementedError


def soft_threshold(z: object, t: float) -> np.ndarray:
    """sign(z) * max(|z| - t, 0); ValueError if t < 0."""
    raise NotImplementedError


def lasso_cd(
    X: object, y: object, lam: float, coef0: object = None, max_iter: int = 10_000, tol: float = 1e-10
) -> LassoFit:
    """Minimize 1/(2n) ||y - X w - b||² + lam * ||w||₁ by cyclic coordinate descent on the centered data.

    Start from coef0 (zeros if None). A sweep updates j = 0, 1, ..., p-1 in order, each from the current residual:
    w_j = soft_threshold(x_jᵀ r_j / n, lam) / (x_jᵀ x_j / n), where r_j is the residual without feature j; a
    constant column keeps w_j = 0. Stop after the first sweep whose largest |change| is <= tol. RuntimeError after
    max_iter sweeps without that; ValueError for lam < 0, tol <= 0, max_iter < 1, or a coef0 that is not finite with
    shape (p,).
    """
    raise NotImplementedError


def lasso_lambda_max(X: object, y: object) -> float:
    """The smallest lam whose lasso solution is all zeros: max |Xcᵀ (y - ȳ)| / n."""
    raise NotImplementedError


def lasso_path(
    X: object, y: object, n_lambdas: int = 50, eps: float = 1e-3, tol: float = 1e-10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lasso solutions on lambdas = lambda_max * geomspace(1, eps, n_lambdas), each from lasso_cd(..., coef0=previous).

    The first point starts from zeros; every later one calls lasso_cd with coef0 = the previous point's coef.

    Returns (lambdas, coefs of shape (n_lambdas, p), intercepts). ValueError when n_lambdas < 1, eps not in (0, 1),
    or lambda_max == 0 (y is constant or orthogonal to every centered column).
    """
    raise NotImplementedError
