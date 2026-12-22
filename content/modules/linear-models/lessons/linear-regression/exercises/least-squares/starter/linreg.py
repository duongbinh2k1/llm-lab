"""Least squares done right: QR instead of the normal equations, gradient descent, error bars, power-law fits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RANK_TOL = 1e-10  # a column is dependent when |R[j, j]| <= RANK_TOL * max |R[i, i]|


@dataclass(frozen=True)
class LinearFit:
    coef: np.ndarray  # shape (p,)
    intercept: float

    def predict(self, X: object) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) @ self.coef + self.intercept


def as_xy(X: object, y: object) -> tuple[np.ndarray, np.ndarray]:
    """Float64 copies of a finite (n, p) matrix and a finite length-n vector; ValueError otherwise."""
    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError(f"need X of shape (n, p) and y of shape (n,), got {X.shape} and {y.shape}")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite")
    return X, y


def centered_qr(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(x_mean, Q, R, y_mean) for the centered problem; ValueError if n <= p or a column is dependent."""
    raise NotImplementedError


def fit_qr(X: object, y: object) -> LinearFit:
    """Least squares with an intercept, via the reduced QR of the centered X."""
    raise NotImplementedError


def fit_gd(X: object, y: object, lr: float, steps: int) -> LinearFit:
    """Batch gradient descent on the mean squared error, in standardized coordinates.

    z = (X - mean) / std (population std); w = 0, b = 0; each step, with r = z @ w + b - y:
    w -= lr * 2/n * z.T @ r and b -= lr * 2/n * sum(r), both from the same r. The result is mapped back to the
    original columns. ValueError for a constant column, lr <= 0 or steps < 0.
    """
    raise NotImplementedError


def r2_score(y: object, y_pred: object) -> float:
    """1 - SS_res / SS_tot; ValueError when the shapes differ or y is constant."""
    raise NotImplementedError


def standard_errors(X: object, y: object) -> np.ndarray:
    """Classical standard errors of the slopes: sigma_hat * sqrt(diag((Xc.T Xc)^-1)), sigma_hat² = RSS / (n - p - 1).

    Uses (Xc.T Xc)^-1 = R^-1 R^-T, so the diagonal is the squared row norms of R^-1. ValueError if n <= p + 1.
    """
    raise NotImplementedError


def fit_power_law(n: object, loss: object) -> tuple[float, float]:
    """(a, alpha) with loss ≈ a * n ** -alpha, by least squares on log(loss) = log(a) - alpha * log(n)."""
    raise NotImplementedError
