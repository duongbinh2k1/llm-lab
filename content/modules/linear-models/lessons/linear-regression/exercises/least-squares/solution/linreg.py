"""Least squares done right: QR instead of the normal equations, gradient descent, error bars, power-law fits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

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
    n, p = X.shape
    if n <= p:
        raise ValueError(f"need more rows than columns plus the intercept, got n={n}, p={p}")
    x_mean = X.mean(axis=0)
    q, r = np.linalg.qr(X - x_mean)
    diag = np.abs(np.diag(r))
    if diag.min() <= RANK_TOL * diag.max():
        raise ValueError("columns of X (with the intercept) are linearly dependent")
    return x_mean, q, r, float(y.mean())


def fit_qr(X: object, y: object) -> LinearFit:
    """Least squares with an intercept, via the reduced QR of the centered X."""
    X, y = as_xy(X, y)
    x_mean, q, r, y_mean = centered_qr(X, y)
    coef = solve_triangular(r, q.T @ (y - y_mean))
    return LinearFit(coef, float(y_mean - x_mean @ coef))


def fit_gd(X: object, y: object, lr: float, steps: int) -> LinearFit:
    """Batch gradient descent on the mean squared error, in standardized coordinates.

    z = (X - mean) / std (population std); w = 0, b = 0; each step, with r = z @ w + b - y:
    w -= lr * 2/n * z.T @ r and b -= lr * 2/n * sum(r), both from the same r. The result is mapped back to the
    original columns. ValueError for a constant column, lr <= 0 or steps < 0.
    """
    X, y = as_xy(X, y)
    if lr <= 0 or steps < 0:
        raise ValueError("need lr > 0 and steps >= 0")
    if (np.ptp(X, axis=0) == 0).any():
        raise ValueError("a column of X is constant")
    mean, std = X.mean(axis=0), X.std(axis=0)
    z = (X - mean) / std
    n = y.size
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(steps):
        r = z @ w + b - y
        w = w - lr * 2 / n * (z.T @ r)
        b = b - lr * 2 / n * float(r.sum())
    coef = w / std
    return LinearFit(coef, float(b - mean @ coef))


def r2_score(y: object, y_pred: object) -> float:
    """1 - SS_res / SS_tot; ValueError when the shapes differ or y is constant."""
    y = np.asarray(y, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y.ndim != 1 or y.shape != y_pred.shape:
        raise ValueError("y and y_pred must be 1-D with the same length")
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        raise ValueError("R² is undefined when y is constant")
    return 1.0 - float(np.sum((y - y_pred) ** 2)) / ss_tot


def standard_errors(X: object, y: object) -> np.ndarray:
    """Classical standard errors of the slopes: sigma_hat * sqrt(diag((Xc.T Xc)^-1)), sigma_hat² = RSS / (n - p - 1).

    Uses (Xc.T Xc)^-1 = R^-1 R^-T, so the diagonal is the squared row norms of R^-1. ValueError if n <= p + 1.
    """
    X, y = as_xy(X, y)
    n, p = X.shape
    if n <= p + 1:
        raise ValueError(f"need n > p + 1 to estimate the noise, got n={n}, p={p}")
    x_mean, q, r, y_mean = centered_qr(X, y)
    yc = y - y_mean
    coef = solve_triangular(r, q.T @ yc)
    residual = yc - (X - x_mean) @ coef
    sigma2 = float(residual @ residual) / (n - p - 1)
    r_inv = solve_triangular(r, np.eye(p))
    return np.sqrt(sigma2 * np.sum(r_inv**2, axis=1))


def fit_power_law(n: object, loss: object) -> tuple[float, float]:
    """(a, alpha) with loss ≈ a * n ** -alpha, by least squares on log(loss) = log(a) - alpha * log(n)."""
    n = np.asarray(n, dtype=np.float64)
    loss = np.asarray(loss, dtype=np.float64)
    if n.ndim != 1 or n.shape != loss.shape:
        raise ValueError("n and loss must be 1-D with the same length")
    if not ((n > 0).all() and (loss > 0).all()):
        raise ValueError("n and loss must be positive")
    fit = fit_qr(np.log(n)[:, None], np.log(loss))
    return float(np.exp(fit.intercept)), float(-fit.coef[0])
