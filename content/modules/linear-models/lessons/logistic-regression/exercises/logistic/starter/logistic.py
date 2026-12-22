"""Logistic and softmax regression: stable losses, exact gradients, Newton's method, gradient descent."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_HALVINGS = 50  # backtracking line search gives up after this many step halvings


@dataclass(frozen=True)
class LogisticFit:
    coef: np.ndarray  # shape (p,)
    intercept: float
    n_iter: int  # Newton steps taken

    def decision_function(self, X: object) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) @ self.coef + self.intercept


def with_intercept(X: object) -> np.ndarray:
    """A float64 copy of a finite (n, p) matrix with a column of ones prepended: shape (n, p + 1)."""
    X = np.array(X, dtype=np.float64)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError(f"X must be a finite 2-D array, got shape {X.shape}")
    return np.column_stack([np.ones(X.shape[0]), X])


def as_labels(y: object, n: int, n_classes: int) -> np.ndarray:
    """An int64 copy of n labels in 0..n_classes-1; ValueError otherwise."""
    labels = np.array(y)
    if labels.shape != (n,):
        raise ValueError(f"y must have shape ({n},), got {labels.shape}")
    if labels.dtype.kind not in "biu" or labels.min(initial=0) < 0 or labels.max(initial=0) >= n_classes:
        raise ValueError(f"y must hold integer labels in 0..{n_classes - 1}")
    return labels.astype(np.int64)


def sigmoid(z: object) -> np.ndarray:
    """1 / (1 + exp(-z)) without overflow warnings for any finite or infinite z."""
    raise NotImplementedError


def bce_with_logits(z: object, y: object) -> float:
    """Mean binary cross-entropy of labels y in {0, 1} given logits z: mean(log(1 + e^z) - y z), computed stably.

    Written as max(z, 0) - y z + log1p(e^-|z|): no overflow, and no cancellation between log(1 + e^z) and y z.
    """
    raise NotImplementedError


def penalty_mask(size: int) -> np.ndarray:
    """1 for every weight except the intercept at index 0."""
    mask = np.ones(size)
    mask[0] = 0.0
    return mask


def loss_grad_hess(w: np.ndarray, X1: np.ndarray, y: np.ndarray, l2: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Loss, gradient and Hessian of mean BCE + l2/2 * ||w[1:]||², weights w intercept first, X1 = with_intercept(X)."""
    raise NotImplementedError


def fit_logistic(X: object, y: object, l2: float = 0.0, tol: float = 1e-8, max_iter: int = 100) -> LogisticFit:
    """Newton's method with backtracking from w = 0.

    Each iteration: if max |grad| <= tol, stop. Otherwise d = solve(hess, grad), t = 1, and halve t while
    loss(w - t d) > loss(w) (at most MAX_HALVINGS times); then w = w - t d. RuntimeError if not converged within
    max_iter steps or if the Hessian is singular. ValueError for bad shapes, labels outside {0, 1}, l2 < 0.
    """
    raise NotImplementedError


def log_softmax(z: np.ndarray) -> np.ndarray:
    """log softmax along the last axis, shifted by the row max so nothing overflows."""
    raise NotImplementedError


def softmax_loss_grad(W: object, X: object, y: object, l2: float = 0.0) -> tuple[float, np.ndarray]:
    """Mean cross-entropy + l2/2 * ||W[1:]||² and its gradient, for W of shape (p + 1, K) with the intercept row first.

    Gradient: X1.T @ (P - Y) / n + l2 * W with the intercept row of the penalty term zeroed, where P is the softmax
    of X1 @ W and Y the one-hot labels.
    """
    raise NotImplementedError


def fit_softmax(X: object, y: object, n_classes: int, lr: float, steps: int, l2: float = 0.0) -> np.ndarray:
    """Plain gradient descent on softmax_loss_grad from W = 0 for `steps` steps; returns W of shape (p + 1, K)."""
    raise NotImplementedError
