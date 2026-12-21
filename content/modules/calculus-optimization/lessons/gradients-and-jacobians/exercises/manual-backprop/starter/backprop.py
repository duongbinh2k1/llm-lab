"""Forward and backward passes of a small MLP, written by hand with NumPy.

Every backward function is a vector-Jacobian product: it receives the gradient of the loss with respect to the
output (same shape as the output) and returns the gradients with respect to the inputs (same shapes as the inputs).
No Jacobian matrix is ever built.
"""

from __future__ import annotations

import numpy as np


def linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """y = x @ w.T + b, with w of shape (out, in) like torch.nn.Linear and any number of leading dims in x."""
    return x @ w.T + b


def linear_backward(dy: np.ndarray, x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gradients (dx, dw, db) of linear() given dy = dL/dy."""
    raise NotImplementedError


def relu_backward(dy: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Gradient of relu(x) given dy; the derivative at exactly 0 is taken as 0."""
    raise NotImplementedError


def softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - z.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def softmax_backward(p: np.ndarray, dp: np.ndarray) -> np.ndarray:
    """Gradient with respect to the logits z, given p = softmax(z) and dp = dL/dp, along the last axis.

    The Jacobian along the last axis is diag(p) - p pᵀ; never build it, it is (n, n) per row.
    """
    raise NotImplementedError


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean cross-entropy of (batch, classes) logits against integer targets, and its gradient wrt the logits."""
    raise NotImplementedError


def mlp_loss_and_grads(
    params: dict[str, np.ndarray], x: np.ndarray, targets: np.ndarray
) -> tuple[float, dict[str, np.ndarray]]:
    """Loss and gradients of linear(w1, b1) -> relu -> linear(w2, b2) -> cross-entropy, one entry per parameter."""
    raise NotImplementedError
