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
    dx = dy @ w
    flat_dy = dy.reshape(-1, dy.shape[-1])  # every leading position used the same w and b: their gradients add up
    flat_x = x.reshape(-1, x.shape[-1])
    dw = flat_dy.T @ flat_x
    db = flat_dy.sum(axis=0)
    return dx, dw, db


def relu_backward(dy: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Gradient of relu(x) given dy; the derivative at exactly 0 is taken as 0."""
    return dy * (x > 0)


def softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - z.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def softmax_backward(p: np.ndarray, dp: np.ndarray) -> np.ndarray:
    """Gradient with respect to the logits z, given p = softmax(z) and dp = dL/dp, along the last axis.

    The Jacobian is diag(p) - p pᵀ, so the product is p * dp - p * (p · dp): O(n) instead of an (n, n) matrix.
    """
    return p * (dp - (p * dp).sum(axis=-1, keepdims=True))


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean cross-entropy of (batch, classes) logits against integer targets, and its gradient wrt the logits."""
    if logits.ndim != 2 or targets.shape != (logits.shape[0],):
        raise ValueError(f"expected logits (batch, classes) and targets (batch,), got {logits.shape}, {targets.shape}")
    batch = logits.shape[0]
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    rows = np.arange(batch)
    loss = float(-log_probs[rows, targets].mean())
    dlogits = np.exp(log_probs)  # softmax(logits)
    dlogits[rows, targets] -= 1.0  # softmax - onehot
    return loss, dlogits / batch  # the mean divides every example's gradient by the batch size


def mlp_loss_and_grads(
    params: dict[str, np.ndarray], x: np.ndarray, targets: np.ndarray
) -> tuple[float, dict[str, np.ndarray]]:
    """Loss and gradients of linear(w1, b1) -> relu -> linear(w2, b2) -> cross-entropy, one entry per parameter."""
    h_pre = linear(x, params["w1"], params["b1"])
    h = np.maximum(h_pre, 0.0)
    logits = linear(h, params["w2"], params["b2"])
    loss, dlogits = cross_entropy(logits, targets)

    dh, dw2, db2 = linear_backward(dlogits, h, params["w2"])
    dh_pre = relu_backward(dh, h_pre)
    _, dw1, db1 = linear_backward(dh_pre, x, params["w1"])
    return loss, {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2}
