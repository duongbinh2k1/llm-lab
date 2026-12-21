"""SGD with momentum, AdamW, global-norm gradient clipping and a warmup + cosine learning-rate schedule.

Like torch.optim, the optimizers keep references to the parameter arrays and update them in place in step().
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def clip_grad_norm(grads: Sequence[np.ndarray], max_norm: float) -> tuple[list[np.ndarray], float]:
    """Scale all gradients by one factor so that their global L2 norm is at most max_norm.

    Returns new arrays (the inputs are left unchanged) and the norm before clipping.
    """
    if max_norm <= 0:
        raise ValueError(f"max_norm must be positive, got {max_norm}")
    total = math.sqrt(sum(float(np.sum(np.square(g, dtype=np.float64))) for g in grads))
    scale = max_norm / total if total > max_norm else 1.0  # one factor for all: the direction is kept
    return [g * scale for g in grads], total


class SGD:
    """Gradient descent with heavy-ball momentum: v = momentum * v + g, then p -= lr * v."""

    def __init__(self, params: Sequence[np.ndarray], lr: float, momentum: float = 0.0) -> None:
        if lr <= 0 or not 0.0 <= momentum < 1.0:
            raise ValueError(f"need lr > 0 and 0 <= momentum < 1, got lr={lr}, momentum={momentum}")
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.velocity = [np.zeros_like(p) for p in self.params]

    def step(self, grads: Sequence[np.ndarray]) -> None:
        for p, v, g in zip(self.params, self.velocity, grads, strict=True):
            v *= self.momentum
            v += g
            p -= self.lr * v


class AdamW:
    """Adam with bias correction and decoupled weight decay, as torch.optim.AdamW."""

    def __init__(
        self,
        params: Sequence[np.ndarray],
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if lr <= 0 or not all(0.0 <= b < 1.0 for b in betas):
            raise ValueError(f"need lr > 0 and betas in [0, 1), got lr={lr}, betas={betas}")
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.t += 1
        correction1 = 1.0 - self.beta1**self.t  # m and v start at 0: early averages are too small without this
        correction2 = 1.0 - self.beta2**self.t
        for p, m, v, g in zip(self.params, self.m, self.v, grads, strict=True):
            p *= 1.0 - self.lr * self.weight_decay  # decoupled: shrink the weights, never mix decay into m or v
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * g * g
            p -= self.lr * (m / correction1) / (np.sqrt(v / correction2) + self.eps)


def warmup_cosine_lr(step: int, *, peak_lr: float, warmup_steps: int, total_steps: int, min_lr: float = 0.0) -> float:
    """Learning rate at a 0-based step: linear warmup to peak_lr, cosine decay to min_lr at total_steps, then flat."""
    if not 0 <= warmup_steps < total_steps or step < 0:
        raise ValueError(
            f"need 0 <= warmup_steps < total_steps and step >= 0: {warmup_steps=}, {total_steps=}, {step=}"
        )
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
