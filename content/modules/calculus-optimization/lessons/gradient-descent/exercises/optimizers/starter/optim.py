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
    raise NotImplementedError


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
        raise NotImplementedError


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
        raise NotImplementedError


def warmup_cosine_lr(step: int, *, peak_lr: float, warmup_steps: int, total_steps: int, min_lr: float = 0.0) -> float:
    """Learning rate at a 0-based step: linear warmup to peak_lr, cosine decay to min_lr at total_steps, then flat."""
    raise NotImplementedError
