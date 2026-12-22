"""Tools for choosing and running optimizers on real networks: an LR range test, the gradient noise scale from two
batch sizes, the Lion update, Adafactor's factored second moment, bf16 rounding, and optimizer memory per parameter.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# loss_and_grad(w) -> (loss, gradient with the shape of w)
LossAndGrad = Callable[[np.ndarray], tuple[float, np.ndarray]]

# Mixed-precision training: bf16 weights (2 bytes) + bf16 gradients (2) + fp32 master weights (4) + optimizer state.
WEIGHT_GRAD_MASTER_BYTES = 2 + 2 + 4
STATE_BYTES = {"sgd": 0, "sgd_momentum": 4, "adamw": 8, "adamw_8bit": 2, "lion": 4}
SUGGESTION_DIVISOR = 10.0


@dataclass(frozen=True)
class LRRangeResult:
    lrs: np.ndarray  # learning rate used at each recorded step
    smoothed_losses: np.ndarray  # bias-corrected exponential moving average of the loss at each recorded step
    suggested_lr: float  # learning rate at the minimum smoothed loss, divided by 10


@dataclass(frozen=True)
class NoiseScale:
    grad_sq: float  # unbiased estimate of |G|^2, the squared norm of the full-batch gradient
    trace_cov: float  # unbiased estimate of tr(Sigma), the per-example gradient covariance trace
    b_simple: float  # trace_cov / grad_sq


@dataclass(frozen=True)
class AdafactorState:
    row: np.ndarray  # (p,) EMA of the row sums of grad**2
    col: np.ndarray  # (q,) EMA of the column sums of grad**2
    step: int


def as_float_array(name: str, values: object) -> np.ndarray:
    """A finite float64 copy of values; ValueError if it is empty or contains NaN/inf."""
    arr = np.array(values, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a non-empty finite array")
    return arr


def lr_range_test(
    loss_and_grad: LossAndGrad,
    w0: object,
    lr_min: float,
    lr_max: float,
    n_steps: int,
    beta: float = 0.98,
    diverge_factor: float = 4.0,
) -> LRRangeResult:
    """Run plain SGD from w0 with a learning rate growing geometrically, lr_i = lr_min * (lr_max/lr_min)**(i/(n_steps-1)).
    Step i: (loss, grad) = loss_and_grad(w); stop before recording if loss is not finite; otherwise
    avg = beta*avg + (1-beta)*loss (avg starts at 0), smoothed = avg / (1 - beta**(i+1)), record (lr_i, smoothed);
    stop if i > 0 and smoothed > diverge_factor * (lowest smoothed loss of the earlier steps); else w = w - lr_i * grad.
    suggested_lr = lr at the first minimum of the smoothed losses / 10. ValueError unless 0 < lr_min < lr_max,
    n_steps >= 2, 0 <= beta < 1 and diverge_factor > 1, or if the first loss is not finite.
    """
    if not 0 < lr_min < lr_max or n_steps < 2 or not 0 <= beta < 1 or not diverge_factor > 1:
        raise ValueError("need 0 < lr_min < lr_max, n_steps >= 2, 0 <= beta < 1 and diverge_factor > 1")
    w = as_float_array("w0", w0)
    lrs: list[float] = []
    smoothed: list[float] = []
    avg, best = 0.0, np.inf
    for i in range(n_steps):
        lr = lr_min * (lr_max / lr_min) ** (i / (n_steps - 1))
        loss, grad = loss_and_grad(w)
        if not np.isfinite(loss):
            break
        avg = beta * avg + (1.0 - beta) * float(loss)
        value = avg / (1.0 - beta ** (i + 1))
        lrs.append(lr)
        smoothed.append(value)
        if i > 0 and value > diverge_factor * best:
            break
        best = min(best, value)
        w = w - lr * np.asarray(grad, dtype=np.float64)
    if not lrs:
        raise ValueError("the loss at w0 is not finite")
    lr_arr, sm_arr = np.array(lrs), np.array(smoothed)
    return LRRangeResult(lr_arr, sm_arr, float(lr_arr[np.argmin(sm_arr)] / SUGGESTION_DIVISOR))


def noise_scale(sq_norm_small: float, sq_norm_big: float, b_small: int, b_big: int) -> NoiseScale:
    """Gradient noise scale from the mean squared gradient norms measured at two batch sizes (McCandlish et al.,
    2018, appendix A.1): grad_sq = (b_big*sq_big - b_small*sq_small) / (b_big - b_small),
    trace_cov = (sq_small - sq_big) / (1/b_small - 1/b_big), b_simple = trace_cov / grad_sq.
    ValueError unless 1 <= b_small < b_big, the norms are finite and >= 0, and grad_sq > 0.
    """
    if not 1 <= b_small < b_big:
        raise ValueError("need 1 <= b_small < b_big")
    small, big = float(sq_norm_small), float(sq_norm_big)
    if not (np.isfinite(small) and np.isfinite(big)) or small < 0 or big < 0:
        raise ValueError("squared norms must be finite and non-negative")
    grad_sq = (b_big * big - b_small * small) / (b_big - b_small)
    if not grad_sq > 0:
        raise ValueError(f"estimated |G|^2 = {grad_sq} is not positive; average more batches")
    trace_cov = (small - big) / (1.0 / b_small - 1.0 / b_big)
    return NoiseScale(grad_sq, trace_cov, trace_cov / grad_sq)


def lion_step(
    param: object,
    grad: object,
    exp_avg: object,
    lr: float,
    betas: tuple[float, float] = (0.9, 0.99),
    weight_decay: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """One Lion step (Chen et al., 2023), in this order: param *= 1 - lr*weight_decay;
    param -= lr * sign(beta1*exp_avg + (1-beta1)*grad) (sign(0) = 0); exp_avg = beta2*exp_avg + (1-beta2)*grad.
    Returns new (param, exp_avg). ValueError for mismatched shapes, lr <= 0, weight_decay < 0 or betas outside [0, 1).
    """
    beta1, beta2 = betas
    if not lr > 0 or weight_decay < 0 or not (0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError("need lr > 0, weight_decay >= 0 and betas in [0, 1)")
    p, g, m = as_float_array("param", param), as_float_array("grad", grad), as_float_array("exp_avg", exp_avg)
    if not p.shape == g.shape == m.shape:
        raise ValueError(f"shape mismatch: {p.shape}, {g.shape}, {m.shape}")
    p = p * (1.0 - lr * weight_decay)
    p = p - lr * np.sign(beta1 * m + (1.0 - beta1) * g)
    return p, beta2 * m + (1.0 - beta2) * g


def adafactor_init(shape: tuple[int, int]) -> AdafactorState:
    """Zero state for a (p, q) matrix parameter. ValueError unless shape is two positive integers."""
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError(f"shape must be (p, q) with p, q >= 1, got {shape}")
    return AdafactorState(np.zeros(shape[0]), np.zeros(shape[1]), 0)


def adafactor_accumulate(state: AdafactorState, grad: object, beta2: float) -> AdafactorState:
    """New state with row = beta2*row + (1-beta2)*sum(grad**2, axis=1), col likewise with axis=0, step + 1.
    ValueError if grad is not (len(row), len(col)) or beta2 is outside [0, 1).
    """
    if not 0 <= beta2 < 1:
        raise ValueError("beta2 must be in [0, 1)")
    g = as_float_array("grad", grad)
    if g.shape != (state.row.size, state.col.size):
        raise ValueError(f"grad must have shape {(state.row.size, state.col.size)}, got {g.shape}")
    sq = g**2
    return AdafactorState(
        beta2 * state.row + (1.0 - beta2) * sq.sum(axis=1),
        beta2 * state.col + (1.0 - beta2) * sq.sum(axis=0),
        state.step + 1,
    )


def adafactor_v_hat(state: AdafactorState, beta2: float) -> np.ndarray:
    """Factored, bias-corrected second moment outer(row, col) / sum(row) / (1 - beta2**step); all zeros if
    sum(row) == 0. ValueError if step < 1 or beta2 is outside [0, 1).
    """
    if state.step < 1 or not 0 <= beta2 < 1:
        raise ValueError("need step >= 1 and beta2 in [0, 1)")
    total = float(state.row.sum())
    if total == 0.0:
        return np.zeros((state.row.size, state.col.size))
    return np.outer(state.row, state.col) / total / (1.0 - beta2**state.step)


def round_to_bf16(x: object) -> np.ndarray:
    """Round to the nearest bfloat16 value (ties to even), returned as float32. x is first converted to float32;
    every NaN stays NaN, +-inf stay, and a finite value becomes +-inf only if it rounds past the largest bf16
    (about 3.39e38), i.e. from the midpoint between that value and inf upwards.
    """
    f32 = np.array(x, dtype=np.float32)
    bits = f32.view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    out = rounded.astype(np.uint32).view(np.float32)
    return np.where(np.isnan(f32), np.float32(np.nan), out)


def training_bytes_per_param(optimizer: str) -> int:
    """Bytes per parameter in mixed-precision training: bf16 weights and gradients, fp32 master weights, plus the
    optimizer state: sgd 0, sgd_momentum 4, adamw 8, adamw_8bit 2, lion 4. ValueError for another optimizer.
    """
    if optimizer not in STATE_BYTES:
        raise ValueError(f"optimizer must be one of {sorted(STATE_BYTES)}, got {optimizer!r}")
    return WEIGHT_GRAD_MASTER_BYTES + STATE_BYTES[optimizer]
