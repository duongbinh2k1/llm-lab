"""Weight initialization schemes, activation statistics through a deep stack, and LayerNorm, RMSNorm and BatchNorm
with hand-written backward passes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

SCHEMES = ("xavier_uniform", "xavier_normal", "kaiming_uniform", "kaiming_normal")
ACTIVATIONS = ("linear", "relu", "tanh")


@dataclass(frozen=True)
class NormCache:
    x_hat: np.ndarray  # normalized input, before gamma and beta
    inv_scale: np.ndarray  # 1 / sqrt(var + eps) or 1 / sqrt(mean(x^2) + eps), broadcastable against x_hat
    gamma: np.ndarray
    axis: int  # axis the statistics were taken over (-1 for LayerNorm/RMSNorm, 0 for BatchNorm)
    centered: bool  # True for LayerNorm/BatchNorm (mean subtracted), False for RMSNorm


@dataclass(frozen=True)
class NormGrads:
    dx: np.ndarray
    dgamma: np.ndarray
    dbeta: np.ndarray | None  # None for RMSNorm, which has no beta


@dataclass(frozen=True)
class BatchNormState:
    running_mean: np.ndarray
    running_var: np.ndarray


def as_float_array(name: str, values: object) -> np.ndarray:
    """A finite float64 copy of values; ValueError if it is empty or contains NaN/inf."""
    arr = np.array(values, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a non-empty finite array")
    return arr


def init_std(scheme: str, fan_in: int, fan_out: int, gain: float = 1.0) -> float:
    """Standard deviation of the weights drawn by scheme: xavier_* gain * sqrt(2 / (fan_in + fan_out)),
    kaiming_* gain / sqrt(fan_in) (uniform and normal variants have the same std).
    ValueError for an unknown scheme, fan_in < 1, fan_out < 1 or gain <= 0.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    if fan_in < 1 or fan_out < 1 or not gain > 0:
        raise ValueError("need fan_in >= 1, fan_out >= 1 and gain > 0")
    if scheme.startswith("xavier"):
        return gain * math.sqrt(2.0 / (fan_in + fan_out))
    return gain / math.sqrt(fan_in)


def init_weight(scheme: str, fan_in: int, fan_out: int, rng: np.random.Generator, gain: float = 1.0) -> np.ndarray:
    """A (fan_out, fan_in) weight matrix (the torch.nn.Linear layout). With std = init_std(...):
    *_uniform draws rng.uniform(-b, b, size=(fan_out, fan_in)) with b = sqrt(3) * std;
    *_normal draws std * rng.standard_normal((fan_out, fan_in)). Errors as init_std.
    """
    std = init_std(scheme, fan_in, fan_out, gain)
    if scheme.endswith("uniform"):
        bound = math.sqrt(3.0) * std
        return rng.uniform(-bound, bound, size=(fan_out, fan_in))
    return std * rng.standard_normal((fan_out, fan_in))


def _activate(z: np.ndarray, activation: str) -> np.ndarray:
    if activation == "relu":
        return np.maximum(z, 0.0)
    if activation == "tanh":
        return np.tanh(z)
    return z


def activation_rms(x: object, weights: Sequence[np.ndarray], activation: str) -> np.ndarray:
    """Pass x (n, d_0) through h <- act(h @ W.T) for each W (d_l, d_{l-1}) in weights and return the root mean
    square sqrt(mean(h**2)) of h after every layer, shape (len(weights),). ValueError for an unknown activation
    ("linear", "relu", "tanh"), empty weights, or mismatched shapes.
    """
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
    h = as_float_array("x", x)
    if h.ndim != 2 or len(weights) == 0:
        raise ValueError("x must be 2-D and weights non-empty")
    rms = np.empty(len(weights))
    for i, w in enumerate(weights):
        mat = as_float_array(f"weights[{i}]", w)
        if mat.ndim != 2 or mat.shape[1] != h.shape[1]:
            raise ValueError(f"weights[{i}] has shape {mat.shape}, expected (*, {h.shape[1]})")
        h = _activate(h @ mat.T, activation)
        rms[i] = math.sqrt(float(np.mean(h**2)))
    return rms


def _check_affine(name: str, values: object, size: int) -> np.ndarray:
    arr = as_float_array(name, values)
    if arr.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {arr.shape}")
    return arr


def _check_eps(eps: float) -> None:
    if not eps > 0:
        raise ValueError("eps must be > 0")


def _at_least_1d(arr: np.ndarray) -> np.ndarray:
    if arr.ndim < 1:
        raise ValueError("x must have at least one axis")
    return arr


def layernorm_forward(x: object, gamma: object, beta: object, eps: float = 1e-5) -> tuple[np.ndarray, NormCache]:
    """LayerNorm over the last axis: (x - mean) / sqrt(var + eps) * gamma + beta, var with ddof=0.
    x has shape (..., d), gamma and beta (d,). ValueError for x.ndim < 1, mismatched shapes or eps <= 0.
    """
    _check_eps(eps)
    xs = _at_least_1d(as_float_array("x", x))
    g = _check_affine("gamma", gamma, xs.shape[-1])
    b = _check_affine("beta", beta, xs.shape[-1])
    mean = xs.mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(xs.var(axis=-1, keepdims=True) + eps)
    x_hat = (xs - mean) * inv
    return x_hat * g + b, NormCache(x_hat, inv, g, axis=-1, centered=True)


def rmsnorm_forward(x: object, gamma: object, eps: float = 1e-6) -> tuple[np.ndarray, NormCache]:
    """RMSNorm over the last axis: x / sqrt(mean(x**2) + eps) * gamma. x (..., d), gamma (d,).
    ValueError for x.ndim < 1, mismatched shapes or eps <= 0.
    """
    _check_eps(eps)
    xs = _at_least_1d(as_float_array("x", x))
    g = _check_affine("gamma", gamma, xs.shape[-1])
    inv = 1.0 / np.sqrt(np.mean(xs**2, axis=-1, keepdims=True) + eps)
    x_hat = xs * inv
    return x_hat * g, NormCache(x_hat, inv, g, axis=-1, centered=False)


def norm_backward(grad_y: object, cache: NormCache) -> NormGrads:
    """Gradients of sum(grad_y * y) for the LayerNorm, RMSNorm or BatchNorm (training mode) forward pass that
    produced cache. dgamma and dbeta are summed over every axis except the feature axis; dbeta is None for RMSNorm.
    ValueError if grad_y is not finite with the shape of y.
    """
    g = as_float_array("grad_y", grad_y)
    if g.shape != cache.x_hat.shape:
        raise ValueError(f"grad_y must have shape {cache.x_hat.shape}, got {g.shape}")
    reduce_axes = tuple(range(cache.x_hat.ndim - 1))  # features are always the last axis
    dgamma = np.sum(g * cache.x_hat, axis=reduce_axes)
    dbeta = np.sum(g, axis=reduce_axes) if cache.centered else None
    d_hat = g * cache.gamma
    proj = np.mean(d_hat * cache.x_hat, axis=cache.axis, keepdims=True) * cache.x_hat
    if cache.centered:
        dx = cache.inv_scale * (d_hat - np.mean(d_hat, axis=cache.axis, keepdims=True) - proj)
    else:
        dx = cache.inv_scale * (d_hat - proj)
    return NormGrads(dx, dgamma, dbeta)


def batchnorm_forward(
    x: object,
    gamma: object,
    beta: object,
    state: BatchNormState,
    training: bool,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> tuple[np.ndarray, BatchNormState, NormCache | None]:
    """BatchNorm1d on x (n, c), statistics per column, following torch.nn.BatchNorm1d.
    training=True: normalize with the batch mean and biased variance (ddof=0); return a new state with
    running_mean <- (1 - momentum) * running_mean + momentum * mean and running_var updated the same way with the
    unbiased variance (ddof=1); return a cache for norm_backward. ValueError if n < 2.
    training=False: normalize with the running statistics, return the state unchanged (same object) and cache None.
    The input state is never modified. ValueError for mismatched shapes, eps <= 0 or momentum outside [0, 1].
    """
    _check_eps(eps)
    if not 0.0 <= momentum <= 1.0:
        raise ValueError("momentum must be in [0, 1]")
    xs = as_float_array("x", x)
    if xs.ndim != 2:
        raise ValueError(f"x must be 2-D (n, c), got shape {xs.shape}")
    c = xs.shape[1]
    g, b = _check_affine("gamma", gamma, c), _check_affine("beta", beta, c)
    run_mean = _check_affine("running_mean", state.running_mean, c)
    run_var = _check_affine("running_var", state.running_var, c)
    if not training:
        out = (xs - run_mean) / np.sqrt(run_var + eps) * g + b
        return out, state, None
    n = xs.shape[0]
    if n < 2:
        raise ValueError("training-mode BatchNorm needs more than one value per channel")
    mean = xs.mean(axis=0)
    var = xs.var(axis=0)
    inv = 1.0 / np.sqrt(var + eps)
    x_hat = (xs - mean) * inv
    new_state = BatchNormState(
        running_mean=(1.0 - momentum) * run_mean + momentum * mean,
        running_var=(1.0 - momentum) * run_var + momentum * var * n / (n - 1),
    )
    return x_hat * g + b, new_state, NormCache(x_hat, inv, g, axis=0, centered=True)
