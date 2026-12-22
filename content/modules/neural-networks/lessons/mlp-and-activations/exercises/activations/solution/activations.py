"""Activation functions with their derivatives, a SwiGLU feed-forward block with a hand-written backward pass,
the Llama rule for the SwiGLU hidden size, FFN parameter counts and a dead-unit detector."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
INV_SQRT_2 = 1.0 / math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
GELU_TANH_COEF = 0.044715
APPROXIMATIONS = ("none", "tanh")

_erf = np.vectorize(math.erf, otypes=[np.float64])


@dataclass(frozen=True)
class SwiGLUCache:
    x: np.ndarray  # (n, d) input
    gate_pre: np.ndarray  # (n, h) x @ w_gate
    up: np.ndarray  # (n, h) x @ w_up
    w_gate: np.ndarray  # (d, h)
    w_up: np.ndarray  # (d, h)
    w_down: np.ndarray  # (h, k)


@dataclass(frozen=True)
class SwiGLUGrads:
    dx: np.ndarray
    dw_gate: np.ndarray
    dw_up: np.ndarray
    dw_down: np.ndarray


def as_float_array(name: str, values: object) -> np.ndarray:
    """A finite float64 copy of values; ValueError if it is empty or contains NaN/inf."""
    arr = np.array(values, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a non-empty finite array")
    return arr


def _check_approximation(approximate: str) -> None:
    if approximate not in APPROXIMATIONS:
        raise ValueError(f"approximate must be one of {APPROXIMATIONS}, got {approximate!r}")


def sigmoid(x: object) -> np.ndarray:
    """1 / (1 + exp(-x)) element-wise, computed without overflow for any finite x (e.g. +-1000)."""
    arr = as_float_array("x", x)
    z = np.exp(-np.abs(arr))
    return np.where(arr >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


def gelu(x: object, approximate: str = "none") -> np.ndarray:
    """GELU element-wise. "none": x * Phi(x) with Phi(x) = (1 + erf(x / sqrt(2))) / 2.
    "tanh": 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3))). ValueError for another approximate.
    """
    _check_approximation(approximate)
    arr = as_float_array("x", x)
    if approximate == "tanh":
        return 0.5 * arr * (1.0 + np.tanh(SQRT_2_OVER_PI * (arr + GELU_TANH_COEF * arr**3)))
    return 0.5 * arr * (1.0 + _erf(arr * INV_SQRT_2))


def gelu_grad(x: object, approximate: str = "none") -> np.ndarray:
    """Derivative of gelu(x, approximate) element-wise. "none": Phi(x) + x * phi(x) with phi the standard normal
    density. "tanh": derivative of the tanh formula. ValueError for another approximate.
    """
    _check_approximation(approximate)
    arr = as_float_array("x", x)
    if approximate == "tanh":
        inner = SQRT_2_OVER_PI * (arr + GELU_TANH_COEF * arr**3)
        t = np.tanh(inner)
        d_inner = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_TANH_COEF * arr**2)
        return 0.5 * (1.0 + t) + 0.5 * arr * (1.0 - t**2) * d_inner
    cdf = 0.5 * (1.0 + _erf(arr * INV_SQRT_2))
    pdf = INV_SQRT_2PI * np.exp(-0.5 * arr**2)
    return cdf + arr * pdf


def silu(x: object) -> np.ndarray:
    """SiLU (Swish-1) element-wise: x * sigmoid(x), without overflow."""
    arr = as_float_array("x", x)
    return arr * sigmoid(arr)


def silu_grad(x: object) -> np.ndarray:
    """Derivative of silu element-wise: s * (1 + x * (1 - s)) with s = sigmoid(x)."""
    arr = as_float_array("x", x)
    s = sigmoid(arr)
    return s * (1.0 + arr * (1.0 - s))


def _as_matrix(name: str, values: object) -> np.ndarray:
    arr = as_float_array(name, values)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    return arr


def swiglu_forward(x: object, w_gate: object, w_up: object, w_down: object) -> tuple[np.ndarray, SwiGLUCache]:
    """SwiGLU feed-forward block without biases: out = (silu(x @ w_gate) * (x @ w_up)) @ w_down.
    Shapes: x (n, d), w_gate (d, h), w_up (d, h), w_down (h, k); returns out (n, k) and a cache holding copies of the
    inputs and of x @ w_gate and x @ w_up. ValueError for non-2-D, non-finite or mismatched arrays.
    """
    xs, wg, wu, wd = (
        _as_matrix("x", x),
        _as_matrix("w_gate", w_gate),
        _as_matrix("w_up", w_up),
        _as_matrix("w_down", w_down),
    )
    if wg.shape != wu.shape or xs.shape[1] != wg.shape[0] or wd.shape[0] != wg.shape[1]:
        raise ValueError(f"shape mismatch: x {xs.shape}, w_gate {wg.shape}, w_up {wu.shape}, w_down {wd.shape}")
    gate_pre = xs @ wg
    up = xs @ wu
    out = (silu(gate_pre) * up) @ wd
    return out, SwiGLUCache(xs, gate_pre, up, wg, wu, wd)


def swiglu_backward(grad_out: object, cache: SwiGLUCache) -> SwiGLUGrads:
    """Gradients of sum(grad_out * out) with respect to x, w_gate, w_up and w_down for the forward pass that made
    cache. ValueError if grad_out is not finite with shape (n, k).
    """
    g = _as_matrix("grad_out", grad_out)
    n, k = cache.x.shape[0], cache.w_down.shape[1]
    if g.shape != (n, k):
        raise ValueError(f"grad_out must have shape {(n, k)}, got {g.shape}")
    act = silu(cache.gate_pre)
    hidden = act * cache.up
    d_hidden = g @ cache.w_down.T
    d_up = d_hidden * act
    d_gate = d_hidden * cache.up * silu_grad(cache.gate_pre)
    return SwiGLUGrads(
        dx=d_gate @ cache.w_gate.T + d_up @ cache.w_up.T,
        dw_gate=cache.x.T @ d_gate,
        dw_up=cache.x.T @ d_up,
        dw_down=hidden.T @ g,
    )


def swiglu_hidden_dim(d_model: int, multiple_of: int, ffn_dim_multiplier: float | None = None) -> int:
    """Llama's SwiGLU hidden size: h = int(2 * (4 * d_model) / 3); if ffn_dim_multiplier is given,
    h = int(ffn_dim_multiplier * h); then h is rounded up to a multiple of multiple_of.
    ValueError unless d_model >= 1, multiple_of >= 1 and ffn_dim_multiplier (if given) > 0.
    """
    if d_model < 1 or multiple_of < 1:
        raise ValueError("d_model and multiple_of must be >= 1")
    if ffn_dim_multiplier is not None and not ffn_dim_multiplier > 0:
        raise ValueError("ffn_dim_multiplier must be > 0")
    hidden = int(2 * (4 * d_model) / 3)
    if ffn_dim_multiplier is not None:
        hidden = int(ffn_dim_multiplier * hidden)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


def ffn_param_count(d_model: int, d_ff: int, gated: bool, bias: bool = False) -> int:
    """Parameters of a feed-forward block d_model -> d_ff -> d_model: two matrices (or three if gated) plus, with
    bias, one bias vector of size d_ff per input matrix and one of size d_model for the output.
    ValueError unless d_model >= 1 and d_ff >= 1.
    """
    if d_model < 1 or d_ff < 1:
        raise ValueError("d_model and d_ff must be >= 1")
    n_in = 2 if gated else 1
    weights = (n_in + 1) * d_model * d_ff
    biases = n_in * d_ff + d_model if bias else 0
    return weights + biases


def dead_unit_mask(pre_activations: object) -> np.ndarray:
    """Boolean mask (h,) of ReLU units that are dead on this batch: pre-activation <= 0 on every row of the (n, h)
    array. ValueError unless pre_activations is a finite, non-empty 2-D array.
    """
    z = _as_matrix("pre_activations", pre_activations)
    return np.all(z <= 0.0, axis=0)
