"""Uniform integer quantization of a linear layer: fitting grids at a chosen granularity, integer matrix products, the
split of outlier columns used by LLM.int8() and the smoothing factors of SmoothQuant.

A layer computes y = x @ weight.T with x of shape (tokens, d_in) and weight of shape (d_out, d_in).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_BITS = 2
MAX_BITS = 8
INT8_BITS = 8
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


@dataclass(frozen=True)
class Grid:
    """value = (code - zero_point) * scale for integer codes in [qmin, qmax]; scale and zero_point broadcast to x."""

    scale: np.ndarray  # float64, > 0
    zero_point: np.ndarray  # int64, inside [qmin, qmax]
    qmin: int
    qmax: int


def as_finite(values: np.ndarray, name: str) -> np.ndarray:
    """A float64 copy; ValueError if it is empty or holds NaN or infinity."""
    array = np.array(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be non-empty and finite")
    return array


def as_layer(x: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Float64 copies of a layer's input and weight; ValueError unless they are 2-D with the same d_in."""
    inputs, matrix = as_finite(x, "x"), as_finite(weight, "weight")
    if inputs.ndim != 2 or matrix.ndim != 2 or inputs.shape[1] != matrix.shape[1]:
        raise ValueError("need x (tokens, d_in) and weight (d_out, d_in)")
    return inputs, matrix


def fit_grid(x: np.ndarray, bits: int, symmetric: bool, axis: int | None) -> Grid:
    """One step for all values along `axis` (kept as a dimension of size 1), or for the whole array when axis is None.

    symmetric: codes -m..m with m = 2**(bits - 1) - 1, scale = max|x| / m, zero_point = 0.
    affine:    codes 0..m with m = 2**bits - 1, lo = min(min x, 0), hi = max(max x, 0), scale = (hi - lo) / m,
               zero_point = rint(-lo / scale).
    A scale of 0 (all values are 0) becomes 1. ValueError unless MIN_BITS <= bits <= MAX_BITS and x is finite.
    """
    if not MIN_BITS <= bits <= MAX_BITS:
        raise ValueError(f"bits must be in [{MIN_BITS}, {MAX_BITS}]")
    values = as_finite(x, "x")
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        span = np.abs(values).max(axis=axis, keepdims=True)
        scale = _nonzero(span / qmax)
        return Grid(scale, np.zeros(scale.shape, dtype=np.int64), -qmax, qmax)
    qmax = 2**bits - 1
    low = np.minimum(values.min(axis=axis, keepdims=True), 0.0)
    high = np.maximum(values.max(axis=axis, keepdims=True), 0.0)
    scale = _nonzero((high - low) / qmax)
    return Grid(scale, np.rint(-low / scale).astype(np.int64), 0, qmax)


def _nonzero(scale: np.ndarray) -> np.ndarray:
    safe: np.ndarray = np.where(scale > 0, scale, 1.0)
    return safe


def quantize(x: np.ndarray, grid: Grid) -> np.ndarray:
    """int32 codes: rint(x / scale) + zero_point, clipped to [qmin, qmax]."""
    codes: np.ndarray = np.rint(np.asarray(x, dtype=np.float64) / grid.scale) + grid.zero_point
    clipped: np.ndarray = np.clip(codes, grid.qmin, grid.qmax).astype(np.int32)
    return clipped


def dequantize(codes: np.ndarray, grid: Grid) -> np.ndarray:
    """float64 values (code - zero_point) * scale."""
    values: np.ndarray = (np.asarray(codes, dtype=np.int64) - grid.zero_point) * grid.scale
    return values


def round_groups(weight: np.ndarray, bits: int, group_size: int, symmetric: bool) -> np.ndarray:
    """Weight after quantize and dequantize with one grid per `group_size` consecutive inputs of each row. ValueError
    unless weight is 2-D and group_size divides d_in."""
    matrix = as_finite(weight, "weight")
    if matrix.ndim != 2 or group_size < 1 or matrix.shape[1] % group_size:
        raise ValueError("weight must be 2-D and group_size must divide d_in")
    groups = matrix.reshape(matrix.shape[0], -1, group_size)
    grid = fit_grid(groups, bits, symmetric, axis=-1)
    return dequantize(quantize(groups, grid), grid).reshape(matrix.shape)


def bits_per_weight(bits: int, group_size: int, symmetric: bool, scale_bits: int) -> float:
    """Stored bits per weight: the code, plus one scale per group, plus (affine only) one zero point of `bits` bits per
    group. ValueError when group_size < 1."""
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    zero_point_bits = 0 if symmetric else bits
    return bits + (scale_bits + zero_point_bits) / group_size


def code_matmul(x_codes: np.ndarray, x_zero_point: np.ndarray, weight_codes: np.ndarray) -> np.ndarray:
    """int32 matrix (x_codes - x_zero_point) @ weight_codes.T, computed as x_codes @ weight_codes.T minus
    x_zero_point times the row sums of weight_codes. Codes may arrive as uint8 or int8. x_zero_point has shape
    (tokens, 1) or (1, 1). ValueError when an entry of x_codes @ weight_codes.T or of the result does not fit in
    int32."""
    left, right = np.asarray(x_codes, dtype=np.int64), np.asarray(weight_codes, dtype=np.int64)
    product = left @ right.T
    result: np.ndarray = product - np.asarray(x_zero_point, dtype=np.int64) * right.sum(axis=1)
    if min(product.min(), result.min()) < INT32_MIN or max(product.max(), result.max()) > INT32_MAX:
        raise ValueError("the accumulated product does not fit in int32")
    narrow: np.ndarray = result.astype(np.int32)
    return narrow


def int8_matmul(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """x @ weight.T with 8-bit symmetric codes: one step per token (row of x) and one per output (row of weight)."""
    inputs, matrix = as_layer(x, weight)
    x_grid = fit_grid(inputs, INT8_BITS, symmetric=True, axis=1)
    w_grid = fit_grid(matrix, INT8_BITS, symmetric=True, axis=1)
    product = code_matmul(quantize(inputs, x_grid), x_grid.zero_point, quantize(matrix, w_grid))
    values: np.ndarray = product * x_grid.scale * w_grid.scale.T
    return values


def outlier_columns(x: np.ndarray, threshold: float) -> np.ndarray:
    """Increasing int64 indices of the columns of x (tokens, d_in) that hold at least one |value| > threshold."""
    return np.flatnonzero((np.abs(x) > threshold).any(axis=0))


def split_matmul(x: np.ndarray, weight: np.ndarray, threshold: float) -> np.ndarray:
    """LLM.int8(): outlier columns of x and the matching columns of weight are multiplied in floating point; the rest
    goes through int8_matmul, whose steps never see the outlier columns. ValueError when threshold < 0 or NaN."""
    if not threshold >= 0:
        raise ValueError("threshold must be >= 0")
    inputs, matrix = as_layer(x, weight)
    outliers = outlier_columns(inputs, threshold)
    result: np.ndarray = inputs[:, outliers] @ matrix[:, outliers].T
    if len(outliers) < inputs.shape[1]:
        result = result + int8_matmul(np.delete(inputs, outliers, axis=1), np.delete(matrix, outliers, axis=1))
    return result


def smoothing_factors(x_absmax: np.ndarray, w_absmax: np.ndarray, strength: float) -> np.ndarray:
    """SmoothQuant factors x_absmax**strength / w_absmax**(1 - strength), one per input channel; 1 where either maximum
    is 0. The layer becomes (x / factors) @ (weight * factors).T. ValueError unless 0 <= strength <= 1 and the two
    1-D arrays have equal length and no negative entry."""
    x_max, w_max = as_finite(x_absmax, "x_absmax"), as_finite(w_absmax, "w_absmax")
    if x_max.ndim != 1 or x_max.shape != w_max.shape or min(x_max.min(), w_max.min()) < 0:
        raise ValueError("need two 1-D arrays of non-negative maxima with equal length")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    usable = (x_max > 0) & (w_max > 0)
    x_safe, w_safe = np.where(usable, x_max, 1.0), np.where(usable, w_max, 1.0)
    factors: np.ndarray = np.where(usable, x_safe**strength / w_safe ** (1 - strength), 1.0)
    return factors


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x, weight = rng.normal(size=(64, 256)), rng.normal(scale=0.02, size=(32, 256))
    x[:, 7] *= 100
    weight[:, 7] /= 100
    exact = x @ weight.T
    for name, y in (("int8", int8_matmul(x, weight)), ("split", split_matmul(x, weight, threshold=6.0))):
        print(f"{name}: relative output error {np.linalg.norm(y - exact) / np.linalg.norm(exact):.4f}")
