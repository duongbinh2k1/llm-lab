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
    raise NotImplementedError


def _nonzero(scale: np.ndarray) -> np.ndarray:
    safe: np.ndarray = np.where(scale > 0, scale, 1.0)
    return safe


def quantize(x: np.ndarray, grid: Grid) -> np.ndarray:
    """int32 codes: rint(x / scale) + zero_point, clipped to [qmin, qmax]."""
    raise NotImplementedError


def dequantize(codes: np.ndarray, grid: Grid) -> np.ndarray:
    """float64 values (code - zero_point) * scale."""
    raise NotImplementedError


def round_groups(weight: np.ndarray, bits: int, group_size: int, symmetric: bool) -> np.ndarray:
    """Weight after quantize and dequantize with one grid per `group_size` consecutive inputs of each row. ValueError
    unless weight is 2-D and group_size divides d_in."""
    raise NotImplementedError


def bits_per_weight(bits: int, group_size: int, symmetric: bool, scale_bits: int) -> float:
    """Stored bits per weight: the code, plus one scale per group, plus (affine only) one zero point of `bits` bits per
    group. ValueError when group_size < 1."""
    raise NotImplementedError


def code_matmul(x_codes: np.ndarray, x_zero_point: np.ndarray, weight_codes: np.ndarray) -> np.ndarray:
    """int32 matrix (x_codes - x_zero_point) @ weight_codes.T, computed as x_codes @ weight_codes.T minus
    x_zero_point times the row sums of weight_codes. Codes may arrive as uint8 or int8. x_zero_point has shape
    (tokens, 1) or (1, 1). ValueError when an entry of x_codes @ weight_codes.T or of the result does not fit in
    int32."""
    raise NotImplementedError


def int8_matmul(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """x @ weight.T with 8-bit symmetric codes: one step per token (row of x) and one per output (row of weight)."""
    raise NotImplementedError


def outlier_columns(x: np.ndarray, threshold: float) -> np.ndarray:
    """Increasing int64 indices of the columns of x (tokens, d_in) that hold at least one |value| > threshold."""
    raise NotImplementedError


def split_matmul(x: np.ndarray, weight: np.ndarray, threshold: float) -> np.ndarray:
    """LLM.int8(): outlier columns of x and the matching columns of weight are multiplied in floating point; the rest
    goes through int8_matmul, whose steps never see the outlier columns. ValueError when threshold < 0 or NaN."""
    raise NotImplementedError


def smoothing_factors(x_absmax: np.ndarray, w_absmax: np.ndarray, strength: float) -> np.ndarray:
    """SmoothQuant factors x_absmax**strength / w_absmax**(1 - strength), one per input channel; 1 where either maximum
    is 0. The layer becomes (x / factors) @ (weight * factors).T. ValueError unless 0 <= strength <= 1 and the two
    1-D arrays have equal length and no negative entry."""
    raise NotImplementedError


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x, weight = rng.normal(size=(64, 256)), rng.normal(scale=0.02, size=(32, 256))
    x[:, 7] *= 100
    weight[:, 7] /= 100
    exact = x @ weight.T
    for name, y in (("int8", int8_matmul(x, weight)), ("split", split_matmul(x, weight, threshold=6.0))):
        print(f"{name}: relative output error {np.linalg.norm(y - exact) / np.linalg.norm(exact):.4f}")
