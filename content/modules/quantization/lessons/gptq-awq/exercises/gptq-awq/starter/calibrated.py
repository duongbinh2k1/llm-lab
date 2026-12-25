"""Weight quantization that looks at the layer's inputs: the output error through the Gram matrix, one step of optimal
brain surgeon, GPTQ and the scale search of AWQ.

A layer computes y = x @ weight.T with x of shape (tokens, d_in) and weight of shape (d_out, d_in). Everything runs in
float64.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

MIN_BITS = 2
MAX_BITS = 8


@dataclass(frozen=True)
class RowGrid:
    """One affine grid per row: value = (code - zero_point) * scale for integer codes in [0, qmax]."""

    scale: Tensor  # (d_out, 1), > 0
    zero_point: Tensor  # (d_out, 1), integers stored as float64
    qmax: int


@dataclass(frozen=True)
class GPTQResult:
    quantized: Tensor  # (d_out, d_in), values on the grids
    predicted_error: float  # sum over rows and columns of (rounding error / U[j, j]) ** 2


@dataclass(frozen=True)
class AWQResult:
    quantized: Tensor  # (d_out, d_in), already divided by channel_scale
    channel_scale: Tensor  # (d_in,)
    exponent: float
    error: float  # mean squared output error on the calibration inputs


def check_groups(weight: Tensor, bits: int, group_size: int) -> None:
    """ValueError unless weight is a finite matrix, bits is supported and group_size divides d_in."""
    if weight.ndim != 2 or weight.numel() == 0 or not torch.isfinite(weight).all():
        raise ValueError("weight must be a non-empty finite matrix")
    if not MIN_BITS <= bits <= MAX_BITS:
        raise ValueError(f"bits must be in [{MIN_BITS}, {MAX_BITS}]")
    if group_size < 1 or weight.shape[1] % group_size:
        raise ValueError("group_size must divide d_in")


def gram_matrix(batches: Iterable[Tensor]) -> Tensor:
    """Mean of x x^T over every token of every batch, shape (d_in, d_in). Batches have shape (tokens, d_in) and may
    differ in length; only the running sum is kept. ValueError when there is no token at all."""
    raise NotImplementedError


def output_error(weight: Tensor, quantized: Tensor, gram: Tensor) -> float:
    """Squared error of the layer output, summed over outputs and averaged over the tokens behind `gram`."""
    raise NotImplementedError


def fit_row_grid(weight: Tensor, bits: int) -> RowGrid:
    """One affine grid per row of `weight`: codes 0..m with m = 2**bits - 1, lo = min(row min, 0), hi = max(row max, 0),
    scale = (hi - lo) / m (1 for an all-zero row), zero_point = round(-lo / scale)."""
    raise NotImplementedError


def round_to_grid(values: Tensor, grid: RowGrid) -> Tensor:
    """Nearest grid values of `values` (d_out, k); codes are clipped to [0, qmax]."""
    raise NotImplementedError


def round_groups(weight: Tensor, bits: int, group_size: int) -> Tensor:
    """Plain rounding, the baseline: every `group_size` consecutive inputs of a row get their own grid."""
    raise NotImplementedError


def obs_step(weights: Tensor, hessian_inv: Tensor, index: int, target: float) -> tuple[Tensor, float]:
    """Optimal brain surgeon: move weights[index] to exactly `target` and the other weights so that the increase of
    delta^T H delta is smallest. Returns the new weights (d,) and that increase."""
    raise NotImplementedError


def gptq(weight: Tensor, gram: Tensor, bits: int, group_size: int, damping: float = 0.01) -> GPTQResult:
    """GPTQ in the natural order of the inputs.

    1. Inputs that are always 0 (diagonal of gram equal to 0): their weights become 0 and their diagonal entry 1.
    2. H = result of step 1 + damping * mean(diagonal of the original gram) * I, and U upper triangular with
       H^-1 = U^T U.
    3. For each column j: at the start of a group, fit the row grids on the current values of the group's columns; round
       column j; subtract (rounding error / U[j, j]) * U[j, k] from every later column k.
    ValueError for a bad weight, bits or group_size (check_groups), a gram of the wrong shape or damping < 0;
    torch.linalg.LinAlgError when the inverse or the Cholesky factorization fails.
    """
    raise NotImplementedError


def awq_search(weight: Tensor, inputs: Tensor, bits: int, group_size: int, n_grid: int = 20) -> AWQResult:
    """AWQ's one-parameter search. With m_j = mean |x_j| over `inputs` (tokens, d_in), try the scales c_j = m_j ** r for
    r = 0, 1/n_grid, ..., (n_grid - 1)/n_grid (c_j = 1 where m_j is 0), quantize weight * c with round_groups, divide by
    c, and keep the r with the smallest output error; the smaller r wins a tie. ValueError when n_grid < 1 or the
    shapes do not match."""
    raise NotImplementedError


if __name__ == "__main__":
    generator = torch.Generator().manual_seed(0)
    shared = torch.randn(4096, 1, generator=generator, dtype=torch.float64)
    x = 0.9**0.5 * shared + 0.1**0.5 * torch.randn(4096, 64, generator=generator, dtype=torch.float64)
    layer = torch.randn(32, 64, generator=generator, dtype=torch.float64)
    h = gram_matrix([x])
    print(f"rounding: {output_error(layer, round_groups(layer, 4, 64), h):.4f}")
    print(f"GPTQ:     {output_error(layer, gptq(layer, h, 4, 64).quantized, h):.4f}")
    print(f"AWQ:      {awq_search(layer, x, 4, 64).error:.4f}")
