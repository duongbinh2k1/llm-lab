"""Matrix multiplication three ways: as a layer, as a cost estimate, and as the tiled loop BLAS libraries run."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class MatmulCost(NamedTuple):
    flops: int  # one multiply and one add per term of every dot product
    bytes: int  # the minimum traffic: read A and B once, write C once
    intensity: float  # flops per byte


def linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """A linear layer in PyTorch's convention: weight has shape (out, in), x has shape (..., in), result (..., out)."""
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(f"x has {x.shape[-1]} input features, weight expects {weight.shape[1]}")
    y = x @ weight.T
    return y if bias is None else y + bias


def matmul_cost(m: int, k: int, n: int, bytes_per_element: int) -> MatmulCost:
    """Cost of (m, k) @ (k, n) when each matrix moves through memory exactly once."""
    flops = 2 * m * k * n
    moved = (m * k + k * n + m * n) * bytes_per_element
    return MatmulCost(flops, moved, flops / moved)


def tiled_matmul(a: np.ndarray, b: np.ndarray, tile: int) -> np.ndarray:
    """a @ b computed block by block: every product is between blocks of at most tile x tile elements."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"cannot multiply shapes {a.shape} and {b.shape}")
    if tile < 1:
        raise ValueError(f"tile must be positive, got {tile}")
    m, k = a.shape
    n = b.shape[1]
    c = np.zeros((m, n), dtype=np.result_type(a, b))
    for i in range(0, m, tile):
        for j in range(0, n, tile):
            block = c[i : i + tile, j : j + tile]  # a view: updates write straight into c
            for p in range(0, k, tile):
                block += a[i : i + tile, p : p + tile] @ b[p : p + tile, j : j + tile]
    return c
