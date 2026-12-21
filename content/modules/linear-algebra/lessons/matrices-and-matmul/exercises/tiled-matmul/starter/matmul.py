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
    raise NotImplementedError


def matmul_cost(m: int, k: int, n: int, bytes_per_element: int) -> MatmulCost:
    """Cost of (m, k) @ (k, n) when each matrix moves through memory exactly once."""
    raise NotImplementedError


def tiled_matmul(a: np.ndarray, b: np.ndarray, tile: int) -> np.ndarray:
    """a @ b computed block by block: every product is between blocks of at most tile x tile elements."""
    raise NotImplementedError
