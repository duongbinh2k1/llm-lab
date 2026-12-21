"""Array views by stride arithmetic: contiguous strides, copy-free reshape, broadcasting and sliding windows."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def contiguous_strides(shape: Sequence[int], itemsize: int, order: str = "C") -> tuple[int, ...]:
    """Byte strides of a freshly allocated array: last axis fastest for "C", first axis fastest for "F".

    A size-0 axis is treated as size 1, so the strides stay meaningful (NumPy itself returns all zeros there).
    """
    raise NotImplementedError


def reshape_strides(
    shape: Sequence[int], strides: Sequence[int], itemsize: int, new_shape: Sequence[int]
) -> tuple[int, ...] | None:
    """Strides that view the same memory with new_shape (C order), or None when a reshape must copy.

    Axes of the old shape are grouped with axes of the new shape whose sizes multiply to the same number;
    a group can be re-split only if its old axes are contiguous with each other.
    """
    raise NotImplementedError


def broadcast_view(x: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Read-only view of x broadcast to shape: stride 0 on every stretched or added axis."""
    raise NotImplementedError


def sliding_windows(x: np.ndarray, window: int, step: int = 1) -> np.ndarray:
    """Read-only (n_windows, window) view of a 1-D array: row i is x[i * step : i * step + window]."""
    raise NotImplementedError
