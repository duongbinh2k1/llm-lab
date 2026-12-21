"""Array views by stride arithmetic: contiguous strides, copy-free reshape, broadcasting and sliding windows."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.lib.stride_tricks import as_strided


def contiguous_strides(shape: Sequence[int], itemsize: int, order: str = "C") -> tuple[int, ...]:
    """Byte strides of a freshly allocated array: last axis fastest for "C", first axis fastest for "F".

    A size-0 axis is treated as size 1, so the strides stay meaningful (NumPy itself returns all zeros there).
    """
    if order not in ("C", "F"):
        raise ValueError(f"order must be 'C' or 'F', got {order!r}")
    dims = list(shape) if order == "C" else list(reversed(shape))
    strides = []
    step = itemsize
    for dim in reversed(dims):  # walk from the fastest axis outwards
        strides.append(step)
        step *= max(dim, 1)
    strides.reverse()
    return tuple(strides) if order == "C" else tuple(reversed(strides))


def reshape_strides(
    shape: Sequence[int], strides: Sequence[int], itemsize: int, new_shape: Sequence[int]
) -> tuple[int, ...] | None:
    """Strides that view the same memory with new_shape (C order), or None when a reshape must copy.

    Axes of the old shape are grouped with axes of the new shape whose sizes multiply to the same number;
    a group can be re-split only if its old axes are contiguous with each other.
    """
    if any(d < 0 for d in new_shape) or math.prod(shape) != math.prod(new_shape):
        raise ValueError(f"cannot reshape {tuple(shape)} into {tuple(new_shape)}")
    if math.prod(shape) == 0:
        return contiguous_strides(new_shape, itemsize)
    old = [(d, s) for d, s in zip(shape, strides, strict=True) if d != 1]  # size-1 axes have no meaningful stride
    old_dims, old_strides = [d for d, _ in old], [s for _, s in old]
    new_dims = list(new_shape)
    new_strides = [0] * len(new_dims)
    # One group at a time: old axes [oi, oj) and new axes [ni, nj) that cover the same number of elements.
    oi, oj, ni, nj = 0, 1, 0, 1
    while ni < len(new_dims) and oi < len(old_dims):
        new_size, old_size = new_dims[ni], old_dims[oi]
        while new_size != old_size:  # grow the smaller side until both groups cover the same elements
            if new_size < old_size:
                new_size *= new_dims[nj]
                nj += 1
            else:
                old_size *= old_dims[oj]
                oj += 1
        for k in range(oi, oj - 1):  # the old axes of the group must form one contiguous block
            if old_strides[k] != old_dims[k + 1] * old_strides[k + 1]:
                return None
        new_strides[nj - 1] = old_strides[oj - 1]
        for k in range(nj - 1, ni, -1):
            new_strides[k - 1] = new_strides[k] * new_dims[k]
        ni, nj, oi, oj = nj, nj + 1, oj, oj + 1
    last = new_strides[ni - 1] if ni > 0 else itemsize
    for k in range(ni, len(new_dims)):  # trailing size-1 axes
        new_strides[k] = last
    return tuple(new_strides)


def broadcast_view(x: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Read-only view of x broadcast to shape: stride 0 on every stretched or added axis."""
    shape = tuple(shape)
    if len(shape) < x.ndim:
        raise ValueError(f"cannot broadcast {x.shape} to fewer dimensions {shape}")
    lead = len(shape) - x.ndim
    strides = [0] * lead
    for dim, stride, target in zip(x.shape, x.strides, shape[lead:], strict=True):
        if dim == target:
            strides.append(stride)
        elif dim == 1:
            strides.append(0)
        else:
            raise ValueError(f"cannot broadcast {x.shape} to {shape}")
    return as_strided(x, shape=shape, strides=tuple(strides), writeable=False)


def sliding_windows(x: np.ndarray, window: int, step: int = 1) -> np.ndarray:
    """Read-only (n_windows, window) view of a 1-D array: row i is x[i * step : i * step + window]."""
    if x.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {x.shape}")
    if window < 1 or step < 1:
        raise ValueError("window and step must be positive")
    if window > x.shape[0]:
        raise ValueError(f"window {window} is longer than the array ({x.shape[0]})")
    n_windows = (x.shape[0] - window) // step + 1
    (stride,) = x.strides
    return as_strided(x, shape=(n_windows, window), strides=(step * stride, stride), writeable=False)
