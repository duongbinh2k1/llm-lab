"""Forward and reverse mode on a tanh network, Hessian-vector products, and gradient checkpointing."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

MODES = ("forward", "reverse", "auto")


@dataclass(frozen=True)
class JacobianResult:
    matrix: np.ndarray  # shape (m, n): d output_i / d x_j
    passes: int  # number of JVPs (forward) or VJPs (reverse) used


@dataclass(frozen=True)
class GradResult:
    grad_x: np.ndarray  # same shape as x
    grad_ws: tuple[np.ndarray, ...]  # same shapes as ws
    peak_stored: int  # most activations h_k held at the same time
    layer_evals: int  # number of layer applications tanh(h @ W.T), forward and recomputation together


def as_network(ws: object, x: object) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Float64 copies of the weights and the input; ValueError unless the shapes chain.

    ws is a non-empty sequence of 2-D matrices, ws[i] of shape (width_{i+1}, width_i); x has shape (width_0,) or
    (batch, width_0).
    """
    mats = tuple(np.array(w, dtype=np.float64) for w in ws)  # type: ignore[union-attr]
    x = np.array(x, dtype=np.float64)
    if not mats or any(w.ndim != 2 for w in mats):
        raise ValueError("ws must be a non-empty sequence of 2-D matrices")
    if x.ndim not in (1, 2) or x.shape[-1] != mats[0].shape[1]:
        raise ValueError(f"x of shape {x.shape} does not match the first layer {mats[0].shape}")
    for prev, nxt in itertools.pairwise(mats):
        if nxt.shape[1] != prev.shape[0]:
            raise ValueError(f"layer shapes {prev.shape} and {nxt.shape} do not chain")
    return mats, x


def as_vector_input(ws: object, x: object) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Like as_network, but x must be a single vector of shape (width_0,) (ValueError otherwise)."""
    mats, x = as_network(ws, x)
    if x.ndim != 1:
        raise ValueError("x must be a single vector here")
    return mats, x


def layer(w: np.ndarray, h: np.ndarray) -> np.ndarray:
    """One layer: tanh(h @ w.T)."""
    return np.tanh(h @ w.T)


def forward(ws: object, x: object) -> np.ndarray:
    """f(x) = h_n with h_0 = x and h_{i+1} = tanh(h_i @ ws[i].T)."""
    mats, h = as_network(ws, x)
    for w in mats:
        h = layer(w, h)
    return h


def as_like(v: object, shape: tuple[int, ...], name: str) -> np.ndarray:
    """A float64 copy of v; ValueError naming `name` unless it has exactly the given shape."""
    v = np.array(v, dtype=np.float64)
    if v.shape != shape:
        raise ValueError(f"{name} has shape {v.shape}, expected {shape}")
    return v


def jvp(ws: object, x: object, v: object) -> tuple[np.ndarray, np.ndarray]:
    """(f(x), J v) in one forward pass carrying a tangent, without building J. x and v are vectors."""
    raise NotImplementedError


def vjp(ws: object, x: object, u: object) -> tuple[np.ndarray, np.ndarray]:
    """(f(x), Jᵀ u): a forward pass storing every h_k, then one backward pass. x is a vector, u has f(x)'s shape."""
    raise NotImplementedError


def jacobian(ws: object, x: object, mode: str = "auto") -> JacobianResult:
    """The full (m, n) Jacobian of f at the vector x.

    "forward": column j is jvp with the j-th basis vector (n passes); "reverse": row i is vjp with the i-th basis
    vector (m passes); "auto": reverse if m <= n, else forward. ValueError for any other mode.
    """
    raise NotImplementedError


def hvp(ws: object, x: object, v: object) -> np.ndarray:
    """H v for the scalar L(x) = ½ ||f(x)||², H the Hessian of L in x, by forward-over-reverse.

    Run the forward pass carrying tangents ḣ (a JVP), then the backward pass of L carrying the tangent of every
    gradient (the JVP of the backward pass). Exact up to rounding, no finite differences, H never built.
    """
    raise NotImplementedError


def backward_segment(
    mats: tuple[np.ndarray, ...], hs: list[np.ndarray], start: int, g: np.ndarray, grad_ws: list[np.ndarray]
) -> np.ndarray:
    """Optional helper (not graded on its own): backprop through one segment.

    g = dL/dh_{start+len(hs)-1}; goes through layers start .. start+len(hs)-2, fills grad_ws and returns dL/dh_start.
    """
    raise NotImplementedError


def checkpointed_grad(ws: object, x: object, segment: int | None = None) -> GradResult:
    """Gradients of L = ½ Σ f(x)² in x and in every weight, keeping only every segment-th activation.

    segment None: plain backprop, keep h_0..h_n (peak n + 1, n layer evaluations). segment s in [1, n]: the forward
    pass keeps only the checkpoints h_k for k in {0, s, 2s, ...} below n. The backward pass then handles the segments
    [a, b) with b = min(a + s, n) from last to first: recompute h_{a+1}..h_b from h_a, backprop through them, drop
    them. Checkpoints stay until the end, so peak = ceil(n / s) + s and layer evaluations = 2n.
    ValueError for s outside [1, n], a bool or a non-int (a Python int is required).
    """
    raise NotImplementedError


def best_segment(n: int) -> int:
    """The s in [1, n] minimizing ceil(n / s) + s, the smallest such s on ties. ValueError if n < 1."""
    raise NotImplementedError
