"""Forward and reverse mode on a tanh network, Hessian-vector products, and gradient checkpointing."""

from __future__ import annotations

import itertools
import math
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
    mats, h = as_vector_input(ws, x)
    t = as_like(v, h.shape, "v")
    for w in mats:
        h = layer(w, h)
        t = (1.0 - h**2) * (w @ t)
    return h, t


def vjp(ws: object, x: object, u: object) -> tuple[np.ndarray, np.ndarray]:
    """(f(x), Jᵀ u): a forward pass storing every h_k, then one backward pass. x is a vector, u has f(x)'s shape."""
    mats, x = as_vector_input(ws, x)
    hs = [x]
    for w in mats:
        hs.append(layer(w, hs[-1]))
    g = as_like(u, hs[-1].shape, "u")
    for w, h_out in zip(reversed(mats), reversed(hs[1:])):
        g = w.T @ ((1.0 - h_out**2) * g)
    return hs[-1], g


def jacobian(ws: object, x: object, mode: str = "auto") -> JacobianResult:
    """The full (m, n) Jacobian of f at the vector x.

    "forward": column j is jvp with the j-th basis vector (n passes); "reverse": row i is vjp with the i-th basis
    vector (m passes); "auto": reverse if m <= n, else forward. ValueError for any other mode.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    mats, x = as_vector_input(ws, x)
    n, m = x.size, mats[-1].shape[0]
    if mode == "auto":
        mode = "reverse" if m <= n else "forward"
    if mode == "forward":
        columns = [jvp(mats, x, e)[1] for e in np.eye(n)]
        return JacobianResult(np.stack(columns, axis=1), n)
    rows = [vjp(mats, x, e)[1] for e in np.eye(m)]
    return JacobianResult(np.stack(rows, axis=0), m)


def hvp(ws: object, x: object, v: object) -> np.ndarray:
    """H v for the scalar L(x) = ½ ||f(x)||², H the Hessian of L in x, by forward-over-reverse.

    Run the forward pass carrying tangents ḣ (a JVP), then the backward pass of L carrying the tangent of every
    gradient (the JVP of the backward pass). Exact up to rounding, no finite differences, H never built.
    """
    mats, h = as_vector_input(ws, x)
    hs, dots = [h], [as_like(v, h.shape, "v")]
    for w in mats:
        hs.append(layer(w, hs[-1]))
        dots.append((1.0 - hs[-1] ** 2) * (w @ dots[-1]))
    g, g_dot = hs[-1].copy(), dots[-1].copy()  # dL/dh_n = h_n
    for i in range(len(mats) - 1, -1, -1):
        w, h_out, h_out_dot = mats[i], hs[i + 1], dots[i + 1]
        slope = 1.0 - h_out**2
        ga = slope * g
        ga_dot = slope * g_dot - 2.0 * h_out * h_out_dot * g
        g, g_dot = w.T @ ga, w.T @ ga_dot
    return g_dot


def backward_segment(
    mats: tuple[np.ndarray, ...], hs: list[np.ndarray], start: int, g: np.ndarray, grad_ws: list[np.ndarray]
) -> np.ndarray:
    """Optional helper (not graded on its own): backprop through one segment.

    g = dL/dh_{start+len(hs)-1}; goes through layers start .. start+len(hs)-2, fills grad_ws and returns dL/dh_start.
    """
    for k in range(len(hs) - 1, 0, -1):
        ga = (1.0 - hs[k] ** 2) * g
        grad_ws[start + k - 1] = np.atleast_2d(ga).T @ np.atleast_2d(hs[k - 1])
        g = ga @ mats[start + k - 1]
    return g


def checkpointed_grad(ws: object, x: object, segment: int | None = None) -> GradResult:
    """Gradients of L = ½ Σ f(x)² in x and in every weight, keeping only every segment-th activation.

    segment None: plain backprop, keep h_0..h_n (peak n + 1, n layer evaluations). segment s in [1, n]: the forward
    pass keeps only the checkpoints h_k for k in {0, s, 2s, ...} below n. The backward pass then handles the segments
    [a, b) with b = min(a + s, n) from last to first: recompute h_{a+1}..h_b from h_a, backprop through them, drop
    them. Checkpoints stay until the end, so peak = ceil(n / s) + s and layer evaluations = 2n.
    ValueError for s outside [1, n], a bool or a non-int (a Python int is required).
    """
    mats, x = as_network(ws, x)
    n = len(mats)
    grad_ws: list[np.ndarray] = [np.empty(0)] * n
    if segment is None:
        hs = [x]
        for w in mats:
            hs.append(layer(w, hs[-1]))
        grad_x = backward_segment(mats, hs, 0, hs[-1], grad_ws)
        return GradResult(grad_x, tuple(grad_ws), n + 1, n)
    if isinstance(segment, bool) or not isinstance(segment, int) or not 1 <= segment <= n:
        raise ValueError(f"segment must be an int in [1, {n}] or None, got {segment!r}")
    checkpoints: dict[int, np.ndarray] = {}
    h = x
    for k, w in enumerate(mats):
        if k % segment == 0:
            checkpoints[k] = h
        h = layer(w, h)
    del h  # the output is recomputed with the last segment, like every other activation
    evals, peak = n, 0
    g: np.ndarray | None = None
    for a in sorted(checkpoints, reverse=True):
        b = min(a + segment, n)
        hs = [checkpoints[a]]
        for k in range(a, b):
            hs.append(layer(mats[k], hs[-1]))
        evals += b - a
        peak = max(peak, len(checkpoints) + b - a)
        g = backward_segment(mats, hs, a, hs[-1] if g is None else g, grad_ws)
    assert g is not None
    return GradResult(g, tuple(grad_ws), peak, evals)


def best_segment(n: int) -> int:
    """The s in [1, n] minimizing ceil(n / s) + s, the smallest such s on ties. ValueError if n < 1."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return min(range(1, n + 1), key=lambda s: (math.ceil(n / s) + s, s))
