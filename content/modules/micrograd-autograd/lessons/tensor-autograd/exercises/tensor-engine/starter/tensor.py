"""A small tensor autograd engine on NumPy: broadcasting, matmul, reductions, gather/scatter-add, fused log-softmax."""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

import numpy as np

BackwardFn = Callable[[np.ndarray], tuple[np.ndarray | None, ...]]


class Tensor:
    """A float64 array plus the node that produced it. .grad has the shape of .data."""

    def __init__(self, data: object, requires_grad: bool = False) -> None:
        self.data = np.array(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._parents: tuple[Tensor, ...] = ()
        self._backward: BackwardFn | None = None

    def __repr__(self) -> str:
        return f"Tensor(shape={self.data.shape}, requires_grad={self.requires_grad})"

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def __add__(self, other: object) -> Tensor:
        return add(self, other)

    def __radd__(self, other: object) -> Tensor:
        return add(other, self)

    def __mul__(self, other: object) -> Tensor:
        return mul(self, other)

    def __rmul__(self, other: object) -> Tensor:
        return mul(other, self)

    def __neg__(self) -> Tensor:
        return mul(self, -1.0)

    def __sub__(self, other: object) -> Tensor:
        return add(self, mul(other, -1.0))

    def __matmul__(self, other: object) -> Tensor:
        return matmul(self, other)

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        return tsum(self, axis, keepdims)

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        axes = normalize_axes(axis, self.data.ndim)
        count = int(np.prod([self.shape[i] for i in axes]))
        return mul(tsum(self, axis, keepdims), 1.0 / count)

    def zero_grad(self) -> None:
        self.grad = None

    def backward(self) -> None:
        """Seed d(self)/d(self) = 1 (self must have one element, else ValueError) and backprop in reverse
        topological order without recursion. Each node runs once; gradients accumulate into .grad of every tensor
        that requires grad, leaves and intermediates alike (the first one stored as a private copy). RuntimeError
        if a backward returns a gradient whose shape differs from its input's."""
        raise NotImplementedError


def topological_order(output: Tensor) -> list[Tensor]:
    """Tensors output depends on that require grad, each after its parents (iterative DFS)."""
    order: list[Tensor] = []
    visited: set[int] = set()
    stack: list[tuple[Tensor, bool]] = [(output, False)]
    while stack:
        node, done = stack.pop()
        if done:
            order.append(node)
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        stack.append((node, True))
        stack.extend((p, False) for p in node._parents if p.requires_grad and id(p) not in visited)
    return order


def as_tensor(value: object) -> Tensor:
    """value itself if it is a Tensor, else a constant Tensor (requires_grad False) holding a float64 copy."""
    return value if isinstance(value, Tensor) else Tensor(value)


def make(data: np.ndarray, parents: tuple[Tensor, ...], backward: BackwardFn) -> Tensor:
    """A result tensor; it records parents and backward only if some parent requires grad."""
    out = Tensor.__new__(Tensor)
    out.data = data
    out.grad = None
    out.requires_grad = any(p.requires_grad for p in parents)
    out._parents = parents if out.requires_grad else ()
    out._backward = backward if out.requires_grad else None
    return out


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum grad down to shape, undoing NumPy broadcasting: sum away the extra leading axes, then sum (keepdims)
    every axis where shape has size 1 and grad does not. ValueError if shape does not broadcast to grad.shape."""
    raise NotImplementedError


def add(a: object, b: object) -> Tensor:
    """a + b with NumPy broadcasting."""
    raise NotImplementedError


def mul(a: object, b: object) -> Tensor:
    """a * b with NumPy broadcasting."""
    raise NotImplementedError


def matmul(a: object, b: object) -> Tensor:
    """a @ b for a, b with ndim >= 2 (ValueError otherwise); leading batch axes broadcast as in np.matmul."""
    raise NotImplementedError


def normalize_axes(axis: int | tuple[int, ...] | None, ndim: int) -> tuple[int, ...]:
    """Axes as a sorted tuple of non-negative ints (all axes for None); ValueError if out of range or repeated."""
    raw = tuple(range(ndim)) if axis is None else (axis,) if isinstance(axis, int) else tuple(axis)
    if any(not -ndim <= ax < ndim for ax in raw):
        raise ValueError(f"axis {axis} out of range for {ndim} dimensions")
    axes = tuple(sorted(ax % ndim for ax in raw))
    if len(set(axes)) != len(axes):
        raise ValueError(f"repeated axis in {axis}")
    return axes


def tsum(a: object, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
    """Sum over axis (all axes if None), like np.sum."""
    raise NotImplementedError


def reshape(a: object, shape: tuple[int, ...]) -> Tensor:
    """a reshaped like np.reshape; the gradient is reshaped back."""
    raise NotImplementedError


def exp(a: object) -> Tensor:
    """e^a; backward reuses the output."""
    raise NotImplementedError


def log(a: object) -> Tensor:
    """Natural log of a (a > 0)."""
    raise NotImplementedError


def relu(a: object) -> Tensor:
    """max(a, 0); the derivative at exactly 0 is 0."""
    raise NotImplementedError


def embedding(weight: Tensor, ids: object) -> Tensor:
    """Rows weight[ids] for an integer array ids of any shape: result shape ids.shape + (dim,).

    Backward scatter-adds: every occurrence of a row id adds its gradient to that row (np.add.at), rows not used get 0.
    ValueError if weight is not 2-D, ids is not an integer array, or an id is outside [0, rows).
    """
    raise NotImplementedError


def check_indices(ids: np.ndarray, size: int) -> None:
    """ValueError unless ids has an integer dtype and every entry lies in [0, size)."""
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("indices must be integers")
    if ids.size and (ids.min() < 0 or ids.max() >= size):
        raise ValueError(f"index out of range [0, {size})")


def gather_last(a: Tensor, index: object) -> Tensor:
    """out[..., j] = a[..., index[..., j]] (np.take_along_axis on the last axis); index has a's shape except the last
    axis. Backward scatter-adds into the gathered positions. ValueError on bad shapes, dtype or range."""
    raise NotImplementedError


def log_softmax(a: object) -> Tensor:
    """Log-softmax over the last axis, computed as (a - max) - log(sum(exp(a - max))).

    Fused backward from the saved output only: grad_in = g - exp(out) * sum(g, last axis).
    """
    raise NotImplementedError


def cross_entropy(logits: Tensor, targets: object) -> Tensor:
    """Mean over rows of -log_softmax(logits)[row, target] for logits (N, C) and integer targets (N,).

    Built from log_softmax and gather_last. ValueError on bad shapes or targets outside [0, C).
    """
    raise NotImplementedError


class Context:
    """Passed to Function.forward and Function.backward; carries what forward saved."""

    def __init__(self) -> None:
        self.saved: tuple[np.ndarray, ...] = ()

    def save_for_backward(self, *arrays: np.ndarray) -> None:
        self.saved = arrays


class Function:
    """Base class for an operation with a hand-written backward, like torch.autograd.Function.

    Subclasses define forward(ctx, *arrays) -> array and backward(ctx, grad) -> tuple with one array (or None) per
    input. apply(*inputs) runs forward on the inputs' arrays and records a node whose backward calls cls.backward.
    """

    name: ClassVar[str] = "Function"

    @staticmethod
    def forward(ctx: Context, *arrays: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def backward(ctx: Context, grad: np.ndarray) -> tuple[np.ndarray | None, ...]:
        raise NotImplementedError

    @classmethod
    def apply(cls, *inputs: object) -> Tensor:
        """Run cls.forward on the inputs' arrays and record a node whose backward calls cls.backward.

        RuntimeError if backward returns a tuple whose length differs from the number of inputs.
        """
        raise NotImplementedError


class SiLU(Function):
    """silu(x) = x * sigmoid(x); saves x and sigmoid(x); d/dx = s * (1 + x * (1 - s))."""

    name = "SiLU"

    @staticmethod
    def forward(ctx: Context, *arrays: np.ndarray) -> np.ndarray:
        """x * sigmoid(x), sigmoid computed without overflow; save x and sigmoid(x)."""
        raise NotImplementedError

    @staticmethod
    def backward(ctx: Context, grad: np.ndarray) -> tuple[np.ndarray | None, ...]:
        """One gradient for the one input: grad * s * (1 + x * (1 - s))."""
        raise NotImplementedError


def silu(a: object) -> Tensor:
    """SiLU through the custom Function."""
    return SiLU.apply(a)


PARAM_NAMES = ("emb", "w1", "b1", "w2", "b2")


def model_loss(params: dict[str, Tensor], ids: np.ndarray, targets: np.ndarray) -> Tensor:
    """Bag-of-embeddings classifier: mean over the T axis of emb[ids] (B, T, d), then silu(x @ w1 + b1) @ w2 + b2,
    then cross_entropy with targets (B,). Weights are (in, out)."""
    x = embedding(params["emb"], ids).mean(axis=1)
    hidden = silu(x @ params["w1"] + params["b1"])
    return cross_entropy(hidden @ params["w2"] + params["b2"], targets)


def train(params: dict[str, np.ndarray], ids: object, targets: object, lr: float, steps: int) -> list[float]:
    """Plain SGD on model_loss for `steps` full-batch steps from copies of params; returns the loss before each
    update. ValueError if params lacks a key of PARAM_NAMES, lr <= 0 or steps < 1."""
    raise NotImplementedError
