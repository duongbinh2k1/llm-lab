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
        if self.data.size != 1:
            raise ValueError("backward() needs a one-element output")
        order = topological_order(self)
        pending: dict[int, np.ndarray] = {id(self): np.ones_like(self.data)}
        for node in reversed(order):
            g = pending.pop(id(node), None)
            if g is None:
                continue
            node.grad = g.copy() if node.grad is None else node.grad + g
            if node._backward is None:
                continue
            for parent, pg in zip(node._parents, node._backward(g), strict=True):
                if pg is None or not parent.requires_grad:
                    continue
                if pg.shape != parent.shape:
                    raise RuntimeError(f"gradient of shape {pg.shape} for a tensor of shape {parent.shape}")
                pending[id(parent)] = pg if id(parent) not in pending else pending[id(parent)] + pg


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
    if np.broadcast_shapes(shape, grad.shape) != grad.shape:
        raise ValueError(f"shape {shape} does not broadcast to {grad.shape}")
    extra = grad.ndim - len(shape)
    if extra:
        grad = grad.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    return grad


def add(a: object, b: object) -> Tensor:
    """a + b with NumPy broadcasting."""
    a, b = as_tensor(a), as_tensor(b)
    return make(a.data + b.data, (a, b), lambda g: (unbroadcast(g, a.shape), unbroadcast(g, b.shape)))


def mul(a: object, b: object) -> Tensor:
    """a * b with NumPy broadcasting."""
    a, b = as_tensor(a), as_tensor(b)
    return make(a.data * b.data, (a, b), lambda g: (unbroadcast(g * b.data, a.shape), unbroadcast(g * a.data, b.shape)))


def matmul(a: object, b: object) -> Tensor:
    """a @ b for a, b with ndim >= 2 (ValueError otherwise); leading batch axes broadcast as in np.matmul."""
    a, b = as_tensor(a), as_tensor(b)
    if a.data.ndim < 2 or b.data.ndim < 2:
        raise ValueError("matmul needs operands with at least 2 dimensions")

    def backward(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        grad_a = g @ np.swapaxes(b.data, -1, -2)
        grad_b = np.swapaxes(a.data, -1, -2) @ g
        return unbroadcast(grad_a, a.shape), unbroadcast(grad_b, b.shape)

    return make(a.data @ b.data, (a, b), backward)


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
    a = as_tensor(a)
    shape = a.shape
    axes = normalize_axes(axis, len(shape))

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        if not keepdims:
            g = np.expand_dims(g, axes)
        return (np.broadcast_to(g, shape).copy(),)

    return make(np.sum(a.data, axis=axes, keepdims=keepdims), (a,), backward)


def reshape(a: object, shape: tuple[int, ...]) -> Tensor:
    """a reshaped like np.reshape; the gradient is reshaped back."""
    a = as_tensor(a)
    return make(a.data.reshape(shape), (a,), lambda g: (g.reshape(a.shape),))


def exp(a: object) -> Tensor:
    """e^a; backward reuses the output."""
    a = as_tensor(a)
    data = np.exp(a.data)
    return make(data, (a,), lambda g: (g * data,))


def log(a: object) -> Tensor:
    """Natural log of a (a > 0)."""
    a = as_tensor(a)
    return make(np.log(a.data), (a,), lambda g: (g / a.data,))


def relu(a: object) -> Tensor:
    """max(a, 0); the derivative at exactly 0 is 0."""
    a = as_tensor(a)
    return make(np.maximum(a.data, 0.0), (a,), lambda g: (g * (a.data > 0),))


def embedding(weight: Tensor, ids: object) -> Tensor:
    """Rows weight[ids] for an integer array ids of any shape: result shape ids.shape + (dim,).

    Backward scatter-adds: every occurrence of a row id adds its gradient to that row (np.add.at), rows not used get 0.
    ValueError if weight is not 2-D, ids is not an integer array, or an id is outside [0, rows).
    """
    ids = np.array(ids)
    if weight.data.ndim != 2:
        raise ValueError("weight must be 2-D")
    check_indices(ids, weight.shape[0])

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        grad = np.zeros_like(weight.data)
        np.add.at(grad, ids.reshape(-1), g.reshape(-1, weight.shape[1]))
        return (grad,)

    return make(weight.data[ids], (weight,), backward)


def check_indices(ids: np.ndarray, size: int) -> None:
    """ValueError unless ids has an integer dtype and every entry lies in [0, size)."""
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("indices must be integers")
    if ids.size and (ids.min() < 0 or ids.max() >= size):
        raise ValueError(f"index out of range [0, {size})")


def gather_last(a: Tensor, index: object) -> Tensor:
    """out[..., j] = a[..., index[..., j]] (np.take_along_axis on the last axis); index has a's shape except the last
    axis. Backward scatter-adds into the gathered positions. ValueError on bad shapes, dtype or range."""
    index = np.array(index)
    if index.ndim != a.data.ndim or index.shape[:-1] != a.shape[:-1]:
        raise ValueError(f"index of shape {index.shape} does not fit {a.shape}")
    check_indices(index, a.shape[-1])

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        grad = np.zeros_like(a.data)
        lead = np.indices(index.shape, sparse=True)[:-1]
        np.add.at(grad, (*lead, index), g)
        return (grad,)

    return make(np.take_along_axis(a.data, index, axis=-1), (a,), backward)


def log_softmax(a: object) -> Tensor:
    """Log-softmax over the last axis, computed as (a - max) - log(sum(exp(a - max))).

    Fused backward from the saved output only: grad_in = g - exp(out) * sum(g, last axis).
    """
    a = as_tensor(a)
    shifted = a.data - a.data.max(axis=-1, keepdims=True)
    out = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        return (g - np.exp(out) * g.sum(axis=-1, keepdims=True),)

    return make(out, (a,), backward)


def cross_entropy(logits: Tensor, targets: object) -> Tensor:
    """Mean over rows of -log_softmax(logits)[row, target] for logits (N, C) and integer targets (N,).

    Built from log_softmax and gather_last. ValueError on bad shapes or targets outside [0, C).
    """
    targets = np.array(targets)
    if logits.data.ndim != 2 or targets.shape != (logits.shape[0],):
        raise ValueError(f"need logits (N, C) and targets (N,), got {logits.shape} and {targets.shape}")
    picked = gather_last(log_softmax(logits), targets[:, None])
    return mul(picked.sum(), -1.0 / targets.shape[0])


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
        tensors = tuple(as_tensor(x) for x in inputs)
        ctx = Context()
        data = np.asarray(cls.forward(ctx, *(t.data for t in tensors)), dtype=np.float64)

        def backward(g: np.ndarray) -> tuple[np.ndarray | None, ...]:
            grads = tuple(cls.backward(ctx, g))
            if len(grads) != len(tensors):
                raise RuntimeError(f"{cls.__name__}.backward returned {len(grads)} gradients for {len(tensors)} inputs")
            return grads

        return make(data, tensors, backward)


class SiLU(Function):
    """silu(x) = x * sigmoid(x); saves x and sigmoid(x); d/dx = s * (1 + x * (1 - s))."""

    name = "SiLU"

    @staticmethod
    def forward(ctx: Context, *arrays: np.ndarray) -> np.ndarray:
        (x,) = arrays
        s = np.exp(-np.logaddexp(0.0, -x))  # sigmoid without overflow
        ctx.save_for_backward(x, s)
        return x * s

    @staticmethod
    def backward(ctx: Context, grad: np.ndarray) -> tuple[np.ndarray | None, ...]:
        x, s = ctx.saved
        return (grad * s * (1.0 + x * (1.0 - s)),)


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
    if set(params) != set(PARAM_NAMES):
        raise ValueError(f"params must have exactly the keys {PARAM_NAMES}")
    if lr <= 0 or steps < 1:
        raise ValueError("need lr > 0 and steps >= 1")
    tensors = {k: Tensor(v, requires_grad=True) for k, v in params.items()}
    ids, targets = np.array(ids), np.array(targets)
    losses: list[float] = []
    for _ in range(steps):
        for t in tensors.values():
            t.zero_grad()
        loss = model_loss(tensors, ids, targets)
        loss.backward()
        losses.append(float(loss.data))
        for t in tensors.values():
            assert t.grad is not None
            t.data = t.data - lr * t.grad
    return losses
