"""A define-by-run autograd tape over NumPy arrays: saved values, graph lifetime, version counters and no_grad."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np

Grads = tuple[np.ndarray | None, ...]
BackwardFn = Callable[[np.ndarray, tuple[np.ndarray, ...]], Grads]

_grad_mode = {"enabled": True}  # global grad mode, switched by no_grad()


def is_grad_enabled() -> bool:
    """True unless we are inside a no_grad() block."""
    return _grad_mode["enabled"]


class VersionCounter:
    """Counts in-place modifications of one buffer; shared by a tensor and its detached views."""

    def __init__(self) -> None:
        self.value = 0


class SavedValue:
    """A tensor saved for backward, together with the version of its buffer at the time it was saved."""

    def __init__(self, tensor: Tensor) -> None:
        self.tensor = tensor
        self.version = tensor.version

    def unpack(self) -> np.ndarray:
        """The saved array; RuntimeError if the buffer was modified in place after it was saved."""
        raise_if_modified(self.tensor, self.version)
        return self.tensor.data


def raise_if_modified(tensor: Tensor, saved_version: int) -> None:
    """RuntimeError ('modified by an inplace operation') if tensor's version is no longer saved_version."""
    if tensor.version != saved_version:
        raise RuntimeError(
            "one of the variables needed for gradient computation has been modified by an inplace operation: "
            f"it is at version {tensor.version}; expected version {saved_version} instead"
        )


class Node:
    """One recorded operation: its inputs, the values its backward needs, and the backward function itself."""

    def __init__(self, name: str, inputs: tuple[Tensor, ...], saved: tuple[Tensor, ...], backward: BackwardFn) -> None:
        self.name = name
        self.inputs = inputs
        self.saved: tuple[SavedValue, ...] | None = tuple(SavedValue(t) for t in saved)
        self._backward = backward

    def apply(self, grad: np.ndarray) -> Grads:
        """Gradients for self.inputs (None where an input does not require grad)."""
        if self.saved is None:
            raise RuntimeError(
                "Trying to backward through the graph a second time (or directly access saved tensors after they "
                "have already been freed). Specify retain_graph=True if you need to backward a second time."
            )
        return self._backward(grad, tuple(s.unpack() for s in self.saved))

    def release(self) -> None:
        """Drop the saved values so their memory can be reclaimed."""
        self.saved = None


class Tensor:
    """A float64 array that may require grad. Results of operations point to the Node that produced them."""

    def __init__(self, data: object, requires_grad: bool = False) -> None:
        self.data = np.array(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self.grad_fn: Node | None = None
        self._version = VersionCounter()
        self._retains_grad = False

    def __repr__(self) -> str:
        return f"Tensor({self.data!r}, requires_grad={self.requires_grad})"

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def is_leaf(self) -> bool:
        return self.grad_fn is None

    @property
    def version(self) -> int:
        return self._version.value

    def __add__(self, other: object) -> Tensor:
        return add(self, other)

    def __mul__(self, other: object) -> Tensor:
        return mul(self, other)

    def retain_grad(self) -> None:
        """Keep .grad of this non-leaf tensor after backward. RuntimeError if it does not require grad."""
        if not self.requires_grad:
            raise RuntimeError("can't retain_grad on a tensor that does not require grad")
        self._retains_grad = True

    def detach(self) -> Tensor:
        """A tensor sharing this buffer and its version counter, outside the graph (requires_grad False)."""
        out = Tensor.__new__(Tensor)
        out.data = self.data
        out.requires_grad = False
        out.grad = None
        out.grad_fn = None
        out._version = self._version
        out._retains_grad = False
        return out

    def add_(self, other: object) -> Tensor:
        """In place: self.data += other. See _inplace for the rules."""
        return self._inplace(other, np.add)

    def mul_(self, other: object) -> Tensor:
        """In place: self.data *= other. See _inplace for the rules."""
        return self._inplace(other, np.multiply)

    def _inplace(self, other: object, ufunc: np.ufunc) -> Tensor:
        """Modify the buffer in place and bump the version counter. Not recorded in the graph.

        RuntimeError if grad mode is enabled and self requires grad; ValueError if other's shape differs and other is
        not a scalar.
        """
        if is_grad_enabled() and self.requires_grad:
            raise RuntimeError("in-place operation on a tensor that requires grad (use no_grad or detach)")
        value = other.data if isinstance(other, Tensor) else np.asarray(other, dtype=np.float64)
        if value.shape not in ((), self.data.shape):
            raise ValueError(f"shape {value.shape} does not match {self.data.shape}")
        ufunc(self.data, value, out=self.data)
        self._version.value += 1
        return self

    def backward(self, grad: object = None, retain_graph: bool = False) -> None:
        """Accumulate d(self)/d(leaf) into .grad of every leaf that requires grad.

        grad defaults to 1 for a one-element tensor (RuntimeError otherwise); a given grad must have self's shape
        (ValueError). RuntimeError if self does not require grad. Each node runs once, in reverse topological order.
        Non-leaf tensors keep their grad only after retain_grad(). Unless retain_graph, every visited node releases
        its saved values afterwards.
        """
        if not self.requires_grad:
            raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
        seed = initial_grad(self, grad)
        order = topological_order(self)
        grads: dict[int, np.ndarray] = {id(self): seed}
        for tensor in reversed(order):
            g = grads.pop(id(tensor), None)
            if g is None:
                continue
            if tensor.grad_fn is None or tensor._retains_grad:
                tensor.grad = g.copy() if tensor.grad is None else tensor.grad + g
            if tensor.grad_fn is None:
                continue
            for inp, gi in zip(tensor.grad_fn.inputs, tensor.grad_fn.apply(g), strict=True):
                if gi is not None and inp.requires_grad:
                    grads[id(inp)] = gi if id(inp) not in grads else grads[id(inp)] + gi
        if not retain_graph:
            for tensor in order:
                if tensor.grad_fn is not None:
                    tensor.grad_fn.release()


def initial_grad(output: Tensor, grad: object) -> np.ndarray:
    """The seed gradient: ones for a one-element output if grad is None, else a float64 copy of grad.

    RuntimeError if grad is None and output has more than one element; ValueError if grad's shape differs.
    """
    if grad is None:
        if output.data.size != 1:
            raise RuntimeError("grad can be implicitly created only for one-element outputs")
        return np.ones_like(output.data)
    seed = grad.data.copy() if isinstance(grad, Tensor) else np.array(grad, dtype=np.float64)
    if seed.shape != output.data.shape:
        raise ValueError(f"grad has shape {seed.shape}, expected {output.data.shape}")
    return seed


def topological_order(output: Tensor) -> list[Tensor]:
    """Tensors that require grad and that output depends on, every input before its users (no recursion)."""
    order: list[Tensor] = []
    visited: set[int] = set()
    stack: list[tuple[Tensor, bool]] = [(output, False)]
    while stack:
        tensor, children_done = stack.pop()
        if children_done:
            order.append(tensor)
            continue
        if id(tensor) in visited:
            continue
        visited.add(id(tensor))
        stack.append((tensor, True))
        if tensor.grad_fn is not None:
            stack.extend((inp, False) for inp in tensor.grad_fn.inputs if inp.requires_grad and id(inp) not in visited)
    return order


def as_tensor(value: object) -> Tensor:
    """value itself if it is a Tensor, else a new constant Tensor (requires_grad False) holding a float64 copy."""
    return value if isinstance(value, Tensor) else Tensor(value)


def same_shape(a: Tensor, b: Tensor) -> None:
    """ValueError unless a and b have exactly the same shape."""
    if a.shape != b.shape:
        raise ValueError(f"shapes {a.shape} and {b.shape} differ (this engine does not broadcast)")


def make_result(
    name: str, data: np.ndarray, inputs: tuple[Tensor, ...], saved: tuple[Tensor, ...], backward: BackwardFn
) -> Tensor:
    """Wrap data; record a Node (and save `saved`) only if grad mode is on and some input requires grad."""
    out = Tensor.__new__(Tensor)
    out.data = data
    out.grad = None
    out.grad_fn = None
    out._version = VersionCounter()
    out._retains_grad = False
    out.requires_grad = is_grad_enabled() and any(t.requires_grad for t in inputs)
    if out.requires_grad:
        out.grad_fn = Node(name, inputs, saved, backward)
    return out


def add(a: object, b: object) -> Tensor:
    """a + b (same shapes). Saves nothing."""
    a, b = as_tensor(a), as_tensor(b)
    same_shape(a, b)

    def backward(grad: np.ndarray, saved: tuple[np.ndarray, ...]) -> Grads:
        return grad, grad

    return make_result("AddBackward", a.data + b.data, (a, b), (), backward)


def mul(a: object, b: object) -> Tensor:
    """a * b (same shapes). Saves b only if a requires grad, and a only if b requires grad (in that order)."""
    a, b = as_tensor(a), as_tensor(b)
    same_shape(a, b)
    need_a, need_b = a.requires_grad, b.requires_grad
    saved = ((b,) if need_a else ()) + ((a,) if need_b else ())

    def backward(grad: np.ndarray, values: tuple[np.ndarray, ...]) -> Grads:
        it = iter(values)
        grad_a = grad * next(it) if need_a else None
        grad_b = grad * next(it) if need_b else None
        return grad_a, grad_b

    return make_result("MulBackward", a.data * b.data, (a, b), saved, backward)


def exp(a: object) -> Tensor:
    """e^a. Saves its output."""
    a = as_tensor(a)
    out = make_result("ExpBackward", np.exp(a.data), (a,), (), lambda grad, values: (grad * values[0],))
    save_output(out)
    return out


def sigmoid(a: object) -> Tensor:
    """1 / (1 + e^-a), computed without overflow. Saves its output."""
    a = as_tensor(a)
    x = a.data
    z = np.exp(-np.abs(x))
    data = np.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))
    out = make_result("SigmoidBackward", data, (a,), (), lambda grad, values: (grad * values[0] * (1.0 - values[0]),))
    save_output(out)
    return out


def save_output(out: Tensor) -> None:
    """Make out's node (if any) save out itself, at its current version, as its only saved value."""
    if out.grad_fn is not None:
        out.grad_fn.saved = (SavedValue(out),)


def sum_all(a: object) -> Tensor:
    """Sum of all elements, a 0-d tensor. Saves nothing (only the input shape)."""
    a = as_tensor(a)
    shape = a.shape

    def backward(grad: np.ndarray, saved: tuple[np.ndarray, ...]) -> Grads:
        return (np.broadcast_to(grad, shape).copy(),)

    return make_result("SumBackward", np.array(a.data.sum()), (a,), (), backward)


@contextmanager
def no_grad() -> Iterator[None]:
    """Disable graph recording inside the block; restore the previous mode on exit, even on an exception."""
    previous = _grad_mode["enabled"]
    _grad_mode["enabled"] = False
    try:
        yield
    finally:
        _grad_mode["enabled"] = previous


def saved_nbytes(output: Tensor) -> int:
    """Bytes held by saved values of every not-yet-released node reachable from output, each buffer counted once."""
    buffers: dict[int, int] = {}
    seen: set[int] = set()
    stack = [output]
    while stack:
        tensor = stack.pop()
        node = tensor.grad_fn
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        for value in node.saved or ():
            buffers[id(value.tensor.data)] = value.tensor.data.nbytes
        stack.extend(node.inputs)
    return sum(buffers.values())
