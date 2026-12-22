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
        raise NotImplementedError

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
        raise NotImplementedError

    def backward(self, grad: object = None, retain_graph: bool = False) -> None:
        """Accumulate d(self)/d(leaf) into .grad of every leaf that requires grad.

        grad defaults to 1 for a one-element tensor (RuntimeError otherwise); a given grad must have self's shape
        (ValueError). RuntimeError if self does not require grad. Each node runs once, in reverse topological order.
        Non-leaf tensors keep their grad only after retain_grad(). Unless retain_graph, every visited node releases
        its saved values afterwards.
        """
        raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


def mul(a: object, b: object) -> Tensor:
    """a * b (same shapes). Saves b only if a requires grad, and a only if b requires grad (in that order)."""
    raise NotImplementedError


def exp(a: object) -> Tensor:
    """e^a. Saves its output."""
    raise NotImplementedError


def sigmoid(a: object) -> Tensor:
    """1 / (1 + e^-a), computed without overflow. Saves its output."""
    raise NotImplementedError


def save_output(out: Tensor) -> None:
    """Make out's node (if any) save out itself, at its current version, as its only saved value."""
    if out.grad_fn is not None:
        out.grad_fn.saved = (SavedValue(out),)


def sum_all(a: object) -> Tensor:
    """Sum of all elements, a 0-d tensor. Saves nothing (only the input shape)."""
    raise NotImplementedError


@contextmanager
def no_grad() -> Iterator[None]:
    """Disable graph recording inside the block; restore the previous mode on exit, even on an exception."""
    raise NotImplementedError


def saved_nbytes(output: Tensor) -> int:
    """Bytes held by saved values of every not-yet-released node reachable from output, each buffer counted once."""
    raise NotImplementedError
