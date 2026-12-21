"""A tiny reverse-mode automatic differentiation engine over scalars."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

Number = int | float


class Value:
    """A scalar that remembers how it was computed, so that backward() can find d(output)/d(self)."""

    def __init__(self, data: Number, parents: tuple[Value, ...] = ()) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._backward: Callable[[], None] = lambda: None  # adds this node's grad into its parents' grads

    def __repr__(self) -> str:
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"

    @staticmethod
    def _wrap(other: Value | Number) -> Value:
        return other if isinstance(other, Value) else Value(other)

    def __add__(self, other: Value | Number) -> Value:
        other = Value._wrap(other)
        out = Value(self.data + other.data, (self, other))

        def backward() -> None:
            self.grad += out.grad  # d(a + b)/da = 1
            other.grad += out.grad

        out._backward = backward
        return out

    def __mul__(self, other: Value | Number) -> Value:
        raise NotImplementedError  # TODO: forward value, plus a backward closure like __add__'s

    def __pow__(self, exponent: Number) -> Value:
        raise NotImplementedError  # TODO: forward value, plus a backward closure like __add__'s

    def exp(self) -> Value:
        raise NotImplementedError  # TODO: forward value, plus a backward closure like __add__'s

    def log(self) -> Value:
        raise NotImplementedError  # TODO: forward value, plus a backward closure like __add__'s

    def tanh(self) -> Value:
        raise NotImplementedError  # TODO: forward value, plus a backward closure like __add__'s

    def relu(self) -> Value:
        raise NotImplementedError  # TODO: forward value, plus a backward closure like __add__'s

    # Everything else is built from the operations above, so it needs no backward of its own.
    def __neg__(self) -> Value:
        return self * -1

    def __sub__(self, other: Value | Number) -> Value:
        return self + (-Value._wrap(other))

    def __truediv__(self, other: Value | Number) -> Value:
        return self * Value._wrap(other) ** -1

    def __radd__(self, other: Number) -> Value:
        return self + other

    def __rmul__(self, other: Number) -> Value:
        return self * other

    def __rsub__(self, other: Number) -> Value:
        return Value(other) - self

    def __rtruediv__(self, other: Number) -> Value:
        return Value(other) / self

    def backward(self) -> None:
        """Set self.grad = 1 and propagate to every Value this one depends on, each node exactly once."""
        raise NotImplementedError  # TODO: order the graph, then call every node's _backward once


def numerical_grad(f: Callable[..., float], xs: Sequence[float], h: float = 1e-5) -> list[float]:
    """Central-difference estimate of the partial derivatives of f at xs, one per argument."""
    raise NotImplementedError
