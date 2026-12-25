"""Read-only helper for the exercise: operators, the shapes and values of a small program, and a kernel runner."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

Shape = tuple[int, ...]


def _silu(x: np.ndarray) -> np.ndarray:
    return np.asarray(x / (1.0 + np.exp(-x)))


# One output element depends only on the input elements at the same index.
POINTWISE: dict[str, Callable[..., np.ndarray]] = {
    "add": np.add,
    "mul": np.multiply,
    "sub": np.subtract,
    "tanh": np.tanh,
    "silu": _silu,
}
# One output element depends on many input elements.
OTHER: dict[str, Callable[..., np.ndarray]] = {
    "matmul": np.matmul,
    "softmax": lambda x: np.exp(x) / np.exp(x).sum(axis=-1, keepdims=True),
}


@dataclass(frozen=True)
class Op:
    """output = function(*inputs). Tensors are named; every name is written once."""

    output: str
    function: str
    inputs: tuple[str, ...]

    @property
    def is_pointwise(self) -> bool:
        return self.function in POINTWISE


@dataclass(frozen=True)
class Kernel:
    """Operators that run in one launch. Only `reads` and `writes` go through GPU memory; everything else that the
    operators pass to each other stays in registers."""

    ops: tuple[Op, ...]
    reads: tuple[str, ...]
    writes: tuple[str, ...]


def apply(op: Op, values: Mapping[str, np.ndarray]) -> np.ndarray:
    function = POINTWISE[op.function] if op.is_pointwise else OTHER[op.function]
    return np.asarray(function(*(values[name] for name in op.inputs)))


def infer_shapes(program: Sequence[Op], inputs: Mapping[str, np.ndarray]) -> dict[str, Shape]:
    """The shape of every tensor, found by running the program once."""
    values = dict(inputs)
    for op in program:
        values[op.output] = apply(op, values)
    return {name: value.shape for name, value in values.items()}


def run_kernels(kernels: Sequence[Kernel], inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Run the kernels in order and return what is in memory at the end. A kernel sees only its reads and what its own
    operators made; only its writes are kept."""
    memory = dict(inputs)
    for kernel in kernels:
        registers = {name: memory[name] for name in kernel.reads}
        for op in kernel.ops:
            registers[op.output] = apply(op, registers)
        memory.update({name: registers[name] for name in kernel.writes})
    return memory
