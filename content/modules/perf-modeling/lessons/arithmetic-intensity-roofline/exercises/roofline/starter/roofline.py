"""Roofline model: a lower bound for the time of one operation, of a step, and where a measured step loses time."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

Limit = Literal["compute", "memory"]


@dataclass(frozen=True)
class GpuSpec:
    """Peak rates for one data type: FLOP/s and byte/s of device memory."""

    name: str
    peak_flops: float
    bandwidth: float


@dataclass(frozen=True)
class Op:
    """One operation: how much it computes and how many bytes it reads from and writes to device memory."""

    name: str
    flops: float
    bytes_moved: float


@dataclass(frozen=True)
class OpTime:
    """Lower bound for the time of one operation, and the limit that sets it."""

    name: str
    seconds: float
    limit: Limit


@dataclass(frozen=True)
class StepBudget:
    """A measured step split into four parts that add up to its duration."""

    compute_s: float
    memory_s: float
    below_roof_s: float
    idle_s: float

    @property
    def total_s(self) -> float:
        return self.compute_s + self.memory_s + self.below_roof_s + self.idle_s


def _require_positive(**values: float) -> None:
    for name, value in values.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be positive and finite, got {value}")


def matmul_op(name: str, m: int, k: int, n: int, bytes_per_element: float) -> Op:
    """The product (m, k) x (k, n): 2mkn FLOP; both inputs are read once and the result is written once.

    Raises ValueError when a size or bytes_per_element is not positive.
    """
    raise NotImplementedError


def elementwise_op(name: str, elements: int, inputs: int, flops_per_element: float, bytes_per_element: float) -> Op:
    """An operation that reads `inputs` tensors of `elements` elements and writes one tensor of the same size.

    flops_per_element may be 0 (a copy). Raises ValueError when it is negative, or when elements, inputs or
    bytes_per_element is not positive.
    """
    raise NotImplementedError


def intensity(op: Op) -> float:
    """Arithmetic intensity in FLOP/byte. Raises ValueError when the operation moves no bytes."""
    raise NotImplementedError


def machine_balance(gpu: GpuSpec) -> float:
    """The intensity R, in FLOP/byte, at which both limits take the same time."""
    raise NotImplementedError


def attainable_flops(gpu: GpuSpec, intensity: float) -> float:
    """The roof: the highest FLOP/s an operation of this intensity can reach. Raises ValueError below 0."""
    raise NotImplementedError


def op_bound(gpu: GpuSpec, op: Op) -> OpTime:
    """The longer of the compute time and the transfer time. When they are equal the limit is "compute"."""
    raise NotImplementedError


def step_bound(gpu: GpuSpec, ops: Sequence[Op]) -> float:
    """Lower bound, in seconds, for operations that run one after another: the sum of their own bounds."""
    raise NotImplementedError


def pooled_bound(gpu: GpuSpec, ops: Sequence[Op]) -> float:
    """The weaker bound that first adds up all FLOP and all bytes, as if the operations could overlap."""
    raise NotImplementedError


def mfu(model_flops: float, seconds: float, gpu: GpuSpec, n_gpus: int) -> float:
    """FLOP the model needs, over the FLOP n_gpus could do at peak in `seconds`.

    Raises ValueError when seconds or n_gpus is not positive, or when model_flops is negative.
    """
    raise NotImplementedError


def step_budget(gpu: GpuSpec, ops: Sequence[Op], measured_s: Mapping[str, float], step_s: float) -> StepBudget:
    """Split a measured step of duration step_s; measured_s gives the measured time of each operation by name.

    - compute_s: FLOP of all operations at the peak rate;
    - memory_s: what the bounds of the operations add to that;
    - below_roof_s: measured time of the operations beyond their bounds;
    - idle_s: the part of the step in which no operation ran.
    Raises ValueError when two operations share a name, when the names of ops and measured_s differ, or when the
    operations together took longer than step_s.
    """
    raise NotImplementedError


def main() -> None:
    gpus = [GpuSpec("H100 SXM (BF16)", 989.5e12, 3.35e12), GpuSpec("RTX 5060 Ti (BF16)", 47.4e12, 448e9)]
    ops = [
        matmul_op("matmul 4096", 4096, 4096, 4096, 2),
        matmul_op("matvec 4096", 1, 4096, 4096, 2),
        elementwise_op("add", 4096 * 4096, 2, 1, 2),
        elementwise_op("RMSNorm", 4096 * 4096, 1, 4, 2),
    ]
    for gpu in gpus:
        print(f"{gpu.name}: R = {machine_balance(gpu):.0f} FLOP/byte")
        for op in ops:
            bound = op_bound(gpu, op)
            share = attainable_flops(gpu, intensity(op)) / gpu.peak_flops
            print(
                f"  {op.name:12s} I = {intensity(op):8.2f}  {bound.seconds * 1e6:9.2f} us  {bound.limit:8s}{share:8.2%}"
            )


if __name__ == "__main__":
    main()
