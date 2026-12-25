"""What a step costs besides arithmetic: kernel fusion, launches that overlap with the GPU, and captured graphs that are
replayed for a few fixed batch sizes."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from ops import Kernel, Op, Shape, infer_shapes, run_kernels

KernelFunction = Callable[..., np.ndarray]


# ------------------------------------------------------------------ provided
@dataclass(frozen=True)
class Command:
    """One recorded kernel: the function and the very arrays (the addresses) it reads and writes."""

    function: KernelFunction
    inputs: tuple[np.ndarray, ...]
    out: np.ndarray


def _run(command: Command) -> None:
    command.out[...] = command.function(*command.inputs)


Step = Callable[["Device", np.ndarray], np.ndarray]  # launches kernels on the device and returns the output array


# ------------------------------------------------------------------ to implement
def fuse(program: Sequence[Op], shapes: Mapping[str, Shape], outputs: Sequence[str]) -> list[Kernel]:
    """Group the operators of a program into kernels, in the order in which the kernels run.

    Take the operators in program order. Let k be the last kernel so far that makes one of the operator's inputs. The
    operator joins k when it is pointwise, every operator of k is pointwise, and its output has the shape of the
    outputs of k; otherwise, or when no kernel makes any of its inputs, it starts a new kernel at the end of the list.

    reads: the tensors that the operators of the kernel take from outside it, each once, in order of first use.
    writes: the tensors made in the kernel that another kernel reads or that are in `outputs`, in program order.
    """
    groups: list[list[Op]] = []
    group_of: dict[str, int] = {}
    for op in program:
        makers = [group_of[name] for name in op.inputs if name in group_of]
        k = max(makers, default=-1)
        if k < 0 or not _can_join(op, groups[k], shapes):
            groups.append([])
            k = len(groups) - 1
        groups[k].append(op)
        group_of[op.output] = k

    used_outside = set(outputs)
    for op in program:
        used_outside.update(name for name in op.inputs if group_of.get(name) != group_of[op.output])
    kernels = []
    for ops in groups:
        made = [op.output for op in ops]
        reads = dict.fromkeys(name for op in ops for name in op.inputs if name not in made)
        writes = tuple(name for name in made if name in used_outside)
        kernels.append(Kernel(tuple(ops), tuple(reads), writes))
    return kernels


def _can_join(op: Op, group: Sequence[Op], shapes: Mapping[str, Shape]) -> bool:
    return op.is_pointwise and all(o.is_pointwise for o in group) and shapes[op.output] == shapes[group[0].output]


def moved_bytes(kernel: Kernel, shapes: Mapping[str, Shape], bytes_per_element: int) -> int:
    """Bytes the kernel reads from and writes to GPU memory."""
    return sum(math.prod(shapes[name]) for name in kernel.reads + kernel.writes) * bytes_per_element


def step_time(kernel_seconds: Sequence[float], launch_s: float) -> float:
    """Time from the start of a step until its last kernel ends. The CPU launches the kernels one after the other,
    launch_s each, without waiting for the GPU. The GPU runs them in order: a kernel starts when it has been launched
    and the previous one has ended. 0.0 without kernels. ValueError when a time is negative."""
    if launch_s < 0 or any(seconds < 0 for seconds in kernel_seconds):
        raise ValueError("times must be >= 0")
    launched = ended = 0.0
    for seconds in kernel_seconds:
        launched += launch_s
        ended = max(launched, ended) + seconds
    return ended


class CapturedGraph:
    """Kernels recorded once, to be replayed with one launch. `output` is the array the captured step returned."""

    def __init__(self, device: Device, commands: Sequence[Command], output: np.ndarray) -> None:
        self.device = device
        self.commands = tuple(commands)
        self.output = output

    def replay(self) -> np.ndarray:
        """Run every recorded command on the recorded arrays, count one launch, and return `output`. No Python code of
        the step runs again. RuntimeError while the device is capturing."""
        if self.device.is_capturing:
            raise RuntimeError("cannot replay a graph during a capture")
        self.device.launches += 1
        for command in self.commands:
            _run(command)
        return self.output


class Device:
    """Runs kernels, or records them while a graph is being captured. `launches` counts what the CPU has to send."""

    def __init__(self) -> None:
        self.launches = 0
        self._recording: list[Command] | None = None

    @property
    def is_capturing(self) -> bool:
        return self._recording is not None

    def launch(self, function: KernelFunction, *inputs: np.ndarray, out: np.ndarray) -> np.ndarray:
        """out[...] = function(*inputs), counted as one launch; returns out. During a capture nothing is computed and
        nothing is counted: the function and the arrays themselves, not copies, are recorded."""
        command = Command(function, inputs, out)
        if self._recording is not None:
            self._recording.append(command)
        else:
            self.launches += 1
            _run(command)
        return out

    def capture(self, step: Step, batch: np.ndarray) -> CapturedGraph:
        """Call step(self, batch) once while recording. The device leaves the capture also when step raises.
        RuntimeError when a capture is already under way, which goes on undisturbed."""
        if self._recording is not None:
            raise RuntimeError("another capture is under way")
        commands: list[Command] = []
        self._recording = commands
        try:
            output = step(self, batch)
        finally:
            self._recording = None
        return CapturedGraph(self, commands, output)


class BucketRunner:
    """Runs a step on batches of any size, with one captured graph per size in `sizes`."""

    def __init__(self, device: Device, step: Step, sizes: Sequence[int]) -> None:
        """ValueError when sizes is empty or holds a number below 1."""
        if len(sizes) == 0 or min(sizes) < 1:
            raise ValueError("need at least one size, all >= 1")
        self.device = device
        self.step = step
        self.sizes = tuple(sorted(set(sizes)))
        self._graphs: dict[int, tuple[np.ndarray, CapturedGraph]] = {}

    def run(self, batch: np.ndarray) -> np.ndarray:
        """The step's output for batch, shape (B, ...). A batch larger than every size runs without a graph. Otherwise:
        take the smallest size that fits; the first time, make an input array of zeros with that many rows, and the
        columns and dtype of batch, and capture the step on it; copy batch into its first B rows and set the others to
        0; replay; return a copy of the first B rows of the output, which the next replay would overwrite. Every batch
        has the same columns and dtype. ValueError on a batch without rows."""
        rows = len(batch)
        if rows == 0:
            raise ValueError("an empty batch")
        size = next((s for s in self.sizes if s >= rows), None)
        if size is None:
            return self.step(self.device, batch)
        if size not in self._graphs:
            static = np.zeros((size, *batch.shape[1:]), dtype=batch.dtype)
            self._graphs[size] = (static, self.device.capture(self.step, static))
        static, graph = self._graphs[size]
        static[:rows] = batch
        static[rows:] = 0
        return np.array(graph.replay()[:rows])


def break_even_steps(capture_s: float, eager_s: float, replay_s: float) -> int | None:
    """The smallest number of steps n >= 1 for which capturing and replaying takes no longer than running eagerly:
    capture_s + n * replay_s <= n * eager_s. None when replaying is not faster."""
    if replay_s >= eager_s:
        return None
    return max(1, math.ceil(capture_s / (eager_s - replay_s)))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    inputs = {"x": rng.normal(size=(4, 8)), "w": rng.normal(size=(8, 8)), "g": rng.normal(size=(4, 8))}
    program = [
        Op("a", "matmul", ("x", "w")),
        Op("b", "silu", ("a",)),
        Op("c", "mul", ("b", "g")),
        Op("y", "add", ("c", "x")),
    ]
    shapes = infer_shapes(program, inputs)
    kernels = fuse(program, shapes, ["y"])
    for kernel in kernels:
        names = "+".join(op.function for op in kernel.ops)
        print(f"{names}: reads {kernel.reads}, writes {kernel.writes}, {moved_bytes(kernel, shapes, 4)} bytes")
    print("y in memory:", "y" in run_kernels(kernels, inputs))
    for seconds in (2e-6, 20e-6):
        print(f"100 kernels of {seconds * 1e6:.0f} us: {step_time([seconds] * 100, 9e-6) * 1e3:.2f} ms")
