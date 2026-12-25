"""Hidden tests: fusion, the launch timeline, captured graphs, buckets of batch sizes, and the break-even point."""

from __future__ import annotations

import numpy as np
import pytest
from engine import (
    BucketRunner,
    Device,
    break_even_steps,
    fuse,
    moved_bytes,
    step_time,
)
from ops import Kernel, Op, infer_shapes, run_kernels


def op(output: str, function: str, *inputs: str) -> Op:
    return Op(output, function, inputs)


def grouped(kernels: list[Kernel]) -> list[list[str]]:
    return [[o.output for o in kernel.ops] for kernel in kernels]


def tensors(*names: str, shape: tuple[int, ...] = (3, 4), seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {name: rng.normal(size=shape) for name in names}


def shapes_of(program: list[Op], inputs: dict[str, np.ndarray]) -> dict[str, tuple[int, ...]]:
    return infer_shapes(program, inputs)


# ------------------------------------------------------------------ fuse
def test_a_pointwise_chain_becomes_one_kernel():
    program = [op("a", "mul", "x", "y"), op("b", "add", "a", "x"), op("c", "silu", "b"), op("d", "mul", "c", "y")]
    (kernel,) = fuse(program, shapes_of(program, tensors("x", "y")), ["d"])
    assert kernel == Kernel(tuple(program), ("x", "y"), ("d",))


def test_matmul_stays_alone_and_nothing_joins_it():
    inputs = {**tensors("x", "g"), **tensors("w", shape=(4, 4), seed=1)}
    program = [op("a", "tanh", "x"), op("b", "matmul", "a", "w"), op("c", "silu", "b"), op("d", "mul", "c", "g")]
    kernels = fuse(program, shapes_of(program, inputs), ["d"])
    assert grouped(kernels) == [["a"], ["b"], ["c", "d"]]
    assert [k.reads for k in kernels] == [("x",), ("a", "w"), ("b", "g")]
    assert [k.writes for k in kernels] == [("a",), ("b",), ("d",)]


def test_an_intermediate_needed_elsewhere_is_written():
    program = [op("a", "tanh", "x"), op("b", "silu", "a"), op("s", "softmax", "a"), op("c", "add", "b", "s")]
    kernels = fuse(program, shapes_of(program, tensors("x")), ["c"])
    # c reads b (kernel 0) and s (kernel 1): the last of them is the softmax, so c starts a kernel of its own.
    assert grouped(kernels) == [["a", "b"], ["s"], ["c"]]
    assert kernels[0].writes == ("a", "b")


def test_a_requested_intermediate_is_written():
    program = [op("a", "tanh", "x"), op("b", "silu", "a")]
    (kernel,) = fuse(program, shapes_of(program, tensors("x")), ["b", "a"])
    assert kernel.writes == ("a", "b"), "program order, not the order of outputs"


def test_an_unused_result_is_not_written():
    program = [op("a", "tanh", "x"), op("unused", "silu", "a"), op("b", "mul", "a", "a")]
    (kernel,) = fuse(program, shapes_of(program, tensors("x")), ["b"])
    assert kernel.writes == ("b",)


def test_an_operator_joins_the_last_kernel_that_feeds_it():
    program = [op("a", "tanh", "x"), op("b", "tanh", "y"), op("c", "add", "b", "a"), op("d", "silu", "a")]
    kernels = fuse(program, shapes_of(program, tensors("x", "y")), ["c", "d"])
    assert grouped(kernels) == [["a", "d"], ["b", "c"]]
    assert kernels[0].writes == ("a", "d") and kernels[1].reads == ("y", "a")


def test_operators_without_a_producer_are_not_merged():
    program = [op("a", "tanh", "x"), op("b", "tanh", "x")]
    assert grouped(fuse(program, shapes_of(program, tensors("x")), ["a", "b"])) == [["a"], ["b"]]


def test_another_shape_starts_a_kernel():
    inputs = {**tensors("x", shape=(1, 4)), **tensors("y", shape=(3, 4), seed=1)}
    program = [op("a", "tanh", "x"), op("b", "add", "a", "y"), op("c", "silu", "b")]
    assert grouped(fuse(program, shapes_of(program, inputs), ["c"])) == [["a"], ["b", "c"]]


def test_shapes_are_compared_not_element_counts():
    inputs = {**tensors("x", shape=(4,)), **tensors("y", shape=(1, 4), seed=1)}
    program = [op("a", "tanh", "x"), op("b", "add", "a", "y")]
    assert grouped(fuse(program, shapes_of(program, inputs), ["b"])) == [["a"], ["b"]]


def test_a_smaller_input_from_outside_does_not_prevent_fusion():
    inputs = {**tensors("x"), **tensors("scale", shape=(1,), seed=1)}
    program = [op("a", "tanh", "x"), op("b", "mul", "a", "scale")]
    (kernel,) = fuse(program, shapes_of(program, inputs), ["b"])
    assert kernel.reads == ("x", "scale")


def test_each_read_is_listed_once():
    program = [op("a", "mul", "x", "x"), op("b", "sub", "a", "x"), op("c", "add", "y", "b")]
    (kernel,) = fuse(program, shapes_of(program, tensors("x", "y")), ["c"])
    assert kernel.reads == ("x", "y")


def test_empty_program():
    assert fuse([], {}, []) == []


def random_program(rng: np.random.Generator, length: int) -> list[Op]:
    names, program = ["x", "y"], []
    for i in range(length):
        function = str(rng.choice(["add", "mul", "sub", "tanh", "silu", "softmax", "matmul"]))
        count = 2 if function in ("add", "mul", "sub") else 1
        chosen = [str(name) for name in rng.choice(names[-5:], count)]
        program.append(op(f"t{i}", function, *chosen, *(["w"] if function == "matmul" else [])))
        names.append(f"t{i}")
    return program


def test_random_programs_keep_their_values():
    rng = np.random.default_rng(0)
    inputs = {**tensors("x", "y"), **tensors("w", shape=(4, 4), seed=1)}
    for trial in range(200):
        program = random_program(rng, 12)
        outputs = ["t11", str(rng.choice([o.output for o in program]))]
        kernels = fuse(program, shapes_of(program, inputs), outputs)
        assert sorted(o.output for k in kernels for o in k.ops) == sorted(o.output for o in program)
        expected = run_kernels([Kernel((o,), o.inputs, (o.output,)) for o in program], inputs)
        for kernel in kernels:
            made = {o.output for o in kernel.ops}
            elsewhere = {name for other in kernels if other is not kernel for name in other.reads}
            assert set(kernel.reads) == {name for o in kernel.ops for name in o.inputs} - made
            assert set(kernel.writes) == made & (elsewhere | set(outputs))
        memory = run_kernels(kernels, inputs)
        for name in outputs:
            np.testing.assert_allclose(memory[name], expected[name], err_msg=f"trial {trial}, tensor {name}")


# ------------------------------------------------------------------ moved_bytes
def test_moved_bytes_of_the_lesson_chain():
    program = [
        op("h1", "mul", "x", "y"),
        op("h2", "add", "h1", "x"),
        op("h3", "silu", "h2"),
        op("h4", "tanh", "h3"),
        op("h5", "sub", "h4", "y"),
        op("h6", "mul", "h5", "x"),
    ]
    shapes = shapes_of(program, tensors("x", "y", shape=(5, 8)))
    apart = [Kernel((o,), o.inputs, (o.output,)) for o in program]
    assert sum(moved_bytes(k, shapes, 4) for k in apart) == 16 * 40 * 4
    assert sum(moved_bytes(k, shapes, 4) for k in fuse(program, shapes, ["h6"])) == 3 * 40 * 4


def test_moved_bytes_uses_each_shape_and_element_size():
    kernel = Kernel((op("c", "matmul", "a", "b"),), ("a", "b"), ("c",))
    assert moved_bytes(kernel, {"a": (2, 3), "b": (3, 5), "c": (2, 5)}, 2) == (6 + 15 + 10) * 2


# ------------------------------------------------------------------ step_time
def test_step_time_when_launching_is_the_limit():
    assert step_time([1.0] * 10, 4.0) == pytest.approx(41.0), "ten launches, then the last kernel"


def test_step_time_when_the_gpu_is_the_limit():
    assert step_time([5.0] * 10, 1.0) == pytest.approx(51.0), "only the first launch is not hidden"


def test_step_time_depends_on_the_order():
    assert step_time([10.0, 1.0, 1.0, 1.0], 2.0) == pytest.approx(15.0), "a long kernel hides the launches after it"
    assert step_time([1.0, 1.0, 1.0, 10.0], 2.0) == pytest.approx(18.0)
    assert step_time([1.0, 10.0, 1.0], 4.0) == pytest.approx(19.0), "launched at 8, then 10 + 1"


def test_step_time_edges():
    assert step_time([], 3.0) == 0.0
    assert step_time([2.0, 3.0], 0.0) == pytest.approx(5.0)
    assert step_time([0.0, 0.0], 3.0) == pytest.approx(6.0)


@pytest.mark.parametrize(("seconds", "launch_s"), [([1.0, -1.0], 1.0), ([1.0], -1.0)])
def test_step_time_rejects_negative_times(seconds: list[float], launch_s: float):
    with pytest.raises(ValueError):
        step_time(seconds, launch_s)


# ------------------------------------------------------------------ Device and CapturedGraph
class DoubleThenAdd:
    """y = 2 x + shift, in two kernels, with its own scratch array per input size; counts its Python calls."""

    def __init__(self) -> None:
        self.calls = 0
        self.shift = np.array([1.0])

    def __call__(self, device: Device, x: np.ndarray) -> np.ndarray:
        self.calls += 1
        doubled = device.launch(lambda a: 2 * a, x, out=np.full_like(x, -7.0))
        return device.launch(np.add, doubled, self.shift, out=np.full_like(x, -7.0))


def test_eager_launches_run_at_once_and_are_counted():
    device, x = Device(), np.array([[1.0], [2.0]])
    out = np.zeros_like(x)
    assert device.launch(np.add, x, x, out=out) is out
    np.testing.assert_array_equal(out, [[2.0], [4.0]])
    assert device.launches == 1 and not device.is_capturing


def test_capture_records_without_computing_or_counting():
    device, step = Device(), DoubleThenAdd()
    graph = device.capture(step, np.array([[1.0]]))
    assert (device.launches, step.calls, len(graph.commands)) == (0, 1, 2)
    np.testing.assert_array_equal(graph.output, [[-7.0]], err_msg="nothing is computed during the capture")
    assert not device.is_capturing


def test_replay_costs_one_launch_and_runs_no_python():
    device, step, x = Device(), DoubleThenAdd(), np.array([[1.0]])
    graph = device.capture(step, x)
    for n in range(1, 4):
        assert graph.replay() is graph.output
        assert (device.launches, step.calls) == (n, 1)
    np.testing.assert_array_equal(graph.output, [[3.0]])


def test_replay_reads_the_same_addresses():
    device, step, x = Device(), DoubleThenAdd(), np.array([[1.0]])
    graph = device.capture(step, x)
    x[...] = 10.0
    np.testing.assert_array_equal(graph.replay(), [[21.0]], err_msg="new contents of the same array are seen")
    step.shift = np.array([100.0])
    np.testing.assert_array_equal(graph.replay(), [[21.0]], err_msg="another array under the same name is not")


def test_a_branch_is_frozen_at_capture():
    device, x = Device(), np.array([1.0])

    def step(dev: Device, batch: np.ndarray) -> np.ndarray:
        function = np.negative if batch[0] > 0 else np.abs
        return dev.launch(function, batch, out=np.zeros_like(batch))

    graph = device.capture(step, x)
    x[...] = -5.0
    np.testing.assert_array_equal(graph.replay(), [5.0], err_msg="the graph still negates")


def test_capture_and_replay_do_not_nest():
    device, x = Device(), np.array([1.0])
    graph = device.capture(DoubleThenAdd(), x)

    def replays(dev: Device, batch: np.ndarray) -> np.ndarray:
        return graph.replay()

    def captures(dev: Device, batch: np.ndarray) -> np.ndarray:
        return dev.capture(DoubleThenAdd(), batch).output

    for step in (replays, captures):
        with pytest.raises(RuntimeError):
            device.capture(step, x)
        assert not device.is_capturing, "a failed capture must not leave the device recording"
    device.launch(np.negative, x, out=x)
    assert device.launches == 1 and x[0] == -1.0


def test_any_error_ends_the_capture_and_leaves_no_command_behind():
    device, x = Device(), np.array([1.0])

    def fails(dev: Device, batch: np.ndarray) -> np.ndarray:
        dev.launch(np.negative, batch, out=batch)
        raise KeyError("a bug in the step")

    with pytest.raises(KeyError):
        device.capture(fails, x)
    assert not device.is_capturing
    assert len(device.capture(DoubleThenAdd(), x).commands) == 2


def test_a_refused_capture_does_not_end_the_one_under_way():
    device, x = Device(), np.array([1.0])

    def step(dev: Device, batch: np.ndarray) -> np.ndarray:
        with pytest.raises(RuntimeError):
            dev.capture(DoubleThenAdd(), batch)
        return dev.launch(np.negative, batch, out=np.zeros_like(batch))

    assert len(device.capture(step, x).commands) == 1
    assert device.launches == 0


# ------------------------------------------------------------------ BucketRunner
class CenterStep:
    """Row values and the batch total in one output, so that a padding row left over from another batch shows up."""

    def __init__(self) -> None:
        self.rows_seen: list[int] = []

    def __call__(self, device: Device, x: np.ndarray) -> np.ndarray:
        self.rows_seen.append(len(x))
        return device.launch(lambda a: a + a.sum(), x, out=np.zeros_like(x))


def expected(batch: np.ndarray) -> np.ndarray:
    return np.asarray(batch + batch.sum())


def test_buckets_give_the_eager_result_and_capture_once_per_size():
    device, step = Device(), CenterStep()
    sizes = [8, 2, 4, 4]
    runner = BucketRunner(device, step, sizes)
    rng = np.random.default_rng(0)
    for rows in (3, 1, 4, 2, 7, 3, 8, 5, 1):
        batch = rng.normal(size=(rows, 2))
        np.testing.assert_allclose(runner.run(batch), expected(batch), err_msg=f"{rows} rows")
    assert step.rows_seen == [4, 2, 8], "smallest size that fits, captured when first needed"
    assert device.launches == 9
    assert sizes == [8, 2, 4, 4], "the caller's list is not sorted in place"


def test_padding_left_by_a_larger_batch_is_cleared():
    runner = BucketRunner(Device(), CenterStep(), [4])
    runner.run(np.full((4, 1), 1000.0))
    np.testing.assert_allclose(runner.run(np.array([[1.0]])), [[2.0]])


def test_a_batch_above_every_size_runs_without_a_graph():
    device, step = Device(), DoubleThenAdd()
    runner = BucketRunner(device, step, [2])
    batch = np.arange(3.0)[:, None]
    for _ in range(2):
        np.testing.assert_allclose(runner.run(batch), 2 * batch + 1)
    assert (step.calls, device.launches) == (2, 4), "two kernels per run, each launched on its own"


def test_the_graph_is_captured_on_an_array_of_zeros():
    seen = []

    def step(device: Device, x: np.ndarray) -> np.ndarray:
        seen.append(x.copy())
        return device.launch(np.negative, x, out=np.zeros_like(x))

    batch = np.ones((3, 2, 2))
    np.testing.assert_array_equal(BucketRunner(Device(), step, [4]).run(batch), -batch)
    np.testing.assert_array_equal(seen, np.zeros((1, 4, 2, 2)))


def test_a_failed_capture_is_tried_again():
    fail = [True, False]

    def step(device: Device, x: np.ndarray) -> np.ndarray:
        if fail.pop(0):
            raise KeyError("out of memory, say")
        return device.launch(np.negative, x, out=np.zeros_like(x))

    runner = BucketRunner(Device(), step, [2])
    with pytest.raises(KeyError):
        runner.run(np.ones((1, 1)))
    np.testing.assert_array_equal(runner.run(np.ones((1, 1))), [[-1.0]])


def test_a_result_survives_the_next_run():
    runner = BucketRunner(Device(), CenterStep(), [2])
    first = runner.run(np.array([[1.0], [2.0]]))
    runner.run(np.array([[50.0], [60.0]]))
    np.testing.assert_allclose(first, [[4.0], [5.0]])


def test_bucket_keeps_dtype_and_does_not_modify_the_batch():
    batch = np.array([[1.0, 2.0]], dtype=np.float32)
    before = batch.copy()
    out = BucketRunner(Device(), CenterStep(), [4]).run(batch)
    assert out.dtype == np.float32 and out.shape == (1, 2)
    np.testing.assert_array_equal(batch, before)


@pytest.mark.parametrize("sizes", [[], [0, 2], [2, 0], [-1]])
def test_bucket_runner_rejects_bad_sizes(sizes: list[int]):
    with pytest.raises(ValueError):
        BucketRunner(Device(), CenterStep(), sizes)


def test_bucket_runner_rejects_an_empty_batch():
    with pytest.raises(ValueError):
        BucketRunner(Device(), CenterStep(), [2]).run(np.zeros((0, 3)))


# ------------------------------------------------------------------ break_even_steps
@pytest.mark.parametrize(
    ("capture_s", "eager_s", "replay_s", "steps"),
    [
        (8.0, 4.0, 2.0, 4),
        (9.0, 4.0, 2.0, 5),
        (0.5, 4.0, 2.0, 1),
        (0.0, 4.0, 2.0, 1),
        (1.0, 2.0, 2.0, None),
        (0.0, 1.0, 2.0, None),
    ],
)
def test_break_even_steps(capture_s: float, eager_s: float, replay_s: float, steps: int | None):
    assert break_even_steps(capture_s, eager_s, replay_s) == steps
