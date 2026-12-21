from __future__ import annotations

import itertools
import random
import signal

import pytest
from scheduler import CycleError, Task, schedule, topological_order

TEST_TIME_LIMIT_S = 20


def _too_slow(signum: int, frame: object) -> None:
    raise TimeoutError(f"still running after {TEST_TIME_LIMIT_S} s")


@pytest.fixture(autouse=True)
def time_limit():
    previous = signal.signal(signal.SIGALRM, _too_slow)
    signal.alarm(TEST_TIME_LIMIT_S)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


def random_dag(rng: random.Random, n: int, p: float) -> dict[str, list[str]]:
    names = [f"t{i:03d}" for i in range(n)]
    rng.shuffle(names)  # a hidden order; edges only go forward in it
    return {name: [names[j] for j in range(i) if rng.random() < p] for i, name in enumerate(names)}


def reference_order(deps: dict[str, list[str]]) -> list[str]:
    """Slow but obviously right: repeatedly take the smallest task whose dependencies are all done."""
    done: set[str] = set()
    order = []
    while len(order) < len(deps):
        ready = sorted(name for name, needs in deps.items() if name not in done and set(needs) <= done)
        order.append(ready[0])
        done.add(ready[0])
    return order


def test_simple_order():
    deps = {"c": ["a", "b"], "b": ["a"], "a": [], "d": []}
    assert topological_order(deps) == ["a", "b", "c", "d"]
    assert topological_order({}) == []


def test_alphabetical_among_ready_tasks():
    deps = {"z": [], "m": [], "a": ["z"], "b": []}
    assert topological_order(deps) == ["b", "m", "z", "a"], "after z finishes, a is the smallest ready task"


def test_random_dags_against_reference():
    rng = random.Random(7)
    for _ in range(60):
        deps = random_dag(rng, rng.randrange(1, 60), rng.random() * 0.3)
        assert topological_order(deps) == reference_order(deps)


def test_repeated_dependency_counts_once():
    assert topological_order({"b": ["a", "a"], "a": []}) == ["a", "b"]


def test_unknown_dependency():
    with pytest.raises(ValueError, match="ghost"):
        topological_order({"a": ["ghost"]})


def check_cycle(cycle: list[str], deps: dict[str, list[str]]) -> None:
    assert len(cycle) >= 2 and cycle[0] == cycle[-1], f"{cycle}: start and end with the same task"
    assert len(set(cycle[:-1])) == len(cycle) - 1, f"{cycle}: no task twice inside the cycle"
    for before, after in itertools.pairwise(cycle):
        assert before in deps[after], f"{cycle}: {after!r} does not depend on {before!r}"


def test_reports_a_real_cycle():
    deps = {"a": ["c"], "b": ["a"], "c": ["b"], "d": ["a"], "e": []}
    with pytest.raises(CycleError) as raised:
        topological_order(deps)
    check_cycle(raised.value.cycle, deps)
    assert "->" in str(raised.value)


def test_self_dependency():
    with pytest.raises(CycleError) as raised:
        topological_order({"a": ["a"], "b": []})
    assert raised.value.cycle == ["a", "a"]


def test_random_cycles():
    rng = random.Random(8)
    for _ in range(100):
        deps = random_dag(rng, rng.randrange(2, 40), 0.15)
        names = list(deps)
        a, b = rng.sample(names, 2)
        deps[a].append(b)
        deps[b].append(a)
        with pytest.raises(CycleError) as raised:
            topological_order(deps)
        check_cycle(raised.value.cycle, deps)


def test_long_chain_is_iterative_and_fast():
    n = 200_000
    deps = {f"t{i:06d}": ([f"t{i - 1:06d}"] if i else []) for i in range(n)}
    order = topological_order(deps)
    assert order[0] == "t000000" and order[-1] == f"t{n - 1:06d}"
    wide = {f"t{i:06d}": [] for i in range(n)}
    assert topological_order(wide) == sorted(wide)


def brute_schedule(tasks: dict[str, Task]) -> dict[str, float]:
    finish: dict[str, float] = {}

    def end(name: str) -> float:
        if name not in finish:
            finish[name] = max((end(d) for d in tasks[name].deps), default=0.0) + tasks[name].duration
        return finish[name]

    for name in tasks:
        end(name)
    return finish


def test_schedule_example():
    tasks = {"a": Task(3), "b": Task(2, ("a",)), "c": Task(4, ("a",)), "d": Task(1, ("b", "c"))}
    plan = schedule(tasks)
    assert plan.order == ["a", "b", "c", "d"]
    assert plan.start == {"a": 0, "b": 3, "c": 3, "d": 7}
    assert plan.makespan == 8
    assert plan.critical_path == ["a", "c", "d"]


def test_schedule_random_against_brute_force():
    rng = random.Random(9)
    for _ in range(60):
        deps = random_dag(rng, rng.randrange(1, 50), 0.2)
        tasks = {name: Task(rng.randrange(0, 10), tuple(needs)) for name, needs in deps.items()}
        plan = schedule(tasks)
        finish = brute_schedule(tasks)
        for name, task in tasks.items():
            assert plan.start[name] + task.duration == finish[name], f"start of {name}"
        assert plan.makespan == max(finish.values())
        path = plan.critical_path
        assert sum(tasks[name].duration for name in path) == plan.makespan, "critical path durations sum to makespan"
        assert plan.start[path[0]] == 0 and path[-1] in {n for n, f in finish.items() if f == plan.makespan}
        for before, after in itertools.pairwise(path):
            assert before in tasks[after].deps and finish[before] == plan.start[after], f"{before} -> {after}"


def test_critical_path_ties_are_alphabetical():
    tasks = {"x": Task(5), "w": Task(5), "end": Task(1, ("x", "w")), "solo": Task(6)}
    assert schedule(tasks).critical_path == ["w", "end"]
    assert schedule({"p": Task(2), "q": Task(2)}).critical_path == ["p"]


def test_schedule_empty_and_cycle():
    assert schedule({}) == schedule({}) and schedule({}).makespan == 0 and schedule({}).critical_path == []
    with pytest.raises(CycleError):
        schedule({"a": Task(1, ("b",)), "b": Task(1, ("a",))})


def test_uses_a_heap_not_a_sorted_scan():
    """Many tasks become ready one at a time: re-sorting the ready list each time would be quadratic."""
    n = 60_000
    deps = {f"r{i:05d}": [] for i in range(n)}
    deps |= {f"s{i:05d}": [f"r{i:05d}"] for i in range(n)}
    assert topological_order(deps) == sorted(deps), "every r task sorts before every s task"
