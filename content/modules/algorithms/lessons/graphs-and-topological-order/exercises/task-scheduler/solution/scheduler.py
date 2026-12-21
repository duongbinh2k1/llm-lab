"""Order and schedule tasks with dependencies: Kahn's algorithm, cycle reporting, critical path."""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass


class CycleError(Exception):
    """The dependencies contain a cycle; `cycle` lists it with the first task repeated at the end."""

    def __init__(self, cycle: list[str]) -> None:
        super().__init__("dependency cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True)
class Task:
    duration: float
    deps: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    order: list[str]
    start: dict[str, float]
    makespan: float
    critical_path: list[str]


def _dependents(deps: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    """Reverse edges: for each task, the tasks that depend on it. Unknown dependencies are an error."""
    dependents: dict[str, list[str]] = {name: [] for name in deps}
    for name, needs in deps.items():
        for need in needs:
            if need not in dependents:
                raise ValueError(f"{name!r} depends on unknown task {need!r}")
            dependents[need].append(name)
    return dependents


def topological_order(deps: Mapping[str, Iterable[str]]) -> list[str]:
    """Every task after all of its dependencies; among ready tasks, the alphabetically smallest goes first."""
    deps = {name: list(needs) for name, needs in deps.items()}
    dependents = _dependents(deps)
    waiting = {name: len(needs) for name, needs in deps.items()}
    ready = [name for name, count in waiting.items() if count == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        name = heapq.heappop(ready)
        order.append(name)
        for dependent in dependents[name]:
            waiting[dependent] -= 1
            if waiting[dependent] == 0:
                heapq.heappush(ready, dependent)
    if len(order) < len(deps):
        raise CycleError(_find_cycle({name for name, count in waiting.items() if count > 0}, deps))
    return order


def _find_cycle(stuck: set[str], deps: Mapping[str, list[str]]) -> list[str]:
    """Every stuck task waits on another stuck task, so walking dependencies from one must revisit a task."""
    seen: dict[str, int] = {}
    path: list[str] = []
    node = min(stuck)
    while node not in seen:
        seen[node] = len(path)
        path.append(node)
        node = min(need for need in deps[node] if need in stuck)
    cycle = path[seen[node] :]
    cycle.reverse()  # path follows "depends on"; report in execution direction: each task before its dependent
    return [*cycle, cycle[0]]


def schedule(tasks: Mapping[str, Task]) -> Plan:
    """Earliest start of every task with unlimited workers, the total time, and one longest chain."""
    order = topological_order({name: task.deps for name, task in tasks.items()})
    start: dict[str, float] = {}
    finish: dict[str, float] = {}
    for name in order:
        task = tasks[name]
        start[name] = max((finish[need] for need in task.deps), default=0.0)
        finish[name] = start[name] + task.duration
    makespan = max(finish.values(), default=0.0)
    critical: list[str] = []
    if tasks:
        node = min(name for name in tasks if finish[name] == makespan)
        while True:
            critical.append(node)
            blocking = [need for need in tasks[node].deps if finish[need] == start[node]]
            if not blocking:
                break
            node = min(blocking)
        critical.reverse()
    return Plan(order, start, makespan, critical)
