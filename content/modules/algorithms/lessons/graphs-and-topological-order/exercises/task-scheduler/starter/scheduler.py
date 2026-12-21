"""Order and schedule tasks with dependencies: Kahn's algorithm, cycle reporting, critical path."""

from __future__ import annotations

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


def topological_order(deps: Mapping[str, Iterable[str]]) -> list[str]:
    """Every task after all of its dependencies; among ready tasks, the alphabetically smallest goes first.

    deps[name] lists the tasks that name depends on. Raise ValueError for an unknown dependency and
    CycleError when no order exists.
    """
    raise NotImplementedError


def schedule(tasks: Mapping[str, Task]) -> Plan:
    """Earliest start of every task with unlimited workers, the total time, and one longest chain."""
    raise NotImplementedError
