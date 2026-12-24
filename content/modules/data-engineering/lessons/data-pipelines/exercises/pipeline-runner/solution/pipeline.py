"""A pipeline that can die anywhere and be run again: tasks in a graph, a fingerprint that says when old work is still
valid, results that are published in one atomic step, and checks that decide whether they may be."""

from __future__ import annotations

import copy
import hashlib
import heapq
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from store import Store

Row = dict[str, object]
Rows = list[Row]
Status = Literal["reused", "ran", "failed", "blocked"]

CURRENT = "current"  # the one path that a reader starts from


@dataclass(frozen=True)
class Gate:
    """What the output of a task must satisfy. A bad row has no usable key, repeats a key, or holds a value outside
    ranges; bad rows are set aside, and too many of them, or too many nulls, stop the task. A rate that equals its limit
    passes. An open range has math.inf or -math.inf as its bound."""

    key: str
    ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)  # column -> (lowest, highest), both allowed
    max_null_rate: Mapping[str, float] = field(default_factory=dict)  # column -> highest share of accepted rows
    max_bad_rate: float = 0.0  # highest share of bad rows


@dataclass(frozen=True)
class Task:
    """One node of the graph: one step on one partition. run gets the rows of every input, by name, and the parameters.
    It must be deterministic, and version must change whenever its code does."""

    name: str
    inputs: tuple[str, ...]  # names of other tasks or of sources
    run: Callable[[Mapping[str, Rows], Mapping[str, object]], Rows]
    version: str = "1"
    params: Mapping[str, object] = field(default_factory=dict)
    gate: Gate | None = None


@dataclass(frozen=True)
class GateResult:
    accepted: Rows
    quarantined: Rows  # each {"row": the bad row, "reason": why}
    problems: tuple[str, ...]  # any of them blocks the task


@dataclass(frozen=True)
class Report:
    statuses: Mapping[str, Status]
    errors: Mapping[str, str]  # task -> what went wrong, for every "failed" task
    drift: Mapping[str, float]  # task -> relative change of its row count, where above the limit; {} when a task failed
    published: bool  # current now names the results of this run


# ---------------------------------------------------------------- bytes and hashes


def to_bytes(value: object) -> bytes:
    """Provided. Canonical JSON: the same bytes for equal values, whatever the order of the keys. ValueError for NaN and
    infinities, TypeError for what JSON does not know. Every character outside ASCII is written as an escape, so that
    half of a surrogate pair, as left by a cut emoji, can be stored too: json.loads gives it back. Two halves
    that stand side by side come back as the character that they form."""
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")


def storable(value: object) -> object:
    """Provided. A copy of value for to_bytes: JSON has no NaN and no infinities, so they become {"float": "nan"},
    {"float": "inf"} and {"float": "-inf"}, and float(...) of the text gives the number back. The string "nan" stays a
    string."""
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": str(value)}
    if isinstance(value, dict):
        return {key: storable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [storable(item) for item in value]
    return value


def digest(data: bytes) -> str:
    """Provided."""
    return hashlib.sha256(data).hexdigest()


def commit(store: Store, path: str, data: bytes) -> None:
    """Put data at path so that path never holds a part of it: write f"tmp/{path}", then rename it to path.
    A crash can leave tmp/{path} behind; nothing reads it, and the next commit of the same path overwrites it. The
    fixed temporary path is safe only because a single process writes to the store."""
    store.write(f"tmp/{path}", data)
    store.rename(f"tmp/{path}", path)


# ---------------------------------------------------------------- the graph


def topological_order(tasks: Sequence[Task], sources: Mapping[str, Rows]) -> list[str]:
    """Task names so that every task comes after its inputs; among the tasks that are ready, the smallest name first.
    ValueError when two tasks, or a task and a source, share a name, when an input is neither a task nor a source, or
    when there is a cycle; then the message names every task that can never start. The graph may be a chain of thousands
    of tasks, so do not recurse."""
    by_name = {task.name: task for task in tasks}
    if len(by_name) < len(tasks) or by_name.keys() & sources.keys():
        raise ValueError("names must be distinct")
    waiting = {task.name: {name for name in task.inputs if name not in sources} for task in tasks}
    unknown = {name for names in waiting.values() for name in names} - by_name.keys()
    if unknown:
        raise ValueError(f"unknown inputs: {sorted(unknown)}")
    users: dict[str, list[str]] = {name: [] for name in by_name}
    for name, needed in waiting.items():
        for needed_name in needed:
            users[needed_name].append(name)
    ready = [name for name, needed in waiting.items() if not needed]
    heapq.heapify(ready)
    order = []
    while ready:
        name = heapq.heappop(ready)
        order.append(name)
        for user in users[name]:
            waiting[user].discard(name)
            if not waiting[user]:
                heapq.heappush(ready, user)
    if len(order) < len(tasks):
        raise ValueError(f"cycle: these tasks can never start: {sorted(by_name.keys() - set(order))}")
    return order


def fingerprints(tasks: Sequence[Task], sources: Mapping[str, Rows]) -> dict[str, str]:
    """The fingerprint of every source and every task. A source: digest(to_bytes(rows)). A task: the digest of to_bytes
    of {"name", "version", "params", "inputs", "gate"}, where "inputs" maps each input to its fingerprint and "gate" is
    gate_config(task.gate). So a change anywhere upstream changes it. Errors: see topological_order."""
    by_name = {task.name: task for task in tasks}
    prints = {name: digest(to_bytes(rows)) for name, rows in sources.items()}
    for name in topological_order(tasks, sources):
        task = by_name[name]
        definition = {
            "name": name,
            "version": task.version,
            "params": dict(task.params),
            "inputs": {source: prints[source] for source in task.inputs},
            "gate": gate_config(task.gate),
        }
        prints[name] = digest(to_bytes(definition))
    return prints


def gate_config(gate: Gate | None) -> object:
    """Provided. A gate as JSON data. The order of the columns counts, because it decides the reason of a bad row."""
    if gate is None:
        return None
    ranges = [[column, *bounds] for column, bounds in gate.ranges.items()]
    null_rates = [list(item) for item in gate.max_null_rate.items()]
    return storable([gate.key, ranges, null_rates, gate.max_bad_rate])


# ---------------------------------------------------------------- the gate


def check_rows(rows: Rows, gate: Gate) -> GateResult:
    """Split rows into accepted and quarantined, in their order, and list the problems.

    A row is quarantined for the first reason that applies:
    - "no key": the key column is missing or null, or holds NaN or an infinity. NaN inside a list or a dict is not
      looked for: to_bytes raises ValueError;
    - "duplicate key": an earlier accepted row has the same key (the same to_bytes);
    - f"{column} out of range", for the columns of gate.ranges in their order: the value is there and not null, but it
      is not an int or a float (a bool is neither), or not lowest <= value <= highest. NaN is never in range.

    A missing or null value outside the key column is not bad; the null rate counts it. Problems, in this order:
    - "no rows": nothing was accepted. Then no null rate is checked;
    - "too many bad rows": quarantined / len(rows) > max_bad_rate;
    - f"too many nulls in {column}", for the columns of max_null_rate in their order: missing or null in more than that
      share of the accepted rows, that is nulls / len(accepted) > limit.

    Divide as written here: limit * len(rows) is rounded, and 0.29 * 100 is less than 29."""
    accepted: Rows = []
    quarantined: Rows = []
    seen: set[bytes] = set()
    for row in rows:
        reason = _why_bad(row, gate, seen)
        if reason is not None:
            quarantined.append({"row": row, "reason": reason})
            continue
        seen.add(to_bytes(row[gate.key]))
        accepted.append(row)
    problems = [] if accepted else ["no rows"]
    if rows and len(quarantined) / len(rows) > gate.max_bad_rate:
        problems.append("too many bad rows")
    for column, limit in gate.max_null_rate.items():
        nulls = sum(row.get(column) is None for row in accepted)
        if accepted and nulls / len(accepted) > limit:
            problems.append(f"too many nulls in {column}")
    return GateResult(accepted, quarantined, tuple(problems))


def _why_bad(row: Row, gate: Gate, seen: set[bytes]) -> str | None:
    key = row.get(gate.key)
    if key is None or (isinstance(key, float) and not math.isfinite(key)):
        return "no key"
    if to_bytes(key) in seen:
        return "duplicate key"
    for column, (lowest, highest) in gate.ranges.items():
        value = row.get(column)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not lowest <= value <= highest:
            return f"{column} out of range"
    return None


# ---------------------------------------------------------------- one task


def manifest_path(name: str, fingerprint: str) -> str:
    """Provided."""
    return f"manifests/{name}/{fingerprint}"


def save_rows(store: Store, rows: Rows) -> str:
    """Commit to_bytes(rows) at f"objects/{digest}" and return the digest. Nothing is written when the object is there:
    its name says what it holds."""
    data = to_bytes(rows)
    name = digest(data)
    if not store.exists(f"objects/{name}"):
        commit(store, f"objects/{name}", data)
    return name


def load_rows(store: Store, name: str) -> Rows:
    """Provided. The rows of an object. ValueError when its bytes do not have the digest in its name. To repair a
    damaged object, delete it: find_result then makes its task run again."""
    data = store.read(f"objects/{name}")
    if digest(data) != name:
        raise ValueError(f"object {name} is damaged")
    rows: Rows = json.loads(data)
    return rows


def find_result(store: Store, name: str, fingerprint: str) -> dict[str, object] | None:
    """The manifest of a finished task, or None when it has to run: there is no manifest, or an object that the manifest
    names in "output" or "quarantine" no longer exists."""
    path = manifest_path(name, fingerprint)
    if not store.exists(path):
        return None
    manifest: dict[str, object] = json.loads(store.read(path))
    objects = [manifest["output"], manifest["quarantine"]]
    return manifest if all(store.exists(f"objects/{o}") for o in objects if o is not None) else None


def run_task(store: Store, task: Task, inputs: Mapping[str, Rows], prints: Mapping[str, str]) -> dict[str, object]:
    """Run one task and commit its result; return its manifest.

    task.run gets deep copies of the inputs and of the parameters. With a gate, the accepted rows are the output. The
    objects are committed first, and the manifest last, with commit at manifest_path: until it is there, the task has
    not happened. The manifest is to_bytes of
    {"task", "fingerprint", "inputs": {input: fingerprint}, "rows": number of output rows, "output": digest,
    "quarantine": digest of the quarantined rows, or None when there are none}.
    A bad row may hold NaN, so each {"row", "reason"} is saved with storable(row) in place of row. Accepted rows are
    saved as they are: NaN in one of them is a ValueError from to_bytes.

    TypeError when task.run does not return a list of dicts, and ValueError("; ".join(problems)) when the gate finds
    problems. In all three cases nothing at all is written. An exception from task.run is not caught."""
    rows = task.run(copy.deepcopy(dict(inputs)), copy.deepcopy(dict(task.params)))
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise TypeError(f"{task.name} must return a list of dicts")
    quarantined: Rows = []
    if task.gate is not None:
        result = check_rows(rows, task.gate)
        if result.problems:
            raise ValueError("; ".join(result.problems))
        rows, quarantined = result.accepted, result.quarantined
    kept: Rows = [{"row": storable(bad["row"]), "reason": bad["reason"]} for bad in quarantined]
    manifest: dict[str, object] = {
        "task": task.name,
        "fingerprint": prints[task.name],
        "inputs": {name: prints[name] for name in task.inputs},
        "rows": len(rows),
        "output": save_rows(store, rows),
        "quarantine": save_rows(store, kept) if kept else None,
    }
    commit(store, manifest_path(task.name, prints[task.name]), to_bytes(manifest))
    return manifest


# ---------------------------------------------------------------- the whole pipeline


def plan(store: Store, tasks: Sequence[Task], sources: Mapping[str, Rows]) -> list[str]:
    """The tasks that run_pipeline would run if none failed, in topological order. Changes nothing."""
    prints = fingerprints(tasks, sources)
    order = topological_order(tasks, sources)
    return [name for name in order if find_result(store, name, prints[name]) is None]


def run_pipeline(
    store: Store, tasks: Sequence[Task], sources: Mapping[str, Rows], max_drift: float | None = None
) -> Report:
    """Bring every task up to date, in topological order, then publish.

    - An input of the task is "failed" or "blocked": "blocked". find_result gives a manifest: "reused". Otherwise
      load its inputs and run_task: "ran", or "failed" when either raises an Exception (load_rows does for a damaged
      object), with str(exception) in errors. The other tasks go on.
    - Publish only when no task is "failed" or "blocked": commit at CURRENT to_bytes({task: fingerprint}) for all tasks.
      When CURRENT already holds exactly these bytes, nothing is written, and published is True.
    - With max_drift, first compare with the snapshot at CURRENT, if there is one: a task that both have, whose rows
      went from n to m with abs(m - n) / n > max_drift, goes into drift with (m - n) / n. From 0 rows, any row at all is
      a change of math.inf. Any drift stops the publication; the finished tasks stay finished, so a run with
      max_drift=None and unchanged sources and tasks publishes them at once.

    Crash is not an Exception: it leaves this function, and the next call continues from what is in the store."""
    by_name = {task.name: task for task in tasks}
    prints = fingerprints(tasks, sources)
    statuses: dict[str, Status] = {}
    errors: dict[str, str] = {}
    manifests: dict[str, dict[str, object]] = {}
    for name in topological_order(tasks, sources):
        task = by_name[name]
        if any(statuses.get(source) in ("failed", "blocked") for source in task.inputs):
            statuses[name] = "blocked"
            continue
        found = find_result(store, name, prints[name])
        if found is not None:
            statuses[name], manifests[name] = "reused", found
            continue
        try:
            inputs = {
                i: sources[i] if i in sources else load_rows(store, str(manifests[i]["output"])) for i in task.inputs
            }
            manifests[name] = run_task(store, task, inputs, prints)
            statuses[name] = "ran"
        except Exception as error:  # noqa: BLE001 - one broken task must not hide the state of the others
            statuses[name], errors[name] = "failed", str(error)
    if errors:
        return Report(statuses, errors, {}, False)
    drift = {} if max_drift is None else row_drift(store, manifests, max_drift)
    if drift:
        return Report(statuses, errors, drift, False)
    snapshot = to_bytes({name: prints[name] for name in by_name})
    if not store.exists(CURRENT) or store.read(CURRENT) != snapshot:
        commit(store, CURRENT, snapshot)
    return Report(statuses, errors, {}, True)


def row_drift(store: Store, manifests: Mapping[str, Mapping[str, object]], max_drift: float) -> dict[str, float]:
    """Provided. The drift part of run_pipeline."""
    if not store.exists(CURRENT):
        return {}
    drift = {}
    for name, fingerprint in json.loads(store.read(CURRENT)).items():
        if name not in manifests:
            continue
        old = json.loads(store.read(manifest_path(name, fingerprint)))["rows"]
        added = int(str(manifests[name]["rows"])) - old
        change = added / old if old else (math.inf if added else 0.0)
        if abs(change) > max_drift:
            drift[name] = change
    return drift


def read_dataset(store: Store, name: str) -> Rows:
    """The published rows of one task, reached through CURRENT, then the manifest, then the object. KeyError when
    nothing was published or the snapshot has no such task. A reader that needs two datasets of one version must read
    CURRENT once and follow both names from it."""
    snapshot: dict[str, str] = json.loads(store.read(CURRENT))
    manifest = json.loads(store.read(manifest_path(name, snapshot[name])))
    return load_rows(store, manifest["output"])


def lineage(store: Store, name: str, fingerprint: str) -> dict[str, str]:
    """The fingerprints of everything that the result with this fingerprint was made from, itself included: {name:
    fingerprint}, following the "inputs" of the manifests. An input without a manifest is a source. KeyError when the
    result itself has no manifest."""
    found = {name: fingerprint}
    open_nodes = [(name, fingerprint)]
    if not store.exists(manifest_path(name, fingerprint)):
        raise KeyError(manifest_path(name, fingerprint))
    while open_nodes:
        path = manifest_path(*open_nodes.pop())
        if not store.exists(path):
            continue
        for source, source_print in json.loads(store.read(path))["inputs"].items():
            if source not in found:
                found[source] = source_print
                open_nodes.append((source, source_print))
    return found


# ---------------------------------------------------------------- demo


def clean(inputs: Mapping[str, Rows], params: Mapping[str, object]) -> Rows:
    (rows,) = inputs.values()
    return [{**row, "text": " ".join(str(row["text"]).split())} for row in rows]


def merge(inputs: Mapping[str, Rows], params: Mapping[str, object]) -> Rows:
    return [row for name in sorted(inputs) for row in inputs[name]]


def main() -> None:
    days = ["raw/01", "raw/02"]
    sources: dict[str, Rows] = {day: [{"id": f"{day}-{i}", "text": f"a  b {i}"} for i in range(3)] for day in days}
    tasks = [Task(day.replace("raw", "clean"), (day,), clean, gate=Gate("id")) for day in days]
    tasks.append(Task("train", tuple(task.name for task in tasks), merge))
    store = Store()
    print(run_pipeline(store, tasks, sources).statuses)
    sources["raw/02"][0]["text"] = "changed"
    print("to run after a change of raw/02:", plan(store, tasks, sources))


if __name__ == "__main__":
    main()
