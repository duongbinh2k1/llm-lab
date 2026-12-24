import json
import math
import random
import re
from collections import Counter

import pytest
from pipeline import (
    CURRENT,
    Gate,
    Task,
    check_rows,
    commit,
    digest,
    find_result,
    fingerprints,
    lineage,
    load_rows,
    manifest_path,
    plan,
    read_dataset,
    run_pipeline,
    run_task,
    save_rows,
    to_bytes,
    topological_order,
)
from store import Crash, Store

DAYS = ("01", "02")
CLEAN, TRAIN, STATS = ("clean/01", "clean/02"), "train", "stats"


def raw(count=4, extra=0):
    """Two partitions; each has count good rows and a repeated id."""
    sources = {f"raw/{day}": [{"id": f"{day}-{i}", "text": f"t{i}", "n": i} for i in range(count)] for day in DAYS}
    for rows in sources.values():
        rows.append(dict(rows[0]))
    sources["raw/02"] += [{"id": f"new-{i}", "text": "x", "n": 1} for i in range(extra)]
    return sources


class Graph:
    """clean/01 and clean/02, then train, then stats. Counts how often each task body runs."""

    def __init__(self, sources=None, version="1", min_n=0, max_bad_rate=0.5, broken=()):
        self.sources = raw() if sources is None else sources
        self.version, self.min_n, self.max_bad_rate, self.broken = version, min_n, max_bad_rate, broken
        self.calls = Counter()

    def body(self, name, function):
        def run(inputs, params):
            self.calls[name] += 1
            if name in self.broken:
                raise RuntimeError(f"{name} is broken")
            return function(inputs, params)

        return run

    @property
    def tasks(self):
        gate = Gate("id", {"n": (0, 100)}, max_bad_rate=self.max_bad_rate)
        clean = [
            Task(f"clean/{day}", (f"raw/{day}",), self.body(f"clean/{day}", keep_large), self.version,
                 {"min_n": self.min_n}, gate)
            for day in DAYS
        ]  # fmt: skip
        merge = Task(TRAIN, CLEAN, self.body(TRAIN, lambda inputs, _: [r for name in CLEAN for r in inputs[name]]))
        count = Task(STATS, (TRAIN,), self.body(STATS, lambda inputs, _: [{"rows": len(inputs[TRAIN])}]))
        return [count, merge, *clean]

    def run(self, store, **options):
        return run_pipeline(store, self.tasks, self.sources, **options)


def keep_large(inputs, params):
    (rows,) = inputs.values()
    return [row for row in rows if row["n"] >= params["min_n"]]


def crash_at(step):
    """A hook that kills the process at the given moment, counted from 0, and the list of the moments seen."""
    seen = []

    def hook(moment, path):
        seen.append((moment, path))
        if len(seen) == step + 1:
            raise Crash(f"{moment} {path}")

    return hook, seen


def record_moments(files, graph):
    hook, seen = crash_at(-1)
    graph.run(Store(files, hook))
    return seen


def finished():
    """A store after one complete run, and the graph that ran."""
    store, graph = Store(), Graph()
    assert graph.run(store).published
    return store, graph


# ---------------------------------------------------------------- commit
def test_commit_never_shows_a_part_of_the_data():
    for step in range(5):
        hook, _ = crash_at(step)
        files = {"a": b"old value"}
        with pytest.raises(Crash):
            commit(Store(files, hook), "a", b"new longer value")
        assert files["a"] == (b"new longer value" if step == 4 else b"old value"), f"crash at moment {step}"


def test_commit_replaces_what_an_earlier_crash_left():
    files = {"tmp/a": b"half"}
    commit(Store(files), "a", b"whole")
    assert files == {"a": b"whole"}


# ---------------------------------------------------------------- topological_order
def node(name, *inputs):
    return Task(name, inputs, lambda inputs, params: [])


def test_topological_order_takes_the_smallest_ready_name():
    tasks = [node("z"), node("b", "z", "src"), node("a", "b"), node("c", "src"), node("d", "z", "c")]
    assert topological_order(tasks, {"src": []}) == ["c", "z", "b", "a", "d"]
    assert topological_order([], {}) == []


def test_topological_order_agrees_with_the_definition_on_random_graphs():
    rng = random.Random(1)
    for _ in range(20):
        names = [f"t{i:02d}" for i in rng.sample(range(100), 25)]
        needs = {name: rng.sample(names[:i], min(i, rng.randrange(3))) for i, name in enumerate(names)}
        expected = []
        while len(expected) < len(names):
            expected.append(min(n for n in names if n not in expected and set(needs[n]) <= set(expected)))
        assert topological_order([node(name, *needs[name]) for name in reversed(names)], {}) == expected


def test_topological_order_names_the_tasks_of_a_cycle():
    tasks = [node("ok"), node("p", "q"), node("q", "p", "ok"), node("after", "q")]
    with pytest.raises(ValueError) as error:
        topological_order(tasks, {})
    words = set(re.findall(r"\w+", str(error.value)))
    assert {"p", "q", "after"} <= words and "ok" not in words


@pytest.mark.parametrize(
    ("tasks", "sources"),
    [
        ([node("a"), node("a")], {}),
        ([node("a")], {"a": []}),
        ([node("a", "missing")], {}),
        ([node("a", "a")], {}),
    ],
)
def test_topological_order_rejects_a_bad_graph(tasks, sources):
    with pytest.raises(ValueError):
        topological_order(tasks, sources)


def test_topological_order_accepts_the_same_input_twice_and_a_long_chain():
    assert topological_order([node("a"), node("b", "a", "a")], {}) == ["a", "b"]
    chain = [node("t0000")] + [node(f"t{i:04d}", f"t{i - 1:04d}") for i in range(1, 1200)]
    assert topological_order(chain[::-1], {}) == [task.name for task in chain]


# ---------------------------------------------------------------- fingerprints
def changed(before, after):
    return {name for name in before if before[name] != after[name]}


def test_fingerprints_follow_the_recipe():
    task = Task("t", ("src",), keep_large, "3", {"min_n": 2}, Gate("id"))
    prints = fingerprints([task], {"src": [{"id": 1}]})
    assert prints["src"] == digest(b'[{"id":1}]')
    definition = {"name": "t", "version": "3", "params": {"min_n": 2}, "inputs": {"src": prints["src"]}}
    assert prints["t"] == digest(to_bytes({**definition, "gate": ["id", [], [], 0.0]}))


def test_fingerprints_change_exactly_downstream():
    base = fingerprints(Graph().tasks, raw())
    downstream = {TRAIN, STATS}
    assert changed(base, fingerprints(Graph().tasks, raw(extra=1))) == {"raw/02", "clean/02", *downstream}
    assert changed(base, fingerprints(Graph(version="2").tasks, raw())) == {*CLEAN, *downstream}
    assert changed(base, fingerprints(Graph(min_n=1).tasks, raw())) == {*CLEAN, *downstream}
    assert changed(base, fingerprints(Graph(max_bad_rate=0.4).tasks, raw())) == {*CLEAN, *downstream}


def test_fingerprints_ignore_the_order_of_keys_and_tasks():
    rows = {day: [dict(reversed(list(row.items()))) for row in part] for day, part in raw().items()}
    assert fingerprints(Graph().tasks[::-1], rows) == fingerprints(Graph().tasks, raw())


def test_fingerprints_see_the_order_of_the_rows():
    first, second = [fingerprints([], {"s": rows}) for rows in ([{"id": 1}, {"id": 2}], [{"id": 2}, {"id": 1}])]
    assert first != second


def test_fingerprints_see_the_order_of_the_ranges_and_accept_an_open_range():
    gates = [Gate("id", {"a": (0, math.inf), "b": (0, 1)}), Gate("id", {"b": (0, 1), "a": (0, math.inf)})]
    first, second = [fingerprints([Task("t", (), keep_large, gate=gate)], {})["t"] for gate in gates]
    assert first != second


# ---------------------------------------------------------------- check_rows
def test_check_rows_splits_rows_by_the_first_reason():
    rows = [
        {"id": "a", "n": 1},
        {"n": 1},
        {"id": None, "n": 99},
        {"id": "a", "n": 99},
        {"id": "b", "n": 11},
        {"id": "b", "n": 10},  # the bad row with this key does not count as its first use
        {"id": "c", "n": 5, "m": 7},
        {"id": "d"},
        {"id": "e", "n": None},
    ]
    result = check_rows(rows, Gate("id", {"n": (0, 10), "m": (0, 1)}, max_bad_rate=0.8))
    assert result.accepted == [rows[i] for i in (0, 5, 7, 8)]
    assert result.quarantined == [
        {"row": rows[1], "reason": "no key"},
        {"row": rows[2], "reason": "no key"},
        {"row": rows[3], "reason": "duplicate key"},
        {"row": rows[4], "reason": "n out of range"},
        {"row": rows[6], "reason": "m out of range"},
    ]
    assert tuple(result.problems) == ()


def test_check_rows_compares_keys_as_json():
    rows = [{"id": key} for key in (1, "1", True, [1], {"a": 1, "b": 2}, [1], {"b": 2, "a": 1})]
    result = check_rows(rows, Gate("id", max_bad_rate=0.3))
    assert result.accepted == rows[:5] and not result.problems


def test_check_rows_takes_a_number_that_is_not_finite_for_no_key():
    result = check_rows([{"id": 0.5}, {"id": math.nan}, {"id": -math.inf}], Gate("id", max_bad_rate=0.7))
    assert result.accepted == [{"id": 0.5}]
    assert [bad["reason"] for bad in result.quarantined] == ["no key", "no key"]


def test_check_rows_takes_the_ranges_in_their_order():
    result = check_rows([{"id": 1, "z": 9, "a": 9}], Gate("id", {"z": (0, 1), "a": (0, 1)}))
    assert result.quarantined[0]["reason"] == "z out of range"


@pytest.mark.parametrize("value", [-0.001, 1.001, math.nan, math.inf, "0.5", "", True, False, [0.5]])
def test_check_rows_rejects_values_outside_the_range(value):
    rows = [{"id": 1, "x": value}, {"id": 2, "x": 0}, {"id": 3, "x": 1.0}]
    result = check_rows(rows, Gate("id", {"x": (0, 1)}, max_bad_rate=0.5))
    assert [row["id"] for row in result.accepted] == [2, 3]
    assert result.quarantined[0]["reason"] == "x out of range"


def test_check_rows_blocks_above_the_budget_but_not_at_it():
    rows = [{"id": i} for i in range(9)] + [{"id": None}]
    assert not check_rows(rows, Gate("id", max_bad_rate=0.1)).problems
    assert tuple(check_rows(rows, Gate("id", max_bad_rate=0.09)).problems) == ("too many bad rows",)
    assert tuple(check_rows(rows, Gate("id")).problems) == ("too many bad rows",)


@pytest.mark.parametrize("bad", [29, 57, 58])  # bad / 100 * 100 is less than bad in floating point
def test_check_rows_divides_so_that_the_limit_itself_passes(bad):
    rows = [{"id": i} for i in range(100 - bad)] + [{"id": None}] * bad
    assert not check_rows(rows, Gate("id", max_bad_rate=bad / 100)).problems
    rows = [{"id": i, "x": None if i < bad else 0} for i in range(100)]
    assert not check_rows(rows, Gate("id", max_null_rate={"x": bad / 100})).problems


def test_check_rows_null_rate_counts_missing_and_null_in_accepted_rows():
    rows = [{"id": 1, "x": 0}, {"id": 2, "x": None}, {"id": 3}, {"id": 4, "x": 1}, {"id": None}]
    assert not check_rows(rows, Gate("id", max_null_rate={"x": 0.5}, max_bad_rate=1)).problems
    gate = Gate("id", max_null_rate={"y": 0.9, "x": 0.45}, max_bad_rate=0.1)
    problems = ("too many bad rows", "too many nulls in y", "too many nulls in x")
    assert tuple(check_rows(rows, gate).problems) == problems


def test_check_rows_without_accepted_rows():
    gate = Gate("id", max_null_rate={"x": 0.0}, max_bad_rate=1.0)
    assert tuple(check_rows([], gate).problems) == ("no rows",)
    assert tuple(check_rows([{"x": 1}], gate).problems) == ("no rows",)
    assert tuple(check_rows([{"x": 1}], Gate("id", max_bad_rate=0.5)).problems) == ("no rows", "too many bad rows")


# ---------------------------------------------------------------- objects and manifests
def test_save_rows_names_an_object_by_its_content_and_writes_it_once():
    store = Store()
    name = save_rows(store, [{"b": 1, "a": "é"}])
    assert store.files == {f"objects/{name}": b'[{"a":"\\u00e9","b":1}]'}
    assert name == digest(store.files[f"objects/{name}"])
    hook, seen = crash_at(-1)
    assert save_rows(Store(store.files, hook), [{"a": "é", "b": 1}]) == name and seen == []


def test_run_task_writes_the_manifest_last():
    hook, seen = crash_at(-1)
    store = Store(hook=hook)
    task = Graph().tasks[2]
    prints = fingerprints([task], {"raw/01": raw()["raw/01"]})
    manifest = run_task(store, task, {"raw/01": raw()["raw/01"]}, prints)
    path = manifest_path("clean/01", prints["clean/01"])
    assert store.files[path] == to_bytes(manifest)
    assert seen[-1] == ("after rename", path)
    assert manifest == {
        "task": "clean/01",
        "fingerprint": prints["clean/01"],
        "inputs": {"raw/01": prints["raw/01"]},
        "rows": 4,
        "output": digest(to_bytes(raw()["raw/01"][:4])),
        "quarantine": digest(to_bytes([{"row": raw()["raw/01"][4], "reason": "duplicate key"}])),
    }
    assert set(store.files) == {path, f"objects/{manifest['output']}", f"objects/{manifest['quarantine']}"}


def test_run_task_without_bad_rows_has_no_quarantine():
    same_key, distinct = [{"id": 1, "n": 1}] * 2, [{"id": 1, "n": 1}, {"id": 2, "n": 1}]
    for rows, gate in [(same_key, None), (distinct, Gate("id"))]:
        task = Task("t", ("src",), keep_large, params={"min_n": 0}, gate=gate)
        manifest = run_task(Store(), task, {"src": rows}, fingerprints([task], {"src": rows}))
        assert manifest["quarantine"] is None and manifest["rows"] == 2


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, "nan"])
def test_a_quarantined_row_that_json_cannot_hold_can_be_read_back(value):
    store = Store()
    gate = Gate("id", {"x": (0, 1)}, max_bad_rate=0.5)
    task = Task("t", (), lambda inputs, params: [{"id": 1, "x": 0}, {"id": 2, "x": value}], gate=gate)
    assert run_pipeline(store, [task], {}).published
    (bad,) = load_rows(store, find_result(store, "t", fingerprints([task], {})["t"])["quarantine"])
    assert bad["reason"] == "x out of range" and bad["row"]["id"] == 2
    stored = bad["row"]["x"]
    assert stored == "nan" if value == "nan" else repr(float(stored["float"])) == repr(value)


def test_half_a_surrogate_pair_is_kept_in_good_and_in_bad_rows():
    half = json.loads('"\\ud83d"')  # what a cut emoji looks like after json.loads
    rows = [{"id": 1, "x": 0, "t": half}, {"id": 2, "x": 9, "t": half}]
    task = Task("t", ("s",), lambda inputs, _: inputs["s"], gate=Gate("id", {"x": (0, 1)}, max_bad_rate=0.5))
    store = Store()
    assert run_pipeline(store, [task], {"s": rows}).published
    manifest = find_result(store, "t", fingerprints([task], {"s": rows})["t"])
    assert read_dataset(store, "t") == rows[:1]
    assert load_rows(store, manifest["quarantine"]) == [{"row": rows[1], "reason": "x out of range"}]


@pytest.mark.parametrize(
    "result", [None, {"id": 1}, {}, "rows", ({"id": 1},), [1, 2], [{"id": 1}, 2], [{"id": 1, "x": math.nan}]]
)
def test_a_task_whose_result_cannot_be_stored_fails_and_writes_nothing(result):
    store = Store()
    report = run_pipeline(store, [Task("t", (), lambda inputs, params: result)], {})
    assert report.statuses == {"t": "failed"} and store.files == {}


def test_run_task_writes_nothing_when_a_good_row_beside_a_bad_one_cannot_be_stored():
    store = Store()
    rows = [{"id": 1, "x": math.nan}, {"id": 1}]
    task = Task("t", (), lambda inputs, params: rows, gate=Gate("id", max_bad_rate=0.5))
    with pytest.raises(ValueError):
        run_task(store, task, {}, fingerprints([task], {}))
    assert store.files == {}


def test_run_task_raises_type_error_for_a_result_that_is_not_a_list_of_dicts():
    for result in (None, ({"id": 1},), [{"id": 1}, 2]):
        task = Task("t", (), lambda inputs, params, result=result: result)
        with pytest.raises(TypeError):
            run_task(Store(), task, {}, fingerprints([task], {}))


def test_run_task_writes_nothing_when_the_gate_blocks():
    store, rows = Store(), {"src": [{"id": 1}, {"id": 1}]}
    task = Task("t", ("src",), lambda inputs, _: inputs["src"], gate=Gate("id", max_null_rate={"x": 0.0}))
    with pytest.raises(ValueError) as error:
        run_task(store, task, rows, fingerprints([task], rows))
    assert str(error.value) == "too many bad rows; too many nulls in x"
    assert store.files == {}


def test_run_task_gives_the_body_its_own_copies():
    def greedy(inputs, params):
        inputs["src"][0]["id"] = "changed"
        inputs["src"].clear()
        params["list"].append(1)
        return []

    rows, params = {"src": [{"id": "a"}]}, {"list": []}
    task = Task("t", ("src",), greedy, params=params)
    run_task(Store(), task, rows, fingerprints([task], rows))
    assert rows == {"src": [{"id": "a"}]} and params == {"list": []}


def test_find_result_needs_the_manifest_and_every_object_it_names():
    store, graph = finished()
    prints = fingerprints(graph.tasks, graph.sources)
    manifest = find_result(store, "clean/01", prints["clean/01"])
    assert manifest["rows"] == 4
    assert find_result(store, "clean/01", "other") is None
    for key in ("output", "quarantine"):
        files = {path: data for path, data in store.files.items() if path != f"objects/{manifest[key]}"}
        assert find_result(Store(files), "clean/01", prints["clean/01"]) is None


# ---------------------------------------------------------------- run_pipeline without crashes
def test_first_run_publishes_every_task():
    store, graph = finished()
    assert graph.calls == dict.fromkeys([*CLEAN, TRAIN, STATS], 1)
    assert json.loads(store.files[CURRENT]).keys() == {*CLEAN, TRAIN, STATS}
    assert read_dataset(store, STATS) == [{"rows": 8}]
    assert not [path for path in store.files if path.startswith("tmp/")]


def test_second_run_reuses_everything_and_writes_nothing():
    store, _ = finished()
    graph = Graph()
    hook, seen = crash_at(-1)
    report = graph.run(Store(store.files, hook))
    assert set(report.statuses.values()) == {"reused"} and report.published
    assert not graph.calls and seen == []


def test_backfill_of_one_partition_leaves_the_other_alone():
    store, _ = finished()
    graph = Graph(raw(extra=2))
    assert plan(store, graph.tasks, graph.sources) == ["clean/02", TRAIN, STATS]
    assert not graph.calls
    report = graph.run(store)
    assert report.statuses == {"clean/01": "reused", "clean/02": "ran", TRAIN: "ran", STATS: "ran"}
    assert read_dataset(store, STATS) == [{"rows": 10}]
    assert plan(store, graph.tasks, graph.sources) == []


def test_lost_object_runs_its_own_task_and_no_other():
    store, _ = finished()
    graph = Graph()
    prints = fingerprints(graph.tasks, graph.sources)
    del store.files[f"objects/{find_result(store, 'clean/01', prints['clean/01'])['output']}"]
    assert plan(store, graph.tasks, graph.sources) == ["clean/01"]
    assert graph.run(store).published and graph.calls == {"clean/01": 1}


def test_a_removed_task_leaves_the_snapshot():
    store, graph = finished()
    run_pipeline(store, graph.tasks[1:], graph.sources)
    assert json.loads(store.files[CURRENT]).keys() == {*CLEAN, TRAIN}


def test_going_back_to_an_old_version_runs_nothing():
    store, _ = finished()
    before = dict(store.files)
    Graph(min_n=2).run(store)
    graph = Graph()
    assert graph.run(store).published and not graph.calls
    assert store.files[CURRENT] == before[CURRENT]
    assert before.items() <= store.files.items()


def test_failure_blocks_what_depends_on_it_and_nothing_else():
    store, _ = finished()
    before = store.files[CURRENT]
    graph = Graph(version="2", broken=("clean/01",))
    report = graph.run(store)
    assert report.statuses == {"clean/01": "failed", "clean/02": "ran", TRAIN: "blocked", STATS: "blocked"}
    assert report.errors == {"clean/01": "clean/01 is broken"} and not report.published
    assert store.files[CURRENT] == before
    fixed = Graph(version="2")
    assert fixed.run(store).published and "clean/02" not in fixed.calls


def test_a_finished_task_behind_a_failed_one_is_blocked():
    store, _ = finished()
    snapshot = json.loads(store.files[CURRENT])
    del store.files[f"objects/{find_result(store, 'clean/01', snapshot['clean/01'])['output']}"]
    report = Graph(broken=("clean/01",)).run(store)
    assert report.statuses == {"clean/01": "failed", "clean/02": "reused", TRAIN: "blocked", STATS: "blocked"}


def test_any_exception_of_a_task_is_a_failure():
    def fail(inputs, params):
        raise KeyError("text")

    report = run_pipeline(Store(), [Task("a", (), fail), Task("b", (), lambda inputs, params: [])], {})
    assert report.statuses == {"a": "failed", "b": "ran"} and report.errors == {"a": "'text'"}


def test_gate_failure_is_reported_like_any_failure():
    store = Store()
    report = Graph(max_bad_rate=0.1).run(store)
    assert report.errors == dict.fromkeys(CLEAN, "too many bad rows")
    assert report.statuses[TRAIN] == "blocked" and store.files == {}


def test_damaged_object_fails_the_task_that_reads_it():
    store, graph = finished()
    snapshot = json.loads(store.files[CURRENT])
    manifest = find_result(store, "clean/01", snapshot["clean/01"])
    store.files[f"objects/{manifest['output']}"] = b"[]"
    del store.files[manifest_path(TRAIN, snapshot[TRAIN])]
    report = graph.run(store)
    assert report.statuses[TRAIN] == "failed" and not report.published
    with pytest.raises(ValueError):
        read_dataset(store, "clean/01")


def test_bad_graph_is_an_error_before_any_work():
    store, graph = Store(), Graph()
    with pytest.raises(ValueError):
        run_pipeline(store, [*graph.tasks, node("lost", "nowhere")], graph.sources)
    assert store.files == {} and not graph.calls


def test_inputs_are_not_modified():
    graph = Graph()
    graph.run(Store())
    assert graph.sources == raw()


# ---------------------------------------------------------------- drift
def test_drift_stops_the_publication_until_someone_accepts_it():
    store, _ = finished()
    before = store.files[CURRENT]
    graph = Graph(raw(extra=6))  # clean/02 goes from 4 to 10 rows, train from 8 to 14
    report = graph.run(store, max_drift=0.7)
    assert report.drift == pytest.approx({"clean/02": 1.5, TRAIN: 0.75})
    assert not report.published and store.files[CURRENT] == before
    calls = graph.calls.copy()
    again = graph.run(store, max_drift=0.7)  # everything is reused now, and still nobody has looked
    assert again.drift == report.drift and not again.published and store.files[CURRENT] == before
    report = graph.run(store)
    assert report.published and graph.calls == calls and read_dataset(store, STATS) == [{"rows": 14}]


def test_drift_needs_an_earlier_snapshot_and_a_change_above_the_limit():
    assert Graph().run(Store(), max_drift=0.0).published
    store, _ = finished()
    report = Graph(raw(extra=2)).run(store, max_drift=0.5)  # 4 to 6 rows is exactly the limit
    assert report.published and not report.drift


def test_drift_divides_and_treats_every_row_after_none_as_a_change():
    for old, new, limit, drift in [
        (100, 129, 0.29, {}),
        (100, 71, 0.29, {}),
        (0, 0, 0.0, {}),
        (0, 1, 9.0, {"t": math.inf}),
    ]:
        store = Store()
        for count, max_drift in [(old, None), (new, limit)]:
            sources = {"s": [{"id": i} for i in range(count)]}
            report = run_pipeline(store, [Task("t", ("s",), lambda inputs, _: inputs["s"])], sources, max_drift)
        assert report.drift == drift and report.published == (not drift)


def test_drift_limit_of_zero_allows_no_change():
    store, _ = finished()
    report = Graph(raw(extra=1)).run(store, max_drift=0.0)
    assert not report.published and set(report.drift) == {"clean/02", TRAIN}
    failed = Graph(raw(extra=2), broken=(TRAIN,)).run(store, max_drift=0.0)
    assert failed.errors and failed.drift == {}


# ---------------------------------------------------------------- crashes
def published_rows(files):
    return {name: read_dataset(Store(files), name) for name in (*CLEAN, TRAIN, STATS)}


def test_first_run_can_die_at_any_moment():
    expected, _ = finished()
    moments = record_moments({}, Graph())
    assert len(moments) >= 30
    for step in range(len(moments)):
        files = {}
        hook, _ = crash_at(step)
        with pytest.raises(Crash):
            Graph().run(Store(files, hook))
        assert (CURRENT in files) == (step == len(moments) - 1), f"crash {moments[step]}"
        assert Graph().run(Store(files)).published
        assert files == expected.files, f"the state after a crash {moments[step]} and a second run differs"


def test_update_shows_the_old_or_the_new_version_at_any_moment():
    store, _ = finished()
    old_files, new_sources = dict(store.files), raw(extra=2)
    old = published_rows(old_files)
    final = dict(old_files)
    moments = record_moments(final, Graph(new_sources))
    new = published_rows(final)
    for step in range(len(moments)):
        files = dict(old_files)
        hook, _ = crash_at(step)
        with pytest.raises(Crash):
            Graph(new_sources).run(Store(files, hook))
        assert published_rows(files) == (new if step == len(moments) - 1 else old), f"crash {moments[step]}"
        assert Graph(new_sources).run(Store(files)).published
        assert files == final, f"the state after a crash {moments[step]} and a second run differs"


def test_finished_tasks_do_not_run_again_after_a_crash():
    moments = record_moments({}, Graph())
    for step in range(len(moments)):
        files = {}
        hook, _ = crash_at(step)
        first, second = Graph(), Graph()
        with pytest.raises(Crash):
            first.run(Store(files, hook))
        done = {path.rpartition("/")[0].removeprefix("manifests/") for path in files if path.startswith("manifests/")}
        second.run(Store(files))
        assert set(second.calls) == {*CLEAN, TRAIN, STATS} - done, f"crash {moments[step]}"


def test_many_crashes_in_a_row_still_end_in_the_same_state():
    expected, _ = finished()
    files, crashes = {}, 0
    while CURRENT not in files:
        hook, _ = crash_at(6)
        try:
            Graph().run(Store(files, hook))
        except Crash:
            crashes += 1
        assert crashes < 100, "no progress between crashes"
    assert crashes > 3 and files == expected.files


# ---------------------------------------------------------------- reading
def test_read_dataset_before_publication_and_for_an_unknown_name():
    store, _ = finished()
    for files, name in [({}, TRAIN), (store.files, "raw/01")]:
        with pytest.raises(KeyError):
            read_dataset(Store(files), name)


def test_lineage_leads_back_to_the_sources_of_an_old_version():
    store, graph = finished()
    prints = fingerprints(graph.tasks, graph.sources)
    Graph(raw(extra=2)).run(store)
    assert lineage(store, STATS, prints[STATS]) == prints
    assert lineage(store, "clean/02", prints["clean/02"]) == {k: prints[k] for k in ("clean/02", "raw/02")}
    with pytest.raises(KeyError):
        lineage(store, STATS, "unknown")


def test_load_rows_returns_what_save_rows_kept():
    store, rows = Store(), [{"id": 1, "x": [1.5, None, "é"]}]
    assert load_rows(store, save_rows(store, rows)) == rows
