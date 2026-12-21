from __future__ import annotations

import itertools
import math
import random
import signal
from collections import Counter
from collections.abc import Mapping
from typing import ClassVar

import pytest
from routes import dag_shortest_paths, path_to, shortest_paths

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


def bellman_ford(graph: dict[str, dict[str, float]], source: str) -> dict[str, float]:
    nodes = set(graph) | {v for edges in graph.values() for v in edges} | {source}
    dist = {node: math.inf for node in nodes}
    dist[source] = 0.0
    for _ in range(len(nodes) - 1):
        for u, edges in graph.items():
            for v, w in edges.items():
                dist[v] = min(dist[v], dist[u] + w)
    return {node: d for node, d in dist.items() if d < math.inf}


def check_paths(graph, source, dist, parent) -> None:
    assert set(parent) == set(dist) - {source}, "parent has an entry for every reached node except the source"
    for target, d in dist.items():
        path = path_to(parent, source, target)
        assert path is not None and path[0] == source and path[-1] == target
        length = sum(graph[u][v] for u, v in itertools.pairwise(path))
        assert length == pytest.approx(d), f"path {path} has length {length}, dist says {d}"


def random_graph(rng: random.Random, n: int, p: float, low: float, dag: bool) -> dict[str, dict[str, float]]:
    names = [f"n{i}" for i in range(n)]
    graph: dict[str, dict[str, float]] = {}
    for i, u in enumerate(names):
        targets = names[i + 1 :] if dag else names
        edges = {v: round(rng.uniform(low, 10), 2) for v in targets if v != u and rng.random() < p}
        if edges or rng.random() < 0.5:  # some nodes appear only as targets
            graph[u] = edges
    return graph


def test_small_example():
    graph = {"a": {"b": 4, "c": 1}, "c": {"b": 2, "d": 7}, "b": {"d": 1}}
    dist, parent = shortest_paths(graph, "a")
    assert dist == {"a": 0, "b": 3, "c": 1, "d": 4}
    assert path_to(parent, "a", "d") == ["a", "c", "b", "d"]
    assert path_to(parent, "a", "a") == ["a"]


def test_unreachable_and_unknown_nodes():
    graph = {"a": {"b": 1}, "c": {"a": 1}}
    dist, parent = shortest_paths(graph, "a")
    assert dist == {"a": 0, "b": 1}
    assert path_to(parent, "a", "c") is None
    assert path_to(parent, "a", "nowhere") is None
    assert shortest_paths({}, "x") == ({"x": 0}, {})


def test_against_bellman_ford():
    rng = random.Random(11)
    for _ in range(80):
        graph = random_graph(rng, rng.randrange(1, 30), rng.random() * 0.3, 0, dag=False)
        source = rng.choice(sorted(graph) or ["n0"])
        dist, parent = shortest_paths(graph, source)
        expected = bellman_ford(graph, source)
        assert dist.keys() == expected.keys()
        for node, d in expected.items():
            assert dist[node] == pytest.approx(d), f"distance to {node}"
        check_paths(graph, source, dist, parent)


def test_a_shorter_path_found_later_wins():
    graph = {"s": {"a": 1, "b": 10}, "a": {"c": 1}, "c": {"b": 1}, "b": {"t": 1}}
    dist, parent = shortest_paths(graph, "s")
    assert dist["b"] == 3 and dist["t"] == 4
    assert path_to(parent, "s", "t") == ["s", "a", "c", "b", "t"]


def test_zero_weights_and_ties():
    graph = {"s": {"a": 0, "b": 0}, "a": {"t": 1}, "b": {"t": 1}}
    dist, parent = shortest_paths(graph, "s")
    assert dist == {"s": 0, "a": 0, "b": 0, "t": 1}
    check_paths(graph, "s", dist, parent)


def test_rejects_negative_weights():
    with pytest.raises(ValueError, match="negative"):
        shortest_paths({"a": {"b": 1}, "b": {"c": -0.5}}, "a")
    with pytest.raises(ValueError, match="negative"):
        shortest_paths({"a": {"b": 1}, "x": {"y": -1}}, "a")  # not reachable, still rejected


def test_large_grid_is_fast():
    """A 300 x 300 grid: 90 000 nodes. Picking the closest node by scanning would be far too slow."""
    rng = random.Random(12)
    side = 300
    graph = {}
    for r in range(side):
        for c in range(side):
            edges = {}
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                if 0 <= r + dr < side and 0 <= c + dc < side:
                    edges[f"{r + dr},{c + dc}"] = rng.randint(1, 9)
            graph[f"{r},{c}"] = edges
    dist, parent = shortest_paths(graph, "0,0")
    assert len(dist) == side * side
    path = path_to(parent, "0,0", f"{side - 1},{side - 1}")
    assert sum(graph[u][v] for u, v in itertools.pairwise(path)) == dist[f"{side - 1},{side - 1}"]


class CountingEdges(Mapping):
    """Edges of one node that count how many times they are scanned, whatever the access path."""

    scans: ClassVar[Counter[str]] = Counter()

    def __init__(self, node: str, edges: dict[str, float]) -> None:
        self._node = node
        self._edges = edges

    def __iter__(self):
        CountingEdges.scans[self._node] += 1
        return iter(self._edges)

    def __getitem__(self, key: str) -> float:
        return self._edges[key]

    def __len__(self) -> int:
        return len(self._edges)


def test_each_node_is_settled_once():
    rng = random.Random(14)
    graph = {u: CountingEdges(u, edges) for u, edges in random_graph(rng, 300, 0.05, 0, dag=False).items()}
    CountingEdges.scans = Counter()
    shortest_paths(graph, "n0")
    worst, scans = CountingEdges.scans.most_common(1)[0]
    assert scans <= 2, (
        f"the edges of {worst} were scanned {scans} times (one check for negative weights, one relaxation at most): "
        "skip heap entries of nodes already settled"
    )


def test_wide_frontier_is_fast():
    """One node with 100 000 neighbours: the heap holds them all at once."""
    rng = random.Random(15)
    n = 100_000
    graph = {"s": {f"v{i}": rng.uniform(1, 100) for i in range(n)}}
    graph |= {f"v{i}": {"t": rng.uniform(1, 100)} for i in range(n)}
    dist, _ = shortest_paths(graph, "s")
    assert len(dist) == n + 2


def test_dag_with_negative_weights():
    graph = {"s": {"a": 2, "b": 5}, "a": {"b": -4, "t": 6}, "b": {"t": 1}}
    dist, parent = dag_shortest_paths(graph, "s")
    assert dist == {"s": 0, "a": 2, "b": -2, "t": -1}
    assert path_to(parent, "s", "t") == ["s", "a", "b", "t"]


def test_dag_against_bellman_ford():
    rng = random.Random(13)
    for _ in range(80):
        graph = random_graph(rng, rng.randrange(1, 30), rng.random() * 0.4, -5, dag=True)
        source = rng.choice(sorted(graph) or ["n0"])
        dist, parent = dag_shortest_paths(graph, source)
        expected = bellman_ford(graph, source)
        assert dist.keys() == expected.keys()
        for node, d in expected.items():
            assert dist[node] == pytest.approx(d), f"distance to {node}"
        check_paths(graph, source, dist, parent)


def test_dag_rejects_cycles():
    with pytest.raises(ValueError, match="cycle"):
        dag_shortest_paths({"a": {"b": 1}, "b": {"c": 1}, "c": {"a": 1}}, "a")


def test_dag_long_chain():
    n = 200_000
    graph = {f"{i}": {f"{i + 1}": -1.0} for i in range(n)}
    dist, parent = dag_shortest_paths(graph, "0")
    assert dist[f"{n}"] == -n
    assert len(path_to(parent, "0", f"{n}")) == n + 1
