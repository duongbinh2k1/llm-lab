"""Single-source shortest paths: Dijkstra for non-negative weights, one pass in topological order for DAGs."""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Mapping

Graph = Mapping[str, Mapping[str, float]]  # graph[u][v] = weight of the edge u -> v


def _nodes(graph: Graph) -> set[str]:
    return set(graph) | {v for edges in graph.values() for v in edges}


def shortest_paths(graph: Graph, source: str) -> tuple[dict[str, float], dict[str, str]]:
    """Dijkstra with a heap and lazy deletion: (distance of every reachable node, parent on a shortest path)."""
    for u, edges in graph.items():
        for v, weight in edges.items():
            if weight < 0:
                raise ValueError(f"negative weight {weight} on {u} -> {v}: Dijkstra needs weights >= 0")
    dist = {source: 0.0}
    parent: dict[str, str] = {}
    done: set[str] = set()
    tie = itertools.count()  # equal distances never fall through to comparing node names
    heap = [(0.0, next(tie), source)]
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in done:  # a stale entry: u was already settled with a shorter distance
            continue
        done.add(u)
        for v, weight in graph.get(u, {}).items():
            candidate = d + weight
            if candidate < dist.get(v, float("inf")):
                dist[v] = candidate
                parent[v] = u
                heapq.heappush(heap, (candidate, next(tie), v))
    return dist, parent


def path_to(parent: Mapping[str, str], source: str, target: str) -> list[str] | None:
    """The path source -> ... -> target recorded in parent, or None if target was not reached."""
    if target != source and target not in parent:
        return None
    path = [target]
    while path[-1] != source:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def dag_shortest_paths(graph: Graph, source: str) -> tuple[dict[str, float], dict[str, str]]:
    """Shortest paths in a DAG, negative weights allowed: relax edges in topological order. ValueError on a cycle."""
    nodes = _nodes(graph)
    waiting = dict.fromkeys(nodes, 0)
    for edges in graph.values():
        for v in edges:
            waiting[v] += 1
    ready = sorted((u for u in nodes if waiting[u] == 0), reverse=True)  # deterministic order
    order: list[str] = []
    while ready:
        u = ready.pop()
        order.append(u)
        for v in graph.get(u, {}):
            waiting[v] -= 1
            if waiting[v] == 0:
                ready.append(v)
    if len(order) < len(nodes):
        raise ValueError("the graph has a cycle")
    dist = {source: 0.0}
    parent: dict[str, str] = {}
    for u in order:
        if u not in dist:
            continue
        for v, weight in graph.get(u, {}).items():
            candidate = dist[u] + weight
            if candidate < dist.get(v, float("inf")):
                dist[v] = candidate
                parent[v] = u
    return dist, parent
