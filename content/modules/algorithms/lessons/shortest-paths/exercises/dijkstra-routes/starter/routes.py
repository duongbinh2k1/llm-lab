"""Single-source shortest paths: Dijkstra for non-negative weights, one pass in topological order for DAGs."""

from __future__ import annotations

from collections.abc import Mapping

Graph = Mapping[str, Mapping[str, float]]  # graph[u][v] = weight of the edge u -> v


def _nodes(graph: Graph) -> set[str]:
    return set(graph) | {v for edges in graph.values() for v in edges}


def shortest_paths(graph: Graph, source: str) -> tuple[dict[str, float], dict[str, str]]:
    """Dijkstra with a heap and lazy deletion: (distance of every reachable node, parent on a shortest path)."""
    raise NotImplementedError


def path_to(parent: Mapping[str, str], source: str, target: str) -> list[str] | None:
    """The path source -> ... -> target recorded in parent, or None if target was not reached."""
    raise NotImplementedError


def dag_shortest_paths(graph: Graph, source: str) -> tuple[dict[str, float], dict[str, str]]:
    """Shortest paths in a DAG, negative weights allowed: relax edges in topological order. ValueError on a cycle."""
    raise NotImplementedError
