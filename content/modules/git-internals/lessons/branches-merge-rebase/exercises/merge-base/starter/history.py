from collections.abc import Mapping, Sequence

Graph = Mapping[str, Sequence[str]]


def ancestors(parents: Graph, commit: str) -> set[str]:
    """Every ancestor of commit, commit included."""
    raise NotImplementedError


def is_ancestor(parents: Graph, a: str, b: str) -> bool:
    """True if a is an ancestor of b (a == b counts)."""
    raise NotImplementedError


def range_commits(parents: Graph, a: str, b: str) -> set[str]:
    """`a..b`: reachable from b, not from a."""
    raise NotImplementedError


def merge_bases(parents: Graph, a: str, b: str) -> set[str]:
    """Common ancestors of a and b that are not a proper ancestor of another common ancestor."""
    raise NotImplementedError


if __name__ == "__main__":
    # main: A <- B <- C, exp: B <- D <- E, then F merges E into C.
    graph = {"A": [], "B": ["A"], "C": ["B"], "D": ["B"], "E": ["D"], "F": ["C", "E"]}
    print("ancestors(E)      ", sorted(ancestors(graph, "E")))  # ['A', 'B', 'D', 'E']
    print("merge base C, E   ", sorted(merge_bases(graph, "C", "E")))  # ['B']
    print("C..E              ", sorted(range_commits(graph, "C", "E")))  # ['D', 'E']
    print("C fast-forwards F?", is_ancestor(graph, "C", "F"))  # True
