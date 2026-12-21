from collections.abc import Iterable, Mapping, Sequence

Graph = Mapping[str, Sequence[str]]


def _reachable(parents: Graph, starts: Iterable[str]) -> set[str]:
    """Every commit reachable from any of starts, the starts included. Iterative: histories are deep."""
    seen: set[str] = set()
    stack = list(starts)
    while stack:
        commit = stack.pop()
        if commit in seen:
            continue
        if commit not in parents:
            raise ValueError(f"unknown commit {commit!r}")
        seen.add(commit)
        stack.extend(parents[commit])
    return seen


def ancestors(parents: Graph, commit: str) -> set[str]:
    """Every ancestor of commit, commit included."""
    return _reachable(parents, [commit])


def is_ancestor(parents: Graph, a: str, b: str) -> bool:
    """True if a is an ancestor of b (a == b counts)."""
    if a not in parents:
        raise ValueError(f"unknown commit {a!r}")
    return a in ancestors(parents, b)


def range_commits(parents: Graph, a: str, b: str) -> set[str]:
    """`a..b`: reachable from b, not from a."""
    return ancestors(parents, b) - ancestors(parents, a)


def merge_bases(parents: Graph, a: str, b: str) -> set[str]:
    """Common ancestors of a and b that are not a proper ancestor of another common ancestor."""
    common = ancestors(parents, a) & ancestors(parents, b)
    # A common ancestor is dominated iff it is reachable from a parent of some common ancestor: one walk finds them all.
    dominated = _reachable(parents, (p for commit in common for p in parents[commit]))
    return common - dominated


if __name__ == "__main__":
    # main: A <- B <- C, exp: B <- D <- E, then F merges E into C.
    graph = {"A": [], "B": ["A"], "C": ["B"], "D": ["B"], "E": ["D"], "F": ["C", "E"]}
    print("ancestors(E)      ", sorted(ancestors(graph, "E")))  # ['A', 'B', 'D', 'E']
    print("merge base C, E   ", sorted(merge_bases(graph, "C", "E")))  # ['B']
    print("C..E              ", sorted(range_commits(graph, "C", "E")))  # ['D', 'E']
    print("C fast-forwards F?", is_ancestor(graph, "C", "F"))  # True
