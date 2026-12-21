from collections.abc import Callable, Sequence

Probe = Callable[[str], bool | None]


def first_bad(commits: Sequence[str], is_bad: Probe) -> list[str]:
    """Candidates for the first bad commit; commits[0] is known good, commits[-1] known bad."""
    if len(commits) < 2:
        raise ValueError("need a good and a bad commit")
    if is_bad(commits[0]) or not is_bad(commits[-1]):
        raise ValueError("commits[0] must be good and commits[-1] bad")
    lo, hi = 0, len(commits) - 1  # commits[lo] is good, commits[hi] is bad
    while hi - lo > 2:
        mid = (lo + hi) // 2
        if is_bad(commits[mid]):
            hi = mid
        else:
            lo = mid
    return [commits[hi]]


if __name__ == "__main__":
    history = [f"c{i:02d}" for i in range(12)]

    def demo(first_bad_index: int, untestable: frozenset[int] = frozenset()) -> None:
        calls: list[str] = []

        def probe(commit: str) -> bool | None:
            calls.append(commit)
            index = history.index(commit)
            return None if index in untestable else index >= first_bad_index

        result = first_bad(history, probe)
        print(f"first bad c{first_bad_index:02d}, untestable {sorted(untestable)}: got {result}, probed {calls}")

    demo(6)
    demo(1)
    demo(6, frozenset({5, 6}))
