from collections.abc import Callable, Sequence

Probe = Callable[[str], bool | None]


def first_bad(commits: Sequence[str], is_bad: Probe) -> list[str]:
    """Candidates for the first bad commit; commits[0] is known good, commits[-1] known bad."""
    if len(commits) < 2:
        raise ValueError("need a good and a bad commit")
    lo, hi = 0, len(commits) - 1  # commits[lo] is good, commits[hi] is bad: the endpoints are never probed
    skipped: set[int] = set()
    while True:
        untested = [i for i in range(lo + 1, hi) if i not in skipped]
        if not untested:
            # Everything strictly between lo and hi was skipped: any of them, or hi, may be the first bad.
            return list(commits[lo + 1 : hi + 1])
        middle = (lo + hi) // 2
        mid = min(untested, key=lambda i: (abs(i - middle), i))
        verdict = is_bad(commits[mid])
        if verdict is None:
            skipped.add(mid)
        elif verdict:
            hi = mid
        else:
            lo = mid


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
