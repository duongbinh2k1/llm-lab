import math
import random

import pytest
from bisect_commits import first_bad


class History:
    """A linear history whose commits are bad from index `first_bad_index` on; some cannot be tested."""

    def __init__(self, n: int, first_bad_index: int, untestable: frozenset[int] = frozenset()) -> None:
        self.commits = [f"{i:04d}" for i in range(n)]
        self.first_bad_index = first_bad_index
        self.untestable = untestable
        self.calls: list[int] = []

    def is_bad(self, commit: str) -> bool | None:
        index = self.commits.index(commit)
        self.calls.append(index)
        return None if index in self.untestable else index >= self.first_bad_index

    def expected(self) -> list[str]:
        """What any correct bisect can conclude: from after the last testable good commit to the first testable bad."""
        good = max(i for i in range(self.first_bad_index) if i not in self.untestable or i == 0)
        bad = min(
            i
            for i in range(self.first_bad_index, len(self.commits))
            if i not in self.untestable or i == len(self.commits) - 1
        )
        return self.commits[good + 1 : bad + 1]

    def check_calls(self, limit: int) -> None:
        n = len(self.commits)
        assert 0 not in self.calls and n - 1 not in self.calls, "the endpoints are known: never probe them"
        assert len(self.calls) == len(set(self.calls)), f"probed the same commit twice: {self.calls}"
        assert len(self.calls) <= limit, f"{len(self.calls)} probes, at most {limit} allowed: {self.calls}"


def log_limit(n: int) -> int:
    return math.ceil(math.log2(n - 1)) if n > 2 else 0


@pytest.mark.parametrize("n", range(2, 70))
def test_finds_the_first_bad_commit_for_every_position(n):
    for first in range(1, n):
        history = History(n, first)
        assert first_bad(history.commits, history.is_bad) == [history.commits[first]], (n, first)
        history.check_calls(log_limit(n))


def test_long_history_needs_few_probes():
    history = History(301, 137)
    assert first_bad(history.commits, history.is_bad) == [history.commits[137]]
    history.check_calls(9)


def test_needs_a_good_and_a_bad_commit():
    with pytest.raises(ValueError):
        first_bad(["only"], lambda _: True)


def test_untestable_first_bad_commit_is_reported_as_a_candidate():
    history = History(12, 6, frozenset({5, 6}))
    assert first_bad(history.commits, history.is_bad) == history.commits[5:8]
    history.check_calls(log_limit(12) + 3)


def test_skipping_a_middle_commit_still_finds_the_answer():
    history = History(16, 11, frozenset({7, 8}))
    assert first_bad(history.commits, history.is_bad) == [history.commits[11]]
    history.check_calls(log_limit(16) + 3)


def test_everything_untestable():
    history = History(6, 3, frozenset({1, 2, 3, 4}))
    assert first_bad(history.commits, history.is_bad) == history.commits[1:6]
    history.check_calls(4)


def test_random_histories_with_untestable_commits():
    rng = random.Random(5)
    for _ in range(300):
        n = rng.randrange(3, 80)
        first = rng.randrange(1, n)
        untestable = frozenset(i for i in range(1, n - 1) if rng.random() < 0.2)
        history = History(n, first, untestable)
        assert first_bad(history.commits, history.is_bad) == history.expected(), (n, first, sorted(untestable))
        history.check_calls(log_limit(n) + len(untestable) + 1)
