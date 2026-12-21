from __future__ import annotations

import functools
import random
import signal
import tracemalloc

import pytest
from edits import Op, align, distance, wer

TEST_TIME_LIMIT_S = 30


def _too_slow(signum: int, frame: object) -> None:
    raise TimeoutError(f"still running after {TEST_TIME_LIMIT_S} s")


@pytest.fixture(autouse=True)
def time_limit():
    previous = signal.signal(signal.SIGALRM, _too_slow)
    signal.alarm(TEST_TIME_LIMIT_S)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


def reference_distance(a, b) -> int:
    """The recursive definition, memoized: obviously right, fine for short inputs."""

    @functools.cache
    def d(i: int, j: int) -> int:
        if i == 0 or j == 0:
            return i + j
        return min(d(i - 1, j) + 1, d(i, j - 1) + 1, d(i - 1, j - 1) + (a[i - 1] != b[j - 1]))

    return d(len(a), len(b))


def random_pair(rng: random.Random) -> tuple[str, str]:
    alphabet = "ab" if rng.random() < 0.5 else "abcdef"
    a = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 12)))
    b = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 12)))
    return a, b


def apply(ops: list[Op], a) -> list:
    out, i = [], 0
    for op in ops:
        if op.kind in ("equal", "sub", "del"):
            assert i < len(a) and a[i] == op.a, f"{op} does not match a[{i}]"
            i += 1
        if op.kind in ("equal", "sub", "ins"):
            out.append(op.b)
        if op.kind in ("equal", "sub"):
            assert (op.a == op.b) == (op.kind == "equal"), f"{op}: equal means same items, sub means different"
    assert i == len(a), "the script must consume all of a"
    return out


def test_known_distances():
    assert distance("kitten", "sitting") == 3
    assert distance("flaw", "lawn") == 2
    assert distance("", "abc") == 3 and distance("abc", "") == 3 and distance("", "") == 0
    assert distance("same", "same") == 0
    assert distance(["the", "cat"], ["a", "cat"]) == 1


def test_against_reference():
    rng = random.Random(21)
    for _ in range(400):
        a, b = random_pair(rng)
        assert distance(a, b) == reference_distance(a, b), (a, b)
        assert distance(b, a) == distance(a, b)


def test_memory_is_linear_in_the_shorter_input():
    rng = random.Random(22)
    long = [rng.randrange(1000) for _ in range(8_000)]
    short = [rng.randrange(1000) for _ in range(40)]
    for a, b in ((long, short), (short, long)):
        tracemalloc.start()
        result = distance(a, b)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert result >= len(long) - len(short)
        assert peak < 100_000, (
            f"peak {peak / 1e6:.1f} MB: keep two rows, each as long as the SHORTER input (41 cells here)"
        )


def test_alignment_is_valid_and_optimal():
    rng = random.Random(23)
    for _ in range(400):
        a, b = random_pair(rng)
        ops = align(a, b)
        assert all(isinstance(op, Op) and op.kind in {"equal", "sub", "del", "ins"} for op in ops)
        assert apply(ops, a) == list(b), (a, b, ops)
        assert sum(op.kind != "equal" for op in ops) == reference_distance(a, b), (a, b, ops)


def test_alignment_tie_breaks():
    assert align("kitten", "sitting") == [
        Op("sub", "k", "s"),
        Op("equal", "i", "i"),
        Op("equal", "t", "t"),
        Op("equal", "t", "t"),
        Op("sub", "e", "i"),
        Op("equal", "n", "n"),
        Op("ins", None, "g"),
    ]
    assert [op.kind for op in align(["the", "mat"], ["a", "hat", "today"])] == ["sub", "sub", "ins"]
    assert [op.kind for op in align("ab", "")] == ["del", "del"]
    assert [op.kind for op in align("", "ab")] == ["ins", "ins"]
    assert [op.kind for op in align("abc", "ac")] == ["equal", "del", "equal"]
    assert align("", "") == []
    assert align("ab", "ba") == [Op("del", "a", None), Op("equal", "b", "b"), Op("ins", None, "a")]


def test_word_error_rate():
    assert wer("the cat sat on the mat", "the cat sat on a hat today") == pytest.approx(3 / 6)
    assert wer("hello world", "hello world") == 0
    assert wer("  spaces   are\tfine ", "spaces are fine") == 0
    assert wer("one", "two three four") == 3, "WER can exceed 1 when the hypothesis inserts many words"
    with pytest.raises(ValueError):
        wer("   ", "anything")
