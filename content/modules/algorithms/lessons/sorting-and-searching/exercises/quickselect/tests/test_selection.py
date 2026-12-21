from __future__ import annotations

import ast
import random
import signal
import statistics
from pathlib import Path

import pytest
from counted import Counted, TooManyComparisons
from selection import percentile, select

SOURCE = Path(__file__).resolve().parents[1] / "selection.py"
TEST_TIME_LIMIT_S = 15


def _too_slow(signum: int, frame: object) -> None:
    raise TimeoutError(f"still running after {TEST_TIME_LIMIT_S} s")


@pytest.fixture(autouse=True)
def time_limit():
    previous = signal.signal(signal.SIGALRM, _too_slow)
    signal.alarm(TEST_TIME_LIMIT_S)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


def test_matches_sorting():
    rng = random.Random(3)
    for _ in range(300):
        items = [rng.randrange(20) for _ in range(rng.randrange(1, 40))]
        ordered = sorted(items)
        for k in range(len(items)):
            assert select(items, k, random.Random(k)) == ordered[k], f"select({items}, {k})"


def test_does_not_modify_the_input():
    items = [5, 3, 9, 1, 7]
    select(items, 2)
    assert items == [5, 3, 9, 1, 7]


def test_k_out_of_range():
    for k in (-1, 3, 10):
        with pytest.raises(IndexError):
            select([1, 2, 3], k)
    with pytest.raises(IndexError):
        select([], 0)


def test_works_without_an_rng_and_on_tuples():
    assert select((4, 1, 3), 0) == 1
    assert select(["b", "c", "a"], 2) == "c"


def comparisons_per_item(data: list[float], k: int, seed: int) -> float:
    """Comparisons per item, stopping early (and reporting 30+) once an algorithm is clearly too slow."""
    values = [Counted(x) for x in data]
    Counted.comparisons = 0
    Counted.limit = 30 * len(values)
    try:
        select(values, k, random.Random(seed))
    except TooManyComparisons:
        return 30.0
    finally:
        Counted.limit = None
    return Counted.comparisons / len(values)


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("random", lambda rng, n: [rng.random() for _ in range(n)]),
        ("sorted", lambda rng, n: sorted(rng.random() for _ in range(n))),
        ("reversed", lambda rng, n: sorted((rng.random() for _ in range(n)), reverse=True)),
        ("few distinct", lambda rng, n: [rng.randrange(3) for _ in range(n)]),
    ],
)
def test_linear_comparisons(name, make):
    rng = random.Random(4)
    n = 20_000
    data = make(rng, n)
    for k in (0, n // 2, n - 1):
        per_item = statistics.median(comparisons_per_item(data, k, seed) for seed in range(5))
        assert per_item <= 12, (
            f"{name} input, k={k}: {per_item:.1f} comparisons per item; quickselect with a random pivot needs "
            "about 7 for the median (sorting needs about 13)"
        )


def test_all_equal_items():
    per_item = comparisons_per_item([1.0] * 20_000, 10_000, 0)
    assert per_item <= 3, f"{per_item:.1f} comparisons per item on equal values: partition three ways"


def test_percentile_nearest_rank():
    values = list(range(1, 101))
    random.Random(5).shuffle(values)
    assert percentile(values, 50) == 50
    assert percentile(values, 99) == 99
    assert percentile(values, 100) == 100
    assert percentile(values, 0) == 1
    assert percentile([7, 3, 5], 50) == 5
    assert percentile(list(range(1, 11)), 25) == 3, "rank = ceil(q / 100 * n) = ceil(2.5) = 3"
    assert percentile(list(range(1, 11)), 91) == 10
    assert percentile([10.0, 20.0, 30.0, 40.0], 75) == 30.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1, 2], 101)


def test_no_sorting():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id != "sorted", "select must not sort"
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"sort", "nsmallest", "nlargest", "partition", "heapify"}, f"do not use {node.attr}"
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) else [])
            assert not {"heapq", "numpy", "statistics"} & set(names), f"do not import {names}"
