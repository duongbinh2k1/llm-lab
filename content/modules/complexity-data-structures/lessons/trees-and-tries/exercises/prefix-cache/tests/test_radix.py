from __future__ import annotations

import random
import signal

import pytest
from radix import Node, RadixCache

TEST_TIME_LIMIT_S = 20


def _too_slow(signum: int, frame: object) -> None:
    raise TimeoutError(f"test still running after {TEST_TIME_LIMIT_S} s")


@pytest.fixture(autouse=True)
def time_limit():
    previous = signal.signal(signal.SIGALRM, _too_slow)
    signal.alarm(TEST_TIME_LIMIT_S)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


def common(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def best_match(stored: set[tuple[int, ...]], query: tuple[int, ...]) -> int:
    return max((common(s, query) for s in stored), default=0)


def distinct_prefixes(stored: set[tuple[int, ...]]) -> int:
    return len({s[:i] for s in stored for i in range(1, len(s) + 1)})


def check_structure(cache: RadixCache) -> None:
    stack = [cache.root]
    while stack:
        node = stack.pop()
        for first, child in node.children.items():
            assert isinstance(child, Node)
            assert child.label, "every node below the root has a non-empty label"
            assert child.label[0] == first, f"child keyed by {first} has label starting with {child.label[0]}"
            assert child.parent is node, "parent pointer does not match"
            stack.append(child)


def random_sequences(rng: random.Random, count: int) -> list[tuple[int, ...]]:
    prefixes = [tuple(rng.randrange(4) for _ in range(rng.randrange(1, 8))) for _ in range(6)]
    return [rng.choice(prefixes) + tuple(rng.randrange(4) for _ in range(rng.randrange(0, 6))) for _ in range(count)]


def test_example_from_the_lesson():
    cache = RadixCache()
    assert cache.insert([1, 2, 3, 4]) == 0
    assert cache.insert([1, 2, 5]) == 2
    assert cache.node_count() == 3, "expected [1, 2] with children [3, 4] and [5]"
    (upper,) = cache.root.children.values()
    assert upper.label == (1, 2)
    assert sorted(child.label for child in upper.children.values()) == [(3, 4), (5,)]
    assert cache.total_tokens == 5
    assert cache.match([1, 2, 3, 9]) == 3
    assert cache.match([2]) == 0
    assert cache.insert([1, 2]) == 2 and cache.node_count() == 3, "a cached prefix needs no new node"
    check_structure(cache)


def test_extending_a_leaf_and_empty_sequences():
    cache = RadixCache()
    assert cache.insert([]) == 0 and cache.node_count() == 0 and cache.match([]) == 0
    cache.insert([5, 6])
    assert cache.insert([5, 6, 7, 8]) == 2
    assert cache.node_count() == 2, "extending a leaf keeps the old leaf; the new tokens become one child node"
    assert cache.sequences() == {(5, 6, 7, 8)}
    assert cache.total_tokens == 4
    check_structure(cache)


def test_long_sequences_are_one_node():
    cache = RadixCache()
    cache.insert(list(range(10_000)))
    assert cache.node_count() == 1, "a radix tree stores an unshared run of tokens in one node"
    cache.insert([*range(5_000), -1])
    assert cache.node_count() == 3
    assert cache.match(range(10_000)) == 10_000


def test_against_brute_force():
    rng = random.Random(3)
    cache, stored = RadixCache(), set()
    for sequence in random_sequences(rng, 400):
        query = random_sequences(rng, 1)[0]
        assert cache.match(query) == best_match(stored, query), f"match({query}) with {len(stored)} stored"
        assert cache.insert(sequence) == best_match(stored, sequence), f"insert({sequence}) hit"
        stored = {s for s in stored if s != sequence[: len(s)]}
        if not any(s[: len(sequence)] == sequence for s in stored):
            stored.add(sequence)
        assert cache.sequences() == stored
        assert cache.total_tokens == distinct_prefixes(stored)
    check_structure(cache)
    assert cache.node_count() <= 2 * 400


def test_evicts_least_recently_used_leaves():
    cache = RadixCache()
    cache.insert([1, 2, 3, 4])
    cache.insert([1, 2, 5, 6])
    cache.insert([7, 8])
    assert cache.match([1, 2, 3, 4]) == 4  # [1, 2, 5, 6] is now the least recently used
    assert cache.evict(1) == 2, "a whole leaf is evicted at once"
    assert cache.sequences() == {(1, 2, 3, 4), (7, 8)}
    assert cache.evict(3) == 4, "[7, 8] goes, then [3, 4]; [1, 2] becomes a leaf but 4 >= 3 tokens are freed"
    assert cache.sequences() == {(1, 2)}
    assert cache.total_tokens == 2
    assert cache.evict(100) == 2 and cache.node_count() == 0
    assert cache.evict(5) == 0


def test_insert_counts_as_a_use():
    cache = RadixCache()
    for first in (5, 1, 9, 3):
        cache.insert([first, first])
    cache.insert([1, 1, 2])  # extends [1, 1]: now the newest
    order = []
    while cache.node_count():
        before = cache.sequences()
        cache.evict(1)
        order.extend(sorted(before - cache.sequences()))
    assert order == [(5, 5), (9, 9), (3, 3), (1, 1, 2), (1, 1)], f"eviction order {order}"


def test_match_refreshes_the_path_it_used():
    cache = RadixCache()
    cache.insert([1, 2, 3])
    cache.insert([9, 9])
    cache.match([1, 2])  # partial match inside the node: it still counts as a use
    assert cache.evict(1) == 2
    assert cache.sequences() == {(1, 2, 3)}


def test_shared_prefix_outlives_its_branches():
    cache = RadixCache()
    system = list(range(100, 150))
    for user in range(5):
        cache.insert([*system, user, user])
    cache.insert([7] * 20)
    cache.match([*system, 0, 0])
    freed = cache.evict(30)
    assert freed >= 30
    assert cache.match(system) == len(system), "the shared prefix is evicted only after all its branches"


def test_evicting_many_leaves_is_fast():
    cache = RadixCache()
    for i in range(100_000):
        cache.insert([i % 50, i])
    assert cache.evict(10**9) == 100_050
    assert cache.node_count() == 0


def test_eviction_against_a_model():
    rng = random.Random(9)
    for _ in range(30):
        cache, stored = RadixCache(), set()
        for sequence in random_sequences(rng, 40):
            cache.insert(sequence)
            stored = {s for s in stored if s != sequence[: len(s)]}
            if not any(s[: len(sequence)] == sequence for s in stored):
                stored.add(sequence)
        before = cache.total_tokens
        target = rng.randrange(1, before + 2)
        freed = cache.evict(target)
        assert cache.total_tokens == before - freed
        assert freed >= target or cache.node_count() == 0
        remaining = cache.sequences()
        assert all(any(s[: len(r)] == r for s in stored) for r in remaining), "eviction must not invent sequences"
        check_structure(cache)
