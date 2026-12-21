from __future__ import annotations

import random

import pytest
from buffer import Buffer
from dynarray import DynamicArray


def reference_capacity(operations: list[str]) -> list[int]:
    """Capacity after each operation under the lesson's policy: double when full, halve at a quarter."""
    size = capacity = 0
    out = []
    for op in operations:
        if op == "append":
            if size == capacity:
                capacity = max(1, 2 * capacity)
            size += 1
        else:
            size -= 1
            if capacity > 1 and size <= capacity // 4:
                capacity //= 2
        out.append(capacity)
    return out


def filled(n: int) -> DynamicArray:
    array = DynamicArray()
    for i in range(n):
        array.append(i)
    return array


def test_behaves_like_a_list():
    rng = random.Random(7)
    array, model = DynamicArray(), []
    for _ in range(5000):
        roll = rng.random()
        if roll < 0.5 or not model:
            value = rng.randint(-99, 99)
            array.append(value)
            model.append(value)
        elif roll < 0.8:
            assert array.pop() == model.pop()
        else:
            i = rng.randrange(len(model))
            array[i] = model[i] = rng.randint(-99, 99)
        assert len(array) == len(model)
    assert [array[i] for i in range(len(array))] == model


def test_index_errors():
    array = filled(3)
    for bad in (3, 10, -1):
        with pytest.raises(IndexError):
            array[bad]
        with pytest.raises(IndexError):
            array[bad] = 0
    empty = DynamicArray()
    with pytest.raises(IndexError):
        empty.pop()
    assert len(empty) == 0 and empty.capacity == 0


def test_single_element_round_trip():
    array = DynamicArray()
    array.append(0)
    array.pop()
    assert len(array) == 0 and array.capacity == 1, "capacity 1 is never shrunk (the policy needs capacity > 1)"


def test_capacity_doubles():
    array = DynamicArray()
    seen = []
    for _ in range(9):
        array.append(0)
        seen.append(array.capacity)
    assert seen == [1, 2, 4, 4, 8, 8, 8, 8, 16]


def test_appends_are_amortized_constant():
    for n in (1000, 10_000, 50_000):
        Buffer.writes = 0
        filled(n)
        assert Buffer.writes <= 3 * n, f"{n} appends made {Buffer.writes} writes; amortized O(1) allows < 3n"


def test_no_thrashing_at_a_power_of_two():
    array = filled(1024)
    Buffer.writes = 0
    for _ in range(1000):
        array.append(0)
        array.pop()
    assert Buffer.writes <= 4 * 2000, f"{Buffer.writes} writes for 2000 operations: the array resizes back and forth"


def test_no_thrashing_after_shrinking():
    array = filled(1024)
    for _ in range(1024 - 256):
        array.pop()
    Buffer.writes = 0
    for _ in range(1000):
        array.pop()
        array.append(0)
    assert Buffer.writes <= 4 * 2000, f"{Buffer.writes} writes for 2000 operations: the array resizes back and forth"


def test_memory_is_given_back():
    array = filled(4096)
    for _ in range(4096 - 10):
        array.pop()
    assert array.capacity <= 64, f"10 elements left in a capacity of {array.capacity}"
    Buffer.writes = 0
    for _ in range(10):
        array.pop()
    assert array.capacity <= 1


def test_capacity_follows_the_policy_exactly():
    rng = random.Random(11)
    operations, size = [], 0
    for _ in range(4000):
        op = "append" if size == 0 or rng.random() < 0.55 else "pop"
        size += 1 if op == "append" else -1
        operations.append(op)
    array = DynamicArray()
    for op, expected in zip(operations, reference_capacity(operations), strict=True):
        if op == "append":
            array.append(1)
        else:
            array.pop()
        assert array.capacity == expected, (
            f"after {op} at size {len(array)}: capacity {array.capacity}, expected {expected}"
        )


def test_elements_live_in_buffers():
    array = filled(100)
    for name, value in vars(array).items():
        assert not isinstance(value, list | tuple | dict | set | bytearray), f"{name}: store elements in a Buffer"
