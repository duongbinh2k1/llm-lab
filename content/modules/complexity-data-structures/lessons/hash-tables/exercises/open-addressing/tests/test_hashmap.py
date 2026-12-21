from __future__ import annotations

import ast
import random
import signal
import string
from pathlib import Path

import pytest
from hashmap import EMPTY, TOMBSTONE, HashMap

SOURCE = Path(__file__).resolve().parents[1] / "hashmap.py"
TEST_TIME_LIMIT_S = 15


def _too_slow(signum: int, frame: object) -> None:
    raise TimeoutError(
        f"test still running after {TEST_TIME_LIMIT_S} s: does a probe loop forever when no slot is EMPTY?"
    )


@pytest.fixture(autouse=True)
def time_limit():
    previous = signal.signal(signal.SIGALRM, _too_slow)
    signal.alarm(TEST_TIME_LIMIT_S)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


class SameHash:
    """Distinct keys that all collide."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __hash__(self) -> int:
        return 42

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SameHash) and other.name == self.name

    def __repr__(self) -> str:
        return f"SameHash({self.name!r})"


def words(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choices(string.ascii_letters, k=12)) for _ in range(n)]


def check_invariants(table: HashMap) -> None:
    capacity = table.capacity
    assert capacity >= 8 and capacity & (capacity - 1) == 0, f"capacity {capacity} is not a power of two >= 8"
    occupied = sum(1 for key in table._keys if key is not EMPTY)
    assert occupied * 3 <= capacity * 2, f"{occupied} occupied slots (keys + tombstones) in {capacity}: above 2/3"


def test_against_dict():
    rng = random.Random(5)
    keys = [*range(300), *words(300, 1), *[(i, str(i)) for i in range(100)], None]
    table, model = HashMap(), {}
    for step in range(30_000):
        key = rng.choice(keys)
        roll = rng.random()
        if roll < 0.5:
            table[key] = model[key] = step
        elif roll < 0.75:
            if key in model:
                del table[key]
                del model[key]
            else:
                with pytest.raises(KeyError):
                    del table[key]
        elif key in model:
            assert table[key] == model[key]
        else:
            with pytest.raises(KeyError):
                table[key]
        assert len(table) == len(model)
        assert (key in table) == (key in model)
    check_invariants(table)
    assert sorted(table.items(), key=repr) == sorted(model.items(), key=repr)


def test_get_and_none_values():
    table = HashMap()
    table["a"] = None
    assert "a" in table and table["a"] is None and table.get("a", 1) is None
    assert table.get("b") is None and table.get("b", 7) == 7
    table[None] = "none is a key too"
    assert table[None] == "none is a key too" and len(table) == 2


def test_equal_keys_share_a_slot():
    table = HashMap()
    table[1] = "int"
    table[1.0] = "float"
    table[True] = "bool"
    assert len(table) == 1 and table[1] == "bool"


def test_collisions_and_tombstones_in_a_cluster():
    table = HashMap()
    keys = [SameHash(str(i)) for i in range(60)]
    for i, key in enumerate(keys):
        table[key] = i
    for key in keys[::3]:
        del table[key]
    for i, key in enumerate(keys):
        if i % 3 == 0:
            assert key not in table
        else:
            assert table[key] == i, f"{key} lost after deleting keys earlier in its probe path"
    table[keys[0]] = "back"
    assert table[keys[0]] == "back" and len(table) == 41
    check_invariants(table)


def test_inserting_after_a_tombstone_does_not_duplicate():
    table = HashMap()
    a, b = SameHash("a"), SameHash("b")
    table[a], table[b] = 1, 2
    del table[a]
    table[b] = 3
    assert len(table) == 1 and table.items() == [(b, 3)]


def test_reuses_the_first_tombstone_on_the_path():
    table = HashMap()
    keys = [SameHash(str(i)) for i in range(4)]
    for key in keys:
        table[key] = 0
    del table[keys[0]]
    del table[keys[2]]
    fresh = SameHash("new")
    table[fresh] = 1
    before = table.probes
    assert table[fresh] == 1
    assert table.probes - before == 1, "a new key takes the FIRST tombstone on its probe path (the home slot here)"


def test_same_object_is_found_by_identity():
    table = HashMap()
    nan = float("nan")
    table[nan] = 1
    assert table[nan] == 1, "compare keys with `is` before `==`: nan != nan, but it is the same object"


class Model:
    """Size, tombstones and capacity under the rules of the exercise, without storing keys."""

    def __init__(self) -> None:
        self.size = self.tombstones = 0
        self.capacity = 8

    def insert_new(self, reuses_tombstone: bool) -> None:
        if (self.size + self.tombstones + 1) * 3 > self.capacity * 2:
            if (self.size + 1) * 3 > self.capacity:
                self.capacity *= 2
            self.tombstones = 0
            reuses_tombstone = False
        elif reuses_tombstone:
            self.tombstones -= 1
        self.size += 1

    def delete(self) -> None:
        self.size -= 1
        self.tombstones += 1


def test_capacity_follows_the_rules_exactly():
    rng = random.Random(21)
    table, model, live = HashMap(), Model(), []
    for step in range(6000):
        if live and rng.random() < 0.45:
            key = live.pop(rng.randrange(len(live)))
            del table[key]
            model.delete()
        else:
            key = f"k{step}"
            tombstones_before = sum(1 for k in table._keys if k is TOMBSTONE)
            table[key] = step
            occupied_after = sum(1 for k in table._keys if k is not EMPTY)
            reused = occupied_after == len(table) + tombstones_before - 1
            model.insert_new(reused)
            live.append(key)
        assert table.capacity == model.capacity, (
            f"step {step}: capacity {table.capacity}, expected {model.capacity} "
            f"(size {model.size}, tombstones {model.tombstones})"
        )
        assert len(table) == model.size


def test_average_probes_are_constant():
    present, missing = words(20_000, 2), [w.upper() + "!" for w in words(20_000, 3)]
    table = HashMap()
    for word in present:
        table[word] = 1
    check_invariants(table)
    before = table.probes
    for word in present:
        assert table[word] == 1
    hit = (table.probes - before) / len(present)
    before = table.probes
    assert not any(word in table for word in missing)
    miss = (table.probes - before) / len(missing)
    assert 1 <= hit <= 3, (
        f"{hit:.2f} probes per successful lookup (expected about 2 at load <= 2/3; do you search twice?)"
    )
    assert 1 <= miss <= 8, f"{miss:.2f} probes per failed lookup (expected about 5 at load <= 2/3)"


def test_probes_count_every_slot_examined():
    table = HashMap()
    keys = [SameHash(str(i)) for i in range(4)]
    for key in keys:
        table[key] = 0
    before = table.probes
    assert keys[3] in table
    assert table.probes - before == 4, "all four keys sit in one cluster: finding the last one examines 4 slots"


def test_churn_keeps_the_table_small():
    table = HashMap()
    for i in range(20_000):
        table[f"job-{i}"] = i
        if i >= 3:
            del table[f"job-{i - 3}"]
        if i % 997 == 0:
            check_invariants(table)
    assert len(table) == 3
    assert table.capacity <= 16, f"3 live keys in a capacity of {table.capacity}: rebuild without growing"
    before = table.probes
    assert "job-0" not in table
    assert table.probes - before <= table.capacity, "a failed lookup must stop at an EMPTY slot"


def test_grows_for_many_keys():
    table = HashMap()
    for i, word in enumerate(words(5000, 4)):
        table[word] = i
    assert 7500 <= table.capacity <= 16384
    check_invariants(table)


def test_no_builtin_hash_tables():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    banned = {"dict", "set", "frozenset", "defaultdict", "OrderedDict", "Counter", "ChainMap"}
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Dict | ast.Set | ast.DictComp | ast.SetComp), "no dict or set literals"
        if isinstance(node, ast.Name):
            assert node.id not in banned, f"do not use {node.id}"
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"__dict__"}, "do not use __dict__"
