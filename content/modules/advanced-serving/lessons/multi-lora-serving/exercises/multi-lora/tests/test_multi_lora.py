from __future__ import annotations

import random

import pytest
import torch
from multi_lora import (
    NO_ADAPTER,
    Adapter,
    AdapterCache,
    AdapterSlots,
    Lease,
    adapter_bytes,
    admit,
    batched_forward,
    loop_forward,
)

D_IN, D_OUT = 7, 5


def make_adapter(seed: int, rank: int, scale: float = 0.5) -> Adapter:
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(rank, D_IN, dtype=torch.float64, generator=generator)
    b = torch.randn(D_OUT, rank, dtype=torch.float64, generator=generator)
    return Adapter(f"adapter-{seed}", a, b, scale)


def make_batch(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(99)
    x = torch.randn(rows, D_IN, dtype=torch.float64, generator=generator)
    return x, torch.randn(D_OUT, D_IN, dtype=torch.float64, generator=generator)


def alone(row: torch.Tensor, weight: torch.Tensor, adapter: Adapter | None) -> torch.Tensor:
    """The reference: merge the adapter into the weight and run this row by itself."""
    merged = weight if adapter is None else weight + adapter.scale * adapter.b @ adapter.a
    return merged @ row


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


class TestAdapterBytes:
    def test_llama_3_8b_rank_16(self) -> None:
        block = [(4096, 4096), (1024, 4096), (1024, 4096), (4096, 4096), (14336, 4096), (14336, 4096), (4096, 14336)]
        assert adapter_bytes(block * 32, 16) == 83_886_080

    def test_grows_with_rank_and_value_size(self) -> None:
        assert adapter_bytes([(10, 6)], 3) == 96
        assert adapter_bytes([(10, 6)], 3, 4) == 192

    def test_no_layers(self) -> None:
        assert adapter_bytes([], 8) == 0

    def test_rejects_rank_zero(self) -> None:
        with pytest.raises(ValueError):
            adapter_bytes([(10, 6)], 0)


class TestLoad:
    def test_small_rank_is_padded_with_zeros(self) -> None:
        slots, adapter = AdapterSlots(3, 4, D_IN, D_OUT), make_adapter(1, 2, scale=3.0)
        slots.load(1, adapter)
        assert_close(slots.a[1, :2], adapter.a)
        assert_close(slots.b[1, :, :2], 3.0 * adapter.b)
        assert slots.a[1, 2:].count_nonzero() == 0
        assert slots.b[1, :, 2:].count_nonzero() == 0

    def test_other_slots_stay_empty(self) -> None:
        slots = AdapterSlots(3, 4, D_IN, D_OUT)
        slots.load(1, make_adapter(1, 4))
        assert slots.a[[0, 2]].count_nonzero() == 0
        assert slots.b[[0, 2]].count_nonzero() == 0

    def test_a_smaller_adapter_leaves_nothing_of_the_larger_one(self) -> None:
        slots = AdapterSlots(1, 4, D_IN, D_OUT)
        slots.load(0, make_adapter(1, 4))
        slots.load(0, make_adapter(2, 1))
        fresh = AdapterSlots(1, 4, D_IN, D_OUT)
        fresh.load(0, make_adapter(2, 1))
        assert_close(slots.a, fresh.a)
        assert_close(slots.b, fresh.b)

    def test_tensors_are_written_in_place(self) -> None:
        slots = AdapterSlots(2, 4, D_IN, D_OUT)
        addresses = slots.a.data_ptr(), slots.b.data_ptr()
        slots.load(0, make_adapter(1, 3))
        assert (slots.a.data_ptr(), slots.b.data_ptr()) == addresses

    def test_the_adapter_is_not_changed(self) -> None:
        slots, adapter = AdapterSlots(1, 4, D_IN, D_OUT), make_adapter(1, 2, scale=3.0)
        slots.load(0, adapter)
        assert_close(adapter.b, make_adapter(1, 2).b)

    @pytest.mark.parametrize("slot", [-1, 2])
    def test_rejects_a_slot_that_does_not_exist(self, slot: int) -> None:
        with pytest.raises(ValueError):
            AdapterSlots(2, 4, D_IN, D_OUT).load(slot, make_adapter(1, 2))

    @pytest.mark.parametrize(
        ("a_shape", "b_shape"),
        [((5, D_IN), (D_OUT, 5)), ((2, D_IN + 1), (D_OUT, 2)), ((2, D_IN), (D_OUT + 1, 2)), ((2, D_IN), (D_OUT, 3))],
        ids=["rank too large", "d_in", "d_out", "ranks differ"],
    )
    def test_rejected_adapter_leaves_the_slot_as_it_was(
        self, a_shape: tuple[int, int], b_shape: tuple[int, int]
    ) -> None:
        slots = AdapterSlots(1, 4, D_IN, D_OUT)
        slots.load(0, make_adapter(1, 3))
        before = slots.a.clone(), slots.b.clone()
        with pytest.raises(ValueError):
            slots.load(0, Adapter("bad", torch.ones(a_shape).double(), torch.ones(b_shape).double(), 1.0))
        assert_close(slots.a, before[0])
        assert_close(slots.b, before[1])


@pytest.mark.parametrize("forward", [loop_forward, batched_forward])
class TestForward:
    def test_each_row_equals_its_adapter_run_alone(self, forward) -> None:  # type: ignore[no-untyped-def]
        adapters = [make_adapter(1, 1), make_adapter(2, 4, scale=2.0), make_adapter(3, 2, scale=-1.0)]
        slots = AdapterSlots(3, 4, D_IN, D_OUT)
        for slot, adapter in enumerate(adapters):
            slots.load(slot, adapter)
        x, weight = make_batch(8)
        ids = [2, 0, NO_ADAPTER, 1, 1, 0, NO_ADAPTER, 2]
        y = forward(x, weight, slots, torch.tensor(ids))
        assert y.shape == (8, D_OUT)
        for row, slot in enumerate(ids):
            assert_close(y[row], alone(x[row], weight, None if slot == NO_ADAPTER else adapters[slot]))

    def test_base_rows_do_not_see_the_last_slot(self, forward) -> None:  # type: ignore[no-untyped-def]
        slots = AdapterSlots(2, 4, D_IN, D_OUT)
        slots.load(1, make_adapter(1, 4))
        x, weight = make_batch(3)
        assert_close(forward(x, weight, slots, torch.full((3,), NO_ADAPTER)), x @ weight.T)

    def test_base_rows_do_not_see_slot_zero(self, forward) -> None:  # type: ignore[no-untyped-def]
        slots = AdapterSlots(2, 4, D_IN, D_OUT)
        slots.load(0, make_adapter(1, 4))
        x, weight = make_batch(3)
        assert_close(forward(x, weight, slots, torch.full((3,), NO_ADAPTER)), x @ weight.T)

    def test_input_is_not_changed(self, forward) -> None:  # type: ignore[no-untyped-def]
        slots = AdapterSlots(1, 4, D_IN, D_OUT)
        slots.load(0, make_adapter(1, 4))
        x, weight = make_batch(3)
        ids = torch.tensor([0, NO_ADAPTER, 0])
        forward(x, weight, slots, ids)
        assert_close(x, make_batch(3)[0])
        assert ids.tolist() == [0, NO_ADAPTER, 0]


class _CountOps(torch.overrides.TorchFunctionMode):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        self.calls += 1
        return func(*args, **(kwargs or {}))


def test_batched_forward_does_not_loop() -> None:
    calls = []
    for count in (2, 32):
        slots = AdapterSlots(count, 2, D_IN, D_OUT)
        for slot in range(count):
            slots.load(slot, make_adapter(slot, 2))
        x, weight = make_batch(count * 2)
        ids = torch.arange(count * 2) % count
        with _CountOps() as counter:
            batched_forward(x, weight, slots, ids)
        calls.append(counter.calls)
    assert calls[0] == calls[1]


class TestAdapterCache:
    def test_empty_slots_are_filled_from_the_lowest(self) -> None:
        cache = AdapterCache(2)
        assert cache.acquire("a") == Lease(0, True, None)
        assert cache.acquire("b") == Lease(1, True, None)

    def test_a_resident_adapter_is_not_loaded_again(self) -> None:
        cache = AdapterCache(2)
        cache.acquire("a")
        assert cache.acquire("a") == Lease(0, False, None)
        cache.release("a")
        cache.release("a")
        assert cache.acquire("a") == Lease(0, False, None)

    def test_least_recently_used_adapter_is_evicted(self) -> None:
        cache = AdapterCache(2)
        for name in ("a", "b", "a"):
            cache.acquire(name)
            cache.release(name)
        assert cache.acquire("c") == Lease(1, True, "b")
        assert cache.slot_of("b") is None
        assert cache.slot_of("a") == 0

    def test_release_counts_as_a_use(self) -> None:
        cache = AdapterCache(2)
        cache.acquire("a")
        cache.acquire("b")
        cache.release("b")
        cache.release("a")
        assert cache.acquire("c") == Lease(1, True, "b")

    def test_a_pinned_adapter_is_passed_over(self) -> None:
        cache = AdapterCache(2)
        cache.acquire("a")
        cache.acquire("b")
        cache.release("b")
        assert cache.acquire("c") == Lease(1, True, "b")

    def test_all_pinned_changes_nothing(self) -> None:
        cache = AdapterCache(2)
        cache.acquire("a")
        cache.acquire("b")
        assert cache.acquire("c") is None
        assert (cache.slot_of("a"), cache.slot_of("b"), cache.slot_of("c")) == (0, 1, None)
        cache.release("a")
        assert cache.acquire("c") == Lease(0, True, "a")

    def test_pinned_until_the_last_user_leaves(self) -> None:
        cache = AdapterCache(1)
        cache.acquire("a")
        cache.acquire("a")
        cache.release("a")
        assert cache.acquire("b") is None
        cache.release("a")
        assert cache.acquire("b") == Lease(0, True, "a")

    def test_looking_up_a_slot_is_not_a_use(self) -> None:
        cache = AdapterCache(2)
        for name in ("a", "b"):
            cache.acquire(name)
            cache.release(name)
        cache.slot_of("a")
        assert cache.acquire("c") == Lease(0, True, "a")

    def test_evicted_adapter_is_loaded_again(self) -> None:
        cache = AdapterCache(1)
        for name in ("a", "b"):
            cache.acquire(name)
            cache.release(name)
        assert cache.acquire("a") == Lease(0, True, "b")

    def test_rejects_release_without_a_user_and_no_slots(self) -> None:
        cache = AdapterCache(1)
        with pytest.raises(ValueError):
            cache.release("a")
        cache.acquire("a")
        cache.release("a")
        with pytest.raises(ValueError):
            cache.release("a")
        with pytest.raises(ValueError):
            AdapterCache(0)

    def test_random_trace_against_a_plain_model(self) -> None:
        rng, cache = random.Random(7), AdapterCache(4)
        order: list[str] = []  # resident adapters, least recently used first
        users: list[str] = []
        for _ in range(3000):
            if users and rng.random() < 0.5:
                name = users.pop(rng.randrange(len(users)))
                cache.release(name)
                order = [n for n in order if n != name] + [name]
                continue
            name = f"adapter-{rng.randrange(8)}"
            idle = [n for n in order if n not in users]
            lease = cache.acquire(name)
            if name not in order and len(order) == 4 and not idle:
                assert lease is None
                continue
            assert lease is not None
            assert lease.must_load == (name not in order)
            assert lease.evicted == (idle[0] if name not in order and len(order) == 4 else None)
            order = [n for n in order if n not in (name, lease.evicted)] + [name]
            users.append(name)
            assert sorted(slot for n in order if (slot := cache.slot_of(n)) is not None) == list(range(4))[: len(order)]


class TestAdmit:
    def test_a_request_over_the_limit_is_skipped_not_blocking(self) -> None:
        assert admit(["c", "a", None, "b"], ["a", "b"], 2, 8) == [1, 2, 3]

    def test_admitted_requests_count_towards_the_limit(self) -> None:
        assert admit(["a", "b", "c", "a"], [], 2, 8) == [0, 1, 3]

    def test_free_places(self) -> None:
        assert admit(["a", "a", "a"], [], 1, 2) == [0, 1]
        assert admit(["a"], [], 1, 0) == []

    def test_a_skipped_request_uses_no_place(self) -> None:
        assert admit(["b", "a", "a"], ["a"], 1, 2) == [1, 2]

    def test_base_requests_need_no_adapter(self) -> None:
        assert admit([None, None, "a"], [None, "b"], 1, 8) == [0, 1]

    def test_base_requests_that_run_do_not_use_a_slot(self) -> None:
        assert admit(["a"], [None, None], 1, 8) == [0]

    def test_running_duplicates_count_once(self) -> None:
        assert admit(["b"], ["a", "a", "a"], 2, 8) == [0]

    def test_empty(self) -> None:
        assert admit([], ["a"], 1, 8) == []


def test_the_lease_names_the_slot_and_nobody_else_moves() -> None:
    rng, cache = random.Random(11), AdapterCache(5)
    names = [f"adapter-{i}" for i in range(9)]
    users: list[str] = []
    for _ in range(2000):
        before = {name: cache.slot_of(name) for name in names}
        if users and rng.random() < 0.5:
            cache.release(users.pop(rng.randrange(len(users))))
            assert {name: cache.slot_of(name) for name in names} == before
            continue
        name = rng.choice(names)
        lease = cache.acquire(name)
        if lease is None:
            assert {other: cache.slot_of(other) for other in names} == before
            continue
        users.append(name)
        moved = {name: lease.slot} | ({lease.evicted: None} if lease.evicted else {})
        assert {other: cache.slot_of(other) for other in names} == before | moved
        if lease.evicted:
            assert lease.slot == before[lease.evicted], "the new adapter takes the slot of the evicted one"


def test_a_waiting_base_request_takes_a_place_but_no_adapter() -> None:
    assert admit([None, "a"], [], 1, 8) == [0, 1], "None is not one of the distinct adapters"
    assert admit([None, None, "a"], [], 1, 2) == [0, 1], "but each base request takes one place"
    assert admit([None, "a", "b"], [], 2, 2) == [0, 1]
    assert admit(["a", "b"], [], 2, -1) == [], "a lowered limit leaves a negative number of places"


PRODUCTS = {"matmul", "__matmul__", "__rmatmul__", "mm", "mv", "bmm", "einsum", "linear", "addmm", "baddbmm"}


class _CountProducts(_CountOps):
    """Matrix products only: reading `slot_ids` element by element is not what the exercise is about."""

    def __torch_function__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        self.calls += func.__name__ in PRODUCTS
        return func(*args, **(kwargs or {}))


def count_loop_calls(counter: _CountOps, rows: int, adapters: int) -> int:
    slots = AdapterSlots(adapters, 2, D_IN, D_OUT)
    for slot in range(adapters):
        slots.load(slot, make_adapter(slot, 2))
    x, weight = make_batch(rows)
    with counter:
        loop_forward(x, weight, slots, torch.arange(rows) % adapters)
    return counter.calls


def test_loop_forward_works_per_adapter_not_per_row() -> None:
    few, many = (count_loop_calls(_CountProducts(), rows, 2) for rows in (4, 64))
    assert few == many, "two adapters: the same number of matrix products for 4 rows and for 64"


def test_loop_forward_loops_over_the_adapters() -> None:
    two, eight = (count_loop_calls(_CountOps(), 64, adapters) for adapters in (2, 8))
    assert two < eight, "every distinct adapter has its own two products"
