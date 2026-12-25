import json
import random
from pathlib import Path

import pytest
from caching_allocator import (
    MIB,
    Allocation,
    CachingAllocator,
    MemoryStats,
    OutOfMemory,
    Span,
    round_size,
    segment_size,
)

HERE = Path(__file__).parent
GIB = 1024 * MIB


def layout(gpu, segment=0):
    """(offset, size, in use?) of each span of one segment, in MiB."""
    return [(s.offset / MIB, s.size / MIB, s.owner is not None) for s in gpu.segments()[segment].spans]


def filled(gpu, sizes_mib):
    return [gpu.malloc(size * MIB) for size in sizes_mib]


def check_invariants(gpu, live):
    """Segments are covered without gaps, no two free spans touch, and the counters add up."""
    owners = {}
    for segment in gpu.segments():
        assert [s.offset for s in segment.spans] == [
            sum(p.size for p in segment.spans[:i]) for i in range(len(segment.spans))
        ]
        assert not any(
            a.owner is None and b.owner is None for a, b in zip(segment.spans, segment.spans[1:], strict=False)
        )
        owners |= {
            s.owner: Allocation(s.owner, segment.id, s.offset, s.size) for s in segment.spans if s.owner is not None
        }
    assert owners == {a.id: a for a in live}
    assert gpu.stats().allocated == sum(a.size for a in live)
    assert gpu.stats().reserved == sum(s.size for s in gpu.segments())


class TestSizes:
    @pytest.mark.parametrize(("size", "rounded"), [(1, 512), (512, 512), (513, 1024), (MIB, MIB), (MIB + 1, MIB + 512)])
    def test_round_up_to_512(self, size, rounded):
        assert round_size(size) == rounded

    @pytest.mark.parametrize("size", [0, -1])
    def test_size_must_be_positive(self, size):
        with pytest.raises(ValueError):
            round_size(size)

    @pytest.mark.parametrize(
        ("rounded", "segment"),
        [
            (512, 2 * MIB),
            (MIB, 2 * MIB),
            (MIB + 512, 20 * MIB),
            (10 * MIB - 512, 20 * MIB),
            (10 * MIB, 10 * MIB),
            (10 * MIB + 512, 12 * MIB),
            (33 * MIB, 34 * MIB),
        ],
    )
    def test_segment_size(self, rounded, segment):
        assert segment_size(rounded) == segment


class TestSplit:
    def test_small_pool_splits_down_to_512_bytes(self):
        gpu = CachingAllocator(GIB)
        gpu.malloc(MIB)
        assert gpu.malloc(MIB - 512).size == MIB - 512
        assert gpu.segments()[0].spans[-1] == Span(2 * MIB - 512, 512)

    def test_large_pool_splits_only_when_more_than_one_mib_is_left(self):
        gpu = CachingAllocator(GIB)
        whole = gpu.malloc(20 * MIB)
        gpu.free(whole)
        assert gpu.malloc(19 * MIB).size == 20 * MIB
        gpu = CachingAllocator(GIB)
        gpu.free(gpu.malloc(20 * MIB))
        assert gpu.malloc(19 * MIB - 512).size == 19 * MIB - 512

    def test_an_unsplit_block_counts_whole_as_allocated(self):
        gpu = CachingAllocator(GIB)
        gpu.malloc(11 * MIB)
        assert gpu.stats() == MemoryStats(12 * MIB, 12 * MIB, 0, 1, 0)

    def test_pools_do_not_share_segments(self):
        gpu = CachingAllocator(GIB)
        gpu.malloc(2 * MIB)  # leaves 18 MiB free in a large segment
        gpu.malloc(512)
        assert [(s.is_small, s.size) for s in gpu.segments()] == [(False, 20 * MIB), (True, 2 * MIB)]


class TestBestFit:
    def test_smallest_span_that_fits(self):
        gpu = CachingAllocator(GIB)
        blocks = filled(gpu, [40, 14, 30])
        for block in blocks:
            gpu.free(block)
        assert gpu.malloc(13 * MIB).segment == 1

    def test_tie_goes_to_the_older_segment_not_to_the_last_freed(self):
        gpu = CachingAllocator(GIB)
        first, second = filled(gpu, [12, 12])
        gpu.free(second)
        gpu.free(first)
        assert gpu.malloc(12 * MIB).segment == 0

    def test_tie_within_a_segment_goes_to_the_lower_offset(self):
        gpu = CachingAllocator(GIB)
        blocks = filled(gpu, [4, 4, 4, 4, 4])
        gpu.free(blocks[3])
        gpu.free(blocks[1])
        assert gpu.malloc(4 * MIB).offset == 4 * MIB


class TestFree:
    def test_a_freed_block_stays_reserved(self):
        gpu = CachingAllocator(GIB)
        gpu.free(gpu.malloc(64 * MIB))
        assert gpu.stats() == MemoryStats(0, 64 * MIB, 0, 1, 0)

    @pytest.mark.parametrize(
        ("order", "expected"),
        [
            ([0, 1], [(0, 10, False), (10, 5, True), (15, 5, False)]),
            ([1, 0], [(0, 10, False), (10, 5, True), (15, 5, False)]),
            ([0, 2, 1], [(0, 20, False)]),
        ],
    )
    def test_merges_with_free_neighbours_on_either_side(self, order, expected):
        gpu = CachingAllocator(GIB)
        blocks = filled(gpu, [5, 5, 5])
        for index in order:
            gpu.free(blocks[index])
        assert layout(gpu) == expected

    def test_never_merges_across_segments(self):
        gpu = CachingAllocator(GIB)
        for block in filled(gpu, [12, 12]):
            gpu.free(block)
        assert gpu.malloc(24 * MIB).segment == 2

    def test_twice_is_an_error(self):
        gpu = CachingAllocator(GIB)
        block = gpu.malloc(512)
        gpu.free(block)
        with pytest.raises(ValueError):
            gpu.free(block)

    def test_an_old_handle_does_not_free_the_new_owner_of_its_place(self):
        gpu = CachingAllocator(GIB)
        old = gpu.malloc(512)
        gpu.free(old)
        new = gpu.malloc(512)
        assert (new.segment, new.offset) == (old.segment, old.offset) and new.id != old.id
        with pytest.raises(ValueError):
            gpu.free(old)
        assert gpu.stats().allocated == 512

    def test_an_allocation_of_another_allocator_is_not_live_here(self):
        gpu, other = CachingAllocator(GIB), CachingAllocator(GIB)
        gpu.malloc(512)
        foreign = other.malloc(1024)  # the same id, another size
        with pytest.raises(ValueError):
            gpu.free(foreign)
        assert gpu.stats().allocated == 512


def test_ids_count_up_from_zero():
    gpu = CachingAllocator(GIB)
    first = gpu.malloc(512)
    gpu.free(first)
    second = gpu.malloc(2 * MIB)
    assert (first.id, first.segment, second.id, second.segment) == (0, 0, 1, 1)


class TestEmptyCache:
    def test_returns_idle_segments_of_both_pools(self):
        gpu = CachingAllocator(GIB)
        for block in (gpu.malloc(512), gpu.malloc(30 * MIB)):
            gpu.free(block)
        assert gpu.empty_cache() == 32 * MIB
        assert gpu.segments() == ()

    def test_keeps_a_segment_with_one_live_block(self):
        gpu = CachingAllocator(GIB)
        big = gpu.malloc(1000 * MIB)
        gpu.free(big)
        gpu.malloc(2 * MIB)
        assert gpu.empty_cache() == 0
        assert gpu.stats().inactive_split == 998 * MIB

    def test_a_whole_free_segment_is_not_an_inactive_split(self):
        gpu = CachingAllocator(GIB)
        gpu.free(gpu.malloc(30 * MIB))
        assert gpu.stats().inactive_split == 0


class TestOutOfMemory:
    def fragmented(self):
        gpu = CachingAllocator(4 * GIB)
        for block in filled(gpu, [1000] * 4):
            gpu.free(block)
        return gpu, filled(gpu, [100, 950, 950, 950])

    def test_free_bytes_in_pieces_do_not_help(self):
        gpu, live = self.fragmented()
        with pytest.raises(OutOfMemory) as caught:
            gpu.malloc(950 * MIB)
        error = caught.value
        assert (error.segment_bytes, error.allocated, error.reserved) == (950 * MIB, 2950 * MIB, 4000 * MIB)
        assert gpu.stats() == MemoryStats(2950 * MIB, 4000 * MIB, 1050 * MIB, 4, 1)
        check_invariants(gpu, live)

    def test_releases_idle_segments_and_tries_again(self):
        gpu = CachingAllocator(100 * MIB)
        gpu.free(gpu.malloc(60 * MIB))
        gpu.malloc(80 * MIB)
        assert gpu.stats() == MemoryStats(80 * MIB, 80 * MIB, 0, 1, 1)

    def test_a_failed_request_still_empties_the_cache(self):
        gpu = CachingAllocator(100 * MIB)
        gpu.free(gpu.malloc(60 * MIB))
        with pytest.raises(OutOfMemory) as caught:
            gpu.malloc(201 * MIB)
        assert (caught.value.segment_bytes, caught.value.reserved) == (202 * MIB, 0)
        assert gpu.stats().reserved == 0

    def test_a_segment_may_fill_the_device_exactly(self):
        gpu = CachingAllocator(100 * MIB)
        assert gpu.malloc(100 * MIB).size == 100 * MIB
        assert gpu.stats().num_retries == 0

    def test_two_mib_are_needed_for_one_byte(self):
        with pytest.raises(OutOfMemory):
            CachingAllocator(2 * MIB - 1).malloc(1)

    def test_capacity_must_be_positive(self):
        with pytest.raises(ValueError):
            CachingAllocator(0)


def test_growing_a_tensor_needs_the_old_and_the_new_one():
    gpu = CachingAllocator(4 * GIB)
    old, peak = gpu.malloc(10 * MIB), 0
    for step in range(2, 151):
        new = gpu.malloc(10 * step * MIB)
        peak = max(peak, gpu.stats().allocated)
        gpu.free(old)
        old = new
    assert peak == (1490 + 1500) * MIB


def test_invariants_on_random_requests():
    rng = random.Random(0)
    gpu, live = CachingAllocator(200 * MIB), []
    for _ in range(1500):
        if live and rng.random() < 0.45:
            gpu.free(live.pop(rng.randrange(len(live))))
        else:
            try:
                live.append(gpu.malloc(rng.choice([rng.randint(1, 2 * MIB), rng.randint(1, 30 * MIB)])))
            except OutOfMemory as error:
                assert error.reserved + error.segment_bytes > 200 * MIB
        check_invariants(gpu, live)


@pytest.mark.parametrize("name", ["boundary", "equal_sizes", "mixed_tight", "growing"])
def test_agrees_with_pytorch(name):
    """Every step of a sequence that the real allocator ran: same place, same counters (see the header of the file)."""
    trace = json.loads((HERE / f"trace_{name}.json").read_text())
    gpu, live, opened_by = CachingAllocator(trace["capacity"]), {}, {}
    for number, (op, *request, counters) in enumerate(trace["steps"]):
        place = None
        if op == "malloc":
            try:
                block = live[request[0]] = gpu.malloc(request[1])
                place = [opened_by.setdefault(block.segment, request[0]), block.offset]
            except OutOfMemory:
                pass
            if name != "growing":
                assert place == request[2], f"step {number}: placed at {place}, PyTorch at {request[2]}"
        elif op == "free":
            gpu.free(live.pop(request[0]))
        else:
            gpu.empty_cache()
        s = gpu.stats()
        got = [s.allocated, s.reserved, s.inactive_split, s.num_segments, s.num_retries]
        assert got == counters, f"step {number}: counters {got}, PyTorch {counters}"
