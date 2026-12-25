import numpy as np
import pytest
from gpu_memory import (
    AccessReport,
    coalescing,
    field_addresses,
    lru_misses,
    memory_bandwidth,
    transactions_in_flight,
    warp_transactions,
)


def touched_segments(addresses, access_bytes, segment_bytes=32):
    """Segments found byte by byte."""
    return {byte // segment_bytes for a in addresses for byte in range(int(a), int(a) + access_bytes)}


def distinct_bytes(addresses, access_bytes):
    return len({byte for a in addresses for byte in range(int(a), int(a) + access_bytes)})


def reference_lru(lines, capacity):
    """A plain list, most recent last."""
    held, misses = [], 0
    for line in lines:
        if line in held:
            held.remove(line)
        else:
            misses += 1
            held = held[1:] if len(held) == capacity else held
        held.append(line)
    return misses


class TestWarpTransactions:
    def test_consecutive_floats(self):
        assert warp_transactions(np.arange(32) * 4, 4) == 4

    def test_order_within_the_warp_does_not_matter(self):
        shuffled = np.random.default_rng(0).permutation(32) * 4
        assert warp_transactions(shuffled, 4) == 4

    def test_start_off_a_segment_boundary_costs_one_more(self):
        assert warp_transactions(16 + np.arange(32) * 4, 4) == 5

    @pytest.mark.parametrize(("stride", "count"), [(1, 4), (2, 8), (4, 16), (8, 32), (16, 32), (64, 32)])
    def test_stride_in_floats(self, stride, count):
        assert warp_transactions(np.arange(32) * 4 * stride, 4) == count

    def test_all_threads_on_one_address(self):
        assert warp_transactions([96] * 32, 4) == 1

    def test_inactive_threads_do_not_count(self):
        addresses = np.arange(32) * 32
        active = np.arange(32) % 4 == 0
        assert warp_transactions(addresses, 4, active) == 8

    def test_flags_may_be_zeros_and_ones(self):
        assert warp_transactions([0, 32, 64, 96], 4, [1, 1, 0, 1]) == 3

    def test_address_of_an_inactive_thread_is_checked_too(self):
        with pytest.raises(ValueError):
            warp_transactions([0, 2], 4, [True, False])

    def test_nobody_active(self):
        assert warp_transactions(np.arange(32) * 4, 4, [False] * 32) == 0

    def test_segment_size_is_an_argument(self):
        assert warp_transactions(np.arange(32) * 4, 4, None, 64) == 2

    @pytest.mark.parametrize("access", [1, 2, 4, 8, 16])
    def test_matches_byte_by_byte_count(self, access):
        rng = np.random.default_rng(access)
        for _ in range(20):
            addresses = rng.integers(0, 600 // access, 32) * access
            assert warp_transactions(addresses, access) == len(touched_segments(addresses, access))

    @pytest.mark.parametrize("addresses", [[2], [-4], [[0, 4]]])
    def test_bad_addresses(self, addresses):
        with pytest.raises(ValueError):
            warp_transactions(addresses, 4)

    @pytest.mark.parametrize(("access", "segment"), [(3, 32), (32, 32), (8, 12)])
    def test_bad_sizes(self, access, segment):
        with pytest.raises(ValueError):
            warp_transactions([0], access, None, segment)

    @pytest.mark.parametrize("active", [[], [True], [True] * 3])
    def test_active_needs_one_flag_per_thread(self, active):
        with pytest.raises(ValueError):
            warp_transactions([0, 32], 4, active)


class TestCoalescing:
    def test_perfect_access(self):
        assert coalescing(np.arange(1024) * 4, 4) == AccessReport(128, 4096, 4096)

    @pytest.mark.parametrize(("stride", "efficiency"), [(1, 1), (2, 1 / 2), (4, 1 / 4), (8, 1 / 8), (32, 1 / 8)])
    def test_efficiency_by_stride(self, stride, efficiency):
        assert coalescing(np.arange(256) * 4 * stride, 4).efficiency == pytest.approx(efficiency)

    def test_warps_do_not_share_transactions(self):
        report = coalescing([0] * 64, 4)
        assert report == AccessReport(2, 64, 8)

    def test_threads_far_apart_do_not_help_each_other(self):
        interleaved = np.arange(64).reshape(32, 2).T.reshape(-1) * 4  # each warp takes every second float
        assert coalescing(interleaved, 4).transactions == 16
        assert coalescing(np.arange(64) * 4, 4).transactions == 8

    def test_partial_last_warp(self):
        assert coalescing(np.arange(40) * 4, 4) == AccessReport(5, 160, 160)

    def test_wider_loads_keep_efficiency_at_a_larger_stride(self):
        assert coalescing(np.arange(32) * 32, 16).efficiency == pytest.approx(0.5)
        assert coalescing(np.arange(32) * 32, 4).efficiency == pytest.approx(0.125)

    def test_matches_byte_by_byte_count(self):
        rng = np.random.default_rng(5)
        for _ in range(20):
            addresses = rng.integers(0, 200, 100) * 8
            warps = [addresses[i : i + 32] for i in range(0, 100, 32)]
            count = sum(len(touched_segments(w, 8)) for w in warps)
            asked = sum(distinct_bytes(w, 8) for w in warps)
            assert coalescing(addresses, 8) == AccessReport(count, 32 * count, asked)

    def test_warp_size_is_an_argument(self):
        assert coalescing(np.arange(8) * 4, 4, warp_size=4).transactions == 2
        assert coalescing([0, 4, 4], 4, warp_size=1) == AccessReport(3, 96, 12)

    def test_segment_size_is_an_argument(self):
        assert coalescing(np.arange(64) * 4, 4, segment_bytes=128) == AccessReport(2, 256, 256)

    def test_no_threads(self):
        report = coalescing([], 4)
        assert report == AccessReport(0, 0, 0) and report.efficiency == 1.0

    @pytest.mark.parametrize("warp_size", [0, -1])
    def test_bad_warp_size(self, warp_size):
        with pytest.raises(ValueError):
            coalescing([0], 4, warp_size=warp_size)

    def test_does_not_change_its_input(self):
        addresses = np.arange(64) * 4
        coalescing(addresses, 4)
        np.testing.assert_array_equal(addresses, np.arange(64) * 4)


class TestFieldAddresses:
    @pytest.mark.parametrize(("layout", "expected"), [("aos", [2, 10, 18]), ("soa", [6, 8, 10])])
    def test_both_layouts(self, layout, expected):
        np.testing.assert_array_equal(field_addresses(layout, 3, 4, 1, 2), expected)

    @pytest.mark.parametrize(("layout", "expected"), [("aos", [13, 25]), ("soa", [16, 19])])
    def test_any_base_and_field_size(self, layout, expected):
        np.testing.assert_array_equal(field_addresses(layout, 2, 4, 1, 3, base=10), expected)

    def test_addresses_beyond_four_gib(self):
        found = field_addresses("soa", 2, 4, 3, 4, base=2**33)
        assert found.dtype == np.int64
        np.testing.assert_array_equal(found, [2**33 + 24, 2**33 + 28])

    def test_no_records(self):
        assert field_addresses("aos", 0, 4, 1, 2).shape == (0,)

    @pytest.mark.parametrize("layout", ["aos", "soa"])
    def test_all_fields_together_fill_the_same_bytes(self, layout):
        found = np.concatenate([field_addresses(layout, 7, 5, f, 4, base=64) for f in range(5)])
        np.testing.assert_array_equal(np.sort(found), 64 + np.arange(35) * 4)

    def test_reading_one_field_of_eight(self):
        assert coalescing(field_addresses("aos", 1024, 8, 2, 4), 4).efficiency == pytest.approx(1 / 8)
        assert coalescing(field_addresses("soa", 1024, 8, 2, 4), 4).efficiency == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "args",
        [("aos", -1, 1, 0, 4), ("aos", 1, 2, 2, 4), ("soa", 1, 2, -1, 4), ("soa", 1, 1, 0, 0), ("aos", 1, 1, 0, 4, -4)],
    )
    def test_bad_input(self, args):
        with pytest.raises(ValueError):
            field_addresses(*args)

    def test_unknown_layout(self):
        with pytest.raises(ValueError):
            field_addresses("rows", 1, 1, 0, 4)


class TestLruMisses:
    def test_a_scan_that_fits_misses_once_per_line(self):
        assert lru_misses(list(range(100)) * 10, 100) == 100

    def test_one_line_too_many_misses_every_time(self):
        assert lru_misses(list(range(101)) * 10, 100) == 1010

    def test_a_hit_makes_a_line_recent(self):
        assert lru_misses([1, 2, 1, 3, 1, 2], 2) == 4

    def test_matches_a_plain_list(self):
        rng = np.random.default_rng(6)
        for capacity in (1, 2, 5, 9):
            lines = rng.integers(0, 12, 400).tolist()
            assert lru_misses(lines, capacity) == reference_lru(lines, capacity)

    def test_accepts_a_generator(self):
        assert lru_misses((i % 3 for i in range(9)), 3) == 3

    def test_no_accesses(self):
        assert lru_misses([], 4) == 0

    @pytest.mark.parametrize("capacity", [0, -1])
    def test_bad_capacity(self, capacity):
        with pytest.raises(ValueError):
            lru_misses([1], capacity)


class TestBandwidth:
    def test_h100(self):
        assert memory_bandwidth(5120, 2 * 2.619) == pytest.approx(3.352e12, rel=1e-3)

    def test_rtx_5060_ti(self):
        assert memory_bandwidth(128, 28.0) == pytest.approx(448e9)

    def test_a_bus_need_not_be_whole_bytes_wide(self):
        assert memory_bandwidth(12, 1.0) == pytest.approx(1.5e9)

    @pytest.mark.parametrize(("bits", "speed"), [(0, 1.0), (1, 0.0), (-8, 1.0), (8, -1.0)])
    def test_bad_bus(self, bits, speed):
        with pytest.raises(ValueError):
            memory_bandwidth(bits, speed)

    def test_transactions_in_flight(self):
        assert transactions_in_flight(448e9, 300e-9) == pytest.approx(4200)
        assert transactions_in_flight(448e9, 300e-9, 128) == pytest.approx(1050)
        assert transactions_in_flight(100.0, 0.5) == pytest.approx(1.5625)  # not rounded

    @pytest.mark.parametrize("args", [(0.0, 1.0), (1.0, 0.0), (1.0, 1.0, 0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0, -1)])
    def test_bad_flight(self, args):
        with pytest.raises(ValueError):
            transactions_in_flight(*args)
