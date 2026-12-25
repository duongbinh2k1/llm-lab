import heapq
import math

import numpy as np
import pytest
from warp_model import (
    Kernel,
    Occupancy,
    Schedule,
    Sm,
    WarpCost,
    branch_cost,
    loop_cost,
    occupancy,
    simulate_scheduler,
    warps_to_saturate,
)

H100 = Sm(max_warps=64, max_blocks=32, shared_bytes=228 * 1024)
RTX_5060_TI = Sm(max_warps=48, max_blocks=24, shared_bytes=100 * 1024)


def fits(kernel: Kernel, sm: Sm, blocks: int) -> dict[str, bool]:
    """Whether `blocks` blocks stay within each limit, counted by adding them up."""
    warps_per_block = -(-kernel.threads_per_block // 32)
    units_per_warp = -(-kernel.registers_per_thread * 32 // sm.register_unit)
    used = {"warps": 0, "blocks": 0, "registers": 0, "shared": 0}
    for _ in range(blocks):
        used["warps"] += warps_per_block
        used["blocks"] += 1
        used["shared"] += kernel.shared_bytes_per_block
    fullest_part = -(-used["warps"] // sm.schedulers)  # warps spread evenly over the schedulers
    used["registers"] = fullest_part * units_per_warp * sm.register_unit
    return {
        "warps": used["warps"] <= sm.max_warps,
        "blocks": used["blocks"] <= sm.max_blocks,
        "registers": used["registers"] <= sm.registers // sm.schedulers,
        "shared": kernel.shared_bytes_per_block == 0 or used["shared"] <= sm.shared_bytes,
    }


def reference_schedule(num_warps: int, latencies: list[int]) -> int:
    """Independent event loop: a heap keyed by when a warp may issue, drained into a second heap by last issue."""
    pending = [(0, w) for w in range(num_warps)]
    heapq.heapify(pending)
    ready: list[tuple[int, int]] = []
    position, last = [0] * num_warps, [-1] * num_warps
    cycle, finish = 0, 0
    while pending or ready:
        while pending and pending[0][0] <= cycle:
            warp = heapq.heappop(pending)[1]
            heapq.heappush(ready, (last[warp], warp))
        if ready:
            warp = heapq.heappop(ready)[1]
            end = cycle + latencies[position[warp]]
            finish, last[warp] = max(finish, end), cycle
            position[warp] += 1
            if position[warp] < len(latencies):
                heapq.heappush(pending, (end, warp))
        cycle += 1
    return finish


class TestBranchCost:
    def test_one_path_costs_that_path(self):
        assert branch_cost([1] * 32, [7, 11]) == WarpCost(11, 11 * 32, 11 * 32)

    def test_a_warp_pays_every_path_it_takes_once(self):
        cost = branch_cost([0] * 31 + [1], [10, 90])
        assert (cost.cycles, cost.useful) == (100, 31 * 10 + 90)

    def test_paths_nobody_takes_are_free(self):
        assert branch_cost([0, 2] * 16, [5, 1000, 6]).cycles == 11

    def test_warps_are_consecutive_threads(self):
        threads = np.arange(256)
        assert branch_cost(threads % 4, [100] * 4).cycles == 8 * 400
        assert branch_cost(threads // 32 % 4, [100] * 4).cycles == 8 * 100

    def test_efficiency_of_equal_paths(self):
        assert branch_cost(np.arange(64) % 8, [30] * 8).efficiency == pytest.approx(1 / 8)

    def test_idle_lanes_of_a_partial_last_warp_count_as_offered(self):
        cost = branch_cost([0] * 40, [10])
        assert cost == WarpCost(20, 640, 400)

    def test_warp_size_is_an_argument(self):
        assert branch_cost([0, 1, 0, 1], [3, 4], warp_size=2) == WarpCost(14, 28, 14)
        assert branch_cost([0, 0, 1, 1], [3, 4], warp_size=2).cycles == 7

    def test_no_threads(self):
        cost = branch_cost([], [1])
        assert (cost.cycles, cost.useful, cost.efficiency) == (0, 0, 1.0)

    @pytest.mark.parametrize("paths", [[0, 2], [-1, 0]])
    def test_unknown_path(self, paths):
        with pytest.raises(ValueError):
            branch_cost(paths, [1, 1])

    @pytest.mark.parametrize("costs", [[-1], [1, -1]])
    def test_negative_cost_even_of_a_path_nobody_takes(self, costs):
        with pytest.raises(ValueError):
            branch_cost([0], costs)

    def test_a_path_may_cost_nothing(self):
        assert branch_cost([0, 1], [0, 5], warp_size=2) == WarpCost(5, 10, 5)

    def test_threads_must_be_one_dimensional(self):
        with pytest.raises(ValueError):
            branch_cost(np.zeros((2, 32), dtype=int), [1])


class TestLoopCost:
    def test_a_warp_waits_for_its_last_thread(self):
        cost = loop_cost([1] * 31 + [100], 3)
        assert (cost.cycles, cost.useful) == (300, 131 * 3)

    def test_sum_over_warps_of_the_maximum(self):
        trips = np.random.default_rng(0).integers(0, 50, 200)
        expected = sum(max(trips[i : i + 32]) for i in range(0, 200, 32))
        cost = loop_cost(trips, 1)
        assert cost == WarpCost(expected, expected * 32, int(trips.sum()))

    def test_sorting_the_threads_never_costs_more(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            trips = rng.integers(0, 1000, 256)
            mixed, grouped = loop_cost(trips, 1), loop_cost(np.sort(trips), 1)
            assert grouped.cycles <= mixed.cycles
            assert grouped.useful == mixed.useful

    def test_a_body_may_cost_nothing(self):
        assert loop_cost([3, 4], 0) == WarpCost(0, 0, 0)

    def test_a_padded_batch_is_one_wide_warp(self):
        assert loop_cost([10, 20, 100, 30], 1, warp_size=4).efficiency == pytest.approx(160 / 400)

    @pytest.mark.parametrize(("trips", "body"), [([1, -1], 1), ([1], -1)])
    def test_bad_input(self, trips, body):
        with pytest.raises(ValueError):
            loop_cost(trips, body)

    def test_warp_size_must_be_positive(self):
        with pytest.raises(ValueError):
            loop_cost([1], 1, warp_size=0)

    def test_does_not_change_its_input(self):
        trips = np.arange(40)
        loop_cost(trips, 2)
        np.testing.assert_array_equal(trips, np.arange(40))


class TestOccupancy:
    def test_limited_by_warps(self):
        assert occupancy(Kernel(256, 16), H100) == Occupancy(8, 64, ("warps",))

    def test_limited_by_registers(self):
        assert occupancy(Kernel(256, 40), H100) == Occupancy(6, 48, ("registers",))

    def test_limited_by_shared_memory(self):
        assert occupancy(Kernel(256, 16, 48 * 1024), H100) == Occupancy(4, 32, ("shared",))

    def test_limited_by_block_slots(self):
        assert occupancy(Kernel(32, 16), H100) == Occupancy(32, 32, ("blocks",))

    def test_every_limit_that_is_reached_is_named(self):
        assert occupancy(Kernel(256, 32), H100).limiters == ("registers", "warps")

    def test_same_kernel_on_a_smaller_sm(self):
        assert occupancy(Kernel(256, 40, 20 * 1024), RTX_5060_TI) == Occupancy(5, 40, ("shared",))

    def test_a_partial_warp_takes_a_whole_slot(self):
        assert occupancy(Kernel(33, 8), H100) == Occupancy(32, 64, ("blocks", "warps"))

    def test_registers_are_handed_out_in_units(self):
        assert occupancy(Kernel(256, 33), H100).blocks == occupancy(Kernel(256, 40), H100).blocks == 6
        fine = Sm(64, 32, shared_bytes=0, register_unit=32)
        assert occupancy(Kernel(256, 33), fine).blocks == 7

    def test_a_warp_takes_its_registers_from_one_scheduler(self):
        # 2 560 registers per warp: 6 warps in each quarter of 16 384, so 24 warps, although 65 536 // 2 560 = 25.
        assert occupancy(Kernel(32, 80), H100) == Occupancy(24, 24, ("registers",))

    def test_a_block_that_does_not_fit(self):
        got = occupancy(Kernel(1024, 80), H100)
        assert got == Occupancy(0, 0, ("registers",))

    def test_without_shared_memory_it_is_not_a_limit(self):
        sm = Sm(max_warps=4, max_blocks=9, shared_bytes=0)
        assert occupancy(Kernel(32, 8), sm) == Occupancy(4, 4, ("warps",))
        assert occupancy(Kernel(32, 8, 1024), sm) == Occupancy(0, 0, ("shared",))

    def test_registers_and_schedulers_of_the_sm_are_arguments(self):
        assert occupancy(Kernel(32, 8), Sm(64, 32, registers=1024)) == Occupancy(4, 4, ("registers",))
        assert occupancy(Kernel(32, 80), Sm(64, 32, schedulers=1)) == Occupancy(25, 25, ("registers",))

    def test_matches_adding_blocks_one_by_one(self):
        rng = np.random.default_rng(3)
        for _ in range(300):
            kernel = Kernel(int(rng.integers(1, 1025)), int(rng.integers(1, 256)), int(rng.integers(0, 40_000)))
            got = occupancy(kernel, RTX_5060_TI)
            assert all(fits(kernel, RTX_5060_TI, got.blocks).values())
            blocked = {name for name, ok in fits(kernel, RTX_5060_TI, got.blocks + 1).items() if not ok}
            assert set(got.limiters) == blocked
            assert got.warps == got.blocks * math.ceil(kernel.threads_per_block / 32)


class TestWarpsToSaturate:
    @pytest.mark.parametrize(("latency", "issue", "warps"), [(4, 1, 4), (4, 4, 16), (24, 1, 24)])
    def test_latency_times_issue_rate(self, latency, issue, warps):
        assert warps_to_saturate(latency, issue) == warps

    @pytest.mark.parametrize(("latency", "issue"), [(0, 1), (1, 0), (-4, 1), (4, -1), (-4, -1)])
    def test_bad_input(self, latency, issue):
        with pytest.raises(ValueError):
            warps_to_saturate(latency, issue)


class TestScheduler:
    @pytest.mark.parametrize("warps", [1, 2, 3, 4])
    def test_too_few_warps_leave_gaps(self, warps):
        got = simulate_scheduler(warps, [4] * 100)
        assert got == Schedule(99 * 4 + (warps - 1) + 4, warps * 100)

    @pytest.mark.parametrize("warps", [4, 5, 9])
    def test_enough_warps_fill_every_cycle(self, warps):
        assert simulate_scheduler(warps, [4] * 50).cycles == warps * 50 - 1 + 4

    def test_utilization_grows_until_the_latency_is_hidden(self):
        shares = [simulate_scheduler(w, [6] * 400).utilization for w in range(1, 9)]
        assert shares[:6] == pytest.approx([w / 6 for w in range(1, 7)], abs=0.01)
        assert shares[6:] == pytest.approx([1.0, 1.0], abs=0.01)

    def test_the_warp_that_issued_longest_ago_goes_first(self):
        # Always preferring warp 0 would run it ahead and leave warp 2 alone at the end: 24 cycles.
        assert simulate_scheduler(3, [2] * 6).cycles == 19

    def test_one_long_load_stalls_everybody(self):
        assert simulate_scheduler(8, [800, 4, 4]) == Schedule(reference_schedule(8, [800, 4, 4]), 24)

    def test_matches_an_independent_event_loop(self):
        rng = np.random.default_rng(4)
        for _ in range(60):
            warps = int(rng.integers(1, 9))
            latencies = [int(v) for v in rng.integers(1, 12, int(rng.integers(1, 15)))]
            got = simulate_scheduler(warps, latencies)
            assert got == Schedule(reference_schedule(warps, latencies), warps * len(latencies))

    @pytest.mark.parametrize(("warps", "latencies"), [(0, [1]), (1, []), (1, [0]), (1, [4, 0])])
    def test_bad_input(self, warps, latencies):
        with pytest.raises(ValueError):
            simulate_scheduler(warps, latencies)
