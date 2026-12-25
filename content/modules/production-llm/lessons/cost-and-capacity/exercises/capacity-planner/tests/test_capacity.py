import copy
import math

import numpy as np
import pytest
from capacity import (
    SelfHosting,
    Usage,
    best_reserved,
    break_even,
    desired_replicas,
    fleet_cost,
    fleet_size,
    self_hosting_cost,
    simulate_fleet,
    token_prices,
)

# ---------------------------------------------------------------- token_prices


def test_token_prices_by_hand():
    # One hour at 4 an hour: the busy half splits 1 : 3, so input tokens carry 1 and output tokens 3.
    got = token_prices(Usage(450, 1350, 1800, 10_000_000, 2_000_000), 4.0)
    assert got.input == pytest.approx(0.1)
    assert got.output == pytest.approx(1.5)


def test_the_prices_add_up_to_the_bill():
    rng = np.random.default_rng(0)
    for _ in range(20):
        prefill, decode, idle = (float(x) for x in rng.uniform(0, 5000, 3))
        usage = Usage(prefill, decode, idle, int(rng.integers(1, 10**8)), int(rng.integers(1, 10**8)))
        got = token_prices(usage, 2.5)
        paid = (got.input * usage.input_tokens + got.output * usage.output_tokens) / 1e6
        assert paid == pytest.approx(2.5 * (prefill + decode + idle) / 3600), "idle hours are part of the bill"


def test_idle_time_does_not_change_the_ratio():
    busy = token_prices(Usage(100, 300, 0, 1000, 1000), 1.0)
    idle = token_prices(Usage(100, 300, 400, 1000, 1000), 1.0)
    assert idle.input == pytest.approx(2 * busy.input)
    assert idle.output == pytest.approx(2 * busy.output)


def test_input_tokens_cost_nothing_without_prefill():
    got = token_prices(Usage(0, 1800, 1800, 1_000_000, 1_000_000), 4.0)
    assert (got.input, got.output) == (0, pytest.approx(4.0))


@pytest.mark.parametrize(
    "usage",
    [
        Usage(0, 0, 10, 5, 5),
        Usage(-1, 5, 0, 5, 5),
        Usage(5, -1, 0, 5, 5),
        Usage(1, 1, -1, 5, 5),
        Usage(1, 1, 0, 0, 5),
        Usage(1, 1, 0, 5, 0),
    ],
)
def test_token_prices_errors(usage):
    with pytest.raises(ValueError):
        token_prices(usage, 1.0)


# ---------------------------------------------------------------- fleet_size


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"peak_rate": 90, "capacity": 10}, 9),
        ({"peak_rate": 91, "capacity": 10}, 10),
        ({"peak_rate": 90, "capacity": 10, "margin": 0.25}, 12),
        ({"peak_rate": 90, "capacity": 10, "margin": 0.25, "spares": 1}, 13),
        ({"peak_rate": 90, "capacity": 10, "margin": 0.25, "spares": 1, "zones": 3}, 18),
        ({"peak_rate": 90, "capacity": 10, "margin": 0.25, "spares": 1, "zones": 2}, 24),
        ({"peak_rate": 90, "capacity": 10, "margin": 0.25, "spares": 8, "zones": 3}, 20),
        ({"peak_rate": 0.5, "capacity": 10, "zones": 3}, 2),
        ({"peak_rate": 100, "capacity": 10, "margin": 0.1}, 11),
    ],
)
def test_fleet_size(arguments, expected):
    assert fleet_size(**arguments) == expected, arguments


def test_fleet_size_is_the_smallest_that_survives():
    def survives(size, needed, spares, zones):
        largest = max(len(range(z, size, zones)) for z in range(zones))
        return size - spares >= needed and (zones == 1 or size - largest >= needed)

    for needed in range(1, 25):
        for spares in range(4):
            for zones in range(1, 6):
                expected = next(s for s in range(1, 200) if survives(s, needed, spares, zones))
                assert fleet_size(needed * 7.0, 7.0, 0.0, spares, zones) == expected, (needed, spares, zones)


@pytest.mark.parametrize("arguments", [(0, 1), (1, 0), (1, 1, -0.1), (1, 1, 0, -1), (1, 1, 0, 0, 0)])
def test_fleet_size_errors(arguments):
    with pytest.raises(ValueError):
        fleet_size(*arguments)


# ---------------------------------------------------------------- fleet_cost, best_reserved

DAY = [4, 3, 3, 2, 2, 3, 4, 6, 8, 10, 11, 12, 12, 12, 11, 11, 10, 10, 9, 9, 8, 7, 6, 5]


def test_fleet_cost_by_hand():
    # 2 reserved for 4 hours at 1, plus 0 + 0 + 1 + 3 on-demand hours at 2.5.
    assert fleet_cost([1, 2, 3, 5], 2, 1.0, 2.5) == pytest.approx(8 + 10)


def test_reserved_machines_cost_the_same_when_idle():
    assert fleet_cost([0, 0, 0], 4, 0.5, 1.0) == pytest.approx(6.0)


@pytest.mark.parametrize(("ratio", "expected"), [(0.4, 9), (0.6, 6), (0.7, 5), (0.9, 3), (1.0, 0), (1.5, 0)])
def test_best_reserved_for_a_day(ratio, expected):
    assert best_reserved(DAY, ratio) == expected


def test_an_equal_share_is_not_reserved():
    assert best_reserved([1, 1, 2, 2], 0.5) == 1
    assert best_reserved([0, 1], 0.5) == 0


def test_best_reserved_is_the_cheapest():
    rng = np.random.default_rng(1)
    for _ in range(60):
        demand = rng.integers(0, 15, int(rng.integers(1, 60))).tolist()
        ratio = float(rng.uniform(0.05, 1.2))
        costs = [fleet_cost(demand, k, ratio, 1.0) for k in range(17)]
        assert costs[best_reserved(demand, ratio)] == pytest.approx(min(costs))


@pytest.mark.parametrize(("demand", "ratio"), [([], 0.5), ([1, -1], 0.5), ([1], 0.0)])
def test_best_reserved_errors(demand, ratio):
    with pytest.raises(ValueError):
        best_reserved(demand, ratio)


# ---------------------------------------------------------------- desired_replicas


@pytest.mark.parametrize(
    ("current", "metric", "target", "expected"),
    [
        (4, 200, 100, 8),
        (4, 50, 100, 2),
        (5, 130, 100, 7),
        (5, 108, 100, 5),
        (20, 92, 100, 20),
        (10, 110, 100, 10),
        (10, 112, 100, 12),
        (15, 62, 30, 31),
        (3, 0, 100, 1),
    ],
)
def test_desired_replicas(current, metric, target, expected):
    assert desired_replicas(current, metric, target) == expected


def test_the_tolerance_is_an_argument():
    assert desired_replicas(10, 105, 100, tolerance=0.0) == 11
    assert desired_replicas(10, 140, 100, tolerance=0.5) == 10


def test_a_saturated_metric_limits_every_round():
    path = [5]
    while path[-1] < 20:
        path.append(desired_replicas(path[-1], 1.0, 0.8))  # utilisation cannot read more than 100 %
    assert path == [5, 7, 9, 12, 15, 19, 24]


@pytest.mark.parametrize("arguments", [(0, 1, 1), (1, -1, 1), (1, 1, 0)])
def test_desired_replicas_errors(arguments):
    with pytest.raises(ValueError):
        desired_replicas(*arguments)


# ---------------------------------------------------------------- simulate_fleet


def rows(steps):
    return [(s.ready, s.paid, s.backlog) for s in steps]


def always(count):
    return lambda ready, arriving, backlog: count


def script(*counts):
    """A policy that asks for the given counts, one per step."""
    remaining = iter(counts)
    return lambda ready, arriving, backlog: next(remaining)


def test_a_fleet_that_is_large_enough():
    assert rows(simulate_fleet([10, 20, 0], 10, always(2), 2, 1)) == [(2, 2, 0), (2, 2, 0), (2, 2, 0)]


def test_a_backlog_builds_up_and_drains():
    assert rows(simulate_fleet([30, 30, 0, 0], 10, always(2), 2, 1)) == [(2, 2, 10), (2, 2, 20), (2, 2, 0), (2, 2, 0)]


def test_ordered_machines_are_paid_before_they_serve():
    steps = rows(simulate_fleet([20] * 5, 10, always(2), 1, 3))
    assert steps == [(1, 1, 10), (1, 2, 20), (1, 2, 30), (2, 2, 30), (2, 2, 30)]


def test_machines_on_their_way_are_not_ordered_twice():
    assert max(s.paid for s in simulate_fleet([50] * 12, 10, always(5), 1, 4)) == 5


def test_orders_of_several_steps_arrive_in_turn():
    steps = simulate_fleet([0] * 6, 10, script(2, 4, 4, 5, 5, 5), 1, 2)
    assert [(s.ready, s.paid) for s in steps] == [(1, 1), (1, 2), (2, 4), (4, 4), (4, 5), (5, 5)]


def test_the_policy_sees_the_step_it_decides_after():
    seen = []

    def policy(ready, arriving, backlog):
        seen.append((ready, arriving, backlog))
        return 3

    simulate_fleet([25, 5, 40], 10, policy, 1, 2)
    assert seen == [(1, 25, 15), (1, 5, 10), (3, 40, 20)]


def test_ready_machines_leave_at_once():
    steps = simulate_fleet([0] * 3, 10, script(2, 2, 2), 5, 4)
    assert [(s.ready, s.paid) for s in steps] == [(5, 5), (2, 2), (2, 2)]


def test_starting_machines_are_cancelled_before_ready_ones():
    steps = simulate_fleet([0] * 6, 10, script(5, 3, 3, 3, 3, 3), 2, 3)
    assert [(s.ready, s.paid) for s in steps] == [(2, 2), (2, 5), (2, 3), (3, 3), (3, 3), (3, 3)]


def test_the_latest_order_is_cancelled_first():
    # Ordered 1 in step 0 and 2 in step 1; one of the later two is cancelled in step 2.
    steps = simulate_fleet([0] * 6, 10, script(2, 4, 3, 3, 3, 3), 1, 3)
    assert [(s.ready, s.paid) for s in steps] == [(1, 1), (1, 2), (1, 4), (2, 3), (3, 3), (3, 3)]


def test_holding_delays_only_the_way_down():
    steps = simulate_fleet([0] * 6, 10, script(4, 1, 1, 1, 1, 1), 4, 1, hold_steps=3)
    assert [s.paid for s in steps] == [4, 4, 4, 4, 1, 1]
    steps = simulate_fleet([0] * 4, 10, script(1, 4, 1, 1), 1, 1, hold_steps=3)
    assert [s.paid for s in steps] == [1, 1, 4, 4]


def test_the_initial_size_does_not_count_as_wanted():
    steps = simulate_fleet([0] * 3, 10, script(2, 2, 2), 5, 1, hold_steps=4)
    assert [s.paid for s in steps] == [5, 2, 2]


def test_the_hold_window_includes_the_current_step():
    steps = simulate_fleet([0] * 5, 10, script(3, 2, 2, 2, 2), 3, 1, hold_steps=2)
    assert [s.paid for s in steps] == [3, 3, 3, 2, 2]


def test_one_ready_machine_always_stays():
    assert [s.ready for s in simulate_fleet([0] * 4, 10, always(0), 3, 2)] == [3, 1, 1, 1]
    steps = simulate_fleet([0] * 4, 10, script(3, 0, 0, 0), 1, 3)
    assert [(s.ready, s.paid) for s in steps] == [(1, 1), (1, 3), (1, 1), (1, 1)]


def test_no_steps():
    assert simulate_fleet([], 10, always(1), 1, 1) == []


@pytest.mark.parametrize("arguments", [(0, 1, 1, 1), (10, 0, 1, 1), (10, 1, 0, 1), (10, 1, 1, 0)])
def test_simulate_fleet_errors(arguments):
    capacity, initial, start_steps, hold_steps = arguments
    with pytest.raises(ValueError):
        simulate_fleet([1.0], capacity, always(1), initial, start_steps, hold_steps)


def test_headroom_must_cover_the_growth_during_the_start():
    # The load grows 2 % a minute and a machine needs 10 minutes: utilisation must stay below 1.02 ** -10 = 0.82.
    load = [100 * 1.02**t for t in range(200)]
    worst = {}
    for target in (0.78, 0.9):

        def follow(ready, arriving, backlog, target=target):
            return math.ceil((arriving + backlog) / target)

        steps = simulate_fleet(load, 1.0, follow, math.ceil(100 / target), start_steps=10)
        worst[target] = max(s.backlog for s in steps)
    assert worst[0.78] == 0
    assert worst[0.9] > 0


# ---------------------------------------------------------------- self_hosting_cost, break_even

PLAN = SelfHosting(fixed=10_000, machine_price=2_000, machine_tokens=8e9, spares=1)


def test_self_hosting_cost_counts_whole_machines():
    assert self_hosting_cost(PLAN, 8e9) == pytest.approx(14_000)
    assert self_hosting_cost(PLAN, 8.1e9) == pytest.approx(16_000)
    assert self_hosting_cost(PLAN, 0) == pytest.approx(14_000), "one machine and its spare run even without load"


def test_a_rounding_error_does_not_buy_a_machine():
    plan = SelfHosting(fixed=0.0, machine_price=1.0, machine_tokens=0.7, spares=0)
    assert self_hosting_cost(plan, 15 * 0.7) == pytest.approx(15), "use whole: 15 * 0.7 / 0.7 is a little above 15"


def test_break_even_by_hand():
    # A full machine saves 2 000. Seven of them pay for 11 000 and the spare, eight for one more empty machine.
    first, last = break_even(SelfHosting(fixed=11_000, machine_price=2_000, machine_tokens=8e9, spares=1), 0.5)
    assert first == pytest.approx(54e9)
    assert last == pytest.approx(58e9)


# Powers of two, and 1 000 000 / 64 as the price: every quotient below is exact, in any order of operations.
EXACT = SelfHosting(fixed=1024.0, machine_price=512.0, machine_tokens=65536.0, spares=1)


def test_a_tie_counts_as_paid_off():
    # The API price of a full machine is 1 024. Three machines and the spare cost 3 072, the same as their tokens.
    first, last = break_even(EXACT, 15625.0)
    assert first == pytest.approx(3 * 65536), "three full machines cost exactly the API price: that is the break-even"
    assert last == pytest.approx(3584 * 64), "with a fifth machine, 4 096, four full machines are exactly enough"


def test_break_even_pays_for_at_least_one_machine():
    # Nothing fixed and no spare: the first machine costs 512, the API price of 512 * 64 tokens.
    first, last = break_even(SelfHosting(fixed=0.0, machine_price=512.0, machine_tokens=65536.0, spares=0), 15625.0)
    assert first == pytest.approx(512 * 64), "even the first token needs one whole machine"
    assert last == pytest.approx(512 * 64)


def test_break_even_against_a_scan():
    rng = np.random.default_rng(2)
    for _ in range(25):
        machine_tokens = float(rng.uniform(1e9, 2e10))
        machine_price = float(rng.uniform(500, 4000))
        plan = SelfHosting(float(rng.uniform(0, 40_000)), machine_price, machine_tokens, int(rng.integers(0, 3)))
        price = machine_price / machine_tokens * 1e6 * float(rng.uniform(1.3, 6))
        first, last = break_even(plan, price)
        volumes = np.linspace(1e-3, 2, 4001) * last
        cheaper = np.array([self_hosting_cost(plan, v) <= v * price / 1e6 for v in volumes])
        assert first <= last * (1 + 1e-9)
        assert not cheaper[volumes < first * (1 - 1e-6)].any(), "below `first` the API must be cheaper"
        assert cheaper[volumes > last * (1 + 1e-6)].all(), "above `last` self-hosting must be cheaper"
        for edge in (first, last):
            assert self_hosting_cost(plan, edge) == pytest.approx(edge * price / 1e6)


def test_no_volume_pays_for_an_expensive_machine():
    assert break_even(PLAN, 0.2) is None
    assert break_even(EXACT, 7812.5) is None, "a full machine that only earns its own price never pays the fixed part"
    assert break_even(PLAN, 0.26) is not None


# ---------------------------------------------------------------- inputs


def test_nothing_is_modified():
    demand, load = [3, 1, 2], [10.0, 50.0, 5.0]
    before = copy.deepcopy((demand, load))
    best_reserved(demand, 0.5)
    fleet_cost(demand, 1, 1.0, 2.0)
    simulate_fleet(load, 10.0, always(2), 1, 1)
    assert (demand, load) == before
