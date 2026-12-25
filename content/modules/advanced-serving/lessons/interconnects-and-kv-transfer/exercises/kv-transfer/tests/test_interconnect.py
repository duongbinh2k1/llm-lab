import math
from fractions import Fraction

import numpy as np
import pytest
from interconnect import (
    Flow,
    bandwidth_for_delay,
    finish_times,
    layerwise_finish,
    max_min_rates,
    transfer_time,
)

GB = 1e9
KV_BYTES = 131_072  # Llama 3 8B, per token


def random_network(rng, flows, links=5):
    names = [f"link{i}" for i in range(links)]
    capacities = {name: float(rng.integers(1, 60)) for name in names}
    routes = [tuple(rng.choice(names, size=rng.integers(1, 4), replace=False).tolist()) for _ in range(flows)]
    return routes, capacities


def exact_rates(routes, capacities):
    """Progressive filling in rational numbers, raising all rates together instead of looking for one link at a time."""
    rates = [Fraction(0)] * len(routes)
    frozen = [False] * len(routes)
    while not all(frozen):
        room = {}
        for link, capacity in capacities.items():
            growing = sum(1 for i, route in enumerate(routes) if link in route and not frozen[i])
            used = sum((rates[i] for i, route in enumerate(routes) if link in route), Fraction(0))
            if growing:
                room[link] = (Fraction(capacity) - used) / growing
        raise_by = min(room.values())
        full = {link for link, value in room.items() if value == raise_by}
        rates = [rate if frozen[i] else rate + raise_by for i, rate in enumerate(rates)]
        frozen = [frozen[i] or bool(full & set(route)) for i, route in enumerate(routes)]
    return rates


def exact_finish(flows, capacities):
    """The fluid model event by event in rational numbers, without latency."""
    left = [Fraction(flow.size_bytes) for flow in flows]
    end = [Fraction(flow.start_s) for flow in flows]
    now = Fraction(0)
    while any(left):
        active = [i for i, flow in enumerate(flows) if left[i] and flow.start_s <= now]
        future = [Fraction(flow.start_s) for i, flow in enumerate(flows) if left[i] and flow.start_s > now]
        rates = exact_rates([flows[i].route for i in active], capacities) if active else []
        steps = [left[i] / rate for i, rate in zip(active, rates, strict=True)] + [start - now for start in future]
        step = min(steps)
        now += step
        for i, rate in zip(active, rates, strict=True):
            left[i] -= rate * step
            if not left[i]:
                end[i] = now
    return [float(value) for value in end]


# --- transfer_time ---


def test_transfer_time_of_the_lesson():
    seconds = transfer_time(2000 * KV_BYTES, 50 * GB, 10e-6)
    assert seconds == pytest.approx(10e-6 + 262_144_000 / 50e9), "one message costs latency + bytes / bandwidth"


def test_each_message_pays_the_latency_once():
    one = transfer_time(4e6, 50 * GB, 10e-6)
    many = transfer_time(4e6, 50 * GB, 10e-6, messages=64)
    assert many - one == pytest.approx(63 * 10e-6), "64 messages pay 63 more latencies, and the same time for the bytes"


def test_half_the_bandwidth_at_latency_times_bandwidth():
    size = 10e-6 * 50 * GB
    assert size / transfer_time(size, 50 * GB, 10e-6) == pytest.approx(25 * GB)


def test_zero_bytes_still_cost_the_latency():
    assert transfer_time(0, 50 * GB, 10e-6) == pytest.approx(10e-6)


@pytest.mark.parametrize(
    "arguments",
    [(-1, 1.0, 0.0), (1, 0.0, 0.0), (1, -1.0, 0.0), (1, 1.0, -1e-6), (1, 1.0, 0.0, 0), (1, math.inf, 0.0)],
)
def test_transfer_time_rejects_invalid_arguments(arguments):
    with pytest.raises(ValueError):
        transfer_time(*arguments)


# --- max_min_rates ---


def test_three_flows_worked_by_hand():
    routes = [("a", "b"), ("a",), ("b",)]
    rates = max_min_rates(routes, {"a": 10.0, "b": 4.0})
    assert rates == pytest.approx((2.0, 8.0, 2.0)), "b fills first at 2 each; the flow alone on a takes the rest, 8"


def test_a_single_flow_gets_its_narrowest_link():
    assert max_min_rates([("nic", "switch", "port")], {"nic": 50.0, "switch": 400.0, "port": 25.0}) == (25.0,)


def test_two_senders_share_the_port_of_one_receiver():
    ports = {"gpu0.out": 450.0, "gpu1.out": 450.0, "gpu2.in": 450.0}
    assert max_min_rates([("gpu0.out", "gpu2.in"), ("gpu1.out", "gpu2.in")], ports) == pytest.approx((225.0, 225.0))


def test_disjoint_pairs_do_not_slow_each_other():
    ports = {f"gpu{i}.{way}": 450.0 for i in range(4) for way in ("in", "out")}
    assert max_min_rates([("gpu0.out", "gpu1.in"), ("gpu2.out", "gpu3.in")], ports) == pytest.approx((450.0, 450.0))


def test_links_may_be_listed_in_any_order():
    routes = [("a", "b"), ("b", "c"), ("c",)]
    capacities = {"a": 3.0, "b": 9.0, "c": 7.0}
    forward = max_min_rates(routes, capacities)
    backward = max_min_rates([route[::-1] for route in routes], dict(reversed(capacities.items())))
    assert forward == pytest.approx(backward)


def test_no_flow_gives_no_rate():
    assert max_min_rates([], {"a": 1.0}) == ()


@pytest.mark.parametrize("seed", range(6))
def test_rates_match_an_exact_reference(seed):
    routes, capacities = random_network(np.random.default_rng(seed), flows=9)
    expected = [float(rate) for rate in exact_rates(routes, capacities)]
    assert max_min_rates(routes, capacities) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_every_flow_has_a_full_link_where_nobody_is_faster(seed):
    routes, capacities = random_network(np.random.default_rng(100 + seed), flows=12)
    rates = max_min_rates(routes, capacities)
    load = {link: sum(r for r, route in zip(rates, routes, strict=True) if link in route) for link in capacities}
    assert all(load[link] <= capacities[link] * (1 + 1e-9) for link in capacities), "a link carries more than it can"
    for rate, route in zip(rates, routes, strict=True):
        bottlenecks = [
            link
            for link in route
            if load[link] >= capacities[link] * (1 - 1e-9)
            and all(rate >= other * (1 - 1e-9) for other, r in zip(rates, routes, strict=True) if link in r)
        ]
        assert bottlenecks, f"the flow on {route} could still be raised without lowering a slower flow"


@pytest.mark.parametrize("routes", [[()], [("a", "a")], [("a", "missing")]])
def test_rates_reject_invalid_routes(routes):
    with pytest.raises(ValueError):
        max_min_rates(routes, {"a": 1.0})


def test_rates_reject_a_link_without_capacity():
    with pytest.raises(ValueError):
        max_min_rates([("a",)], {"a": 1.0, "down": 0.0})


# --- finish_times ---


def test_one_flow_equals_transfer_time():
    (arrival,) = finish_times([Flow(("nic",), 262e6, 0.5)], {"nic": 50 * GB}, latency_s=10e-6)
    assert arrival == pytest.approx(0.5 + transfer_time(262e6, 50 * GB, 10e-6))


def test_rates_change_when_a_flow_joins_and_when_one_ends():
    flows = [Flow(("link",), 60.0, 0.0), Flow(("link",), 20.0, 2.0)]
    # alone until 2 s: 20 sent; then 5 each: the second is done at 6 s; the first has 20 left and is alone again
    assert finish_times(flows, {"link": 10.0}) == pytest.approx((8.0, 6.0))


def test_a_freed_link_speeds_up_flows_elsewhere():
    flows = [Flow(("a", "b"), 4.0), Flow(("a",), 24.0), Flow(("b",), 2.0)]
    expected = exact_finish(flows, {"a": 10, "b": 4})
    assert finish_times(flows, {"a": 10.0, "b": 4.0}) == pytest.approx(expected)


def test_an_idle_gap_between_two_flows():
    flows = [Flow(("a",), 10.0, 0.0), Flow(("a",), 10.0, 5.0)]
    assert finish_times(flows, {"a": 10.0}) == pytest.approx((1.0, 6.0)), "nothing is in flight between 1 s and 5 s"


def test_flows_may_be_given_in_any_order():
    flows = [Flow(("a",), 10.0, 3.0), Flow(("a",), 40.0, 0.0), Flow(("a",), 5.0, 1.0)]
    forward = finish_times(flows, {"a": 10.0})
    assert forward == pytest.approx(exact_finish(flows, {"a": 10}))
    assert finish_times(flows[::-1], {"a": 10.0}) == pytest.approx(forward[::-1])


def test_a_flow_without_bytes_slows_nobody():
    flows = [Flow(("a",), 0.0, 0.5), Flow(("a",), 10.0, 0.0)]
    assert finish_times(flows, {"a": 10.0}, latency_s=0.1) == pytest.approx((0.6, 1.1))


def test_equal_flows_finish_together_and_no_event_repeats_forever():
    flows = [Flow(("a",), 1e9 / 3, 0.1)] * 7
    assert finish_times(flows, {"a": 0.7e9}) == pytest.approx((0.1 + 7 / 2.1,) * 7)


@pytest.mark.parametrize("seed", range(8))
def test_finish_times_match_an_exact_reference(seed):
    rng = np.random.default_rng(seed)
    routes, capacities = random_network(rng, flows=7)
    flows = [Flow(route, float(rng.integers(1, 200)), float(rng.integers(0, 12))) for route in routes]
    assert finish_times(flows, capacities) == pytest.approx(exact_finish(flows, capacities), rel=1e-6)


def test_one_link_moves_its_bytes_at_full_rate():
    flows = [Flow(("a",), size) for size in (3.0, 11.0, 26.0)]
    assert max(finish_times(flows, {"a": 8.0})) == pytest.approx(5.0), "40 bytes at 8 byte/s take 5 s however shared"


def test_no_flows_at_all():
    assert finish_times([], {"a": 1.0}) == ()


@pytest.mark.parametrize("flow", [Flow(("a",), -1.0), Flow(("a",), 1.0, -1.0), Flow(("b",), 1.0), Flow((), 0.0)])
def test_finish_times_reject_invalid_flows(flow):
    with pytest.raises(ValueError):
        finish_times([flow], {"a": 1.0})


def test_finish_times_reject_a_negative_latency():
    with pytest.raises(ValueError):
        finish_times([Flow(("a",), 1.0)], {"a": 1.0}, latency_s=-1e-6)


def test_inputs_are_not_changed():
    routes, capacities = [["a", "b"], ["b"]], {"a": 2.0, "b": 3.0}
    flows = [Flow(("a", "b"), 4.0), Flow(("b",), 5.0, 1.0)]
    max_min_rates(routes, capacities)
    finish_times(flows, capacities)
    assert routes == [["a", "b"], ["b"]] and capacities == {"a": 2.0, "b": 3.0}
    assert flows == [Flow(("a", "b"), 4.0), Flow(("b",), 5.0, 1.0)]


# --- layerwise_finish ---


def test_fast_link_leaves_one_layer_to_wait_for():
    finish = layerwise_finish([4.0] * 8, [3.0] * 8, bandwidth=1.0)
    assert finish - 32.0 == pytest.approx(3.0), "each message is gone before the next layer is ready"


def test_slow_link_builds_a_queue():
    finish = layerwise_finish([2.0] * 8, [3.0] * 8, bandwidth=1.0)
    assert finish - 16.0 == pytest.approx(8 * 3.0 - 7 * 2.0), "first message starts at 2, then 8 of them back to back"


def test_latency_occupies_the_link_for_every_layer():
    assert layerwise_finish([1.0] * 4, [2.0] * 4, bandwidth=2.0, latency_s=0.5) == pytest.approx(1.0 + 4 * 1.5)


def test_layers_of_different_cost():
    # computed at 1, 6, 7; the messages of 4, 1 and 2 seconds end at 5, 7 and 9
    assert layerwise_finish([1.0, 5.0, 1.0], [4.0, 1.0, 2.0], bandwidth=1.0) == pytest.approx(9.0)


@pytest.mark.parametrize("bandwidth", [0.5, 1.0, 5.0, 100.0])
def test_layer_by_layer_lies_between_its_two_bounds(bandwidth):
    rng = np.random.default_rng(3)
    compute, sizes = rng.uniform(0.1, 2, 12).tolist(), rng.uniform(0.1, 2, 12).tolist()
    finish = layerwise_finish(compute, sizes, bandwidth)
    assert finish <= sum(compute) + sum(sizes) / bandwidth + 1e-9, "never later than sending after the prefill"
    assert finish >= sum(compute) + sizes[-1] / bandwidth - 1e-9, "the last layer always has to be waited for"


def test_one_layer_is_the_same_as_sending_after_the_prefill():
    assert layerwise_finish([2.0], [6.0], 3.0, 0.5) == pytest.approx(2.0 + transfer_time(6.0, 3.0, 0.5))


@pytest.mark.parametrize(
    "arguments",
    [([], [], 1.0), ([1.0], [1.0, 1.0], 1.0), ([-1.0], [1.0], 1.0), ([1.0], [-1.0], 1.0), ([1.0], [1.0], 0.0)],
)
def test_layerwise_finish_rejects_invalid_arguments(arguments):
    with pytest.raises(ValueError):
        layerwise_finish(*arguments)


# --- bandwidth_for_delay ---


def test_equal_layers_need_one_layer_of_bytes_per_layer_of_compute():
    needed = bandwidth_for_delay([2.0] * 10, [6.0] * 10, latency_s=0.0, max_delay_s=2.0)
    assert needed == pytest.approx(3.0), "6 bytes every 2 s, and the last layer gets the same 2 s"


@pytest.mark.parametrize("latency_s", [0.0, 0.01])
@pytest.mark.parametrize("seed", range(4))
def test_needed_bandwidth_is_the_smallest_that_works(seed, latency_s):
    rng = np.random.default_rng(seed)
    compute, sizes = rng.uniform(0.1, 2, 9).tolist(), rng.uniform(0, 5, 9).tolist()
    limit = sum(compute) + 0.4
    needed = bandwidth_for_delay(compute, sizes, latency_s, 0.4)
    assert layerwise_finish(compute, sizes, needed * (1 + 1e-9), latency_s) <= limit * (1 + 1e-9)
    assert layerwise_finish(compute, sizes, needed * 0.999, latency_s) > limit, "a slower link would also do"


def test_the_binding_layer_may_be_in_the_middle():
    needed = bandwidth_for_delay([1.0, 1.0, 1.0, 5.0], [0.0, 90.0, 0.0, 1.0], latency_s=0.0, max_delay_s=1.0)
    assert needed == pytest.approx(91.0 / 7.0), "layer 2 is ready at 2 s; 91 bytes must arrive before 9 s"


def test_no_bandwidth_beats_the_latency():
    assert bandwidth_for_delay([1.0, 1.0], [1.0, 1.0], latency_s=0.5, max_delay_s=0.4) == math.inf
    assert bandwidth_for_delay([1.0, 1.0], [1.0, 1.0], latency_s=0.5, max_delay_s=0.5) == math.inf


def test_nothing_to_send_needs_no_bandwidth():
    assert bandwidth_for_delay([1.0, 1.0], [0.0, 0.0], latency_s=0.0, max_delay_s=0.0) == 0.0


@pytest.mark.parametrize("arguments", [([], [], 0.0, 1.0), ([1.0], [1.0], -1.0, 1.0), ([1.0], [1.0], 0.0, -1.0)])
def test_bandwidth_for_delay_rejects_invalid_arguments(arguments):
    with pytest.raises(ValueError):
        bandwidth_for_delay(*arguments)


def test_the_ports_of_the_lesson():
    routes = [("p1.out", "d1.in"), ("p1.out", "d2.in"), ("p2.out", "d1.in"), ("p2.out", "d1.in")]
    rates = max_min_rates(routes, {"p1.out": 50.0, "p2.out": 50.0, "d1.in": 50.0, "d2.in": 50.0})
    assert rates == pytest.approx((50 / 3, 100 / 3, 50 / 3, 50 / 3)), "d1.in fills first; p1 -> d2 takes the rest"


def test_eight_senders_queue_at_the_port_of_one_receiver():
    ports = {f"p{i}.out": 50 * GB for i in range(8)} | {"d.in": 50 * GB}
    flows = [Flow((f"p{i}.out", "d.in"), 2000 * KV_BYTES) for i in range(8)]
    expected = 10e-6 + 8 * 2000 * KV_BYTES / 50e9
    assert finish_times(flows, ports, latency_s=10e-6) == pytest.approx((expected,) * 8), "each arrival has the latency"


def test_flows_that_end_almost_together_are_two_events():
    flows = [Flow(("a",), 1000.0), Flow(("a",), 1000.5)]
    assert finish_times(flows, {"a": 1.0}) == pytest.approx((2000.0, 2000.5), rel=1e-9)


def test_a_layer_without_bytes_still_costs_the_latency():
    assert layerwise_finish([1.0, 1.0], [0.0, 0.0], bandwidth=1.0, latency_s=3.0) == pytest.approx(7.0)


def test_latencies_alone_can_break_the_limit():
    assert bandwidth_for_delay([1.0, 1.0], [0.0, 0.0], latency_s=0.5, max_delay_s=0.25) == math.inf
    assert bandwidth_for_delay([1.0, 1.0], [0.0, 0.0], latency_s=0.5, max_delay_s=0.5) == 0.0
