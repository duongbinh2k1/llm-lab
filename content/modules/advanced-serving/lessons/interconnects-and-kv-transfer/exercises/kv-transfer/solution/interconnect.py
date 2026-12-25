"""How long bytes take between GPUs: one message, several flows that share links, and a KV cache sent layer by layer.
Every bandwidth is in byte/s in ONE direction; nothing here measures or sleeps, all times are computed."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate

RELATIVE_TOLERANCE = 1e-9  # two events closer than this fraction of a time step are the same event


@dataclass(frozen=True)
class Flow:
    """Provided. Bytes that leave at `start_s` and cross every link of `route` at the same time, as a stream."""

    route: tuple[str, ...]
    size_bytes: float
    start_s: float = 0.0


def _check_link(bandwidth: float, latency_s: float) -> None:
    """Provided. A link needs a positive finite bandwidth and a finite latency that is not negative."""
    if not (0 < bandwidth < math.inf) or not (0 <= latency_s < math.inf):
        raise ValueError("bandwidth must be positive and latency_s must not be negative, both finite")


def _check_routes(routes: Sequence[Sequence[str]], capacities: Mapping[str, float]) -> None:
    """Provided. Every route names at least one known link, none of them twice, and capacities are positive."""
    if any(not (0 < capacity < math.inf) for capacity in capacities.values()):
        raise ValueError("every capacity must be positive and finite")
    for route in routes:
        if not route or len(set(route)) != len(route):
            raise ValueError(f"a route needs at least one link and no link twice: {route}")
        if unknown := [link for link in route if link not in capacities]:
            raise ValueError(f"unknown links {unknown}")


def _check_layers(compute_s: Sequence[float], layer_bytes: Sequence[float]) -> None:
    """Provided. One compute time and one size per layer, at least one layer, nothing negative."""
    if not compute_s or len(compute_s) != len(layer_bytes):
        raise ValueError("compute_s and layer_bytes need the same length, at least 1")
    if any(value < 0 for value in (*compute_s, *layer_bytes)):
        raise ValueError("times and sizes must not be negative")


def transfer_time(total_bytes: float, bandwidth: float, latency_s: float, messages: int = 1) -> float:
    """Seconds to send `total_bytes` split into `messages` messages, each sent after the previous one has arrived:
    `messages * latency_s + total_bytes / bandwidth`. ValueError when total_bytes < 0, messages < 1, or the link is
    invalid (`_check_link`)."""
    _check_link(bandwidth, latency_s)
    if total_bytes < 0 or messages < 1:
        raise ValueError("total_bytes must not be negative and messages must be at least 1")
    return messages * latency_s + total_bytes / bandwidth


def max_min_rates(routes: Sequence[Sequence[str]], capacities: Mapping[str, float]) -> tuple[float, ...]:
    """The max-min fair rate of each route (byte/s), in the order given, by progressive filling: every unfrozen flow has
    the same rate, which grows until some link is full; the flows crossing that link are frozen at that rate; repeat.

    `routes[i]` lists the links flow i crosses and `capacities` maps a link to its bandwidth. Call `_check_routes`
    first. Without routes the result is ()."""
    _check_routes(routes, capacities)
    left = dict(capacities)
    rates: dict[int, float] = {}
    while len(rates) < len(routes):
        active = [i for i in range(len(routes)) if i not in rates]
        crossing = Counter(link for i in active for link in routes[i])
        share = {link: left[link] / count for link, count in crossing.items()}
        bottleneck = min(share, key=share.__getitem__)
        rate = share[bottleneck]
        for i in active:
            if bottleneck in routes[i]:
                rates[i] = rate
                for link in routes[i]:
                    left[link] -= rate
    return tuple(rates[i] for i in range(len(routes)))


def finish_times(flows: Sequence[Flow], capacities: Mapping[str, float], latency_s: float = 0.0) -> tuple[float, ...]:
    """The time at which the last byte of each flow arrives, in the order given.

    Between two events (a flow starts or a flow has sent its last byte) every flow in progress sends at its
    `max_min_rates` rate; at each event the rates are computed again. A flow arrives `latency_s` after its last byte was
    sent. A flow of 0 bytes arrives at `start_s + latency_s` and never takes bandwidth from others. ValueError when a
    size, a start or latency_s is negative; routes are checked with `_check_routes`."""
    _check_routes([flow.route for flow in flows], capacities)
    if latency_s < 0 or any(flow.size_bytes < 0 or flow.start_s < 0 for flow in flows):
        raise ValueError("sizes, starts and latency_s must not be negative")
    arrival = [flow.start_s + latency_s for flow in flows]
    waiting = sorted((i for i, flow in enumerate(flows) if flow.size_bytes > 0), key=lambda i: flows[i].start_s)
    remaining: dict[int, float] = {}
    now = 0.0
    while waiting or remaining:
        if not remaining:
            now = max(now, flows[waiting[0]].start_s)
        while waiting and flows[waiting[0]].start_s <= now:
            index = waiting.pop(0)
            remaining[index] = flows[index].size_bytes
        active = list(remaining)
        rates = dict(zip(active, max_min_rates([flows[i].route for i in active], capacities), strict=True))
        drain = min(remaining[i] / rates[i] for i in active)
        next_start = flows[waiting[0]].start_s if waiting else math.inf
        step = min(drain, next_start - now)
        done = [i for i in active if remaining[i] <= rates[i] * step * (1 + RELATIVE_TOLERANCE)]
        now = next_start if next_start - now <= drain else now + drain
        remaining = {i: remaining[i] - rates[i] * step for i in active if i not in done}
        for i in done:
            arrival[i] = now + latency_s
    return tuple(arrival)


def layerwise_finish(
    compute_s: Sequence[float], layer_bytes: Sequence[float], bandwidth: float, latency_s: float = 0.0
) -> float:
    """The time, counted from the start of the prefill, at which the cache of the last layer has arrived when each layer
    is sent as soon as it is computed.

    Layers are computed one after another without waiting for the link. Layer l is one message that occupies the link
    for `latency_s + layer_bytes[l] / bandwidth`; it starts when layer l is computed and the message of layer l - 1 has
    arrived. ValueError from `_check_layers` or `_check_link`."""
    _check_layers(compute_s, layer_bytes)
    _check_link(bandwidth, latency_s)
    computed = 0.0
    link_free = 0.0
    for seconds, size in zip(compute_s, layer_bytes, strict=True):
        computed += seconds
        link_free = max(computed, link_free) + transfer_time(size, bandwidth, latency_s)
    return link_free


def bandwidth_for_delay(
    compute_s: Sequence[float], layer_bytes: Sequence[float], latency_s: float, max_delay_s: float
) -> float:
    """The smallest bandwidth (byte/s) at which layer-by-layer sending finishes at most `max_delay_s` after the last
    layer is computed: `layerwise_finish(...) <= sum(compute_s) + max_delay_s`.

    The last arrival is the maximum over l of: the time layer l is computed, plus the transfer times of layers l, l + 1,
    ..., L. Each l gives one condition on the bandwidth. Returns 0.0 when no byte has to be sent and the latencies fit,
    and `math.inf` when no bandwidth is enough. ValueError from `_check_layers`, or when latency_s or max_delay_s is
    negative."""
    _check_layers(compute_s, layer_bytes)
    if latency_s < 0 or max_delay_s < 0:
        raise ValueError("latency_s and max_delay_s must not be negative")
    layers = len(compute_s)
    computed = list(accumulate(compute_s))
    bytes_from = list(accumulate(reversed(layer_bytes)))[::-1]
    needed = 0.0
    for layer in range(layers):
        slack = computed[-1] + max_delay_s - computed[layer] - (layers - layer) * latency_s
        if slack < 0 or (slack == 0 and bytes_from[layer] > 0):
            return math.inf
        if bytes_from[layer] > 0:
            needed = max(needed, bytes_from[layer] / slack)
    return needed


def main() -> None:
    """Provided. A 2 000-token prompt of Llama 3 8B on an assumed H100 leaves over InfiniBand NDR."""
    layers, tokens, kv_bytes = 32, 2000, 131_072
    prefill_s = 2 * 8e9 * tokens / (0.7 * 989.5e12)
    compute = [prefill_s / layers] * layers
    sizes = [kv_bytes * tokens / layers] * layers
    after = transfer_time(sum(sizes), 50e9, 10e-6)
    by_layer = layerwise_finish(compute, sizes, 50e9, 10e-6) - prefill_s
    print(f"prefill {prefill_s * 1e3:.1f} ms; sent after the prefill: +{after * 1e3:.2f} ms; by layer: +", end="")
    print(f"{by_layer * 1e3:.2f} ms")
    ports = {"prefill-1.out": 50e9, "prefill-2.out": 50e9, "decode.in": 50e9}
    flows = [Flow(("prefill-1.out", "decode.in"), 262e6), Flow(("prefill-2.out", "decode.in"), 262e6, 0.002)]
    print("two senders, one receiver:", [round(t * 1e3, 2) for t in finish_times(flows, ports)], "ms")


if __name__ == "__main__":
    main()
