"""How many machines a load needs and what they cost.

Every price, rate and capacity is an argument. Money has no unit here: whatever goes in comes out.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

TOKENS_PER_PRICE = 1_000_000  # prices are quoted per million tokens
ROUNDING = 1e-9  # a quotient this close above a whole number is that whole number


@dataclass(frozen=True)
class Usage:
    """What one fleet did over some period: machine-seconds by activity, and the tokens it handled."""

    prefill_s: float
    decode_s: float
    idle_s: float
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class TokenPrices:
    """Cost per million tokens."""

    input: float
    output: float


@dataclass(frozen=True)
class Step:
    """One step of a simulated fleet: machines able to serve, machines paid for, requests left waiting at its end."""

    ready: int
    paid: int
    backlog: float


@dataclass(frozen=True)
class SelfHosting:
    """A month of running the model yourself.

    `fixed` is paid whatever the volume (people, monitoring). A machine costs `machine_price` a month and can handle
    `machine_tokens` tokens a month at the real shape of the load, nights included. `spares` machines carry no load.
    """

    fixed: float
    machine_price: float
    machine_tokens: float
    spares: int = 1


Decide = Callable[[int, float, float], int]  # ready machines, arrivals of the step, backlog -> machines wanted


def whole(quotient: float) -> int:
    """Round up, forgiving rounding errors: 100 * 1.1 / 10 is 11 machines, not 12."""
    return math.ceil(quotient - ROUNDING)


def token_prices(usage: Usage, hourly_price: float) -> TokenPrices:
    """Split the whole bill between input and output tokens.

    The bill is the price of every machine-second, idle ones included. Prefill pays for the input tokens and decode
    for the output tokens; idle time is shared in proportion to the two, so that input tokens and output tokens at
    these prices add up to the bill exactly. ValueError when a time is negative, when a token count is not positive,
    or when nothing was busy.
    """
    raise NotImplementedError


def fleet_size(peak_rate: float, capacity: float, margin: float = 0.0, spares: int = 0, zones: int = 1) -> int:
    """The smallest fleet that still carries peak_rate * (1 + margin) after a loss.

    `capacity` is the rate one machine serves within the SLO. The fleet must be large enough after losing any
    `spares` machines, and, with two zones or more, after losing any one whole zone; the two losses are not added.
    Machines are spread over the zones as evenly as possible, so the largest zone holds ceil(fleet / zones).
    ValueError unless peak_rate > 0, capacity > 0, margin >= 0, spares >= 0 and zones >= 1.
    """
    raise NotImplementedError


def fleet_cost(demand: Sequence[int], reserved: int, reserved_price: float, on_demand_price: float) -> float:
    """The cost of serving hours of which hour h needs `demand[h]` machines.

    `reserved` machines are paid every hour, used or not. An hour that needs more rents the difference on demand.
    """
    raise NotImplementedError


def best_reserved(demand: Sequence[int], price_ratio: float) -> int:
    """How many machines to reserve, for reserved price / on-demand price = `price_ratio`.

    The k-th machine is worth reserving when the share of hours that need at least k machines is greater than the
    ratio; an equal share costs the same either way and is not reserved. ValueError for no hours, a negative demand
    or a ratio that is not positive.
    """
    raise NotImplementedError


def desired_replicas(current: int, metric: float, target: float, tolerance: float = 0.1) -> int:
    """The Kubernetes rule: ceil(current * metric / target), where `metric` is the average over the replicas.

    When metric / target is within `tolerance` of 1 (inclusive) the count stays. Never below 1.
    ValueError unless current >= 1, metric >= 0 and target > 0.
    """
    raise NotImplementedError


def simulate_fleet(
    arrivals: Sequence[float], capacity: float, decide: Decide, initial: int, start_steps: int, hold_steps: int = 1
) -> list[Step]:
    """Run a fleet whose new machines need `start_steps` steps before they serve.

    `arrivals[t]` requests arrive in step t and one ready machine serves up to `capacity` requests per step.
    The fleet starts with `initial` ready machines and no backlog. Each step does, in this order:
    1. machines ordered in step t - start_steps become ready;
    2. the ready machines serve the backlog and the arrivals, up to their capacity; the rest is the new backlog.
       This is the Step that is recorded, with every machine paid for, ready or starting;
    3. wanted = max(1, decide(ready, arrivals[t], backlog)). If more machines are wanted than are paid for, the
       difference is ordered. Otherwise the fleet shrinks at once to the largest `wanted` of the last `hold_steps`
       steps (this one included, or all so far when there are fewer; `initial` was never wanted): machines still
       starting are cancelled first, the latest order first, then ready machines leave.
    ValueError unless capacity > 0, initial >= 1, start_steps >= 1 and hold_steps >= 1.
    """
    raise NotImplementedError


def self_hosting_cost(plan: SelfHosting, tokens: float) -> float:
    """The monthly cost of `tokens` tokens: the fixed part and whole machines, at least one besides the spares."""
    raise NotImplementedError


def break_even(plan: SelfHosting, api_price: float) -> tuple[float, float] | None:
    """The monthly volumes (first, last) between which the cheaper side can change, in tokens.

    Below `first` the API, at `api_price` per million tokens, is always cheaper; at `first` self-hosting costs the
    same for the first time; above `last` self-hosting is always cheaper. In between the answer can flip each time
    another machine is needed. A tie counts as paid off: n full machines are enough as soon as they cost no more than
    the API price of the tokens they handle, equal included.
    None when a full machine costs at least as much as the API price of the tokens it handles, equal included: then no
    volume makes self-hosting cheaper for good.
    """
    raise NotImplementedError


def main() -> None:
    """A day of load under three fleets, then the volume from which self-hosting pays."""
    day = [60 * (60 + 40 * math.cos(2 * math.pi * (minute / 60 - 15) / 24)) for minute in range(1440)]
    for minute in range(540, 600):  # half as much again between 9 and 10 o'clock, reached within five minutes
        day[minute] *= 1 + 0.5 * min(1.0, (minute - 540) / 5)
    capacity = 600.0  # requests one machine serves in a minute

    def follow(target: float) -> Decide:
        return lambda ready, arriving, backlog: whole((arriving + backlog) / (capacity * target))

    peak = fleet_size(max(day), capacity, margin=0.1, spares=1)
    for name, target, initial in (("fixed", None, peak), ("target 0.95", 0.95, 4), ("target 0.65", 0.65, 5)):
        decide = follow(target) if target else (lambda ready, arriving, backlog: peak)
        steps = simulate_fleet(day, capacity, decide, initial, start_steps=10, hold_steps=5)
        hours = sum(step.paid for step in steps) / 60
        print(f"{name}: {hours:.0f} machine-hours, longest backlog {max(step.backlog for step in steps):.0f} requests")

    plan = SelfHosting(fixed=10_000, machine_price=2_000, machine_tokens=8e9)
    print("break-even, billion tokens a month:", [round(v / 1e9, 1) for v in break_even(plan, 0.5) or ()])


if __name__ == "__main__":
    main()
