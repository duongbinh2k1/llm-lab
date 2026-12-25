"""A router in front of machines that serve the same model. It never sees the present: load and cache come from reports
that are already old, a silent machine may be dead or slow, and every retry is extra load. The caller owns the clock."""

from __future__ import annotations

import random
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    request_id: int
    prompt_tokens: int
    prefix: str = ""  # name of the shared prefix the prompt starts with, "" when there is none
    prefix_tokens: int = 0
    deadline_s: float = float("inf")  # when the first token must be there


@dataclass(frozen=True)
class Report:
    """What a machine said about itself when the router asked."""

    taken_s: float  # when the router asked, on the router's own clock: clocks of two machines cannot be compared
    waiting_tokens: int = 0  # prompt tokens it still has to compute
    prefixes: frozenset[str] = frozenset()  # prefixes in its cache or in a prompt that waits there


def queue_tail(load: float, choices: int, length: int) -> float:
    """Share of the machines with at least `length` requests, in the limit of many machines, when every request takes
    the shortest of `choices` queues picked at random: load ** (1 + d + ... + d**(length - 1)), with d = choices. The
    share for length 0 is 1. ValueError unless 0 <= load < 1, choices >= 1 and length >= 0."""
    raise NotImplementedError


def two_choices(machines: Sequence[int], load: Callable[[int], float], rng: random.Random) -> int:
    """Draw two different machines with rng.sample and return the one with less load, the first drawn on a tie. A
    single machine is returned without a draw. ValueError when there is none."""
    raise NotImplementedError


@dataclass(frozen=True)
class Sent:
    at_s: float
    tokens: int  # tokens the machine has to compute for it, as estimated when it was sent
    prefix: str


class LoadView:
    """What this router believes about the machines: the newest report, corrected by what it has sent since."""

    def __init__(self) -> None:
        """Provided."""
        self.reports: dict[int, Report] = {}
        self.sent: dict[int, list[Sent]] = {}

    def on_report(self, machine: int, report: Report) -> None:
        """Keep the report if none is known or it was taken later than the known one, and then forget what was sent
        to the machine up to and including taken_s: the report contains it already. Otherwise nothing changes."""
        raise NotImplementedError

    def waiting_tokens(self, machine: int) -> int:
        """The reported tokens plus those of the requests sent since. A machine without a report starts at 0."""
        raise NotImplementedError

    def uncached_tokens(self, machine: int, request: Request) -> int:
        """Prompt tokens the machine must compute for this request: without the prefix when the report lists it, or a
        request with the same prefix was sent since."""
        raise NotImplementedError

    def on_send(self, machine: int, request: Request, now_s: float) -> None:
        """Remember a request sent now, with the tokens the machine had to compute as seen just before."""
        raise NotImplementedError

    def cheapest(self, machines: Collection[int], request: Request) -> int:
        """The machine with the smallest waiting + uncached tokens; ties go to fewer waiting tokens, then to the
        smaller number. ValueError when there is none."""
        raise NotImplementedError


class Health:
    """Up or down, per machine. One bad answer proves nothing, so a state changes only after several in a row."""

    def __init__(self, fail_after: int, rise_after: int, min_share: float) -> None:
        """Provided. min_share: the smallest share of the machines that can carry the load."""
        if fail_after < 1 or rise_after < 1 or not 0 <= min_share <= 1:
            raise ValueError("thresholds start at 1 and min_share is between 0 and 1")
        self.fail_after = fail_after
        self.rise_after = rise_after
        self.min_share = min_share
        self.down: set[int] = set()
        self.streak: dict[int, int] = {}  # results in a row that speak against the present state

    def on_result(self, machine: int, ok: bool) -> None:
        """Machines start up. fail_after failures in a row take a machine down, rise_after successes in a row bring
        it back; a result that agrees with the present state ends the row."""
        raise NotImplementedError

    def usable(self, pool: Sequence[int]) -> list[int]:
        """The machines of the pool that are up, in its order. When they are less than min_share of the pool, or
        none, the whole pool (fail open): a bet that the checks are wrong. It costs requests when the machines are
        really dead, and pays only when those that are up cannot carry the load, so the caller chooses min_share."""
        raise NotImplementedError


class RetryBudget:
    """Retries are paid from first attempts, so they can never be more than a fixed share of the traffic."""

    def __init__(self, ratio: float, cap: float) -> None:
        """Provided. The budget starts full."""
        if ratio < 0 or cap < 0:
            raise ValueError("ratio and cap must not be negative")
        self.ratio = ratio
        self.cap = cap
        self.balance = cap

    def on_first_attempt(self) -> None:
        """Pay in `ratio`, up to `cap`."""
        raise NotImplementedError

    def try_retry(self) -> bool:
        """Pay 1 and return True if the balance has it; otherwise return False and change nothing."""
        raise NotImplementedError


@dataclass(frozen=True)
class Flight:
    request: Request
    machine: int  # the machine that has the request now
    tried: frozenset[int]  # every machine that ever had it, this one included


class Router:
    def __init__(
        self, machines: Sequence[int], tokens_per_s: float, health: Health, budget: RetryBudget, grace_s: float
    ) -> None:
        """Provided. tokens_per_s: prompt tokens a full machine takes off its queue per second. grace_s: how long a
        machine that is being drained may still work."""
        if not machines or tokens_per_s <= 0:
            raise ValueError("need a machine and a positive speed")
        self.machines = list(machines)
        self.tokens_per_s = tokens_per_s
        self.health = health
        self.budget = budget
        self.grace_s = grace_s
        self.view = LoadView()
        self.in_flight: dict[int, Flight] = {}  # by request_id
        self.draining: dict[int, float] = {}  # machine -> when draining began

    def pick(self, request: Request, now_s: float, tried: Collection[int] = ()) -> int | None:
        """The cheapest machine, or None when it is better to refuse. The pool is every machine that is not draining;
        health decides which of the pool are usable, and those in `tried` are left out after that. None when no
        machine remains, or when even the cheapest one would need until after the deadline to compute what waits
        there and the uncached part of this prompt. Changes nothing."""
        raise NotImplementedError

    def route(self, request: Request, now_s: float) -> int | None:
        """First attempt: pick a machine, pay into the retry budget and note the request in the view and in
        in_flight. None: the request is refused, nobody has it, and nothing is paid for it."""
        raise NotImplementedError

    def on_done(self, request_id: int) -> None:
        """The answer is complete: a good result for its machine, and the request is no longer in flight."""
        raise NotImplementedError

    def on_failure(self, request_id: int, now_s: float, tokens_delivered: int) -> int | None:
        """The attempt failed: a bad result for its machine. Return the machine of the next attempt, noted like the
        first one, or None when the client gets the error and the request is no longer in flight. No retry once the
        client has seen a token, because a second run may continue differently; none without a machine that has not
        been tried and can meet the deadline; none without budget, which pays only for a retry that is really
        sent."""
        raise NotImplementedError

    def drain(self, machine: int, now_s: float) -> None:
        """Send nothing new to the machine from now on. A second call does not restart the clock."""
        raise NotImplementedError

    def may_stop(self, machine: int, now_s: float) -> bool:
        """Whether a machine that is being drained can be switched off: nothing is in flight on it, or grace_s has
        passed since draining began. False for a machine that is not being drained."""
        raise NotImplementedError


def spread(machines: Sequence[int], picks: Sequence[int]) -> Mapping[int, int]:
    """Provided: how many requests each machine got."""
    return {machine: picks.count(machine) for machine in machines}


def main() -> None:
    machines = range(8)
    rng = random.Random(0)
    old = {machine: Report(0.0, waiting_tokens=rng.randrange(1000)) for machine in machines}
    requests = [Request(i, prompt_tokens=500) for i in range(200)]
    view = LoadView()
    for machine in machines:
        view.on_report(machine, old[machine])
    frozen = [view.cheapest(machines, request) for request in requests]
    pairs = [two_choices(machines, view.waiting_tokens, rng) for _ in requests]
    corrected = []
    for request in requests:
        corrected.append(view.cheapest(machines, request))
        view.on_send(corrected[-1], request, now_s=0.5)
    print("200 requests between two reports, per machine")
    for name, picks in (("least reported", frozen), ("two choices", pairs), ("own sends counted", corrected)):
        print(f"{name:18s}", *(f"{count:4d}" for count in spread(machines, picks).values()))


if __name__ == "__main__":
    main()
