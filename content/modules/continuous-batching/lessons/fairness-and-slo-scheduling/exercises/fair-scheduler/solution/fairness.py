"""Who goes first when not everybody fits: fair queueing between tenants, passing a blocked head, deadlines, and the
choice of a machine by cached prefix. Clocks and costs are arguments."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

# (tokens that pass through the weights in the step, cached tokens the step reads) -> seconds
StepCost = Callable[[int, int], float]


@dataclass(frozen=True)
class Request:
    request_id: int
    tenant: str
    arrival_s: float
    prompt_tokens: int
    output_tokens: int
    ttft_slo_s: float = math.inf

    def __post_init__(self) -> None:
        if not (math.isfinite(self.arrival_s) and self.arrival_s >= 0 and self.ttft_slo_s > 0):
            raise ValueError("arrival_s must be finite and not negative, ttft_slo_s positive")
        if self.prompt_tokens < 1 or self.output_tokens < 1:
            raise ValueError("prompt_tokens and output_tokens must be positive")

    @property
    def deadline_s(self) -> float:
        return self.arrival_s + self.ttft_slo_s

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


class QueuePolicy(Protocol):
    """The waiting queue of the engine: it decides who is next, the engine decides whether that request fits."""

    def on_arrival(self, request: Request) -> None: ...

    def next_request(self) -> Request | None: ...

    def on_admit(self, request: Request) -> None: ...

    def on_output(self, tenant: str, tokens: int) -> None: ...


class FirstComeFirstServed:
    """Provided: the policy to compare with. It ignores who sent a request."""

    def __init__(self) -> None:
        self.queue: deque[Request] = deque()

    def on_arrival(self, request: Request) -> None:
        self.queue.append(request)

    def next_request(self) -> Request | None:
        return self.queue[0] if self.queue else None

    def on_admit(self, request: Request) -> None:
        self.queue.remove(request)

    def on_output(self, tenant: str, tokens: int) -> None:
        pass


class VirtualTokenCounter:
    """Fair queueing by tokens served. Every tenant has a counter: input_weight per prompt token of an admitted request
    plus output_weight per generated token. The queued tenant with the smallest counter goes next."""

    def __init__(self, input_weight: float, output_weight: float) -> None:
        """Provided."""
        if not (input_weight > 0 and output_weight > 0):
            raise ValueError("weights must be positive")
        self.input_weight = input_weight
        self.output_weight = output_weight
        self.counters: dict[str, float] = {}
        self.queues: dict[str, deque[Request]] = {}  # only tenants that have a waiting request
        self.last_to_leave: str | None = None  # the tenant whose queue became empty most recently

    def on_arrival(self, request: Request) -> None:
        """Queue the request behind the tenant's others. A tenant that had nothing waiting is lifted first, so that time
        without demand is not saved up as credit: its counter (0 for a new tenant) becomes at least the smallest counter
        among the queued tenants or, when no tenant is queued, at least the present counter of `last_to_leave` if there
        is one. A counter never goes down."""
        tenant = request.tenant
        counter = self.counters.get(tenant, 0.0)
        if tenant not in self.queues:
            if self.queues:
                counter = max(counter, min(self.counters[other] for other in self.queues))
            elif self.last_to_leave is not None:
                counter = max(counter, self.counters[self.last_to_leave])
            self.queues[tenant] = deque()
        self.counters[tenant] = counter
        self.queues[tenant].append(request)

    def next_request(self) -> Request | None:
        """The oldest waiting request of the queued tenant with the smallest counter; on a tie between tenants, the
        request with the smaller (arrival_s, request_id). None when nothing waits. Changes nothing."""
        heads = [queue[0] for queue in self.queues.values()]
        return min(heads, key=lambda head: (self.counters[head.tenant], head.arrival_s, head.request_id), default=None)

    def on_admit(self, request: Request) -> None:
        """Remove the request from the queue and charge its whole prompt at once. When it was the tenant's last waiting
        request, the tenant leaves the queue and becomes `last_to_leave`. ValueError when the request is not the oldest
        one waiting of its tenant, and then nothing changes."""
        tenant = request.tenant
        if tenant not in self.queues or self.queues[tenant][0] != request:
            raise ValueError(f"request {request.request_id} is not at the front of its tenant's queue")
        self.queues[tenant].popleft()
        self.counters[tenant] += self.input_weight * request.prompt_tokens
        if not self.queues[tenant]:
            del self.queues[tenant]
            self.last_to_leave = tenant

    def on_output(self, tenant: str, tokens: int) -> None:
        """Charge generated tokens, also when the tenant has nothing waiting any more."""
        self.counters[tenant] += self.output_weight * tokens


def largest_service_gap(service_a: Sequence[float], service_b: Sequence[float]) -> float:
    """The largest |A(t2) - A(t1) - (B(t2) - B(t1))| over all pairs t1 <= t2, where A and B are the services two tenants
    have received up to the same instants. ValueError when the lengths differ or are 0."""
    if len(service_a) != len(service_b) or not service_a:
        raise ValueError("need two histories of the same positive length")
    lead = [a - b for a, b in zip(service_a, service_b, strict=True)]
    return max(lead) - min(lead)


def first_that_fits(waiting: Sequence[Request], free_tokens: int, now_s: float, patience_s: float) -> Request | None:
    """The first request, in queue order, whose total_tokens fit into free_tokens. The head of the queue may be passed
    only while it has waited less than patience_s: after that, nothing but the head may start, so that the room it needs
    can build up. None when nobody may start."""
    if not waiting:
        return None
    head = waiting[0]
    if now_s - head.arrival_s >= patience_s:
        return head if head.total_tokens <= free_tokens else None
    return next((request for request in waiting if request.total_tokens <= free_tokens), None)


@dataclass(frozen=True)
class DeadlineChoice:
    request: Request | None
    dropped: tuple[Request, ...]


def next_by_deadline(waiting: Sequence[Request], now_s: float, prefill_s: Callable[[Request], float]) -> DeadlineChoice:
    """Earliest deadline first, without the hopeless. A request is dropped when even starting now gives its first token
    too late: now_s + prefill_s(request) > deadline_s. `dropped` keeps the order of `waiting`. Of the others the one
    with the smallest (deadline_s, arrival_s, request_id) is chosen, or None when nobody is left."""
    alive: list[Request] = []
    dropped: list[Request] = []
    for request in waiting:
        (dropped if now_s + prefill_s(request) > request.deadline_s else alive).append(request)
    chosen = min(alive, key=lambda request: (request.deadline_s, request.arrival_s, request.request_id), default=None)
    return DeadlineChoice(chosen, tuple(dropped))


def route(queued_tokens: Sequence[int], uncached_tokens: Sequence[int]) -> int:
    """The index of the machine with the least prefill work ahead of the first token: uncached prompt
    tokens already queued there plus the tokens of this prompt that are not in its prefix cache. Ties go to the
    machine with fewer queued tokens, then to the smaller index. ValueError when the lengths differ or are 0,
    or a number is negative."""
    if len(queued_tokens) != len(uncached_tokens) or not queued_tokens:
        raise ValueError("need one entry per machine")
    if min(*queued_tokens, *uncached_tokens) < 0:
        raise ValueError("token counts must not be negative")
    machines = range(len(queued_tokens))
    return min(machines, key=lambda i: (queued_tokens[i] + uncached_tokens[i], queued_tokens[i], i))


@dataclass(frozen=True)
class Snapshot:
    """The engine right after a step."""

    end_s: float
    input_tokens: Mapping[str, int]  # prompt tokens admitted so far, by tenant
    output_tokens: Mapping[str, int]
    queued: frozenset[str]  # tenants with a waiting request


@dataclass(frozen=True)
class Outcome:
    token_times_s: Mapping[int, tuple[float, ...]]
    history: tuple[Snapshot, ...]


def serve(requests: Sequence[Request], policy: QueuePolicy, max_batch_tokens: int, step_cost: StepCost) -> Outcome:
    """Provided. Continuous batching without preemption: a request reserves total_tokens when it is admitted, and the
    running requests together never hold more than max_batch_tokens. Before each step the requests that have arrived
    join the queue, and the policy's next request is admitted as long as it fits; the first that does not stops
    admission. New requests prefill their whole prompt beside the decodes."""
    pending = deque(sorted(requests, key=lambda request: (request.arrival_s, request.request_id)))
    if pending and max(request.total_tokens for request in pending) > max_batch_tokens:
        raise ValueError("a request can never fit")
    times: dict[int, list[float]] = {request.request_id: [] for request in pending}
    tenants = sorted({request.tenant for request in pending})
    served_in, served_out, waiting = (dict.fromkeys(tenants, 0) for _ in range(3))
    running: list[Request] = []
    history: list[Snapshot] = []
    clock = 0.0
    while pending or running or policy.next_request() is not None:
        if not running and policy.next_request() is None:
            clock = max(clock, pending[0].arrival_s)
        while pending and pending[0].arrival_s <= clock:
            waiting[pending[0].tenant] += 1
            policy.on_arrival(pending.popleft())
        free = max_batch_tokens - sum(request.total_tokens for request in running)
        while (request := policy.next_request()) is not None and request.total_tokens <= free:
            policy.on_admit(request)
            running.append(request)
            free -= request.total_tokens
            waiting[request.tenant] -= 1
            served_in[request.tenant] += request.prompt_tokens
        done = {request.request_id: len(times[request.request_id]) for request in running}
        weight_tokens = sum(1 if done[r.request_id] else r.prompt_tokens for r in running)
        cached_tokens = sum(r.prompt_tokens + done[r.request_id] - 1 for r in running if done[r.request_id])
        clock += step_cost(weight_tokens, cached_tokens)
        for request in running:
            times[request.request_id].append(clock)
            served_out[request.tenant] += 1
            policy.on_output(request.tenant, 1)
        queued = frozenset(tenant for tenant in tenants if waiting[tenant])
        history.append(Snapshot(clock, dict(served_in), dict(served_out), queued))
        running = [request for request in running if len(times[request.request_id]) < request.output_tokens]
    return Outcome({request_id: tuple(values) for request_id, values in times.items()}, tuple(history))


def main() -> None:
    batch = [Request(i, "batch", 0.0, 400, 100) for i in range(60)]
    chat = [Request(100 + i, "chat", 0.5 * i, 100, 50) for i in range(20)]
    policies: list[tuple[str, QueuePolicy]] = [("FCFS", FirstComeFirstServed()), ("VTC", VirtualTokenCounter(1.0, 2.0))]
    for name, policy in policies:
        outcome = serve([*batch, *chat], policy, 4000, lambda x, cached: 0.01 + 2e-5 * x + 5e-8 * cached)
        waits = sorted(outcome.token_times_s[r.request_id][0] - r.arrival_s for r in chat)
        end = outcome.history[-1].end_s
        print(f"{name}: a chat request waits {waits[10]:.2f} s (median), everything is done after {end:.1f} s")


if __name__ == "__main__":
    main()
