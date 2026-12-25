"""Latency metrics from request traces, and open and closed load against a simulated engine.

Every time is in seconds of a simulated clock: nothing here sleeps or reads a real clock.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

PrefillCost = Callable[[int], float]  # prompt tokens -> seconds of one prefill step
DecodeCost = Callable[[tuple[int, ...]], float]  # cached tokens of every running request -> seconds of one step


@dataclass(frozen=True)
class Request:
    prompt_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        if self.prompt_tokens < 1 or self.output_tokens < 1:
            raise ValueError("a request needs at least one prompt token and one output token")


@dataclass(frozen=True)
class RequestTrace:
    """What happened to one request. `token_times_s` has one entry per output token, in order; tokens delivered
    together have equal times. `admitted_s` is the moment the engine started working on the request."""

    arrival_s: float
    admitted_s: float
    prompt_tokens: int
    token_times_s: tuple[float, ...]


@dataclass(frozen=True)
class RequestMetrics:
    ttft_s: float
    tpot_s: float | None
    itl_s: tuple[float, ...]
    e2e_s: float


@dataclass(frozen=True)
class LatencySummary:
    """One percentile of each metric: over requests, except `itl_s`, which is over the gaps of all requests."""

    ttft_s: float
    tpot_s: float | None
    itl_s: float | None
    e2e_s: float


@dataclass(frozen=True)
class Slo:
    """Upper limits, inclusive."""

    ttft_s: float = math.inf
    tpot_s: float = math.inf
    e2e_s: float = math.inf


@dataclass(frozen=True)
class StepResult:
    """One engine step: when it ended, and the ids admitted in it, given a token by it, and finished by it."""

    end_s: float
    admitted: tuple[int, ...]
    delivered: tuple[int, ...]
    finished: tuple[int, ...]


@dataclass
class _Running:
    request: Request
    produced: int


@dataclass
class Engine:
    """A small engine. While a request waits and fewer than `max_running` run, a step is the whole prefill of the
    oldest waiting request and delivers its first token; otherwise a step decodes one token for every running
    request. Section 19.1 is about better schedulers; here the engine is only something to measure.
    """

    prefill_s: PrefillCost
    decode_s: DecodeCost
    max_running: int
    _waiting: deque[tuple[int, Request]] = field(default_factory=deque, init=False)
    _running: dict[int, _Running] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.max_running < 1:
            raise ValueError("max_running must be at least 1")

    @property
    def has_work(self) -> bool:
        return bool(self._waiting or self._running)

    def submit(self, request_id: int, request: Request) -> None:
        self._waiting.append((request_id, request))

    def step(self, now_s: float) -> StepResult:
        """Run one step starting at `now_s`. RuntimeError when there is nothing to do."""
        if not self.has_work:
            raise RuntimeError("step() on an idle engine")
        admitted: tuple[int, ...] = ()
        if self._waiting and len(self._running) < self.max_running:
            request_id, request = self._waiting.popleft()
            self._running[request_id] = _Running(request, 0)
            admitted = (request_id,)
            delivered: tuple[int, ...] = admitted
            end_s = now_s + self.prefill_s(request.prompt_tokens)
        else:
            delivered = tuple(self._running)
            cached = tuple(r.request.prompt_tokens + r.produced - 1 for r in self._running.values())
            end_s = now_s + self.decode_s(cached)
        for request_id in delivered:
            self._running[request_id].produced += 1
        finished = tuple(i for i in delivered if self._running[i].produced == self._running[i].request.output_tokens)
        for request_id in finished:
            del self._running[request_id]
        return StepResult(end_s, admitted, delivered, finished)


@dataclass
class _Recorder:
    """Collects the times of every request while a load is running."""

    requests: Sequence[Request]
    arrival_s: dict[int, float] = field(default_factory=dict)
    admitted_s: dict[int, float] = field(default_factory=dict)
    token_times_s: dict[int, list[float]] = field(default_factory=dict)

    def record(self, start_s: float, result: StepResult) -> None:
        for request_id in result.admitted:
            self.admitted_s[request_id] = start_s
            self.token_times_s[request_id] = []
        for request_id in result.delivered:
            self.token_times_s[request_id].append(result.end_s)

    def traces(self) -> list[RequestTrace]:
        return [
            RequestTrace(self.arrival_s[i], self.admitted_s[i], r.prompt_tokens, tuple(self.token_times_s[i]))
            for i, r in enumerate(self.requests)
        ]


def request_metrics(trace: RequestTrace) -> RequestMetrics:
    """The metrics of one request.

    TTFT and the end-to-end latency start at the arrival. TPOT is (last - first) / (tokens - 1), None for a single
    token. `itl_s` holds the gaps between successive deliveries: tokens with equal times are one delivery.
    ValueError for a trace without tokens.
    """
    times = trace.token_times_s
    if not times:
        raise ValueError("a trace needs at least one token")
    gaps = tuple(later - earlier for earlier, later in zip(times, times[1:], strict=False) if later > earlier)
    tpot = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else None
    return RequestMetrics(times[0] - trace.arrival_s, tpot, gaps, times[-1] - trace.arrival_s)


def summarize(traces: Sequence[RequestTrace], q: float) -> LatencySummary:
    """Percentile `q` (0 to 100, linear interpolation as np.percentile) of each metric.

    Requests without a TPOT are left out of `tpot_s`; `tpot_s` or `itl_s` is None when no value is left.
    ValueError for no traces or q outside [0, 100].
    """
    if not traces or not 0 <= q <= 100:
        raise ValueError("need at least one trace and 0 <= q <= 100")
    metrics = [request_metrics(trace) for trace in traces]
    tpots = [m.tpot_s for m in metrics if m.tpot_s is not None]
    gaps = [gap for m in metrics for gap in m.itl_s]
    return LatencySummary(
        ttft_s=float(np.percentile([m.ttft_s for m in metrics], q)),
        tpot_s=float(np.percentile(tpots, q)) if tpots else None,
        itl_s=float(np.percentile(gaps, q)) if gaps else None,
        e2e_s=float(np.percentile([m.e2e_s for m in metrics], q)),
    )


def mean_count(intervals: Sequence[tuple[float, float]], start_s: float, end_s: float) -> float:
    """Time average, over the window [start_s, end_s], of the number of open intervals.

    An interval counts only for its part inside the window. ValueError unless end_s > start_s and every interval
    ends no earlier than it begins.
    """
    if end_s <= start_s or any(end < begin for begin, end in intervals):
        raise ValueError("need end_s > start_s and intervals with begin <= end")
    inside = sum(max(0.0, min(end, end_s) - max(begin, start_s)) for begin, end in intervals)
    return inside / (end_s - start_s)


def meets_slo(metrics: RequestMetrics, slo: Slo) -> bool:
    """True when no metric exceeds its limit; a request without a TPOT meets the TPOT limit."""
    tpot_ok = metrics.tpot_s is None or metrics.tpot_s <= slo.tpot_s
    return metrics.ttft_s <= slo.ttft_s and tpot_ok and metrics.e2e_s <= slo.e2e_s


def goodput(traces: Sequence[RequestTrace], slo: Slo, duration_s: float) -> float:
    """Requests per second that meet every limit of the SLO. ValueError unless duration_s > 0."""
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    return sum(meets_slo(request_metrics(trace), slo) for trace in traces) / duration_s


def poisson_arrivals(rate: float, count: int, rng: np.random.Generator) -> np.ndarray:
    """Arrival times of a Poisson process: the running sum of `count` gaps drawn by one call
    rng.exponential(1 / rate, count), so the first request arrives after the first gap.
    ValueError unless rate > 0 and count >= 1.
    """
    if rate <= 0 or count < 1:
        raise ValueError("need rate > 0 and count >= 1")
    return np.cumsum(rng.exponential(1.0 / rate, count))


def run_open(
    engine: Engine, requests: Sequence[Request], arrivals_s: Sequence[float] | np.ndarray
) -> list[RequestTrace]:
    """Open load: request i arrives at arrivals_s[i] whatever the engine is doing. Traces in request order.

    The clock starts at 0. Before every step, all requests that have arrived (arrival <= clock) are submitted in
    order. An idle engine moves the clock to the next arrival. A request that arrives during a step waits for its
    end, and its trace keeps the true arrival time. ValueError unless there is one arrival per request, none
    negative, in non-decreasing order.
    """
    arrivals = [float(a) for a in arrivals_s]
    if len(arrivals) != len(requests) or any(not a <= b for a, b in zip([0.0, *arrivals], arrivals, strict=False)):
        raise ValueError("need one non-negative arrival per request, in non-decreasing order")
    recorder = _Recorder(requests, arrival_s=dict(enumerate(arrivals)))
    now_s, submitted = 0.0, 0
    while submitted < len(requests) or engine.has_work:
        if not engine.has_work:
            now_s = max(now_s, arrivals[submitted])
        while submitted < len(requests) and arrivals[submitted] <= now_s:
            engine.submit(submitted, requests[submitted])
            submitted += 1
        result = engine.step(now_s)
        recorder.record(now_s, result)
        now_s = result.end_s
    return recorder.traces()


def run_closed(engine: Engine, requests: Sequence[Request], users: int) -> list[RequestTrace]:
    """Closed load: `users` clients, each sending its next request the moment its previous one finishes.

    The first min(users, len(requests)) requests arrive at 0. When a step finishes requests, the next requests in
    order arrive at the end of that step, one per finished request, while any are left. Traces in request order.
    ValueError unless users >= 1.
    """
    if users < 1:
        raise ValueError("users must be at least 1")
    recorder = _Recorder(requests)
    now_s, submitted = 0.0, 0
    free_users = users
    while True:
        for _ in range(min(free_users, len(requests) - submitted)):
            recorder.arrival_s[submitted] = now_s
            engine.submit(submitted, requests[submitted])
            submitted += 1
        if not engine.has_work:
            return recorder.traces()
        result = engine.step(now_s)
        recorder.record(now_s, result)
        now_s = result.end_s
        free_users = len(result.finished)


def max_rate(attainment: Callable[[float], float], rates: Sequence[float], target: float) -> float | None:
    """The highest rate served within the SLO: `attainment(rate)` is the share of requests that meet it.

    Tries `rates` in order and stops at the first one whose share is below `target`; returns the rate before it, or
    the last rate if none fails, or None if the first one fails. Rates after the first failure are not tried.
    ValueError unless rates are strictly increasing, not empty, and 0 < target <= 1.
    """
    if not rates or any(b <= a for a, b in zip(rates, rates[1:], strict=False)) or not 0 < target <= 1:
        raise ValueError("need strictly increasing rates and 0 < target <= 1")
    best: float | None = None
    for rate in rates:
        if attainment(rate) < target:
            return best
        best = rate
    return best


def main() -> None:
    """Two loads on one engine: the open load shows the queue that the closed one hides."""
    rng = np.random.default_rng(0)
    requests = [
        Request(int(p), int(t)) for p, t in zip(rng.integers(50, 800, 600), rng.integers(20, 300, 600), strict=True)
    ]

    def prefill_s(prompt_tokens: int) -> float:
        return 0.004 + 1.3e-4 * prompt_tokens

    def decode_s(cached: tuple[int, ...]) -> float:
        return 0.020 + 2.6e-4 * len(cached) + 3.2e-7 * sum(cached)

    def engine() -> Engine:
        return Engine(prefill_s, decode_s, max_running=32)

    slo = Slo(ttft_s=1.0, tpot_s=0.05)
    loads = {f"open, {rate} request/s": poisson_arrivals(rate, 600, np.random.default_rng(1)) for rate in (3, 6)}
    results = {name: run_open(engine(), requests, arrivals) for name, arrivals in loads.items()}
    results["closed, 32 users"] = run_closed(engine(), requests, 32)
    for name, traces in results.items():
        duration = max(t.token_times_s[-1] for t in traces)
        p99 = summarize(traces, 99)
        print(
            f"{name}: {len(traces) / duration:.2f} request/s, goodput {goodput(traces, slo, duration):.2f}, "
            f"p99 TTFT {p99.ttft_s:.2f} s, p99 ITL {p99.itl_s or 0:.3f} s"
        )


if __name__ == "__main__":
    main()
