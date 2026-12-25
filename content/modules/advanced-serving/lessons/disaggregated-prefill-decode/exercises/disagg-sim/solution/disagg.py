"""Simulate the same requests on GPUs that share prefill and decode, and on GPUs that do only one of the two.

Time is computed from a step cost passed in as a function: nothing is measured, nothing sleeps. Times are seconds, sizes
bytes, lengths tokens."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import pairwise

StepCost = Callable[[int, int, int], float]  # (prompt tokens computed, sequences decoding, cached tokens read) -> s


@dataclass(frozen=True)
class Request:
    arrival_s: float
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Job:
    """Provided. What one engine has to do for one request: compute `to_prefill` prompt tokens, on top of the `cached`
    tokens already in its KV cache, and then produce `to_generate` tokens."""

    ready_s: float
    to_prefill: int
    cached: int
    to_generate: int


@dataclass(frozen=True)
class Link:
    """Provided. One direction of the link that leaves a prefill GPU."""

    bandwidth: float
    latency_s: float
    kv_bytes_per_token: float


@dataclass(frozen=True)
class Result:
    ttft_s: float
    tpot_s: float | None  # None when only one token was produced
    first_gap_s: float | None  # time between the first and the second token


@dataclass(frozen=True)
class Slo:
    ttft_s: float
    tpot_s: float


class Mixed(Enum):
    """Provided. What the linear layers cost in a step that has decoding sequences and prompt tokens."""

    ONE_PASS = "one pass over the weights for all tokens"
    CHUNK_ON_TOP = "the decode step, plus the compute of the prompt tokens"
    TWO_PASSES = "a decode pass, then a prefill pass"


@dataclass(frozen=True)
class LinearCost:
    """Provided. The step cost of the lesson: a fixed part, the linear layers (computing or reading the weights,
    whichever is slower), then the reading of the KV cache."""

    fixed_s: float
    flops_per_token: float
    weight_bytes: float
    kv_bytes_per_token: float
    flops_per_s: float  # reachable, not the peak
    bytes_per_s: float  # reachable memory bandwidth, not the peak
    mixed: Mixed = Mixed.ONE_PASS

    def _pass(self, tokens: int) -> float:
        return max(tokens * self.flops_per_token / self.flops_per_s, self.weight_bytes / self.bytes_per_s)

    def __call__(self, prefill_tokens: int, running: int, cached_tokens: int) -> float:
        if self.mixed is Mixed.ONE_PASS or prefill_tokens == 0 or running == 0:
            linear = self._pass(prefill_tokens + running)
        elif self.mixed is Mixed.CHUNK_ON_TOP:
            linear = self._pass(running) + prefill_tokens * self.flops_per_token / self.flops_per_s
        else:
            linear = self._pass(running) + self._pass(prefill_tokens)
        return self.fixed_s + linear + cached_tokens * self.kv_bytes_per_token / self.bytes_per_s


@dataclass
class _Progress:
    """Provided. The state of one job inside an engine."""

    index: int
    to_prefill: int
    cached: int
    to_generate: int


def _check_requests(requests: Sequence[Request]) -> None:
    """Provided. Requests come in order of arrival and have at least one prompt token and one output token."""
    if any(r.arrival_s < 0 or r.prompt_tokens < 1 or r.output_tokens < 1 for r in requests):
        raise ValueError("arrival_s must not be negative, prompt_tokens and output_tokens must be at least 1")
    if any(a.arrival_s > b.arrival_s for a, b in pairwise(requests)):
        raise ValueError("requests must be sorted by arrival_s")


def plan_prefill(
    waiting: Sequence[_Progress], running: int, token_budget: int, max_running: int
) -> list[tuple[_Progress, int]]:
    """Which prompts advance in the next step, and by how many tokens: (job, tokens) pairs, first come first served.

    The `running` decoding sequences take one token of `token_budget` each; the prompts share what is left, each taking
    what it still needs or what is left, whichever is smaller. The plan stops at the first job that gets no token, that
    has nothing to prefill, or that would make more than `max_running` sequences together with the running ones. No job
    behind it enters. Changes nothing."""
    left = token_budget - running
    plan: list[tuple[_Progress, int]] = []
    for job in waiting:
        tokens = min(left, job.to_prefill)
        if tokens <= 0 or running + len(plan) >= max_running:
            break
        plan.append((job, tokens))
        left -= tokens
    return plan


def run_engine(jobs: Sequence[Job], step_cost: StepCost, token_budget: int, max_running: int) -> list[list[float]]:
    """The times at which each job produces its tokens, on one GPU that runs one step after another.

    `jobs` are in the order in which they are served, so `ready_s` never decreases. The engine starts at time 0; when it
    has nothing to do, it waits for the next job. At the start of a step:
      1. every job with `ready_s <= now` joins the queue;
      2. while the head of the queue has nothing to prefill and fewer than `max_running` sequences run, it starts;
      3. `plan_prefill` chooses the prompts that advance.
    The step lasts `step_cost(prompt tokens computed, running sequences, cached tokens read)`; the cached tokens are
    those of the running sequences plus those the planned prompts already had. At its end every running sequence and
    every prompt that became complete has one more token. A running sequence has one more cached token; a prompt has as
    many more as it computed. Jobs with tokens left to generate run in the next step, the others leave.

    ValueError unless 1 <= max_running <= token_budget: every running sequence needs its token of the budget."""
    if not 1 <= max_running <= token_budget:
        raise ValueError("needs 1 <= max_running <= token_budget")
    arriving = deque(_Progress(i, job.to_prefill, job.cached, job.to_generate) for i, job in enumerate(jobs))
    waiting: deque[_Progress] = deque()
    running: list[_Progress] = []
    times: list[list[float]] = [[] for _ in jobs]
    now = 0.0
    while arriving or waiting or running:
        if not waiting and not running:
            now = max(now, jobs[arriving[0].index].ready_s)
        while arriving and jobs[arriving[0].index].ready_s <= now:
            waiting.append(arriving.popleft())
        while waiting and waiting[0].to_prefill == 0 and len(running) < max_running:
            running.append(waiting.popleft())
        plan = plan_prefill(waiting, len(running), token_budget, max_running)
        cached = sum(job.cached for job in running) + sum(job.cached for job, _ in plan)
        now += step_cost(sum(tokens for _, tokens in plan), len(running), cached)
        for job in running:
            job.cached += 1
        for job, tokens in plan:
            job.to_prefill -= tokens
            job.cached += tokens
            if job.to_prefill == 0:
                running.append(waiting.popleft())
        for job in running:
            job.to_generate -= 1
            times[job.index].append(now)
        running = [job for job in running if job.to_generate > 0]
    return times


def summarize(request: Request, token_times: Sequence[float]) -> Result:
    """TTFT, TPOT = (last - first) / (tokens - 1) and the gap between the first two tokens. ValueError when
    `token_times` does not hold one time per output token."""
    if len(token_times) != request.output_tokens:
        raise ValueError("needs one time per output token")
    first, last = token_times[0], token_times[-1]
    if len(token_times) == 1:
        return Result(first - request.arrival_s, None, None)
    return Result(first - request.arrival_s, (last - first) / (len(token_times) - 1), token_times[1] - first)


def simulate_shared(
    requests: Sequence[Request], step_cost: StepCost, engines: int, token_budget: int, max_running: int
) -> list[Result]:
    """Every engine does prefill and decode; request i goes to engine `i % engines`. Results in the order of `requests`.
    ValueError from `_check_requests`, or when `engines` < 1."""
    _check_requests(requests)
    if engines < 1:
        raise ValueError("needs at least one engine")
    results: dict[int, Result] = {}
    for engine in range(engines):
        mine = range(engine, len(requests), engines)
        jobs = [Job(requests[i].arrival_s, requests[i].prompt_tokens, 0, requests[i].output_tokens) for i in mine]
        for i, times in zip(mine, run_engine(jobs, step_cost, token_budget, max_running), strict=True):
            results[i] = summarize(requests[i], times)
    return [results[i] for i in range(len(requests))]


def transfer_ends(ready_s: Sequence[float], prompt_tokens: Sequence[int], link: Link) -> list[float]:
    """When each cache has arrived, for caches that leave one prefill GPU in the given order. A transfer occupies the
    link for `latency_s + bytes / bandwidth` and starts when the cache is ready and the transfer before it has ended."""
    ends: list[float] = []
    free = 0.0
    for ready, tokens in zip(ready_s, prompt_tokens, strict=True):
        free = max(free, ready) + link.latency_s + tokens * link.kv_bytes_per_token / link.bandwidth
        ends.append(free)
    return ends


def simulate_separate(
    requests: Sequence[Request],
    step_cost: StepCost,
    prefill_engines: int,
    decode_engines: int,
    link: Link,
    prefill_budget: int,
    max_running: int,
) -> list[Result]:
    """Prefill on some engines, decode on others. Results in the order of `requests`.

    Request i goes to prefill engine `i % prefill_engines`, which takes up to `prefill_budget` prompt tokens a step and
    produces the first token. A request with one output token ends there. The cache of any other one crosses the link of
    its prefill engine (`transfer_ends`). The requests, sorted by the arrival of their cache (ties: lower i first), are
    dealt to the decode engines in turn, which produce the other tokens, at most `max_running` sequences at a time.
    ValueError from `_check_requests`, or when either number of engines is < 1."""
    _check_requests(requests)
    if prefill_engines < 1 or decode_engines < 1:
        raise ValueError("needs at least one engine of each kind")
    times: dict[int, list[float]] = {}
    arrived: list[tuple[float, int]] = []
    for engine in range(prefill_engines):
        mine = range(engine, len(requests), prefill_engines)
        jobs = [Job(requests[i].arrival_s, requests[i].prompt_tokens, 0, 1) for i in mine]
        times.update(zip(mine, run_engine(jobs, step_cost, prefill_budget, prefill_budget), strict=True))
        leaving = [i for i in mine if requests[i].output_tokens > 1]
        ends = transfer_ends([times[i][0] for i in leaving], [requests[i].prompt_tokens for i in leaving], link)
        arrived += zip(ends, leaving, strict=True)
    arrived.sort()
    for engine in range(decode_engines):
        share = arrived[engine::decode_engines]
        jobs = [Job(end, 0, requests[i].prompt_tokens, requests[i].output_tokens - 1) for end, i in share]
        for (_, i), rest in zip(share, run_engine(jobs, step_cost, max_running, max_running), strict=True):
            times[i] = times[i] + rest
    return [summarize(request, times[i]) for i, request in enumerate(requests)]


def attainment(results: Sequence[Result], slo: Slo) -> float:
    """The share of requests that meet both limits (at the limit counts as met; no TPOT counts as met). ValueError when
    there are no results."""
    if not results:
        raise ValueError("needs at least one result")
    good = [r.ttft_s <= slo.ttft_s and (r.tpot_s is None or r.tpot_s <= slo.tpot_s) for r in results]
    return sum(good) / len(good)


def max_rate(attained: Callable[[float], float], rates: Sequence[float], target: float) -> float | None:
    """The highest of the increasing `rates` such that `attained(rate) >= target` there and at every lower one; None
    when the first already fails. Does not call `attained` beyond the first rate that fails."""
    best: float | None = None
    for rate in rates:
        if attained(rate) < target:
            break
        best = rate
    return best


def main() -> None:
    """Provided. Four simulated H100: 2 000 prompt tokens and 200 output tokens per request, one arrival every 50 ms."""
    cost = LinearCost(0.002, 16e9, 16e9, 131_072, 0.7 * 989.5e12, 0.8 * 3.35e12)
    link = Link(50e9, 10e-6, 131_072)
    requests = [Request(0.05 * i, 2_000, 200) for i in range(400)]
    rows = {
        "shared, whole prompts": simulate_shared(requests, cost, 4, 8_192, 256),
        "shared, budget 512": simulate_shared(requests, cost, 4, 512, 256),
        "2 prefill + 2 decode": simulate_separate(requests, cost, 2, 2, link, 8_192, 256),
    }
    print(f"{'':>24}  TTFT p90 (ms)  TPOT p90 (ms)  first gap p90 (ms)")
    for name, results in rows.items():
        columns = ([r.ttft_s for r in results], [r.tpot_s or 0 for r in results], [r.first_gap_s or 0 for r in results])
        p90 = [1e3 * sorted(column)[int(0.9 * len(column))] for column in columns]
        print(f"{name:>24}  {p90[0]:13.1f}  {p90[1]:13.2f}  {p90[2]:18.2f}")


if __name__ == "__main__":
    main()
