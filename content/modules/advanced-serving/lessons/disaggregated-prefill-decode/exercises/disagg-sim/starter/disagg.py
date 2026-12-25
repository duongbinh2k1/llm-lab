"""Simulate the same requests on GPUs that share prefill and decode, and on GPUs that do only one of the two.

Time is computed from a step cost passed in as a function: nothing is measured, nothing sleeps. Times are seconds, sizes
bytes, lengths tokens."""

from __future__ import annotations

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
    raise NotImplementedError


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
    raise NotImplementedError


def summarize(request: Request, token_times: Sequence[float]) -> Result:
    """TTFT, TPOT = (last - first) / (tokens - 1) and the gap between the first two tokens. ValueError when
    `token_times` does not hold one time per output token."""
    raise NotImplementedError


def simulate_shared(
    requests: Sequence[Request], step_cost: StepCost, engines: int, token_budget: int, max_running: int
) -> list[Result]:
    """Every engine does prefill and decode; request i goes to engine `i % engines`. Results in the order of `requests`.
    ValueError from `_check_requests`, or when `engines` < 1."""
    raise NotImplementedError


def transfer_ends(ready_s: Sequence[float], prompt_tokens: Sequence[int], link: Link) -> list[float]:
    """When each cache has arrived, for caches that leave one prefill GPU in the given order. A transfer occupies the
    link for `latency_s + bytes / bandwidth` and starts when the cache is ready and the transfer before it has ended."""
    raise NotImplementedError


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
    raise NotImplementedError


def attainment(results: Sequence[Result], slo: Slo) -> float:
    """The share of requests that meet both limits (at the limit counts as met; no TPOT counts as met). ValueError when
    there are no results."""
    raise NotImplementedError


def max_rate(attained: Callable[[float], float], rates: Sequence[float], target: float) -> float | None:
    """The highest of the increasing `rates` such that `attained(rate) >= target` there and at every lower one; None
    when the first already fails. Does not call `attained` beyond the first rate that fails."""
    raise NotImplementedError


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
