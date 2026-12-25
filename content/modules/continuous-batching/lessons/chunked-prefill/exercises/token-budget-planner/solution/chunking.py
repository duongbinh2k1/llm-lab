"""Chunked prefill under a token budget per step: a planner, its effect on the state, a small simulation, and the search
for the largest budget that keeps a latency target. Time comes from the step cost, an argument."""

from __future__ import annotations

import itertools
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

# (tokens that pass through the weights in the step, cached tokens the step reads) -> seconds
StepCost = Callable[[int, int], float]


@dataclass(frozen=True)
class Request:
    request_id: int
    arrival_s: float
    prompt_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.arrival_s) and self.arrival_s >= 0):
            raise ValueError("arrival_s must be finite and not negative")
        if self.prompt_tokens < 1 or self.output_tokens < 1:
            raise ValueError("prompt_tokens and output_tokens must be positive")


@dataclass(frozen=True)
class Progress:
    """How far one request has come."""

    request: Request
    prefilled: int = 0  # prompt tokens already in the cache
    generated: int = 0

    @property
    def prompt_left(self) -> int:
        return self.request.prompt_tokens - self.prefilled

    @property
    def cached_tokens(self) -> int:
        """Tokens in the KV cache. The newest generated token is not there yet: the next step feeds it."""
        return self.prefilled + max(0, self.generated - 1)


@dataclass(frozen=True)
class Chunk:
    request_id: int
    tokens: int


@dataclass(frozen=True)
class StepPlan:
    decode: tuple[int, ...]  # ids that feed one token each
    chunks: tuple[Chunk, ...]  # prompt pieces, in the order in which they were planned

    @property
    def weight_tokens(self) -> int:
        return len(self.decode) + sum(chunk.tokens for chunk in self.chunks)


@dataclass(frozen=True)
class EngineState:
    running: tuple[Progress, ...] = ()  # in admission order
    waiting: tuple[Request, ...] = ()  # in arrival order


@dataclass(frozen=True)
class Outcome:
    token_times_s: Mapping[int, tuple[float, ...]]
    plans: tuple[StepPlan, ...]
    end_times_s: tuple[float, ...]  # one per plan


def plan_step(state: EngineState, token_budget: int, max_running: int) -> StepPlan:
    """Spend at most `token_budget` tokens on one step, in this order:

    1. one token for every running request whose prompt is complete;
    2. the prompts already begun, in admission order, each as many of its remaining tokens as the budget still allows;
    3. waiting requests in arrival order, likewise, while fewer than `max_running` requests are running, counting the
       ones this plan starts.

    A chunk is never empty. ValueError when max_running < 1 or token_budget < max_running: the budget would not even
    cover the decodes, and the last requests would starve.
    """
    if max_running < 1 or token_budget < max_running:
        raise ValueError("need 1 <= max_running <= token_budget")
    decode = tuple(progress.request.request_id for progress in state.running if progress.prompt_left == 0)
    begun = [
        (progress.request.request_id, progress.prompt_left) for progress in state.running if progress.prompt_left > 0
    ]
    places = max(0, max_running - len(state.running))
    new = [(request.request_id, request.prompt_tokens) for request in state.waiting[:places]]
    left = token_budget - len(decode)
    chunks: list[Chunk] = []
    for request_id, prompt_left in begun + new:
        if left <= 0:
            break
        tokens = min(prompt_left, left)
        chunks.append(Chunk(request_id, tokens))
        left -= tokens
    return StepPlan(decode, tuple(chunks))


def cached_tokens_read(state: EngineState, plan: StepPlan) -> int:
    """Cached tokens the step reads: the cache of every decoding request and of every prompt that is continued."""
    planned = set(plan.decode) | {chunk.request_id for chunk in plan.chunks}
    return sum(progress.cached_tokens for progress in state.running if progress.request.request_id in planned)


def apply_plan(state: EngineState, plan: StepPlan) -> tuple[EngineState, tuple[int, ...]]:
    """The state after the step, and the ids that received a token, in running order.

    A decoding request gets one token. A chunk extends `prefilled`; only the chunk that completes a prompt yields a
    token, the first one. Waiting requests with a chunk move to the end of `running` in queue order. Requests that have
    all their output tokens leave. `state` is not changed.
    """
    sizes = {chunk.request_id: chunk.tokens for chunk in plan.chunks}
    started = [Progress(request) for request in state.waiting if request.request_id in sizes]
    waiting = tuple(request for request in state.waiting if request.request_id not in sizes)
    decoding = set(plan.decode)
    running: list[Progress] = []
    receivers: list[int] = []
    for progress in [*state.running, *started]:
        request_id = progress.request.request_id
        after = replace(progress, prefilled=progress.prefilled + sizes.get(request_id, 0))
        if request_id in decoding or (request_id in sizes and after.prompt_left == 0):
            after = replace(after, generated=after.generated + 1)
            receivers.append(request_id)
        if after.generated < after.request.output_tokens:
            running.append(after)
    return EngineState(tuple(running), waiting), tuple(receivers)


def simulate(requests: Sequence[Request], token_budget: int, max_running: int, step_cost: StepCost) -> Outcome:
    """Provided. Requests join the queue by arrival (ties by id) at step boundaries; every step is planned, paid with
    step_cost(weight_tokens, cached tokens read) and applied. With nothing to do the clock jumps to the next arrival."""
    pending = deque(sorted(requests, key=lambda request: (request.arrival_s, request.request_id)))
    times: dict[int, list[float]] = {request.request_id: [] for request in pending}
    state = EngineState()
    plans: list[StepPlan] = []
    ends: list[float] = []
    clock = 0.0
    while pending or state.waiting or state.running:
        if not (state.waiting or state.running):
            clock = max(clock, pending[0].arrival_s)
        arrived: list[Request] = []
        while pending and pending[0].arrival_s <= clock:
            arrived.append(pending.popleft())
        state = replace(state, waiting=(*state.waiting, *arrived))
        plan = plan_step(state, token_budget, max_running)
        clock += step_cost(plan.weight_tokens, cached_tokens_read(state, plan))
        state, receivers = apply_plan(state, plan)
        plans.append(plan)
        ends.append(clock)
        for request_id in receivers:
            times[request_id].append(clock)
    return Outcome({request_id: tuple(values) for request_id, values in times.items()}, tuple(plans), tuple(ends))


def largest_budget(
    step_cost: StepCost, decode_sequences: int, cached_tokens: int, itl_slo_s: float, max_budget: int
) -> int:
    """The largest token budget C with decode_sequences <= C <= max_budget and step_cost(C, cached_tokens) <= itl_slo_s,
    or 0 when even C = decode_sequences misses the target. step_cost never falls when tokens are added, so bisection
    finds it with at most about log2(max_budget) + 2 calls. ValueError unless 1 <= decode_sequences <= max_budget."""
    if not 1 <= decode_sequences <= max_budget:
        raise ValueError("need 1 <= decode_sequences <= max_budget")
    if step_cost(decode_sequences, cached_tokens) > itl_slo_s:
        return 0
    good, bad = decode_sequences, max_budget + 1
    while bad - good > 1:
        middle = (good + bad) // 2
        if step_cost(middle, cached_tokens) <= itl_slo_s:
            good = middle
        else:
            bad = middle
    return good


def main() -> None:
    chat = [Request(i, 0.0, 50, 60) for i in range(8)]
    document = Request(8, 0.2, 6000, 5)

    def step_cost(weight_tokens: int, cached_tokens: int) -> float:
        return 0.002 + max(2.3e-5 * weight_tokens, 0.006) + 5e-8 * cached_tokens

    for budget in (10_000, 2048, 512, 128):
        outcome = simulate([*chat, document], budget, 16, step_cost)
        gaps = [b - a for i in range(8) for a, b in itertools.pairwise(outcome.token_times_s[i])]
        first = outcome.token_times_s[8][0] - document.arrival_s
        print(f"budget {budget:6d}: longest gap of a chat {1e3 * max(gaps):6.1f} ms, document waits {first:.2f} s")
    print("largest budget for gaps of 25 ms:", largest_budget(step_cost, 8, 800, 0.025, 10_000))


if __name__ == "__main__":
    main()
