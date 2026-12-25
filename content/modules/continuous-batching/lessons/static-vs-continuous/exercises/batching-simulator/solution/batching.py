"""Request-level (static) and iteration-level (continuous) batching as deterministic simulations. Time only comes from
the step cost, which is an argument, so nothing here sleeps or reads a clock."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

# (tokens that pass through the weights in the step, cached tokens the step reads) -> seconds
StepCost = Callable[[int, int], float]


@dataclass(frozen=True)
class Request:
    request_id: int
    arrival_s: float
    prompt_tokens: int
    output_tokens: int  # tokens the model will generate; a real server only learns this at the end

    def __post_init__(self) -> None:
        if not (math.isfinite(self.arrival_s) and self.arrival_s >= 0):
            raise ValueError("arrival_s must be finite and not negative")
        if self.prompt_tokens < 1 or self.output_tokens < 1:
            raise ValueError("prompt_tokens and output_tokens must be positive")


@dataclass(frozen=True)
class Step:
    """One forward pass of the engine."""

    start_s: float
    end_s: float
    request_ids: tuple[int, ...]  # requests that receive a token at end_s, in batch order
    weight_tokens: int
    cached_tokens: int


@dataclass(frozen=True)
class Trace:
    steps: tuple[Step, ...]
    token_times_s: Mapping[int, tuple[float, ...]]  # request id -> time of each of its output tokens


@dataclass(frozen=True)
class SequenceInput:
    """What one sequence feeds to the model in a step: its whole prompt, or its newest token."""

    token_ids: tuple[int, ...]
    cached_tokens: int  # tokens of the sequence that are already in its KV cache


@dataclass(frozen=True)
class FlatStep:
    """A batch without padding: all new tokens of all sequences in one row."""

    token_ids: tuple[int, ...]
    positions: tuple[int, ...]  # position of each token inside its own sequence
    offsets: tuple[int, ...]  # sequence i owns token_ids[offsets[i] : offsets[i + 1]]
    logit_indices: tuple[int, ...]  # index of the last new token of each sequence, the only one that needs logits


def arrival_order(requests: Sequence[Request], max_batch: int) -> list[Request]:
    """Provided. The requests by arrival, ties by id. ValueError when max_batch < 1 or two requests share an id."""
    if max_batch < 1:
        raise ValueError("max_batch must be positive")
    if len({request.request_id for request in requests}) != len(requests):
        raise ValueError("request ids must be unique")
    return sorted(requests, key=lambda request: (request.arrival_s, request.request_id))


def build_trace(steps: Sequence[Step]) -> Trace:
    """Provided. Collects the token times of every request from the steps."""
    times: dict[int, list[float]] = {}
    for step in steps:
        for request_id in step.request_ids:
            times.setdefault(request_id, []).append(step.end_s)
    return Trace(tuple(steps), {request_id: tuple(values) for request_id, values in times.items()})


def batch_efficiency(output_tokens: Sequence[int], batch_size: int) -> float:
    """Share of the (row, step) cells of static batching that produce a wanted token.

    The requests are cut into consecutive batches of `batch_size` in the given order; the last batch may be smaller. A
    batch of b rows runs for as many steps as its longest answer has tokens. ValueError when `output_tokens` is empty,
    holds a value below 1, or batch_size < 1.
    """
    if not output_tokens or min(output_tokens) < 1 or batch_size < 1:
        raise ValueError("need positive output lengths and a positive batch size")
    cells = 0
    for start in range(0, len(output_tokens), batch_size):
        batch = output_tokens[start : start + batch_size]
        cells += len(batch) * max(batch)
    return sum(output_tokens) / cells


def flatten_step(sequences: Sequence[SequenceInput]) -> FlatStep:
    """Lay the new tokens of all sequences one after another, in the given order. A sequence with c cached tokens and m
    new ones occupies positions c, ..., c + m - 1. `offsets` has one more entry than there are sequences and starts with
    0. ValueError when a sequence has no new token or a negative number of cached tokens."""
    token_ids: list[int] = []
    positions: list[int] = []
    offsets = [0]
    for sequence in sequences:
        if not sequence.token_ids or sequence.cached_tokens < 0:
            raise ValueError("every sequence needs a new token and a cache size of at least 0")
        first = sequence.cached_tokens
        token_ids.extend(sequence.token_ids)
        positions.extend(range(first, first + len(sequence.token_ids)))
        offsets.append(len(token_ids))
    return FlatStep(tuple(token_ids), tuple(positions), tuple(offsets), tuple(end - 1 for end in offsets[1:]))


def run_static_batch(batch: Sequence[Request], start_s: float, step_cost: StepCost) -> list[Step]:
    """Run one fixed batch to the end of its longest answer, starting at start_s.

    With b rows, longest prompt P and longest answer T there are T steps. Step 0 is the prefill of the padded prompts:
    b * P weight tokens, nothing cached. Step j >= 1 feeds one token per row and reads P + j - 1 cached tokens per row.
    Rows that have finished, and padding, cost as much as the others. A request receives a token in steps
    0, ..., output_tokens - 1; `request_ids` keeps the order of the batch.
    """
    rows = len(batch)
    prompt = max(request.prompt_tokens for request in batch)
    steps: list[Step] = []
    clock = start_s
    for index in range(max(request.output_tokens for request in batch)):
        weight_tokens = rows * prompt if index == 0 else rows
        cached_tokens = 0 if index == 0 else rows * (prompt + index - 1)
        end = clock + step_cost(weight_tokens, cached_tokens)
        receivers = tuple(request.request_id for request in batch if request.output_tokens > index)
        steps.append(Step(clock, end, receivers, weight_tokens, cached_tokens))
        clock = end
    return steps


def simulate_static(requests: Sequence[Request], max_batch: int, step_cost: StepCost) -> Trace:
    """Request-level batching. Whenever the engine is free it takes the first `max_batch` requests, in arrival order,
    among those with arrival_s <= now, without waiting for the batch to fill, and runs them with run_static_batch. With
    nobody waiting, the clock jumps to the next arrival."""
    pending = arrival_order(requests, max_batch)
    steps: list[Step] = []
    clock = 0.0
    while pending:
        clock = max(clock, pending[0].arrival_s)
        batch = [request for request in pending[:max_batch] if request.arrival_s <= clock]
        pending = pending[len(batch) :]
        steps.extend(run_static_batch(batch, clock, step_cost))
        clock = steps[-1].end_s
    return build_trace(steps)


def simulate_continuous(requests: Sequence[Request], max_batch: int, step_cost: StepCost) -> Trace:
    """Iteration-level batching, first come first served.

    Before every step, requests with arrival_s <= now join in arrival order while fewer than `max_batch` are running.
    The step then gives every running request one token: one that has just joined feeds its whole prompt and reads
    nothing from the cache; one that already has g tokens feeds the newest and reads prompt_tokens + g - 1 cached ones.
    There is no padding. A request leaves right after its last token, so its place is free for the next step.
    `request_ids` is in joining order. With nobody running or waiting, the clock jumps to the next arrival.
    """
    pending = arrival_order(requests, max_batch)
    running: list[Request] = []
    produced = {request.request_id: 0 for request in requests}
    steps: list[Step] = []
    clock = 0.0
    while pending or running:
        if not running:
            clock = max(clock, pending[0].arrival_s)
        while pending and len(running) < max_batch and pending[0].arrival_s <= clock:
            running.append(pending.pop(0))
        weight_tokens = cached_tokens = 0
        for request in running:
            done = produced[request.request_id]
            weight_tokens += 1 if done else request.prompt_tokens
            cached_tokens += request.prompt_tokens + done - 1 if done else 0
            produced[request.request_id] = done + 1
        end = clock + step_cost(weight_tokens, cached_tokens)
        receivers = tuple(request.request_id for request in running)
        steps.append(Step(clock, end, receivers, weight_tokens, cached_tokens))
        running = [request for request in running if produced[request.request_id] < request.output_tokens]
        clock = end
    return build_trace(steps)


def main() -> None:
    requests = [Request(i, 0.4 * i, 200, tokens) for i, tokens in enumerate([20, 300, 40, 60, 250, 30])]

    def step_cost(weight_tokens: int, cached_tokens: int) -> float:
        return 0.01 + 2e-5 * weight_tokens + 5e-8 * cached_tokens

    print(f"useful cells with batches of 3: {batch_efficiency([r.output_tokens for r in requests], 3):.0%}")
    for name, simulate in (("static", simulate_static), ("continuous", simulate_continuous)):
        trace = simulate(requests, 3, step_cost)
        waits = [trace.token_times_s[r.request_id][0] - r.arrival_s for r in requests]
        print(f"{name:10s} ends at {trace.steps[-1].end_s:5.2f} s, first token after", [f"{w:.2f}" for w in waits])


if __name__ == "__main__":
    main()
