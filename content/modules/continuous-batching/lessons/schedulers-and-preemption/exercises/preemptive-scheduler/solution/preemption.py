"""Admission and preemption under a budget of KV blocks. The scheduler only knows how many blocks are free, never which
ones: handing out blocks is the allocator's job. Time comes from the step cost, an argument."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

# (tokens that pass through the weights in the step, cached tokens the step reads) -> seconds
StepCost = Callable[[int, int], float]
Admission = Literal["grow", "reserve"]
Recovery = Literal["recompute", "swap"]


@dataclass(frozen=True)
class Request:
    request_id: int
    arrival_s: float
    prompt_tokens: int
    output_tokens: int  # tokens the model will generate; only `step` may look at it, to see that an answer has ended
    max_tokens: int  # the most output tokens the client allows; known at arrival

    def __post_init__(self) -> None:
        if not (math.isfinite(self.arrival_s) and self.arrival_s >= 0):
            raise ValueError("arrival_s must be finite and not negative")
        if self.prompt_tokens < 1 or not 1 <= self.output_tokens <= self.max_tokens:
            raise ValueError("need prompt_tokens >= 1 and 1 <= output_tokens <= max_tokens")


@dataclass(frozen=True)
class Limits:
    total_blocks: int
    block_size: int  # tokens per block
    max_running: int
    watermark_blocks: int = 0  # blocks that must stay free after admitting a request beside running ones

    def __post_init__(self) -> None:
        if min(self.total_blocks, self.block_size, self.max_running) < 1 or self.watermark_blocks < 0:
            raise ValueError("limits must be positive and the watermark not negative")


@dataclass
class RunState:
    """One request inside the scheduler. `cached` tokens have their key and value on the GPU."""

    request: Request
    generated: int = 0
    cached: int = 0
    blocks: int = 0
    swapped: int = 0  # tokens whose cache waits in host memory

    @property
    def total_tokens(self) -> int:
        """Prompt and generated tokens: what must be in the cache after the next step."""
        return self.request.prompt_tokens + self.generated


@dataclass(frozen=True)
class StepResult:
    delivered: tuple[int, ...]  # requests that receive a token in this step, in running order
    admitted: tuple[int, ...]
    preempted: tuple[int, ...]  # in the order in which they were preempted
    finished: tuple[int, ...]
    weight_tokens: int
    cached_tokens: int
    dropped_tokens: int  # cached tokens thrown away, to be computed again
    swapped_tokens: int  # cached tokens copied to or from host memory


@dataclass(frozen=True)
class Outcome:
    token_times_s: Mapping[int, tuple[float, ...]]
    steps: tuple[StepResult, ...]


def blocks_for(tokens: int, block_size: int) -> int:
    """Blocks that hold `tokens` tokens; 0 for 0 tokens. ValueError when tokens < 0 or block_size < 1."""
    if tokens < 0 or block_size < 1:
        raise ValueError("need tokens >= 0 and block_size >= 1")
    return -(-tokens // block_size)


def cheaper_recovery(recompute_s_per_token: float, copy_s_per_token: float) -> Recovery:
    """How to bring back a preempted request at the lowest cost. Swapping copies every token twice, out and in. A tie is
    "recompute", which needs no host memory. ValueError when a cost is negative or not finite."""
    costs = (recompute_s_per_token, copy_s_per_token)
    if not all(math.isfinite(cost) and cost >= 0 for cost in costs):
        raise ValueError("costs must be finite and not negative")
    return "swap" if 2 * copy_s_per_token < recompute_s_per_token else "recompute"


class BlockScheduler:
    """First come, first served, with preemption of the latest request.

    `waiting` and `running` are in submission order. Between steps, free_blocks + the blocks of all running sequences =
    total_blocks, and a waiting sequence owns no block.
    """

    def __init__(self, limits: Limits, admission: Admission = "grow", recovery: Recovery = "recompute") -> None:
        """Provided."""
        self.limits = limits
        self.admission = admission
        self.recovery = recovery
        self.free_blocks = limits.total_blocks
        self.waiting: deque[RunState] = deque()
        self.running: list[RunState] = []

    def full_blocks(self, request: Request) -> int:
        """Blocks the request needs in the worst case. Its last token is returned but never fed back, so at most
        prompt_tokens + max_tokens - 1 tokens are cached."""
        return blocks_for(request.prompt_tokens + request.max_tokens - 1, self.limits.block_size)

    def submit(self, request: Request) -> None:
        """Queue a request. ValueError when full_blocks(request) exceeds total_blocks: alone on the machine it could
        still not finish, and waiting would never help."""
        if self.full_blocks(request) > self.limits.total_blocks:
            raise ValueError(f"request {request.request_id} can never fit")
        self.waiting.append(RunState(request))

    def blocks_to_admit(self, sequence: RunState) -> int:
        """Blocks a waiting sequence receives when it is admitted: full_blocks with admission "reserve"; with "grow"
        just enough for its total_tokens."""
        if self.admission == "reserve":
            return self.full_blocks(sequence.request)
        return blocks_for(sequence.total_tokens, self.limits.block_size)

    def preempt_last(self) -> RunState:
        """Take the last running sequence off the GPU and put it at the FRONT of the waiting queue. All its blocks
        become free and `cached` becomes 0. With recovery "swap", `swapped` keeps the number of tokens that were
        cached."""
        victim = self.running.pop()
        self.free_blocks += victim.blocks
        victim.swapped = victim.cached if self.recovery == "swap" else 0
        victim.blocks = victim.cached = 0
        self.waiting.appendleft(victim)
        return victim

    def grow_running(self) -> list[tuple[int, int]]:
        """Give every running sequence, oldest first, the blocks for its total_tokens. While the free blocks do not
        suffice, call preempt_last; a sequence may preempt itself, and then nobody is left after it. Returns (request
        id, tokens that were cached) for each victim, in order."""
        victims: list[tuple[int, int]] = []
        index = 0
        while index < len(self.running):
            sequence = self.running[index]
            missing = max(0, blocks_for(sequence.total_tokens, self.limits.block_size) - sequence.blocks)
            if missing <= self.free_blocks:
                self.free_blocks -= missing
                sequence.blocks += missing
                index += 1
                continue
            cached = self.running[-1].cached
            victims.append((self.preempt_last().request.request_id, cached))
        return victims

    def admit_waiting(self) -> list[RunState]:
        """Move sequences from the front of the queue to the end of `running` while fewer than max_running run and the
        first one fits: its blocks_to_admit, plus watermark_blocks when something is already running, must be free. Stop
        at the first that does not fit, even if a later one would. Returns the admitted sequences."""
        admitted: list[RunState] = []
        while self.waiting and len(self.running) < self.limits.max_running:
            sequence = self.waiting[0]
            needed = self.blocks_to_admit(sequence)
            headroom = self.limits.watermark_blocks if self.running else 0
            if needed + headroom > self.free_blocks:
                break
            self.waiting.popleft()
            self.free_blocks -= needed
            sequence.blocks = needed
            self.running.append(sequence)
            admitted.append(sequence)
        return admitted

    def step(self) -> StepResult:
        """Schedule one forward pass and account for its result.

        1. grow_running.
        2. admit_waiting. After a preemption this admits nobody: the last victim is now first in the queue, and it needs
           more blocks than it left over.
        3. An admitted sequence with `swapped` tokens gets them back: `cached` = swapped, `swapped` = 0.
        4. Every running sequence feeds its missing total_tokens - cached tokens and reads its cached ones. After that
           cached = total_tokens, and generated grows by one.
        5. A sequence with output_tokens generated tokens leaves and frees its blocks.

        swapped_tokens counts the copies out of step 1 and the copies in of step 3; dropped_tokens the cached tokens of
        the victims when recovery is "recompute".
        """
        victims = self.grow_running()
        admitted = self.admit_waiting()
        lost = sum(cached for _, cached in victims)
        copied = lost if self.recovery == "swap" else 0
        for sequence in admitted:
            copied += sequence.swapped
            sequence.cached, sequence.swapped = sequence.swapped, 0
        weight_tokens = sum(sequence.total_tokens - sequence.cached for sequence in self.running)
        cached_tokens = sum(sequence.cached for sequence in self.running)
        receivers = tuple(sequence.request.request_id for sequence in self.running)
        for sequence in self.running:
            sequence.cached = sequence.total_tokens
            sequence.generated += 1
        return StepResult(
            delivered=receivers,
            admitted=tuple(sequence.request.request_id for sequence in admitted),
            preempted=tuple(request_id for request_id, _ in victims),
            finished=self.release_finished(),
            weight_tokens=weight_tokens,
            cached_tokens=cached_tokens,
            dropped_tokens=0 if self.recovery == "swap" else lost,
            swapped_tokens=copied,
        )

    def release_finished(self) -> tuple[int, ...]:
        """Provided. Remove the sequences whose answer has ended and free their blocks."""
        done = [sequence for sequence in self.running if sequence.generated == sequence.request.output_tokens]
        self.running = [sequence for sequence in self.running if sequence.generated < sequence.request.output_tokens]
        self.free_blocks += sum(sequence.blocks for sequence in done)
        return tuple(sequence.request.request_id for sequence in done)


def simulate(
    scheduler: BlockScheduler, requests: Sequence[Request], step_cost: StepCost, copy_s_per_token: float = 0.0
) -> Outcome:
    """Provided. Feed the requests to an empty scheduler by arrival (ties by id) and run it until all have finished. A
    step lasts step_cost(weight_tokens, cached_tokens) plus copy_s_per_token for every token copied by a swap: copies
    block the engine here, which a real one can partly hide."""
    pending = deque(sorted(requests, key=lambda request: (request.arrival_s, request.request_id)))
    times: dict[int, list[float]] = {request.request_id: [] for request in pending}
    steps: list[StepResult] = []
    clock = 0.0
    while pending or scheduler.waiting or scheduler.running:
        if not (scheduler.waiting or scheduler.running):
            clock = max(clock, pending[0].arrival_s)
        while pending and pending[0].arrival_s <= clock:
            scheduler.submit(pending.popleft())
        result = scheduler.step()
        clock += step_cost(result.weight_tokens, result.cached_tokens) + copy_s_per_token * result.swapped_tokens
        steps.append(result)
        for request_id in result.delivered:
            times[request_id].append(clock)
    return Outcome({request_id: tuple(values) for request_id, values in times.items()}, tuple(steps))


def main() -> None:
    requests = [Request(i, 0.0, 40, tokens, 200) for i, tokens in enumerate([60, 150, 90, 30, 120, 80])]
    policies: list[tuple[str, Admission, int]] = [
        ("reserve", "reserve", 0),
        ("grow", "grow", 0),
        ("grow, 4 blocks spare", "grow", 4),
    ]
    for name, admission, watermark in policies:
        scheduler = BlockScheduler(Limits(30, 16, 8, watermark), admission)
        outcome = simulate(scheduler, requests, lambda x, cached: 0.01 + 2e-5 * x + 5e-8 * cached)
        end = max(times[-1] for times in outcome.token_times_s.values())
        preemptions = sum(len(step.preempted) for step in outcome.steps)
        dropped = sum(step.dropped_tokens for step in outcome.steps)
        print(f"{name:21s} ends at {end:.2f} s, {preemptions} preemptions, {dropped} tokens computed again")


if __name__ == "__main__":
    main()
