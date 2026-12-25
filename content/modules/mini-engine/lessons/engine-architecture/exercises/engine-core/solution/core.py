"""The core of an inference engine without the model: which request runs, in which blocks, and what each one is told.

The core never sees a tensor. It exchanges three messages with the rest of the engine: `schedule` returns a StepPlan for
the model runner, `commit` takes the tokens the runner sampled, and returns the outputs for the streams.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum


class FinishReason(Enum):
    STOP = "stop"  # the model produced eos_id
    LENGTH = "length"  # max_tokens tokens were generated
    ABORT = "abort"  # somebody outside the core gave up on the request


class RequestTooLarge(ValueError):
    """The request can never run on this engine. Sending it again does not help."""


class EngineBusy(RuntimeError):
    """The waiting queue is full. The same request may succeed later, or on another engine."""


MIN_TEMPERATURE = 1e-3


@dataclass(frozen=True)
class SamplingParams:
    """How to choose a token from the logits. The core carries it to the runner and never reads it."""

    temperature: float = 0.0  # 0 means greedy
    seed: int = 0

    def __post_init__(self) -> None:
        """Refuse here what would fail in the middle of a step, where it would stop everybody. Below MIN_TEMPERATURE,
        logits / temperature can overflow."""
        if not (self.temperature == 0 or self.temperature >= MIN_TEMPERATURE) or self.seed < 0:  # also refuses nan
            raise ValueError(f"need temperature 0 or at least {MIN_TEMPERATURE}, and seed >= 0")


@dataclass(frozen=True)
class Request:
    prompt: tuple[int, ...]
    max_tokens: int
    eos_id: int | None = None
    sampling: SamplingParams = SamplingParams()

    def __post_init__(self) -> None:
        if not self.prompt or self.max_tokens < 1:
            raise ValueError("need a prompt and max_tokens >= 1")


@dataclass(frozen=True)
class Limits:
    total_blocks: int
    block_size: int  # tokens per block
    max_running: int
    token_budget: int  # tokens that may pass through the weights in one step
    max_waiting: int

    def __post_init__(self) -> None:
        if min(self.total_blocks, self.block_size, self.max_running, self.max_waiting) < 1:
            raise ValueError("limits must be at least 1")
        if self.token_budget < self.max_running:
            raise ValueError("token_budget must give every running request at least one token")


# ---------------------------------------------------------------- messages to and from the model runner
@dataclass(frozen=True)
class Started:
    """A request the runner does not know (any more): everything about it."""

    request_id: int
    tokens: tuple[int, ...]  # the prompt, and the tokens generated before a preemption
    blocks: tuple[int, ...]
    sampling: SamplingParams
    count: int  # compute the first `count` tokens in this step


@dataclass(frozen=True)
class Continued:
    """A request the runner knows: only what changed since the last plan that contained it."""

    request_id: int
    new_tokens: tuple[int, ...]  # to append to its tokens
    new_blocks: tuple[int, ...]  # to append to its block table
    count: int  # compute the next `count` tokens in this step


@dataclass(frozen=True)
class StepPlan:
    dropped: tuple[int, ...]  # forget these first: the same id may start again in the same plan
    work: tuple[Started | Continued, ...]  # in running order

    @property
    def num_tokens(self) -> int:
        """Tokens that pass through the weights in this step."""
        return sum(item.count for item in self.work)


@dataclass(frozen=True)
class Output:
    """What one step produced for one request."""

    request_id: int
    token: int
    finish: FinishReason | None  # set on the last output of a request


# ---------------------------------------------------------------- state
@dataclass
class LiveRequest:
    """A request inside the core. Its state is two numbers: how many tokens it has, and how many are computed."""

    request_id: int
    request: Request
    tokens: list[int]  # prompt and generated
    computed: int = 0  # the first `computed` tokens have their key and value in `blocks`
    blocks: list[int] = field(default_factory=list)
    sent_tokens: int = 0  # how much of `tokens` the runner has been told; 0 means it does not know the request
    sent_blocks: int = 0

    @property
    def uncomputed(self) -> int:
        """Tokens that still have to pass through the weights."""
        return len(self.tokens) - self.computed

    @property
    def num_generated(self) -> int:
        return len(self.tokens) - len(self.request.prompt)


@dataclass(frozen=True)
class RequestView:
    request_id: int
    num_tokens: int
    computed: int
    blocks: tuple[int, ...]


@dataclass(frozen=True)
class Snapshot:
    """The whole state of a core between two steps, as plain values."""

    limits: Limits
    free_blocks: tuple[int, ...]
    waiting: tuple[RequestView, ...]
    running: tuple[RequestView, ...]


def blocks_for(tokens: int, block_size: int) -> int:
    """Provided. Blocks that hold `tokens` tokens."""
    return -(-tokens // block_size)


def _view(live: LiveRequest) -> RequestView:
    return RequestView(live.request_id, len(live.tokens), live.computed, tuple(live.blocks))


# ---------------------------------------------------------------- the core
class EngineCore:
    """First come, first served; preemption of the latest request by recomputation; chunked prefill under a budget."""

    def __init__(self, limits: Limits) -> None:
        """Provided."""
        self.limits = limits
        self._ids = itertools.count()
        self._free: deque[int] = deque(range(limits.total_blocks))
        self._waiting: deque[LiveRequest] = deque()
        self._running: list[LiveRequest] = []
        self._dropped: list[int] = []  # known to the runner, gone here, not yet told
        self._in_flight: StepPlan | None = None

    @property
    def has_work(self) -> bool:
        """Provided. Whether another `schedule` would return a plan, now or after the step in flight."""
        return bool(self._waiting or self._running or self._dropped)

    def snapshot(self) -> Snapshot:
        """Provided."""
        return Snapshot(
            self.limits, tuple(self._free), tuple(map(_view, self._waiting)), tuple(map(_view, self._running))
        )

    def submit(self, request: Request) -> int:
        """Queue a request and return its id: 0, 1, 2, ... in order of acceptance. The core makes the ids, so an id
        never means two requests. RequestTooLarge when prompt + max_tokens - 1 tokens need more than total_blocks blocks
        (the last token is never cached); otherwise EngineBusy when max_waiting requests already wait. A refused request
        changes nothing, and takes no id. Allowed while a step is in flight."""
        worst_case = len(request.prompt) + request.max_tokens - 1
        if blocks_for(worst_case, self.limits.block_size) > self.limits.total_blocks:
            raise RequestTooLarge(f"{worst_case} tokens never fit")
        if len(self._waiting) >= self.limits.max_waiting:
            raise EngineBusy(f"{len(self._waiting)} requests are waiting")
        live = LiveRequest(next(self._ids), request, list(request.prompt))
        self._waiting.append(live)
        return live.request_id

    def abort(self, request_id: int) -> bool:
        """Remove a waiting or running request and free its blocks at once. False, and nothing changes, when the request
        is not alive: it has finished, was aborted before, or never existed. Allowed while a step is in flight; the
        runner then still computes the request, and `commit` ignores the result."""
        live = self._find(request_id)
        if live is None:
            return False
        if live in self._waiting:
            self._waiting.remove(live)
        else:
            self._running.remove(live)
        self._release(live)
        return True

    def schedule(self) -> StepPlan | None:
        """Plan one step. None when there is nothing to run and nothing for the runner to forget. RuntimeError, and
        nothing changes, while a step is in flight.

        1. _grow_running. 2. _admit_waiting, unless step 1 preempted somebody. 3. Share out token_budget in running
        order: `count` is the smaller of what is left and what the request has uncomputed. One _message for each, and
        the ids to forget. The plan is then in flight until `commit`."""
        if self._in_flight is not None:
            raise RuntimeError("the previous step has not been committed")
        if not self._grow_running():
            self._admit_waiting()
        if not self._running and not self._dropped:
            return None
        budget = self.limits.token_budget
        work: list[Started | Continued] = []
        for live in self._running:
            count = min(budget, live.uncomputed)
            budget -= count
            work.append(self._message(live, count))
        plan = StepPlan(tuple(self._dropped), tuple(work))
        self._dropped.clear()
        self._in_flight = plan
        return plan

    def commit(self, sampled: Mapping[int, int]) -> tuple[Output, ...]:
        """Take the result of the step in flight: request id -> sampled token, for every request of the plan whose last
        token was computed. RuntimeError when no step is in flight.

        For every item of the plan whose request is still alive, in plan order: `computed` grows by `count`. If all its
        tokens are now computed, append the sampled token and output it. The request finishes with STOP when the token
        is eos_id, otherwise with LENGTH when it has max_tokens generated tokens; it then leaves and its blocks are
        free. A result for a request that is no longer alive is ignored.

        ValueError, and nothing changes, when `sampled` lacks a token for a live request that needs one, or has one for
        a live request that does not (or that is not in the plan)."""
        if self._in_flight is None:
            raise RuntimeError("no step is in flight")
        counts = {item.request_id: item.count for item in self._in_flight.work}
        planned = [live for live in self._running if live.request_id in counts]
        complete = {live.request_id for live in planned if live.computed + counts[live.request_id] == len(live.tokens)}
        alive = {live.request_id for live in (*self._waiting, *self._running)}
        if complete != alive & set(sampled):
            raise ValueError("sampled tokens do not match the plan")
        self._in_flight = None
        outputs: list[Output] = []
        for live in planned:
            live.computed += counts[live.request_id]
            if live.request_id in complete:
                outputs.append(self._append(live, sampled[live.request_id]))
        return tuple(outputs)

    def _grow_running(self) -> bool:
        """Give every running request, oldest first, the blocks for all its tokens. While the free blocks do not
        suffice, _preempt_last; a request may preempt itself, and then nobody is left after it. Returns whether anybody
        was preempted."""
        preempted = False
        index = 0
        while index < len(self._running):
            live = self._running[index]
            missing = blocks_for(len(live.tokens), self.limits.block_size) - len(live.blocks)
            if missing > len(self._free):
                self._preempt_last()
                preempted = True
                continue
            self._take(live, missing)
            index += 1
        return preempted

    def _admit_waiting(self) -> None:
        """Move requests from the front of the queue to the end of `running`, while fewer than max_running run, some of
        token_budget is left after the uncomputed tokens of everybody who runs, and the blocks for ALL tokens of the
        first one are free (also when only a part of them is computed in this step). Each takes its blocks. Stop at the
        first that does not fit."""
        budget = self.limits.token_budget - sum(live.uncomputed for live in self._running)
        while self._waiting and len(self._running) < self.limits.max_running and budget > 0:
            live = self._waiting[0]
            needed = blocks_for(len(live.tokens), self.limits.block_size)
            if needed > len(self._free):
                return
            self._running.append(self._waiting.popleft())
            self._take(live, needed)
            budget -= live.uncomputed

    def _preempt_last(self) -> None:
        """Take the last running request off the engine: _release it, `computed` becomes 0, and it goes to the FRONT of
        the waiting queue. Its generated tokens stay: they have been shown to somebody."""
        live = self._running.pop()
        self._release(live)
        live.computed = 0
        self._waiting.appendleft(live)

    def _message(self, live: LiveRequest, count: int) -> Started | Continued:
        """What the runner must be told to compute the next `count` tokens of this request: Started with everything when
        it does not know the request, otherwise Continued with the tokens and blocks added since the last message. Sets
        sent_tokens and sent_blocks: from now on the runner knows them all."""
        known_tokens, known_blocks = live.sent_tokens, live.sent_blocks
        live.sent_tokens, live.sent_blocks = len(live.tokens), len(live.blocks)
        if known_tokens == 0:
            return Started(live.request_id, tuple(live.tokens), tuple(live.blocks), live.request.sampling, count)
        return Continued(live.request_id, tuple(live.tokens[known_tokens:]), tuple(live.blocks[known_blocks:]), count)

    def _append(self, live: LiveRequest, token: int) -> Output:
        """Provided. Add a sampled token; retire the request if it was the last one."""
        live.tokens.append(token)
        finish = None
        if token == live.request.eos_id:
            finish = FinishReason.STOP
        elif live.num_generated == live.request.max_tokens:
            finish = FinishReason.LENGTH
        if finish is not None:
            self._running.remove(live)
            self._release(live)
        return Output(live.request_id, token, finish)

    def _find(self, request_id: int) -> LiveRequest | None:
        """Provided. The live request with this id."""
        return next((live for live in (*self._running, *self._waiting) if live.request_id == request_id), None)

    def _take(self, live: LiveRequest, count: int) -> None:
        """Provided. Move `count` free blocks to the end of the request's table."""
        live.blocks.extend(self._free.popleft() for _ in range(count))

    def _release(self, live: LiveRequest) -> None:
        """Provided. Give back all blocks. If the runner knows the request, remember to tell it to forget."""
        self._free.extend(live.blocks)
        live.blocks.clear()
        if live.sent_tokens > 0:
            self._dropped.append(live.request_id)
        live.sent_tokens = live.sent_blocks = 0


# ---------------------------------------------------------------- what must hold between steps
def violations(state: Snapshot) -> tuple[str, ...]:
    """The names of the broken invariants, in the order below; an empty tuple for a sound state.

    "blocks": every block id in range(total_blocks) is exactly once in free_blocks or in the table of one request, and
        no other id appears.
    "order": the ids of running followed by waiting are strictly increasing.
    "waiting": a waiting request has no blocks and computed == 0.
    "capacity": at most max_running requests run.
    "covered": for every running request, blocks_for(computed) <= number of its blocks <= blocks_for(num_tokens).
    "pending": every running request has 0 <= computed < num_tokens: something is always left to compute.
    "prefill": only the last running request may have more than one token left to compute.
    """
    size = state.limits.block_size
    owned = [block for view in (*state.running, *state.waiting) for block in view.blocks]
    ids = [view.request_id for view in (*state.running, *state.waiting)]
    holds = {
        "blocks": sorted([*state.free_blocks, *owned]) == list(range(state.limits.total_blocks)),
        "order": all(first < second for first, second in itertools.pairwise(ids)),
        "waiting": all(not view.blocks and view.computed == 0 for view in state.waiting),
        "capacity": len(state.running) <= state.limits.max_running,
        "covered": all(
            blocks_for(view.computed, size) <= len(view.blocks) <= blocks_for(view.num_tokens, size)
            for view in state.running
        ),
        "pending": all(0 <= view.computed < view.num_tokens for view in state.running),
        "prefill": all(view.num_tokens - view.computed <= 1 for view in state.running[:-1]),
    }
    return tuple(name for name, held in holds.items() if not held)


# ---------------------------------------------------------------- the way out
@dataclass(frozen=True)
class Chunk:
    """Everything a stream collected since the last take."""

    tokens: tuple[int, ...]
    finish: FinishReason | None


class OutputStream:
    """The outputs of one request between the engine loop, which must never wait, and a reader of any speed. What the
    reader has not taken is merged into one chunk, so a slow reader costs memory for its own tokens and nothing else."""

    def __init__(self) -> None:
        """Provided."""
        self._tokens: list[int] = []
        self._finish: FinishReason | None = None
        self._closed = False  # the finish reason has been put

    def put(self, token: int | None, finish: FinishReason | None = None) -> None:
        """Add one token (None for an end without a token, such as an abort) and possibly the end. Never blocks.
        ValueError for neither a token nor an end; RuntimeError after the end."""
        if token is None and finish is None:
            raise ValueError("nothing to put")
        if self._closed:
            raise RuntimeError("the stream has ended")
        if token is not None:
            self._tokens.append(token)
        self._finish = finish
        self._closed = finish is not None

    def take(self) -> Chunk | None:
        """All tokens since the last take, in order, and the end if it has come; None when there is nothing new. The end
        is delivered exactly once."""
        if not self._tokens and self._finish is None:
            return None
        chunk = Chunk(tuple(self._tokens), self._finish)
        self._tokens.clear()
        self._finish = None
        return chunk
