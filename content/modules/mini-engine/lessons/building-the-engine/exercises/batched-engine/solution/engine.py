"""A batched inference engine: the core of the previous lesson, driving a real model over a paged KV cache.

Every step takes the plan of the core, pushes all its tokens through the weights as one flat row, and lets each request
attend to its own tokens only, read through its block table. The answer of a request never depends on its neighbours."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from core import (
    Chunk,
    Continued,
    EngineBusy,
    EngineCore,
    FinishReason,
    Limits,
    OutputStream,
    Request,
    SamplingParams,
    Started,
    StepPlan,
)
from model import Layer, TinyGPT

Tensor = torch.Tensor


@dataclass
class Known:
    """What the runner knows about a request. Built from the messages of the core, and from nothing else."""

    request_id: int
    tokens: list[int]
    blocks: list[int]
    sampling: SamplingParams
    computed: int = 0  # the first `computed` tokens have their key and value in the pool


@dataclass(frozen=True)
class Batch:
    """The tokens of one step, those of each request next to each other, in plan order. No padding."""

    tokens: Tensor  # (row,) token ids
    positions: Tensor  # (row,) index of each token in its own request
    bounds: tuple[int, ...]  # request i owns row entries bounds[i] .. bounds[i + 1] - 1
    write_slots: Tensor  # (row,) pool slot of each token
    read_slots: tuple[Tensor, ...]  # per request: the slots of all its tokens up to and including the new ones
    sample_rows: tuple[int, ...]  # row entries that need logits
    sample_ids: tuple[int, ...]  # the request of each of them


# ---------------------------------------------------------------- from a plan to a row of tokens
def token_slots(blocks: Sequence[int], block_size: int, start: int, stop: int) -> Tensor:
    """Pool slots, int64, of the tokens at positions start .. stop - 1 of a request with this block table. The pool is
    one long line of slots: block b owns slots b * block_size .. (b + 1) * block_size - 1. ValueError unless
    0 <= start <= stop and the table covers position stop - 1."""
    if not 0 <= start <= stop <= len(blocks) * block_size:
        raise ValueError("the block table does not cover these positions")
    positions = torch.arange(start, stop)
    return torch.tensor(blocks, dtype=torch.int64)[positions // block_size] * block_size + positions % block_size


def build_batch(work: Sequence[tuple[Known, int]], block_size: int) -> Batch:
    """Lay out one step: for every (request, count), its next `count` tokens after the computed ones. A request needs
    logits, for its last new token, only when all its tokens are then computed. Changes nothing. `work` is not empty."""
    tokens: list[int] = []
    positions: list[int] = []
    bounds = [0]
    write_slots, read_slots = [], []
    sample_rows, sample_ids = [], []
    for known, count in work:
        stop = known.computed + count
        tokens += known.tokens[known.computed : stop]
        positions += range(known.computed, stop)
        bounds.append(len(tokens))
        slots = token_slots(known.blocks, block_size, 0, stop)
        write_slots.append(slots[known.computed :])
        read_slots.append(slots)
        if stop == len(known.tokens):
            sample_rows.append(len(tokens) - 1)
            sample_ids.append(known.request_id)
    return Batch(
        torch.tensor(tokens),
        torch.tensor(positions),
        tuple(bounds),
        torch.cat(write_slots),
        tuple(read_slots),
        tuple(sample_rows),
        tuple(sample_ids),
    )


# ---------------------------------------------------------------- the two places where a request can go wrong
def attend(query: Tensor, keys: Tensor, values: Tensor) -> Tensor:
    """Causal attention inside one request, shape (count, n_heads, head_dim).

    query (count, n_heads, head_dim) holds the LAST `count` of the n tokens; keys and values (n, n_kv_heads, head_dim)
    hold all n. A token sees itself and every earlier one. Query head h uses key/value head
    h // (n_heads // n_kv_heads). Scores are q . k / sqrt(head_dim)."""
    count, n_heads, head_dim = query.shape
    n, n_kv_heads, _ = keys.shape
    group = n_heads // n_kv_heads
    keys, values = keys.repeat_interleave(group, dim=1), values.repeat_interleave(group, dim=1)
    scores = torch.einsum("chd,nhd->hcn", query, keys) / math.sqrt(head_dim)
    hidden = torch.arange(n) > torch.arange(n - count, n)[:, None]
    weights = scores.masked_fill(hidden, -math.inf).softmax(dim=-1)
    return torch.einsum("hcn,nhd->chd", weights, values)


def choose_token(logits: Tensor, sampling: SamplingParams, position: int) -> int:
    """The token for `position` of a request, from its logits (vocab_size,). It depends on these arguments only.

    Temperature 0: the largest logit, the lowest id on a tie. Otherwise p = softmax(logits / temperature) in float64,
    cdf = cumsum(p), u = np.random.default_rng((seed, position)).random(), and the token is the first with
    cdf > u * cdf[-1]."""
    if sampling.temperature == 0:
        return int(logits.argmax())
    cdf = torch.softmax(logits.to(torch.float64) / sampling.temperature, dim=-1).cumsum(0).numpy()
    u = np.random.default_rng((sampling.seed, position)).random()
    return int(np.searchsorted(cdf, u * cdf[-1], side="right"))


# ---------------------------------------------------------------- the runner
class ModelRunner:
    """Owns the tensors: the weights and the pool. Learns about requests from plans only."""

    def __init__(self, model: TinyGPT, limits: Limits) -> None:
        """Provided. The pool: keys and values of every layer, (n_layers, slots, n_kv_heads, head_dim)."""
        self.model = model
        self.block_size = limits.block_size
        self.known: dict[int, Known] = {}
        config = model.config
        shape = (config.n_layers, limits.total_blocks * limits.block_size, config.n_kv_heads, config.head_dim)
        dtype = model.embed.weight.dtype
        self.keys = torch.zeros(shape, dtype=dtype)
        self.values = torch.zeros(shape, dtype=dtype)

    def execute(self, plan: StepPlan) -> dict[int, int]:
        """Run one step and return request id -> sampled token, for every request whose tokens are now all computed.
        Forget the dropped requests first, then read the messages, then make ONE pass over the weights; an empty plan
        makes none. The position of a sampled token is the number of tokens before it."""
        for request_id in plan.dropped:
            del self.known[request_id]
        work = [(self._receive(item), item.count) for item in plan.work]
        if not work:
            return {}
        batch = build_batch(work, self.block_size)
        logits = self._forward(batch)
        for known, count in work:
            known.computed += count
        sampled = {}
        for row, request_id in zip(logits, batch.sample_ids, strict=True):
            known = self.known[request_id]
            sampled[request_id] = choose_token(row, known.sampling, len(known.tokens))
        return sampled

    def _receive(self, item: Started | Continued) -> Known:
        """Bring `known` up to date with one message of the core, and return the request. Started describes a request
        from the beginning, with nothing computed; Continued adds tokens and blocks to a known one."""
        if isinstance(item, Started):
            known = Known(item.request_id, list(item.tokens), list(item.blocks), item.sampling)
            self.known[item.request_id] = known
            return known
        known = self.known[item.request_id]
        known.tokens += item.new_tokens
        known.blocks += item.new_blocks
        return known

    @torch.inference_mode()
    def _forward(self, batch: Batch) -> Tensor:
        """Logits (len(sample_rows), vocab_size) of the batch. In every layer: project the row, write the new keys and
        values into the pool, and only then let each request attend to its own slots."""
        x: Tensor = self.model.embed(batch.tokens)
        for index, layer in enumerate(self.model.layers):
            assert isinstance(layer, Layer)
            query, key, value = layer.project(x, batch.positions)
            self.keys[index, batch.write_slots] = key
            self.values[index, batch.write_slots] = value
            attended = [
                attend(query[start:stop], self.keys[index, slots], self.values[index, slots])
                for start, stop, slots in zip(batch.bounds, batch.bounds[1:], batch.read_slots, strict=False)
            ]
            x = layer.combine(x, torch.cat(attended))
        return self.model.logits(x[list(batch.sample_rows)])


# ---------------------------------------------------------------- the engine
class Engine:
    """The loop: core, runner, and one stream per request."""

    def __init__(self, model: TinyGPT, limits: Limits) -> None:
        """Provided."""
        self.core = EngineCore(limits)
        self.runner = ModelRunner(model, limits)
        self.streams: dict[int, OutputStream] = {}

    def submit(self, request: Request) -> int:
        """Provided. Queue a request and open its stream. ValueError for a token outside the vocabulary, which would
        break the step of everybody in the batch; otherwise raises what the core raises."""
        if not all(0 <= token < self.runner.model.config.vocab_size for token in request.prompt):
            raise ValueError("a prompt token is outside the vocabulary")
        request_id = self.core.submit(request)
        self.streams[request_id] = OutputStream()
        return request_id

    def take(self, request_id: int) -> Chunk | None:
        """Provided. What the stream of a request has collected since the last take. The stream is closed and forgotten
        when its end is taken, so take until then, also after an abort."""
        chunk = self.streams[request_id].take()
        if chunk is not None and chunk.finish is not None:
            del self.streams[request_id]
        return chunk

    def step(self) -> bool:
        """Plan, execute, commit, and put every output into its stream. False, and nothing happens, when the core has
        nothing to do. An exception of the runner goes out as it is, and it is the end of this engine: the plan was not
        committed, and must not be sent again, because the runner may have read a part of it."""
        plan = self.core.schedule()
        if plan is None:
            return False
        for output in self.core.commit(self.runner.execute(plan)):
            self.streams[output.request_id].put(output.token, output.finish)
        return True

    def abort(self, request_id: int) -> bool:
        """Stop a request. Its stream ends with ABORT after the tokens it already has. False, and nothing happens, when
        the request is not alive."""
        if not self.core.abort(request_id):
            return False
        self.streams[request_id].put(None, FinishReason.ABORT)
        return True

    def generate(self, requests: Sequence[Request]) -> list[list[int]]:
        """The answers to all requests, in the order given; there may be more of them than the queue holds. When the
        core is busy, make a step and submit again. When a request is refused for good (ValueError, which
        RequestTooLarge is), abort those already submitted, take the end of their streams, and raise the error again."""
        ids: list[int] = []
        while len(ids) < len(requests):
            try:
                ids.append(self.submit(requests[len(ids)]))
            except EngineBusy:
                self.step()
            except ValueError:
                for request_id in ids:
                    self.abort(request_id)
                    self.take(request_id)
                raise
        while self.step():
            pass
        chunks = [self.take(request_id) for request_id in ids]
        return [list(chunk.tokens) if chunk is not None else [] for chunk in chunks]
