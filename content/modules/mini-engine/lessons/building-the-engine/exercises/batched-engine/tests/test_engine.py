from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import pytest
import run
import torch
from core import (
    Chunk,
    Continued,
    EngineBusy,
    FinishReason,
    Limits,
    Request,
    RequestTooLarge,
    SamplingParams,
    Started,
    StepPlan,
)
from engine import Engine, Known, ModelRunner, attend, build_batch, choose_token, token_slots
from model import Layer, ModelConfig, TinyGPT
from reference import causal_attention, next_logits

torch.set_num_threads(1)
Tensor = torch.Tensor
GREEDY = SamplingParams()
ROOMY = Limits(total_blocks=64, block_size=4, max_running=8, token_budget=64, max_waiting=100)
GARBAGE = 1e3


@pytest.fixture(scope="module")
def model() -> TinyGPT:
    return TinyGPT(ModelConfig(), seed=1).double()


# ---------------------------------------------------------------- the answer of a lone request
def pick(logits: Tensor, sampling: SamplingParams, position: int) -> int:
    if sampling.temperature == 0:
        return int(np.argmax(logits.numpy()))
    p = np.exp(logits.numpy().astype(np.float64) / sampling.temperature)
    cdf = np.cumsum(p / p.sum())
    u = np.random.default_rng((sampling.seed, position)).random() * cdf[-1]
    return next(token for token, edge in enumerate(cdf) if edge > u)


_cache: dict[tuple[int, Request], list[int]] = {}


def alone(model: TinyGPT, request: Request) -> list[int]:
    """The answer a request must get."""
    key = (id(model), request)
    if key not in _cache:
        tokens = list(request.prompt)
        while len(tokens) < len(request.prompt) + request.max_tokens:
            tokens.append(pick(next_logits(model, tokens), request.sampling, len(tokens)))
            if tokens[-1] == request.eos_id:
                break
        _cache[key] = tokens[len(request.prompt) :]
    return _cache[key]


def random_requests(seed: int, count: int, sampled: bool = False) -> list[Request]:
    rng = random.Random(seed)
    return [
        Request(
            tuple(rng.randrange(64) for _ in range(rng.randint(1, 13))),
            rng.randint(1, 9),
            eos_id=rng.choice([None, 5]),
            sampling=SamplingParams(rng.choice([0.0, 0.7, 1.5]), rng.randrange(3)) if sampled else GREEDY,
        )
        for _ in range(count)
    ]


# ---------------------------------------------------------------- token_slots
class TestTokenSlots:
    def test_blocks_need_not_be_neighbours(self) -> None:
        slots = token_slots([5, 0, 2], 4, 0, 10)
        assert slots.tolist() == [20, 21, 22, 23, 0, 1, 2, 3, 8, 9]
        assert slots.dtype == torch.int64

    def test_a_range_in_the_middle(self) -> None:
        assert token_slots([5, 0, 2], 4, 3, 6).tolist() == [23, 0, 1]

    def test_empty_range(self) -> None:
        assert token_slots([5], 4, 4, 4).tolist() == []

    @pytest.mark.parametrize(("start", "stop"), [(0, 9), (-1, 2), (3, 2)])
    def test_positions_outside_the_table(self, start: int, stop: int) -> None:
        with pytest.raises(ValueError):
            token_slots([5, 0], 4, start, stop)


# ---------------------------------------------------------------- build_batch
class TestBuildBatch:
    def three(self) -> list[tuple[Known, int]]:
        """A decode, a chunk in the middle of a prompt, and a whole short prompt. Blocks of two tokens."""
        return [
            (Known(7, [11, 12, 13, 14], [4, 1], GREEDY, computed=3), 1),
            (Known(8, [21, 22, 23, 24, 25, 26], [0, 5, 2], GREEDY, computed=2), 3),
            (Known(9, [31, 32], [3], GREEDY), 2),
        ]

    def test_one_flat_row(self) -> None:
        batch = build_batch(self.three(), 2)
        assert batch.tokens.tolist() == [14, 23, 24, 25, 31, 32]
        assert batch.positions.tolist() == [3, 2, 3, 4, 0, 1]
        assert batch.bounds == (0, 1, 4, 6)

    def test_write_slots_are_those_of_the_new_tokens(self) -> None:
        assert build_batch(self.three(), 2).write_slots.tolist() == [3, 10, 11, 4, 6, 7]

    def test_read_slots_cover_old_and_new_tokens_and_no_more(self) -> None:
        batch = build_batch(self.three(), 2)
        assert [slots.tolist() for slots in batch.read_slots] == [[8, 9, 2, 3], [0, 1, 10, 11, 4], [6, 7]]

    def test_an_unfinished_prompt_needs_no_logits(self) -> None:
        batch = build_batch(self.three(), 2)
        assert batch.sample_rows == (0, 5)
        assert batch.sample_ids == (7, 9)

    def test_changes_nothing(self) -> None:
        work = self.three()
        build_batch(work, 2)
        assert work == self.three()


# ---------------------------------------------------------------- attend
def random_qkv(count: int, n: int, n_heads: int = 4, n_kv_heads: int = 2) -> tuple[Tensor, Tensor, Tensor]:
    generator = torch.Generator().manual_seed(n)
    shapes = ((n, n_heads, 6), (n, n_kv_heads, 6), (n, n_kv_heads, 6))
    query, key, value = (torch.randn(shape, dtype=torch.float64, generator=generator) for shape in shapes)
    return query[n - count :], key, value


class TestAttend:
    @pytest.mark.parametrize(("n_heads", "n_kv_heads"), [(4, 2), (4, 4), (6, 1), (6, 3)])
    def test_whole_prompt(self, n_heads: int, n_kv_heads: int) -> None:
        query, key, value = random_qkv(7, 7, n_heads, n_kv_heads)
        torch.testing.assert_close(attend(query, key, value), causal_attention(query, key, value))

    @pytest.mark.parametrize("count", [1, 3])
    def test_the_last_tokens_of_a_longer_request(self, count: int) -> None:
        query, key, value = random_qkv(9, 9)
        expected = causal_attention(query, key, value)[-count:]
        torch.testing.assert_close(attend(query[-count:], key, value), expected)

    def test_a_token_does_not_see_later_ones_of_its_chunk(self) -> None:
        query, key, value = random_qkv(3, 8)
        changed = value.clone()
        changed[-1] += 100
        before, after = attend(query, key, value), attend(query, key, changed)
        torch.testing.assert_close(before[:2], after[:2])
        assert not torch.allclose(before[2], after[2])

    def test_a_single_token_returns_its_value(self) -> None:
        query, key, value = random_qkv(1, 1)
        torch.testing.assert_close(attend(query, key, value), value.repeat_interleave(2, dim=1))


# ---------------------------------------------------------------- choose_token
class TestChooseToken:
    def test_greedy_takes_the_first_maximum(self) -> None:
        assert choose_token(torch.tensor([0.0, 3.0, 1.0, 3.0]), SamplingParams(0.0, 4), 9) == 1

    def test_same_arguments_same_token(self) -> None:
        logits = torch.randn(50, generator=torch.Generator().manual_seed(0))
        sampling = SamplingParams(1.0, 3)
        first = [choose_token(logits, sampling, position) for position in range(30)]
        np.random.seed(0)
        torch.manual_seed(5)
        assert first == [choose_token(logits, sampling, position) for position in range(30)]

    def test_matches_the_rule(self) -> None:
        generator = torch.Generator().manual_seed(1)
        for position in range(60):
            logits = 2 * torch.randn(40, generator=generator)
            sampling = SamplingParams(0.6, position % 4)
            assert choose_token(logits, sampling, position) == pick(logits.double(), sampling, position)

    def test_the_rule_is_computed_in_float64(self) -> None:
        u = np.random.default_rng((3, 7)).random()
        for edge, token in ((u + 1e-10, 0), (u - 1e-10, 1)):
            logits = torch.tensor([edge, 1 - edge], dtype=torch.float64).log()
            assert choose_token(logits, SamplingParams(1.0, 3), 7) == token

    @pytest.mark.parametrize("vary", ["seed", "position"])
    def test_seed_and_position_both_matter(self, vary: str) -> None:
        logits = torch.zeros(1000)
        if vary == "seed":
            tokens = {choose_token(logits, SamplingParams(1.0, seed), 7) for seed in range(20)}
        else:
            tokens = {choose_token(logits, SamplingParams(1.0, 7), position) for position in range(20)}
        assert len(tokens) > 15

    def test_frequencies(self) -> None:
        p = torch.tensor([0.5, 0.0, 0.3, 0.2], dtype=torch.float64)
        logits = 2.0 * p.log()
        tokens = [choose_token(logits, SamplingParams(2.0, 11), position) for position in range(4000)]
        counts = np.bincount(tokens, minlength=4) / 4000
        assert counts[1] == 0
        assert np.abs(counts - p.numpy()).max() < 0.04


# ---------------------------------------------------------------- the runner
def record_logits(runner: ModelRunner, monkeypatch: pytest.MonkeyPatch) -> list[Tensor]:
    """Collect the logits the runner asks the model for, row by row."""
    rows: list[Tensor] = []
    original = TinyGPT.logits

    def logits(self: TinyGPT, x: Tensor) -> Tensor:
        out = original(self, x)
        rows.extend(out.clone())
        return out

    monkeypatch.setattr(TinyGPT, "logits", logits)
    return rows


class TestModelRunner:
    def test_a_prompt_then_a_token(self, model: TinyGPT) -> None:
        runner = ModelRunner(model, ROOMY)
        prompt = (3, 1, 4, 1, 5)
        first, second = alone(model, Request(prompt, 2))
        assert runner.execute(StepPlan((), (Started(0, prompt, (9, 2), GREEDY, 5),))) == {0: first}
        assert runner.execute(StepPlan((), (Continued(0, (first,), (), 1),))) == {0: second}

    def test_a_prompt_in_chunks(self, model: TinyGPT) -> None:
        runner = ModelRunner(model, ROOMY)
        prompt = (3, 1, 4, 1, 5, 9, 2)
        assert runner.execute(StepPlan((), (Started(0, prompt, (9, 2), GREEDY, 3),))) == {}
        assert runner.execute(StepPlan((), (Continued(0, (), (), 2),))) == {}
        assert runner.execute(StepPlan((), (Continued(0, (), (), 2),))) == {0: alone(model, Request(prompt, 1))[0]}

    def test_a_new_block_arrives_with_a_token(self, model: TinyGPT) -> None:
        runner = ModelRunner(model, ROOMY)
        prompt = (3, 1, 4, 1)
        first, second = alone(model, Request(prompt, 2))
        runner.execute(StepPlan((), (Started(0, prompt, (9,), GREEDY, 4),)))
        assert runner.execute(StepPlan((), (Continued(0, (first,), (0,), 1),))) == {0: second}

    def test_drop_comes_before_start(self, model: TinyGPT) -> None:
        runner = ModelRunner(model, ROOMY)
        prompt = (3, 1, 4)
        first, second = alone(model, Request(prompt, 2))
        runner.execute(StepPlan((), (Started(0, prompt, (9,), GREEDY, 3),)))
        plan = StepPlan((0,), (Started(0, (*prompt, first), (5,), GREEDY, 4),))
        assert runner.execute(plan) == {0: second}

    def test_the_work_may_come_in_any_order(self, model: TinyGPT) -> None:
        requests = {5: Request((3, 1, 4), 1), 2: Request((2, 7), 1)}
        work = tuple(Started(i, r.prompt, (i,), GREEDY, len(r.prompt)) for i, r in requests.items())
        assert ModelRunner(model, ROOMY).execute(StepPlan((), work)) == {
            i: alone(model, r)[0] for i, r in requests.items()
        }

    def test_an_empty_plan_only_forgets(self, model: TinyGPT) -> None:
        runner = ModelRunner(model, ROOMY)
        runner.execute(StepPlan((), (Started(0, (3, 1), (9,), GREEDY, 2),)))
        assert runner.execute(StepPlan((0,), ())) == {}
        assert runner.known == {}

    def test_a_step_is_one_pass_over_the_weights(self, model: TinyGPT) -> None:
        runner = ModelRunner(model, ROOMY)
        rows: list[int] = []
        layer = model.layers[0]
        assert isinstance(layer, Layer)
        handle = layer.attn_norm.register_forward_hook(lambda _m, args, _out: rows.append(len(args[0])))
        try:
            work = tuple(Started(i, (i, i + 1, i + 2), (i,), GREEDY, 3) for i in range(5))
            runner.execute(StepPlan((), work))
            runner.execute(StepPlan((), tuple(Continued(i, (1,), (), 1) for i in range(5))))
            runner.execute(StepPlan((0, 1), ()))
        finally:
            handle.remove()
        assert rows == [15, 5]

    def test_logits_are_those_of_the_lone_request(self, model: TinyGPT, monkeypatch: pytest.MonkeyPatch) -> None:
        prompts = [(3, 1, 4, 1, 5), (9, 2, 6), (5, 3, 5, 8, 9, 7, 9)]
        expected = [next_logits(model, prompt) for prompt in prompts]
        runner = ModelRunner(model, ROOMY)
        rows = record_logits(runner, monkeypatch)
        blocks = [(8, 1), (0,), (3, 7)]
        work = tuple(
            Started(i, prompt, table, GREEDY, len(prompt))
            for i, (prompt, table) in enumerate(zip(prompts, blocks, strict=True))
        )
        runner.execute(StepPlan((), work))
        assert len(rows) == 3
        for row, lone in zip(rows, expected, strict=True):
            torch.testing.assert_close(row, lone, rtol=0, atol=1e-10)

    def test_only_last_tokens_get_logits(self, model: TinyGPT, monkeypatch: pytest.MonkeyPatch) -> None:
        runner = ModelRunner(model, ROOMY)
        rows = record_logits(runner, monkeypatch)
        work = (Started(0, (1, 2, 3, 4), (0,), GREEDY, 4), Started(1, (1, 2, 3, 4), (1,), GREEDY, 2))
        runner.execute(StepPlan((), work))
        assert len(rows) == 1


# ---------------------------------------------------------------- the engine
LOADS: list[tuple[str, Limits]] = [
    ("roomy", ROOMY),
    ("tight memory", Limits(7, 4, 8, 40, 100)),
    ("small chunks", Limits(40, 4, 3, 3, 100)),
    ("tight everything", Limits(8, 3, 4, 5, 100)),
    ("blocks of one token", Limits(24, 1, 6, 9, 100)),
]


def run_with_garbage(engine: Engine) -> None:
    """Step to the end. Between steps, fill every slot that holds no computed token with garbage."""
    runner, size = engine.runner, engine.core.limits.block_size
    while engine.step():
        held = torch.zeros(runner.keys.shape[1], dtype=torch.bool)
        for view in engine.core.snapshot().running:
            for position in range(view.computed):
                held[view.blocks[position // size] * size + position % size] = True
        runner.keys[:, ~held] = GARBAGE
        runner.values[:, ~held] = -GARBAGE


class TestEngine:
    @pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
    @pytest.mark.parametrize(("name", "limits"), LOADS, ids=[name for name, _ in LOADS])
    def test_every_answer_is_the_answer_given_alone(
        self, model: TinyGPT, name: str, limits: Limits, sampled: bool
    ) -> None:
        requests = random_requests(len(name), 14, sampled)
        engine = Engine(model, limits)
        ids = [engine.submit(request) for request in requests]
        run_with_garbage(engine)
        for request_id, request in zip(ids, requests, strict=True):
            chunk = engine.take(request_id)
            assert chunk is not None
            expected = alone(model, request)
            assert list(chunk.tokens) == expected
            assert chunk.finish is (FinishReason.STOP if expected[-1] == request.eos_id else FinishReason.LENGTH)
        assert engine.runner.known == {}

    def test_requests_that_arrive_and_leave_at_any_moment(self, model: TinyGPT) -> None:
        rng = random.Random(2)
        requests = random_requests(7, 24, sampled=True)
        engine = Engine(model, Limits(9, 3, 4, 7, 100))
        given: dict[int, list[int]] = {}
        ends: dict[int, FinishReason] = {}
        aborted: set[int] = set()
        while len(given) < len(requests) or engine.core.has_work:
            while len(given) < len(requests) and rng.random() < 0.5:
                given[engine.submit(requests[len(given)])] = []
            if given and rng.random() < 0.2:
                victim = rng.randrange(len(given))
                if engine.abort(victim):
                    aborted.add(victim)
            engine.step()
            for request_id in set(given) - set(ends):
                if rng.random() < 0.5 and (chunk := engine.take(request_id)) is not None:
                    given[request_id] += chunk.tokens
                    if chunk.finish is not None:
                        ends[request_id] = chunk.finish
        for request_id in set(given) - set(ends):
            chunk = engine.take(request_id)
            assert chunk is not None and chunk.finish is not None
            given[request_id] += chunk.tokens
            ends[request_id] = chunk.finish
        assert aborted
        for request_id, request in enumerate(requests):
            expected = alone(model, request)
            if request_id in aborted:
                assert given[request_id] == expected[: len(given[request_id])]
                assert ends[request_id] is FinishReason.ABORT
            else:
                assert given[request_id] == expected

    def test_a_seed_gives_the_same_answer_in_any_company(self, model: TinyGPT) -> None:
        request = Request((9, 8, 7), 8, sampling=SamplingParams(1.2, 5))
        others = random_requests(3, 6, sampled=True)
        first = Engine(model, ROOMY).generate([request, *others])[0]
        last = Engine(model, Limits(9, 3, 4, 7, 100)).generate([*others, request])[-1]
        assert first == last == alone(model, request)

    def test_tokens_come_out_step_by_step(self, model: TinyGPT) -> None:
        request = Request((3, 1, 4), 3)
        engine = Engine(model, ROOMY)
        request_id = engine.submit(request)
        seen = []
        while engine.step():
            seen.append(engine.take(request_id) if request_id in engine.streams else None)
        a, b, c = alone(model, request)
        assert seen == [Chunk((a,), None), Chunk((b,), None), Chunk((c,), FinishReason.LENGTH), None]

    def test_step_without_work(self, model: TinyGPT) -> None:
        assert Engine(model, ROOMY).step() is False

    def test_abort_ends_the_stream_after_its_tokens(self, model: TinyGPT) -> None:
        request = Request((3, 1, 4), 9)
        engine = Engine(model, ROOMY)
        request_id = engine.submit(request)
        engine.step()
        engine.step()
        assert engine.abort(request_id) is True
        assert engine.take(request_id) == Chunk(tuple(alone(model, request)[:2]), FinishReason.ABORT)
        assert len(engine.core.snapshot().free_blocks) == ROOMY.total_blocks

    def test_abort_of_a_finished_request_leaves_its_stream(self, model: TinyGPT) -> None:
        request = Request((3, 1, 4), 1)
        engine = Engine(model, ROOMY)
        request_id = engine.submit(request)
        engine.step()
        assert engine.abort(request_id) is False
        assert engine.abort(99) is False
        assert engine.take(request_id) == Chunk(tuple(alone(model, request)), FinishReason.LENGTH)

    def test_generate_with_more_requests_than_the_queue_holds(self, model: TinyGPT) -> None:
        requests = random_requests(5, 10)
        engine = Engine(model, replace(ROOMY, max_waiting=2, max_running=3))
        other = engine.submit(Request((3, 1, 4), 2))
        assert engine.generate(requests) == [alone(model, request) for request in requests]
        assert set(engine.streams) == {other}, "generate takes its own streams and no others"

    @pytest.mark.parametrize(
        ("refused", "error"),
        [(Request((1, 2, 3), 40), RequestTooLarge), (Request((64,), 1), ValueError)],
        ids=["never fits", "not a token"],
    )
    def test_generate_passes_on_a_refusal_and_aborts_its_own_requests(
        self, model: TinyGPT, refused: Request, error: type[Exception]
    ) -> None:
        engine = Engine(model, Limits(8, 4, 2, 8, 1))
        earlier, short = Request((3, 1, 4), 13), Request((1, 2, 3), 4)
        other = engine.submit(earlier)
        with pytest.raises(error):
            engine.generate([short, short, short, refused])  # one done, one running, one waiting
        state = engine.core.snapshot()
        assert ([view.request_id for view in state.running], state.waiting) == ([other], ())
        while engine.step():
            pass
        assert engine.take(other) == Chunk(tuple(alone(model, earlier)), FinishReason.LENGTH)
        assert engine.streams == {}

    @pytest.mark.parametrize(
        ("limits", "count", "expected"),
        [(ROOMY, 8, 6), (replace(ROOMY, max_waiting=1, max_running=2), 4, 13)],
        ids=["all at once", "short queue"],
    )
    def test_generate_batches(self, model: TinyGPT, limits: Limits, count: int, expected: int) -> None:
        engine = Engine(model, limits)
        steps = 0
        original = engine.runner.execute

        def execute(plan: StepPlan) -> dict[int, int]:
            nonlocal steps
            steps += bool(plan.work)
            return original(plan)

        engine.runner.execute = execute  # type: ignore[method-assign]
        engine.generate([Request((i, i + 1), 6) for i in range(count)])
        assert steps == expected

    @pytest.mark.parametrize("prompt", [(1, 64), (-1,)])
    def test_submit_refuses_a_token_outside_the_vocabulary(self, model: TinyGPT, prompt: tuple[int, ...]) -> None:
        engine = Engine(model, ROOMY)
        with pytest.raises(ValueError, match="vocabulary"):
            engine.submit(Request(prompt, 1))
        assert engine.streams == {}
        assert not engine.core.has_work

    def test_an_error_of_the_runner_ends_the_engine(self, model: TinyGPT, monkeypatch: pytest.MonkeyPatch) -> None:
        engine = Engine(model, ROOMY)
        ids = [engine.submit(Request((3, 1, 4), 5)), engine.submit(Request((1, 5), 5))]
        engine.step()

        original, calls = TinyGPT.logits, 0

        def out_of_memory_once(self: TinyGPT, x: Tensor) -> Tensor:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise torch.OutOfMemoryError("no memory left")
            return original(self, x)

        monkeypatch.setattr(TinyGPT, "logits", out_of_memory_once)
        with pytest.raises(torch.OutOfMemoryError):  # a second try would succeed, but the plan must not be sent twice
            engine.step()
        with pytest.raises(RuntimeError):
            engine.step()
        for request_id in ids:
            assert engine.abort(request_id)
            chunk = engine.take(request_id)
            assert chunk is not None
            assert (len(chunk.tokens), chunk.finish) == (1, FinishReason.ABORT)

    def test_submit_reports_a_full_queue(self, model: TinyGPT) -> None:
        engine = Engine(model, replace(ROOMY, max_waiting=1))
        engine.submit(Request((1,), 1))
        with pytest.raises(EngineBusy):
            engine.submit(Request((1,), 1))


def test_the_example_program(capsys: pytest.CaptureFixture[str]) -> None:
    run.main()
    assert capsys.readouterr().out.count("same as alone") == 5
