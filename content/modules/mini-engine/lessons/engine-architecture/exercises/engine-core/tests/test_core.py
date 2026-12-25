from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import replace

import pytest
from core import (
    Continued,
    EngineBusy,
    EngineCore,
    FinishReason,
    Limits,
    Output,
    OutputStream,
    Request,
    RequestTooLarge,
    RequestView,
    SamplingParams,
    Snapshot,
    Started,
    StepPlan,
    violations,
)
from fake_model import FakeModel, answer_alone

ROOMY = Limits(total_blocks=64, block_size=4, max_running=8, token_budget=64, max_waiting=100)


def core_with(**changes: int) -> EngineCore:
    return EngineCore(replace(ROOMY, **changes))


def prompt(length: int, first: int = 1) -> tuple[int, ...]:
    return tuple(range(first, first + length))


def broken(state: Snapshot) -> list[str]:
    """This file's own check of a state, written apart from `violations`."""
    limits, problems = state.limits, []
    owner: dict[int, str] = {}
    for name, blocks in [("free", state.free_blocks)] + [
        (f"request {view.request_id}", view.blocks) for view in (*state.waiting, *state.running)
    ]:
        for block in blocks:
            if block in owner:
                problems.append(f"block {block} belongs to {owner[block]} and to {name}")
            owner[block] = name
    if set(owner) != set(range(limits.total_blocks)):
        problems.append(f"lost blocks: {sorted(set(range(limits.total_blocks)) - set(owner))}")
    ids = [view.request_id for view in (*state.running, *state.waiting)]
    if ids != sorted(set(ids)):
        problems.append(f"running then waiting is not in order of arrival: {ids}")
    if len(state.running) > limits.max_running:
        problems.append("too many running requests")
    for view in state.waiting:
        if view.blocks or view.computed:
            problems.append(f"waiting request {view.request_id} still holds blocks or computed tokens")
    for place, view in enumerate(state.running):
        room = len(view.blocks) * limits.block_size
        if room < view.computed or room - limits.block_size >= view.num_tokens:
            problems.append(f"request {view.request_id}: {len(view.blocks)} blocks for {view.computed} computed tokens")
        left = view.num_tokens - view.computed
        if left < 1 or (left > 1 and place < len(state.running) - 1):
            problems.append(f"request {view.request_id}: {left} tokens left to compute at place {place}")
    return problems


def run_step(core: EngineCore, model: FakeModel) -> tuple[StepPlan, tuple[Output, ...]]:
    plan = core.schedule()
    assert plan is not None, "schedule returned None although there is work"
    outputs = core.commit(model.execute(plan))
    assert broken(core.snapshot()) == []
    return plan, outputs


def drain(core: EngineCore, model: FakeModel) -> dict[int, list[int]]:
    answers: dict[int, list[int]] = {}
    for _ in range(100_000):
        if not core.has_work:
            return answers
        for output in run_step(core, model)[1]:
            answers.setdefault(output.request_id, []).append(output.token)
    raise AssertionError("the engine never finishes")


# ---------------------------------------------------------------- submit
class TestSubmit:
    @pytest.mark.parametrize("values", [(-0.5, 0), (float("nan"), 0), (1e-310, 0), (1.0, -1)])
    def test_sampling_that_would_break_a_step_is_refused_at_the_door(self, values: tuple[float, int]) -> None:
        with pytest.raises(ValueError):
            SamplingParams(*values)
        assert SamplingParams(0.0, 0) == SamplingParams()

    def test_ids_count_up_from_zero(self) -> None:
        core = core_with()
        assert [core.submit(Request(prompt(3), 2)) for _ in range(3)] == [0, 1, 2]

    def test_worst_case_leaves_out_the_last_token(self) -> None:
        core = core_with(total_blocks=3)
        core.submit(Request(prompt(8), 5))  # 12 tokens in the cache, exactly 3 blocks
        with pytest.raises(RequestTooLarge):
            core.submit(Request(prompt(8), 6))

    def test_full_queue_is_busy(self) -> None:
        core = core_with(max_waiting=2)
        core.submit(Request(prompt(3), 2))
        core.submit(Request(prompt(3), 2))
        with pytest.raises(EngineBusy):
            core.submit(Request(prompt(3), 2))

    def test_too_large_is_reported_even_when_busy(self) -> None:
        core = core_with(max_waiting=1, total_blocks=3)
        core.submit(Request(prompt(3), 2))
        with pytest.raises(RequestTooLarge):
            core.submit(Request(prompt(30), 2))

    def test_refused_request_changes_nothing_and_takes_no_id(self) -> None:
        core = core_with(max_waiting=1, total_blocks=3)
        core.submit(Request(prompt(3), 2))
        before = core.snapshot()
        for request in (Request(prompt(3), 2), Request(prompt(30), 2)):
            with pytest.raises((EngineBusy, RequestTooLarge)):
                core.submit(request)
        assert core.snapshot() == before
        assert core.schedule() is not None
        assert core.submit(Request(prompt(3), 2)) == 1

    def test_running_requests_do_not_count_as_waiting(self) -> None:
        core, model = core_with(max_waiting=1), FakeModel(ROOMY)
        core.submit(Request(prompt(3), 4))
        run_step(core, model)
        assert core.submit(Request(prompt(3), 4)) == 1


# ---------------------------------------------------------------- schedule
class TestSchedule:
    def test_nothing_to_do(self) -> None:
        core = core_with()
        assert core.schedule() is None
        assert not core.has_work

    def test_first_plan_tells_everything(self) -> None:
        core = core_with()
        sampling = SamplingParams(0.7, 5)
        core.submit(Request((7, 8, 9, 10, 11), 3, sampling=sampling))
        plan = core.schedule()
        blocks = core.snapshot().running[0].blocks
        assert len(blocks) == 2
        assert plan == StepPlan((), (Started(0, (7, 8, 9, 10, 11), blocks, sampling, 5),))

    def test_later_plans_tell_only_what_is_new(self) -> None:
        core = core_with()
        core.submit(Request(prompt(3), 4))
        core.schedule()
        core.commit({0: 41})
        second = core.schedule()
        core.commit({0: 42})
        third = core.schedule()
        new_block = core.snapshot().running[0].blocks[1:]
        assert second == StepPlan((), (Continued(0, (41,), (), 1),))
        assert third == StepPlan((), (Continued(0, (42,), new_block, 1),))
        assert len(new_block) == 1

    def test_a_long_prompt_is_cut_by_the_budget(self) -> None:
        core = core_with(token_budget=8)
        core.submit(Request(prompt(18), 2))
        counts = []
        for sampled in ({}, {}, {0: 5}):
            plan = core.schedule()
            assert plan is not None
            counts.append(plan.work[0].count)
            core.commit(sampled)
        assert counts == [8, 8, 2]

    def test_a_chunk_continues_without_new_tokens(self) -> None:
        core = core_with(token_budget=8)
        core.submit(Request(prompt(10), 2))
        core.schedule()
        assert core.commit({}) == ()
        assert core.schedule() == StepPlan((), (Continued(0, (), (), 2),))

    def test_decode_first_then_the_rest_of_the_budget(self) -> None:
        core = core_with(token_budget=8)
        for length in (3, 20, 2):
            core.submit(Request(prompt(length), 9))
        model, seen = FakeModel(core.limits), []
        for _ in range(5):
            plan, _ = run_step(core, model)
            seen.append([(item.request_id, item.count) for item in plan.work])
        assert seen == [
            [(0, 3), (1, 5)],
            [(0, 1), (1, 7)],
            [(0, 1), (1, 7)],
            [(0, 1), (1, 1), (2, 2)],
            [(0, 1), (1, 1), (2, 1)],
        ]

    def test_admission_needs_blocks_for_the_whole_prompt(self) -> None:
        core = core_with(total_blocks=5, token_budget=8)
        core.submit(Request(prompt(8), 5))
        core.submit(Request(prompt(16), 2))
        core.schedule()
        core.commit({0: 1})
        plan = core.schedule()
        assert plan is not None
        assert [item.request_id for item in plan.work] == [0], "3 free blocks do not hold a prompt of 4 blocks"

    def test_nobody_overtakes_the_first_in_the_queue(self) -> None:
        core = core_with(total_blocks=5)
        for length in (8, 16, 2):
            core.submit(Request(prompt(length), 3))
        plan = core.schedule()
        assert plan is not None
        assert [item.request_id for item in plan.work] == [0]

    def test_running_requests_are_limited(self) -> None:
        core = core_with(max_running=2)
        for _ in range(3):
            core.submit(Request(prompt(2), 3))
        plan = core.schedule()
        assert plan is not None
        assert [item.request_id for item in plan.work] == [0, 1]

    def test_one_step_at_a_time(self) -> None:
        core = core_with()
        core.submit(Request(prompt(2), 3))
        core.schedule()
        core.submit(Request(prompt(2), 3))
        before = core.snapshot()
        with pytest.raises(RuntimeError):
            core.schedule()
        assert core.snapshot() == before

    def test_num_tokens_never_exceeds_the_budget(self) -> None:
        core, model = core_with(token_budget=9), FakeModel(ROOMY)
        for length in (5, 14, 3, 9):
            core.submit(Request(prompt(length), 6))
        totals = []
        while core.has_work:
            totals.append(run_step(core, model)[0].num_tokens)
        assert max(totals) == 9


# ---------------------------------------------------------------- preemption
class TestPreemption:
    def three_full_blocks(self) -> tuple[EngineCore, FakeModel]:
        """Three requests that fill one block each on a pool of three: the next step needs three more."""
        core = core_with(total_blocks=3)
        model = FakeModel(core.limits)
        for first in (1, 11, 21):
            core.submit(Request(prompt(4, first), 6))
        run_step(core, model)
        return core, model

    def test_the_latest_goes_first_and_may_be_the_one_that_asks(self) -> None:
        core, _ = self.three_full_blocks()
        plan = core.schedule()
        assert plan is not None
        assert [item.request_id for item in plan.work] == [0]
        assert sorted(plan.dropped) == [1, 2]
        state = core.snapshot()
        assert [view.request_id for view in state.waiting] == [1, 2]
        assert len(state.free_blocks) == 1

    def test_victims_give_their_blocks_to_those_who_stay(self) -> None:
        core, _ = self.three_full_blocks()
        core.schedule()
        running = core.snapshot().running
        assert [len(view.blocks) for view in running] == [2]
        assert running[0].blocks[0] not in core.snapshot().free_blocks

    def test_a_preempted_request_starts_again_with_its_answer(self) -> None:
        core, model = self.three_full_blocks()
        first_answer = answer_alone(prompt(4, 11), 1)
        restarted = []
        while core.has_work:
            plan, _ = run_step(core, model)
            restarted += [item for item in plan.work if isinstance(item, Started) and item.request_id == 1]
        assert restarted[0].tokens == (*prompt(4, 11), *first_answer)
        assert restarted[0].count == 5

    def test_blocks_that_fit_exactly_preempt_nobody(self) -> None:
        core = core_with(total_blocks=2)
        model = FakeModel(core.limits)
        core.submit(Request(prompt(4), 5))  # 8 tokens in the cache, exactly 2 blocks
        plans = [run_step(core, model)[0] for _ in range(5)]
        assert [(plan.dropped, plan.num_tokens) for plan in plans] == [((), 4)] + [((), 1)] * 4

    def test_the_oldest_request_moves_in_every_step(self) -> None:
        core = core_with(total_blocks=7, token_budget=8)
        model = FakeModel(core.limits)
        for first in range(6):
            core.submit(Request(prompt(5 + first, first), 12))
        while core.has_work:
            before = core.snapshot()
            plan, _ = run_step(core, model)
            alive = [view.request_id for view in (*before.running, *before.waiting)]
            assert not alive or plan.work[0].request_id == alive[0]


# ---------------------------------------------------------------- abort
class TestAbort:
    def test_waiting_request_leaves_without_a_message(self) -> None:
        core = core_with()
        core.submit(Request(prompt(3), 2))
        assert core.abort(0) is True
        assert not core.has_work
        assert core.schedule() is None

    def test_running_request_frees_its_blocks_and_the_runner_is_told_once(self) -> None:
        core, model = core_with(), FakeModel(ROOMY)
        core.submit(Request(prompt(9), 5))
        run_step(core, model)
        assert core.abort(0) is True
        assert len(core.snapshot().free_blocks) == ROOMY.total_blocks
        assert core.has_work, "the runner must still be told"
        assert core.schedule() == StepPlan((0,), ())
        assert core.commit({}) == ()
        assert not core.has_work

    def test_abort_of_a_request_that_is_not_alive(self) -> None:
        core, model = core_with(), FakeModel(ROOMY)
        core.submit(Request(prompt(3), 1))
        run_step(core, model)
        core.submit(Request(prompt(3), 3))
        before = core.snapshot()
        assert core.abort(0) is False, "it has finished"
        assert core.abort(99) is False
        assert core.snapshot() == before

    def test_second_abort_is_false(self) -> None:
        core = core_with()
        core.submit(Request(prompt(3), 3))
        assert [core.abort(0), core.abort(0)] == [True, False]

    def test_result_of_an_aborted_request_is_ignored(self) -> None:
        core, model = core_with(), FakeModel(ROOMY)
        core.submit(Request(prompt(3), 5))
        core.submit(Request(prompt(3, 20), 5))
        plan = core.schedule()
        assert plan is not None
        sampled = model.execute(plan)
        core.abort(0)
        outputs = core.commit(sampled)
        assert outputs == (Output(1, answer_alone(prompt(3, 20), 1)[0], None),)
        assert broken(core.snapshot()) == []

    def test_everybody_aborted_while_the_step_runs(self) -> None:
        core, model = core_with(), FakeModel(ROOMY)
        core.submit(Request(prompt(3), 5))
        plan = core.schedule()
        assert plan is not None
        sampled = model.execute(plan)
        core.abort(0)
        assert core.commit(sampled) == ()
        assert core.schedule() == StepPlan((0,), ())

    def test_preempted_request_is_not_dropped_twice(self) -> None:
        core = core_with(total_blocks=3)
        model = FakeModel(core.limits)
        for first in (1, 11):
            core.submit(Request(prompt(4, first), 9))
        while not core.snapshot().waiting:
            run_step(core, model)
        core.abort(1)
        drain(core, model)
        assert model.known == {}


# ---------------------------------------------------------------- commit
class TestCommit:
    def test_needs_a_step_in_flight(self) -> None:
        with pytest.raises(RuntimeError):
            core_with().commit({})

    def test_length_and_stop(self) -> None:
        core = core_with()
        core.submit(Request(prompt(3), 1))
        core.submit(Request(prompt(3), 4, eos_id=9))
        core.submit(Request(prompt(3), 1, eos_id=9))
        core.schedule()
        assert core.commit({0: 9, 1: 9, 2: 9}) == (
            Output(0, 9, FinishReason.LENGTH),
            Output(1, 9, FinishReason.STOP),
            Output(2, 9, FinishReason.STOP),
        )
        assert len(core.snapshot().free_blocks) == ROOMY.total_blocks

    def test_only_the_last_chunk_gives_a_token(self) -> None:
        core = core_with(token_budget=8)
        core.submit(Request(prompt(12), 2))
        core.schedule()
        with pytest.raises(ValueError):
            core.commit({0: 5})
        assert core.commit({}) == ()
        core.schedule()
        assert core.commit({0: 5}) == (Output(0, 5, None),)

    def test_a_rejected_result_changes_nothing(self) -> None:
        core = core_with()
        core.submit(Request(prompt(3), 2))
        core.submit(Request(prompt(3), 2))
        core.schedule()
        before = core.snapshot()
        with pytest.raises(ValueError):
            core.commit({0: 5})
        assert core.snapshot() == before
        assert len(core.commit({0: 5, 1: 6})) == 2, "the step must still be in flight"

    def test_token_for_a_request_outside_the_plan(self) -> None:
        core = core_with()
        core.submit(Request(prompt(3), 2))
        core.schedule()
        late = core.submit(Request(prompt(3), 2))
        with pytest.raises(ValueError):
            core.commit({0: 5, late: 6})

    def test_requests_may_arrive_while_a_step_runs(self) -> None:
        core, model = core_with(), FakeModel(ROOMY)
        core.submit(Request(prompt(3), 3))
        plan = core.schedule()
        assert plan is not None
        core.submit(Request(prompt(5), 3))
        assert len(core.commit(model.execute(plan))) == 1
        assert drain(core, model)[1] == answer_alone(prompt(5), 3)


# ---------------------------------------------------------------- the whole engine
LOADS: list[tuple[str, Limits]] = [
    ("roomy", Limits(200, 4, 16, 64, 100)),
    ("tight memory", Limits(12, 4, 8, 40, 100)),
    ("tiny budget", Limits(40, 4, 5, 5, 100)),
    ("tight everything", Limits(11, 3, 4, 6, 100)),
    ("one at a time", Limits(12, 4, 1, 3, 100)),
    ("blocks of one token", Limits(34, 1, 6, 12, 100)),
]


@pytest.mark.parametrize(("name", "limits"), LOADS, ids=[name for name, _ in LOADS])
def test_every_answer_is_the_answer_given_alone(name: str, limits: Limits) -> None:
    rng = random.Random(name)
    core, model = EngineCore(limits), FakeModel(limits)
    requests: dict[int, Request] = {}
    answers: dict[int, list[int]] = {}
    finished: dict[int, FinishReason] = {}
    aborted: set[int] = set()
    to_send = 60

    def outside_world() -> None:
        """What may happen at any moment: a new request, or somebody who gives up."""
        nonlocal to_send
        while to_send and rng.random() < 0.4:
            to_send -= 1
            tokens = tuple(rng.randrange(50) for _ in range(rng.randint(1, 16)))
            request = Request(tokens, rng.randint(1, 17), eos_id=rng.choice([None, 3]))
            requests[core.submit(request)] = request
        if requests and rng.random() < 0.08:
            victim = rng.randrange(len(requests))
            if core.abort(victim):
                aborted.add(victim)

    while to_send or core.has_work:
        outside_world()
        plan = core.schedule()
        if plan is None:
            continue
        assert plan.num_tokens <= limits.token_budget
        assert all(item.count >= 1 for item in plan.work)
        sampled = model.execute(plan)
        outside_world()
        for output in core.commit(sampled):
            assert output.request_id not in aborted | set(finished)
            answers.setdefault(output.request_id, []).append(output.token)
            if output.finish is not None:
                finished[output.request_id] = output.finish
        assert broken(core.snapshot()) == []
        assert violations(core.snapshot()) == ()
        alive = [view.request_id for view in (*core.snapshot().running, *core.snapshot().waiting)]
        assert set(alive) == set(requests) - aborted - set(finished)
    for request_id, request in requests.items():
        alone = answer_alone(request.prompt, request.max_tokens, request.eos_id)
        given = answers.get(request_id, [])
        if request_id in aborted:
            assert given == alone[: len(given)]
        else:
            assert given == alone
            assert finished[request_id] is (FinishReason.STOP if alone[-1] == request.eos_id else FinishReason.LENGTH)
    assert model.known == {}, "the runner was not told to forget everybody"


# ---------------------------------------------------------------- violations
def view(request_id: int, num_tokens: int, computed: int, *blocks: int) -> RequestView:
    return RequestView(request_id, num_tokens, computed, blocks)


SOUND = Snapshot(
    Limits(8, 4, 3, 16, 10),
    free_blocks=(7, 5),
    waiting=(view(6, 9, 0), view(8, 2, 0)),
    running=(view(1, 9, 8, 0, 4), view(2, 4, 3, 6), view(5, 11, 4, 1, 2, 3)),
)


def with_running(place: int, changed: RequestView) -> Callable[[Snapshot], Snapshot]:
    def change(state: Snapshot) -> Snapshot:
        return replace(state, running=(*state.running[:place], changed, *state.running[place + 1 :]))

    return change


CORRUPTIONS: list[tuple[str, Callable[[Snapshot], Snapshot], tuple[str, ...]]] = [
    ("block lost", lambda s: replace(s, free_blocks=(7,)), ("blocks",)),
    ("block free and used", lambda s: replace(s, free_blocks=(7, 5, 0)), ("blocks",)),
    ("block in two tables", with_running(1, view(2, 4, 3, 4)), ("blocks",)),
    ("one block swapped for a copy", lambda s: replace(s, free_blocks=(7, 7)), ("blocks",)),
    ("unknown block", lambda s: replace(s, free_blocks=(7, 5, 8)), ("blocks",)),
    ("queue out of order", lambda s: replace(s, waiting=s.waiting[::-1]), ("order",)),
    ("queue before running", lambda s: replace(s, waiting=(view(4, 9, 0),)), ("order",)),
    ("running out of order", lambda s: replace(s, running=(*s.running[1::-1], s.running[2])), ("order",)),
    ("request twice", lambda s: replace(s, waiting=(view(5, 9, 0),)), ("order",)),
    ("waiting has computed", lambda s: replace(s, waiting=(view(6, 9, 3),)), ("waiting",)),
    ("waiting has a block", lambda s: replace(s, free_blocks=(7,), waiting=(view(6, 9, 0, 5),)), ("waiting",)),
    ("too many", lambda s: replace(s, limits=replace(s.limits, max_running=2)), ("capacity",)),
    ("table too short", with_running(0, view(1, 10, 9, 0, 4)), ("covered",)),
    ("table too long", with_running(1, view(2, 3, 2, 6, 5)), ("blocks", "covered")),
    ("nothing left", with_running(0, view(1, 8, 8, 0, 4)), ("pending",)),
    ("negative", with_running(2, view(5, 11, -1, 1, 2, 3)), ("pending",)),
    ("unfinished prefill first", with_running(0, view(1, 8, 6, 0, 4)), ("prefill",)),
]


class TestViolations:
    def test_sound_states(self) -> None:
        assert violations(SOUND) == ()
        assert violations(Snapshot(Limits(3, 4, 1, 1, 1), (2, 0, 1), (), ())) == ()

    @pytest.mark.parametrize(
        ("change", "names"), [case[1:] for case in CORRUPTIONS], ids=[case[0] for case in CORRUPTIONS]
    )
    def test_corrupted(self, change: Callable[[Snapshot], Snapshot], names: tuple[str, ...]) -> None:
        assert violations(change(SOUND)) == names


# ---------------------------------------------------------------- the stream
class TestOutputStream:
    def test_every_token_once_in_order(self) -> None:
        stream = OutputStream()
        assert stream.take() is None
        stream.put(4)
        stream.put(4)
        stream.put(6)
        chunk = stream.take()
        assert chunk is not None
        assert (chunk.tokens, chunk.finish) == ((4, 4, 6), None)
        assert stream.take() is None

    def test_token_zero_is_a_token(self) -> None:
        stream = OutputStream()
        stream.put(0)
        chunk = stream.take()
        assert chunk is not None and chunk.tokens == (0,)

    def test_the_end_comes_once_with_the_last_tokens(self) -> None:
        stream = OutputStream()
        stream.put(1)
        stream.put(2, FinishReason.LENGTH)
        chunk = stream.take()
        assert chunk is not None
        assert (chunk.tokens, chunk.finish) == ((1, 2), FinishReason.LENGTH)
        assert stream.take() is None

    def test_an_end_without_a_token(self) -> None:
        stream = OutputStream()
        stream.put(None, FinishReason.ABORT)
        chunk = stream.take()
        assert chunk is not None
        assert (chunk.tokens, chunk.finish) == ((), FinishReason.ABORT)

    @pytest.mark.parametrize("taken", [False, True])
    def test_nothing_after_the_end(self, taken: bool) -> None:
        stream = OutputStream()
        stream.put(1, FinishReason.STOP)
        if taken:
            stream.take()
        with pytest.raises(RuntimeError):
            stream.put(2)

    def test_empty_put(self) -> None:
        with pytest.raises(ValueError):
            OutputStream().put(None)

    def test_a_chunk_does_not_change_later(self) -> None:
        stream = OutputStream()
        stream.put(1)
        first = stream.take()
        stream.put(2)
        assert first is not None and first.tokens == (1,)
