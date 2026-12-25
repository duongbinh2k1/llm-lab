"""Read-only: three requests on five blocks of four tokens, one of them aborted while a step runs."""

from __future__ import annotations

from core import EngineCore, Limits, Request, violations
from fake_model import FakeModel, answer_alone


def main() -> None:
    core = EngineCore(Limits(total_blocks=5, block_size=4, max_running=3, token_budget=6, max_waiting=8))
    model = FakeModel(core.limits)
    prompts = [tuple(range(1, length + 1)) for length in (4, 7, 3)]
    ids = [core.submit(Request(prompt, max_tokens=6)) for prompt in prompts]
    answers: dict[int, list[int]] = {request_id: [] for request_id in ids}
    step = 0
    while (plan := core.schedule()) is not None:
        sampled = model.execute(plan)
        note = f"  abort {ids[1]}: {core.abort(ids[1])}" if step == 4 else ""
        outputs = core.commit(sampled)
        for output in outputs:
            answers[output.request_id].append(output.token)
        work = " ".join(f"{type(item).__name__}({item.request_id}, {item.count})" for item in plan.work)
        broken = violations(core.snapshot())
        print(f"step {step:2d}  drop {list(plan.dropped)!s:4} {work}{note}{f'  BROKEN {broken}' if broken else ''}")
        step += 1
    for request_id, prompt in zip(ids, prompts, strict=True):
        print(f"request {request_id}: {answers[request_id]}, alone {answer_alone(prompt, 6)}")


if __name__ == "__main__":
    main()
