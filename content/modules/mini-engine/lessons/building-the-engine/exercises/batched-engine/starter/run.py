"""Read-only: five requests together on a pool that is too small for all of them, against reference.py.

The reference runs each request alone and shares no line with engine.py. Greedy only: sampling is left to the tests."""

from __future__ import annotations

import torch
from core import Limits, Request
from engine import Engine
from model import ModelConfig, TinyGPT
from reference import greedy_alone


def main() -> None:
    torch.set_num_threads(1)
    model = TinyGPT(ModelConfig()).double()
    requests = [Request(tuple(range(1 + 7 * i, 1 + 7 * i + n)), 10) for i, n in enumerate((5, 11, 3, 8, 6))]
    engine = Engine(model, Limits(total_blocks=9, block_size=4, max_running=4, token_budget=8, max_waiting=8))
    ids = [engine.submit(request) for request in requests]
    step = 0
    while engine.step():
        state = engine.core.snapshot()
        running = [view.request_id for view in state.running]
        waiting = [view.request_id for view in state.waiting]
        print(
            f"after step {step:2d}: running {running!s:12} waiting {waiting!s:15} {len(state.free_blocks)} blocks free"
        )
        step += 1
    for request_id, request in zip(ids, requests, strict=True):
        expected = greedy_alone(model, request.prompt, request.max_tokens)
        chunk = engine.take(request_id)
        answer = list(chunk.tokens) if chunk is not None else []
        print(f"request {request_id}: {answer}  {'same as alone' if answer == expected else f'ALONE {expected}'}")


if __name__ == "__main__":
    main()
