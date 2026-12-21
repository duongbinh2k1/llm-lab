import time
from collections.abc import Callable, Sequence

import numpy as np  # noqa: F401 (you will need it)
from kv import KVCache, forward_with_cache, generate_uncached  # noqa: F401 (you will need all three)
from model import Config, TinyDecoder


def token_passes(prompt_len: int, n_new: int, use_cache: bool) -> int:
    """Tokens sent through the model (per layer) to generate n_new tokens greedily."""
    raise NotImplementedError  # TODO


def predicted_speedup(prompt_len: int, n_new: int) -> float:
    """Uncached over cached token passes: the speedup if time were proportional to tokens processed."""
    raise NotImplementedError  # TODO


def generate_cached(model: TinyDecoder, prompt: Sequence[int], n_new: int) -> list[int]:
    """Greedy decoding with a KV cache: one prefill, then one token per step. Same tokens as the baseline."""
    raise NotImplementedError  # TODO


def best_time(fn: Callable[..., object], *args: object) -> float:
    """The fastest of three runs, in seconds: the least disturbed by whatever else the machine was doing."""
    runs = []
    for _ in range(3):
        start = time.perf_counter()
        fn(*args)
        runs.append(time.perf_counter() - start)
    return min(runs)


if __name__ == "__main__":
    model = TinyDecoder(Config(vocab=64, d_model=128, n_heads=4, n_layers=4, max_len=256))
    prompt, n_new = list(range(1, 33)), 128
    slow = best_time(generate_uncached, model, prompt, n_new)
    fast = best_time(generate_cached, model, prompt, n_new)
    print(f"without cache: {slow * 1000:7.1f} ms")
    print(f"with cache   : {fast * 1000:7.1f} ms")
    print(f"measured speedup : {slow / fast:5.1f}x")
    print(f"predicted speedup: {predicted_speedup(len(prompt), n_new):5.1f}x  (time proportional to tokens)")
