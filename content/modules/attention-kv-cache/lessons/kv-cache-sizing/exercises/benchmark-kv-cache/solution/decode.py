import time
from collections.abc import Callable, Sequence

import numpy as np
from kv import KVCache, forward_with_cache, generate_uncached
from model import Config, TinyDecoder


def token_passes(prompt_len: int, n_new: int, use_cache: bool) -> int:
    """Tokens sent through the model (per layer) to generate n_new tokens greedily."""
    if use_cache:
        return prompt_len + n_new - 1 if n_new > 0 else 0
    return n_new * prompt_len + n_new * (n_new - 1) // 2


def predicted_speedup(prompt_len: int, n_new: int) -> float:
    """Uncached over cached token passes: the speedup if time were proportional to tokens processed."""
    return token_passes(prompt_len, n_new, use_cache=False) / token_passes(prompt_len, n_new, use_cache=True)


def generate_cached(model: TinyDecoder, prompt: Sequence[int], n_new: int) -> list[int]:
    """Greedy decoding with a KV cache: one prefill, then one token per step. Same tokens as the baseline."""
    c = model.config
    cache = KVCache(c.n_layers, c.n_heads, c.max_len, c.head_dim)
    tokens = list(prompt)
    logits = forward_with_cache(model, tokens, cache)
    for step in range(n_new):
        tokens.append(int(np.argmax(logits[-1])))
        if step < n_new - 1:
            logits = forward_with_cache(model, tokens[-1:], cache)
    return tokens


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
