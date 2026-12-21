import os

# One BLAS thread, set before NumPy loads: multithreading speeds up the big uncached matmuls more than the
# one-row cached ones, which would make the measured ratio depend on the machine's core count.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import time

import pytest
from decode import generate_cached, predicted_speedup, token_passes
from kv import generate_uncached
from model import Config, TinyDecoder

THRESHOLD = 3.0


def test_token_passes():
    assert token_passes(100, 100, use_cache=False) == 14950
    assert token_passes(100, 100, use_cache=True) == 199
    assert token_passes(32, 1, use_cache=False) == token_passes(32, 1, use_cache=True) == 32
    assert token_passes(5, 3, use_cache=False) == 5 + 6 + 7


def test_predicted_speedup():
    assert predicted_speedup(32, 128) == pytest.approx(12224 / 159)
    assert predicted_speedup(10, 1) == pytest.approx(1.0)


def test_cached_tokens_equal_uncached_tokens():
    model = TinyDecoder()
    assert generate_cached(model, [5, 9], 20) == generate_uncached(model, [5, 9], 20)
    assert generate_cached(model, [7], 1) == generate_uncached(model, [7], 1)


def test_cached_decoding_never_calls_forward(monkeypatch):
    model = TinyDecoder()
    expected = generate_uncached(model, [5, 9], 8)

    def forbidden(tokens):
        raise AssertionError("generate_cached must not call model.forward")

    monkeypatch.setattr(model, "forward", forbidden)
    assert generate_cached(model, [5, 9], 8) == expected


def test_prefill_once_then_one_token_per_step(monkeypatch):
    model = TinyDecoder()
    calls = []
    original = model.qkv

    def counting(layer, x):
        calls.append((layer, x.shape[0]))
        return original(layer, x)

    monkeypatch.setattr(model, "qkv", counting)
    generate_cached(model, list(range(1, 33)), 10)
    layer_0 = [n for layer, n in calls if layer == 0]
    assert layer_0 == [32] + [1] * 9, (
        f"tokens per model pass: {layer_0}; expected one prefill of 32, then 9 single tokens"
    )


def timed(fn, *args):
    start = time.perf_counter()
    fn(*args)
    return time.perf_counter() - start


def test_cache_is_at_least_three_times_faster_in_the_same_run():
    model = TinyDecoder(Config(vocab=64, d_model=128, n_heads=4, n_layers=4, max_len=256))
    prompt, n_new = list(range(1, 33)), 128
    # Interleaved and best of five, so a burst of load on the machine hits both versions alike.
    slow, fast = float("inf"), float("inf")
    for _ in range(5):
        slow = min(slow, timed(generate_uncached, model, prompt, n_new))
        fast = min(fast, timed(generate_cached, model, prompt, n_new))
    speedup = slow / fast
    print(f"measured {speedup:.1f}x, predicted {predicted_speedup(32, 128):.1f}x")
    assert speedup >= THRESHOLD, f"with cache only {speedup:.1f}x faster than without; need at least {THRESHOLD}x"
