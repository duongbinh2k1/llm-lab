import numpy as np
import pytest
from kv_decode import KVCache, forward_with_cache, generate
from model import Config, TinyDecoder

PROMPT = [5, 9, 61, 59, 10]


def new_cache(model):
    c = model.config
    return KVCache(c.n_layers, c.n_heads, c.max_len, c.head_dim)


@pytest.fixture
def model():
    return TinyDecoder()


def test_cache_is_preallocated_and_starts_empty(model):
    cache = new_cache(model)
    assert len(cache) == 0
    assert cache.keys.shape == (2, 4, 64, 8) and cache.values.shape == (2, 4, 64, 8)


def test_write_returns_everything_cached_so_far_and_advance_counts_tokens_once():
    cache = KVCache(n_layers=2, n_heads=1, max_len=5, head_dim=1)
    k = np.array([[[1.0], [2.0]]])
    keys, values = cache.write(0, k, -k)
    np.testing.assert_array_equal(keys, [[[1.0], [2.0]]])
    np.testing.assert_array_equal(values, [[[-1.0], [-2.0]]])
    assert np.shares_memory(keys, cache.keys) and np.shares_memory(values, cache.values), (
        "write must store into the preallocated arrays and return views of them, not copies"
    )
    np.testing.assert_array_equal(cache.keys[0, :, :2], k)
    cache.write(1, k * 10, k * 10)
    assert len(cache) == 0, "write must not move `length`; advance does, once for all layers"
    cache.advance(2)
    assert len(cache) == 2
    keys, _ = cache.write(0, np.array([[[3.0]]]), np.array([[[3.0]]]))
    np.testing.assert_array_equal(keys, [[[1.0], [2.0], [3.0]]])
    keys1, _ = cache.write(1, np.array([[[30.0]]]), np.array([[[30.0]]]))
    np.testing.assert_array_equal(keys1, [[[10.0], [20.0], [30.0]]], err_msg="each layer has its own keys")


def test_writing_past_max_len_raises():
    cache = KVCache(n_layers=1, n_heads=1, max_len=3, head_dim=1)
    cache.write(0, np.zeros((1, 3, 1)), np.zeros((1, 3, 1)))
    cache.advance(3)
    with pytest.raises(ValueError):
        cache.write(0, np.zeros((1, 1, 1)), np.zeros((1, 1, 1)))


def test_prefill_matches_the_full_forward(model):
    np.testing.assert_allclose(forward_with_cache(model, PROMPT, new_cache(model)), model.forward(PROMPT), atol=1e-10)


def test_one_token_at_a_time_matches_the_full_forward(model):
    reference = model.forward(PROMPT)
    cache = new_cache(model)
    for i, token in enumerate(PROMPT):
        logits = forward_with_cache(model, [token], cache)
        assert logits.shape == (1, model.config.vocab)
        np.testing.assert_allclose(logits[0], reference[i], atol=1e-10, err_msg=f"decode step at position {i}")
        assert len(cache) == i + 1


def test_chunks_see_every_earlier_token_and_nothing_later(model):
    tokens = [5, 9, 61, 59, 10, 3, 62, 0]
    reference = model.forward(tokens)
    cache = new_cache(model)
    got = [forward_with_cache(model, tokens[:3], cache), forward_with_cache(model, tokens[3:7], cache)]
    got.append(forward_with_cache(model, tokens[7:], cache))
    np.testing.assert_allclose(
        np.concatenate(got), reference, atol=1e-10, err_msg="use a causal mask offset by len(cache)"
    )


def test_cached_generation_equals_uncached_generation(model):
    expected = generate(model, [5, 9], 20, use_cache=False)
    assert generate(model, [5, 9], 20) == expected
    assert generate(model, [7], 1) == generate(model, [7], 1, use_cache=False)


def test_decoding_never_reruns_the_whole_sequence(model, monkeypatch):
    def forbidden(tokens):
        raise AssertionError("generate(use_cache=True) must not call model.forward")

    expected = generate(model, [5, 9], 10, use_cache=False)
    monkeypatch.setattr(model, "forward", forbidden)
    assert generate(model, [5, 9], 10) == expected


def test_the_cache_holds_the_keys_and_values_of_every_layer(model):
    cache = new_cache(model)
    forward_with_cache(model, PROMPT, cache)
    x = model.embed(PROMPT, 0)
    n = len(PROMPT)
    for layer in range(model.config.n_layers):
        q, k, v = model.qkv(layer, x)
        np.testing.assert_allclose(cache.keys[layer, :, :n], k, atol=1e-12, err_msg=f"keys of layer {layer}")
        np.testing.assert_allclose(cache.values[layer, :, :n], v, atol=1e-12, err_msg=f"values of layer {layer}")
        x = model.finish(layer, x, model.attend(q, k, v, np.tril(np.ones((n, n), dtype=bool))))


def test_each_token_is_projected_exactly_once_per_layer(model, monkeypatch):
    projected = []
    original = model.qkv

    def counting(layer, x):
        projected.append((layer, x.shape[0]))
        return original(layer, x)

    monkeypatch.setattr(model, "qkv", counting)
    generate(model, PROMPT, 10)
    per_layer = [sum(n for layer, n in projected if layer == i) for i in range(model.config.n_layers)]
    # Prefill projects the 5 prompt tokens; then 9 decode steps feed one token each (the 10th output is not fed).
    assert per_layer == [14, 14], f"tokens projected per layer: {per_layer}, expected 5 + 9 = 14"
    calls = [sum(1 for layer, _ in projected if layer == i) for i in range(model.config.n_layers)]
    assert calls == [10, 10], (
        f"model passes per layer: {calls}, expected 1 prefill of the whole prompt + 9 decode steps"
    )


def test_the_cache_arrays_are_reused_not_reallocated(model):
    cache = new_cache(model)
    keys, values = cache.keys, cache.values
    forward_with_cache(model, PROMPT, cache)
    for token in [3, 62, 0]:
        forward_with_cache(model, [token], cache)
    assert cache.keys is keys and cache.values is values, (
        "write into the preallocated arrays instead of growing new ones"
    )
    assert len(cache) == 8


def test_a_different_model_size(monkeypatch):
    model = TinyDecoder(Config(vocab=40, d_model=48, n_heads=6, n_layers=3, max_len=32), seed=3)
    tokens = [1, 2, 3, 4, 5, 6]
    cache = new_cache(model)
    forward_with_cache(model, tokens[:2], cache)
    logits = forward_with_cache(model, tokens[2:], cache)
    np.testing.assert_allclose(logits, model.forward(tokens)[2:], atol=1e-10)
