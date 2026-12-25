import numpy as np
import pytest
from kvquant import (
    CHANNEL_AXIS,
    TOKEN_AXIS,
    CacheShape,
    QuantizedKVCache,
    attention,
    closed_tokens,
    dequantize,
    max_sequences,
    output_errors,
    quantize_groups,
    sequence_bytes,
)

LLAMA = CacheShape(layers=32, kv_heads=8, head_dim=128)


def normal(*shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape)


def round_trip(x, bits, group, axis):
    return dequantize(quantize_groups(x, bits, group, axis))


# ---------------------------------------------------------------- quantize_groups, dequantize
def test_one_group_by_hand():
    x = np.array([1.0, 1.9, 4.0, 2.2]).reshape(1, 4, 1)
    q = quantize_groups(x, 2, 4, TOKEN_AXIS)
    np.testing.assert_array_equal(q.codes.ravel(), [0, 1, 3, 1])
    np.testing.assert_allclose([q.scale.item(), q.offset.item()], [1.0, 1.0])
    np.testing.assert_allclose(dequantize(q).ravel(), [1.0, 2.0, 4.0, 2.0])


def test_shapes_and_code_type():
    x = normal(2, 12, 8)
    tokens, channels = quantize_groups(x, 4, 4, TOKEN_AXIS), quantize_groups(x, 4, 4, CHANNEL_AXIS)
    assert tokens.codes.shape == channels.codes.shape == (2, 12, 8)
    assert tokens.codes.dtype == np.uint8 and tokens.codes.max() <= 15
    assert tokens.scale.shape == tokens.offset.shape == (2, 3, 8)
    assert channels.scale.shape == channels.offset.shape == (2, 12, 2)


@pytest.mark.parametrize("axis", [TOKEN_AXIS, CHANNEL_AXIS])
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_matches_a_loop_over_groups(bits, axis):
    x, expected = normal(2, 8, 8, seed=bits), np.empty((2, 8, 8))
    for head in range(2):
        for line in range(8):
            for start in (0, 4):
                block = slice(start, start + 4)
                index = (head, block, line) if axis == TOKEN_AXIS else (head, line, block)
                group = x[index]
                step = (group.max() - group.min()) / (2**bits - 1)
                expected[index] = np.rint((group - group.min()) / step) * step + group.min()
    np.testing.assert_allclose(round_trip(x, bits, 4, axis), expected)


def test_error_is_at_most_half_a_step_and_the_extremes_are_exact():
    x = normal(2, 16, 4) + 5
    q = quantize_groups(x, 2, 16, TOKEN_AXIS)
    back = dequantize(q)
    assert (np.abs(back - x) <= q.scale * (0.5 + 1e-9)).all()
    np.testing.assert_allclose(back.min(axis=1), x.min(axis=1))
    np.testing.assert_allclose(back.max(axis=1), x.max(axis=1))


def test_a_constant_shift_does_not_change_the_error():
    x = normal(1, 32, 4)
    error = np.abs(round_trip(x, 2, 32, TOKEN_AXIS) - x).max()
    shifted = np.abs(round_trip(x + 100, 2, 32, TOKEN_AXIS) - (x + 100)).max()
    assert shifted == pytest.approx(error), "the range must follow the data, not be stretched to 0"


def test_constant_groups_are_exact():
    x = np.full((1, 4, 4), -2.5)
    for axis in (TOKEN_AXIS, CHANNEL_AXIS):
        q = quantize_groups(x, 2, 4, axis)
        np.testing.assert_array_equal(q.scale, 1.0)
        np.testing.assert_array_equal(dequantize(q), x)


def test_requantizing_the_same_groups_changes_nothing():
    once = round_trip(normal(2, 8, 8), 2, 4, TOKEN_AXIS)
    np.testing.assert_allclose(round_trip(once, 2, 4, TOKEN_AXIS), once, atol=1e-12)


def test_a_loud_channel_hurts_only_the_grouping_along_channels():
    x = normal(1, 16, 8)
    loud = x.copy()
    loud[:, :, 3] *= 100
    others = np.arange(8) != 3
    along_tokens = np.abs(round_trip(loud, 4, 16, TOKEN_AXIS) - loud)[:, :, others].mean()
    along_channels = np.abs(round_trip(loud, 4, 8, CHANNEL_AXIS) - loud)[:, :, others].mean()
    assert along_channels > 8 * along_tokens


def test_a_loud_token_hurts_only_the_grouping_along_tokens():
    x = normal(1, 16, 8)
    loud = x.copy()
    loud[:, 5] *= 100
    others = np.arange(16) != 5
    along_tokens = np.abs(round_trip(loud, 4, 16, TOKEN_AXIS) - loud)[:, others].mean()
    along_channels = np.abs(round_trip(loud, 4, 8, CHANNEL_AXIS) - loud)[:, others].mean()
    assert along_tokens > 8 * along_channels


@pytest.mark.parametrize(
    "x, bits, group, axis",
    [
        (np.ones((4, 4)), 4, 4, 1),
        (np.full((1, 4, 4), np.nan), 4, 4, 1),
        (np.ones((1, 4, 4)), 3, 4, 1),
        (np.ones((1, 4, 4)), 4, 3, 1),
        (np.ones((1, 4, 4)), 4, 0, 1),
        (np.ones((4, 4, 4)), 4, 4, 0),
    ],
)
def test_bad_group_arguments_raise(x, bits, group, axis):
    with pytest.raises(ValueError):
        quantize_groups(x, bits, group, axis)


# ---------------------------------------------------------------- attention, output_errors
def test_attention_by_hand():
    keys = np.array([[[2 * np.log(3), 0, 0, 0], [0, 0, 0, 0.0]]])
    values = np.array([[[4.0, 0, 0, 0], [0, 8.0, 0, 0]]])
    output, weights = attention(np.array([[1.0, 0, 0, 0]]), keys, values)
    np.testing.assert_allclose(weights, [[0.75, 0.25]])
    np.testing.assert_allclose(output, [[3.0, 2.0, 0, 0]])


def test_attention_survives_huge_scores():
    keys = np.array([[[1e5], [0.0], [-1e5]]])
    output, weights = attention(np.array([[1.0]]), keys, np.array([[[7.0], [1.0], [1.0]]]))
    np.testing.assert_allclose(weights, [[1.0, 0.0, 0.0]])
    np.testing.assert_allclose(output, [[7.0]])


def test_a_loud_head_does_not_underflow_a_quiet_one():
    keys = np.array([[[1e5], [0.0]], [[0.0], [0.0]]])
    _, weights = attention(np.ones((2, 1)), keys, np.ones((2, 2, 1)))
    np.testing.assert_allclose(weights, [[1.0, 0.0], [0.5, 0.5]])


def test_heads_are_independent():
    query, keys, values = normal(3, 4), normal(3, 6, 4, seed=1), normal(3, 6, 4, seed=2)
    output, _ = attention(query, keys, values)
    for head in range(3):
        one = slice(head, head + 1)
        np.testing.assert_allclose(attention(query[one], keys[one], values[one])[0], output[one])


def test_output_errors_separate_keys_from_values():
    query, keys, values = normal(2, 4), normal(2, 6, 4, seed=1), normal(2, 6, 4, seed=2)
    assert output_errors(query, keys, values, keys, values) == (0.0, 0.0)
    key_error, value_error = output_errors(query, keys, values, keys + 1e-3 * normal(2, 6, 4, seed=3), values * 1.1)
    assert value_error == pytest.approx(0.1), "values scaled by 1.1 move the output by exactly 10 %"
    assert 0 < key_error < 0.01
    louder, _ = output_errors(query, keys, 100 * values, keys + 1e-3 * normal(2, 6, 4, seed=3), values)
    assert louder == pytest.approx(key_error), "the error is relative to the size of the output"


def test_a_shift_of_every_score_is_harmless():
    query, keys, values = np.ones((1, 4)), normal(1, 6, 4), normal(1, 6, 4, seed=1)
    key_error, _ = output_errors(query, keys, values, keys + 3.0, values)
    assert key_error < 1e-12, "softmax does not see a constant added to every key"


# ---------------------------------------------------------------- closed_tokens, sequence_bytes, max_sequences
@pytest.mark.parametrize(
    "tokens, group, window, expected",
    [
        (0, 32, 0, 0),
        (100, 32, 128, 0),
        (31, 32, 0, 0),
        (32, 32, 0, 32),
        (159, 32, 128, 0),
        (160, 32, 128, 32),
        (8192, 32, 100, 8064),
    ],
)
def test_closed_tokens(tokens, group, window, expected):
    assert closed_tokens(tokens, group, window) == expected


def test_sequence_bytes_by_hand():
    shape = CacheShape(layers=1, kv_heads=1, head_dim=8)
    # 10 tokens, 16 numbers each; 8 closed: 128 codes of 2 bits = 32 bytes, 32 groups of 4 numbers x 4 bytes = 128
    assert sequence_bytes(shape, 10, bits=2, group=4, exact_window=2) == 2 * 16 * 2 + 32 + 128
    assert sequence_bytes(shape, 10, bits=2, group=4, exact_window=2, float_bytes=4) == 2 * 16 * 4 + 32 + 128


def test_exact_cache_of_llama_3_8b_is_one_gib_at_8k():
    assert sequence_bytes(LLAMA, 8192, bits=2, group=32, exact_window=8192) == 2**30


def test_two_bits_cost_three_and_the_window_is_not_free():
    assert sequence_bytes(LLAMA, 8192, bits=2, group=32, exact_window=0) == 2**30 * 3 // 16
    assert sequence_bytes(LLAMA, 8192, bits=2, group=32, exact_window=128) == 205 * 2**20


def test_a_partial_byte_counts_as_one():
    # 1 closed token of 2 numbers in 2 bits, with 2 steps and 2 offsets of 16 bits: 68 bits
    assert sequence_bytes(CacheShape(1, 1, 1), 1, bits=2, group=1, exact_window=0) == 9


def test_max_sequences():
    assert max_sequences(205 * 2**20 * 7, LLAMA, 8192, 2, 32, 128) == 7
    assert max_sequences(205 * 2**20 * 7 - 1, LLAMA, 8192, 2, 32, 128) == 6


# ---------------------------------------------------------------- QuantizedKVCache
def filled(tokens, splits=(), bits=2, group=4, window=3, seed=0):
    keys, values = normal(2, tokens, 8, seed=seed), normal(2, tokens, 8, seed=seed + 1)
    cache = QuantizedKVCache(2, 8, bits, group, window)
    for start, end in zip((0, *splits), (*splits, tokens), strict=True):
        cache.append(keys[:, start:end], values[:, start:end])
    return cache, keys, values


def test_empty_cache():
    keys, values = QuantizedKVCache(2, 8, 2, 4, 3).materialize()
    assert keys.shape == values.shape == (2, 0, 8)


def test_nothing_is_quantized_before_the_window_overflows():
    cache, keys, values = filled(6)
    assert len(cache.closed) == 0 and cache.num_tokens == 6
    np.testing.assert_array_equal(cache.materialize()[0], keys)
    np.testing.assert_array_equal(cache.materialize()[1], values)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_old_tokens_are_quantized_and_recent_ones_exact(bits):
    cache, keys, values = filled(13, bits=bits)
    assert len(cache.closed) == 2 and cache.num_tokens == 13
    new_keys, new_values = cache.materialize()
    np.testing.assert_allclose(new_keys[:, :8], round_trip(keys[:, :8], bits, 4, TOKEN_AXIS))
    np.testing.assert_allclose(new_values[:, :8], round_trip(values[:, :8], bits, 4, CHANNEL_AXIS))
    np.testing.assert_array_equal(new_keys[:, 8:], keys[:, 8:])
    np.testing.assert_array_equal(new_values[:, 8:], values[:, 8:])


@pytest.mark.parametrize("splits", [(1,), (5, 6), (12,), tuple(range(1, 21))])
def test_the_split_into_calls_does_not_matter(splits):
    whole, _, _ = filled(21)
    pieces, _, _ = filled(21, splits)
    for a, b in zip(whole.materialize(), pieces.materialize(), strict=True):
        np.testing.assert_array_equal(a, b)


def test_closed_groups_never_change():
    cache, _, _ = filled(9)
    before = [part.codes.copy() for part in cache.closed[0]]
    first = cache.materialize()[0][:, :4]
    loud = 1000 * normal(2, 30, 8, seed=9)
    cache.append(loud, loud)
    for part, codes in zip(cache.closed[0], before, strict=True):
        np.testing.assert_array_equal(part.codes, codes)
    np.testing.assert_array_equal(cache.materialize()[0][:, :4], first)


def test_window_zero_closes_a_group_as_soon_as_it_is_full():
    cache, _, _ = filled(8, window=0)
    assert len(cache.closed) == 2 and cache.recent_keys.shape[1] == 0


def test_cache_bytes_match_the_formula():
    cache, _, _ = filled(13)
    assert cache.num_bytes() == sequence_bytes(CacheShape(1, 2, 8), 13, 2, 4, 3)
    assert cache.num_bytes() == 5 * 32 * 2 + 8 * 32 * 2 // 8 + 8 * 32 // 4 * 4


def test_the_cache_keeps_its_own_copy():
    cache = QuantizedKVCache(2, 8, 2, 4, 3)
    keys = normal(2, 2, 8)
    expected = keys.copy()
    cache.append(keys, keys)
    keys[:] = 0
    np.testing.assert_array_equal(cache.materialize()[0], expected)


@pytest.mark.parametrize(
    "keys, values",
    [
        (np.ones((2, 5, 8)), np.ones((2, 4, 8))),
        (np.ones((1, 5, 8)), np.ones((1, 5, 8))),
        (np.ones((2, 5, 4)), np.ones((2, 5, 4))),
        (np.ones((2, 8)), np.ones((2, 8))),
        (np.ones((2, 5, 8)), np.full((2, 5, 8), np.inf)),
        (np.full((2, 5, 8), np.nan), np.ones((2, 5, 8))),
    ],
)
def test_a_rejected_append_changes_nothing(keys, values):
    cache, _, _ = filled(6)
    before = cache.materialize()
    with pytest.raises(ValueError):
        cache.append(keys, values)
    assert cache.num_tokens == 6 and len(cache.closed) == 0
    for after, original in zip(cache.materialize(), before, strict=True):
        np.testing.assert_array_equal(after, original)


@pytest.mark.parametrize("bad_keys", [True, False])
def test_a_non_finite_token_is_rejected_even_when_no_group_closes(bad_keys):
    cache, good, bad = QuantizedKVCache(2, 8, 2, 4, 3), np.ones((2, 1, 8)), np.full((2, 1, 8), np.nan)
    with pytest.raises(ValueError):
        cache.append(*((bad, good) if bad_keys else (good, bad)))
    assert cache.num_tokens == 0


@pytest.mark.parametrize("bits, group, window", [(3, 4, 0), (2, 0, 0), (2, 3, 0), (2, 4, -1)])
def test_bad_cache_settings_raise(bits, group, window):
    with pytest.raises(ValueError):
        QuantizedKVCache(2, 8, bits, group, window)
