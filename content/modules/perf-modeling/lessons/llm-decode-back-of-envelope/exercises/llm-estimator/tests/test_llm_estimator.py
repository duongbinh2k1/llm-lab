from __future__ import annotations

import dataclasses

import pytest
from llm_estimator import (
    GpuSpec,
    ModelSpec,
    StepBound,
    StepWork,
    critical_batch,
    critical_context,
    decode_rate,
    decode_work,
    generation_bound,
    kv_bytes_per_token,
    max_sequences,
    prefill_work,
    read_params,
    step_bound,
)

# heads * head_dim (12) differs from d_model (10), and every size is different, so mixed-up fields show.
TOY = ModelSpec(
    params=1000, layers=3, heads=4, kv_heads=2, head_dim=3, d_model=10, vocab_size=20, tied_embeddings=False
)
TIED = dataclasses.replace(TOY, tied_embeddings=True)
TOY_GPU = GpuSpec(peak_flops=100.0, bandwidth=10.0, memory_bytes=100_000)

LLAMA = ModelSpec(
    params=8_030_261_248,
    layers=32,
    heads=32,
    kv_heads=8,
    head_dim=128,
    d_model=4096,
    vocab_size=128_256,
    tied_embeddings=False,
)
H100 = GpuSpec(peak_flops=989.5e12, bandwidth=3.35e12, memory_bytes=85_520_809_984)
RTX = GpuSpec(peak_flops=47.4e12, bandwidth=448e9, memory_bytes=17_074_421_760)


def llama_params_by_matrix() -> tuple[int, int]:
    """(all parameters, parameters read in a step), counted matrix by matrix from the config."""
    d, ff = 4096, 14336
    layer = d * d + 2 * d * (8 * 128) + d * d + 3 * d * ff + 2 * d  # q, k and v, o, MLP, two norms
    read = 32 * layer + d + 128_256 * d
    return read + 128_256 * d, read


# ---- read_params, kv_bytes_per_token


def test_an_untied_input_embedding_is_not_read():
    assert read_params(TOY) == 1000 - 20 * 10


def test_a_tied_table_is_read_as_the_output_layer():
    assert read_params(TIED) == 1000


def test_read_params_of_llama_3_8b_matches_the_count_by_matrix():
    everything, read = llama_params_by_matrix()
    assert everything == LLAMA.params and read_params(LLAMA) == read


def test_kv_bytes_use_the_kv_heads_and_their_own_type():
    assert kv_bytes_per_token(TOY) == 2 * 3 * 2 * 3 * 2
    assert kv_bytes_per_token(dataclasses.replace(TOY, bytes_per_kv=1, bytes_per_weight=4)) == 36
    assert kv_bytes_per_token(LLAMA) == 131_072


# ---- decode_work


def test_decode_work_by_hand():
    work = decode_work(TOY, [5, 7])
    assert work == StepWork(
        weight_flops=2 * 800 * 2, weight_bytes=1600, attention_flops=4 * 3 * 4 * 3 * 12, cache_bytes=72 * 12
    )


def test_the_batch_shares_the_weights_but_not_the_caches():
    one, four = decode_work(TOY, [6]), decode_work(TOY, [6] * 4)
    assert four.weight_bytes == one.weight_bytes
    assert four.cache_bytes == 4 * one.cache_bytes and four.weight_flops == 4 * one.weight_flops


def test_only_the_total_of_the_contexts_matters():
    assert decode_work(TOY, [1, 9]) == decode_work(TOY, [5, 5])


def test_an_empty_cache_costs_nothing_to_read():
    work = decode_work(TOY, [0])
    assert work.cache_bytes == 0 and work.attention_flops == 0


def test_attention_does_four_flops_per_cached_byte_in_llama():
    work = decode_work(LLAMA, [1000])
    assert work.attention_flops / work.cache_bytes == 4, "32 query heads share 8 KV heads"


@pytest.mark.parametrize("contexts", [[], [3, -1]])
def test_decode_work_rejects_bad_contexts(contexts):
    with pytest.raises(ValueError):
        decode_work(TOY, contexts)


# ---- prefill_work


def test_prefill_work_by_hand_untied():
    work = prefill_work(TOY, 2, 3)
    assert work.weight_flops == 2 * 2 * (600 * 3 + 200), "body: 3 tokens, output layer: 1 token"
    assert work.weight_bytes == 1600
    assert work.attention_flops == 4 * 3 * 4 * 3 * 2 * (1 + 2 + 3)
    assert work.cache_bytes == 0


def test_prefill_work_by_hand_tied():
    work = prefill_work(TIED, 2, 3)
    assert work.weight_flops == 2 * 2 * (800 * 3 + 200)
    assert work.weight_bytes == 2000


def test_prefill_of_one_token_equals_a_decode_step_that_looks_at_itself():
    prefill, decode = prefill_work(TOY, 1, 1), decode_work(TOY, [1])
    assert prefill.weight_flops == decode.weight_flops
    assert prefill.attention_flops == decode.attention_flops


def test_prefill_attention_is_the_sum_over_positions():
    expected = sum(decode_work(TOY, [j]).attention_flops for j in range(1, 41))
    assert prefill_work(TOY, 1, 40).attention_flops == expected


def test_prefill_shortcut_of_two_n_per_token_overestimates_llama_by_fifteen_percent():
    exact = prefill_work(LLAMA, 1, 4096).weight_flops
    assert 2 * LLAMA.params * 4096 / exact == pytest.approx(1.151, abs=1e-3)


def test_prefill_reads_the_weights_once_in_their_own_type():
    assert prefill_work(dataclasses.replace(TOY, bytes_per_weight=1), 2, 3).weight_bytes == 800


@pytest.mark.parametrize(("batch", "prompt"), [(0, 5), (1, 0), (-1, 5)])
def test_prefill_work_rejects_sizes_below_one(batch, prompt):
    with pytest.raises(ValueError):
        prefill_work(TOY, batch, prompt)


# ---- step_bound


def test_step_bound_takes_the_longer_time_of_each_part():
    assert step_bound(StepWork(500, 20, 100, 40), TOY_GPU) == StepBound(weight_s=5.0, attention_s=4.0)
    assert step_bound(StepWork(100, 20, 1000, 40), TOY_GPU) == StepBound(weight_s=2.0, attention_s=10.0)


def test_the_total_is_the_sum_of_the_parts():
    assert StepBound(5.0, 4.0).total_s == 9.0


def test_small_batches_reproduce_the_bound_that_only_counts_bytes():
    for batch in (1, 8, 32):
        work = decode_work(LLAMA, [8192] * batch)
        by_bytes = (work.weight_bytes + work.cache_bytes) / H100.bandwidth
        assert step_bound(work, H100).total_s == pytest.approx(by_bytes)


def test_beyond_the_critical_batch_the_bound_is_above_the_one_that_pools_all_work():
    work = decode_work(LLAMA, [128] * 200)
    pooled = max(
        (work.weight_flops + work.attention_flops) / RTX.peak_flops,
        (work.weight_bytes + work.cache_bytes) / RTX.bandwidth,
    )
    assert step_bound(work, RTX).total_s > 1.05 * pooled


def test_a_long_prefill_counts_its_attention():
    bound = step_bound(prefill_work(LLAMA, 1, 8192), H100)
    assert bound.attention_s / bound.weight_s == pytest.approx(0.1539, abs=1e-3)


# ---- critical_batch, critical_context


def test_critical_batch_is_the_machine_balance_in_two_byte_weights():
    assert critical_batch(LLAMA, H100) == 296
    assert critical_batch(LLAMA, RTX) == 106


def test_critical_batch_halves_when_the_weights_take_one_byte():
    assert critical_batch(dataclasses.replace(LLAMA, bytes_per_weight=1), H100) == 148


@pytest.mark.parametrize("model", [LLAMA, TOY, TIED, dataclasses.replace(LLAMA, bytes_per_weight=4)])
@pytest.mark.parametrize("gpu", [H100, RTX, TOY_GPU])
def test_critical_batch_is_the_first_one_limited_by_compute(model, gpu):
    def limited_by_compute(batch: int) -> bool:
        work = decode_work(model, [0] * batch)
        return work.weight_flops / gpu.peak_flops >= work.weight_bytes / gpu.bandwidth * (1 - 1e-12)

    batch = critical_batch(model, gpu)
    assert limited_by_compute(batch) and (batch == 1 or not limited_by_compute(batch - 1))


def test_critical_batch_is_at_least_one():
    assert critical_batch(TOY, GpuSpec(peak_flops=1.0, bandwidth=100.0, memory_bytes=1)) == 1


def test_critical_context_by_hand():
    assert critical_context(LLAMA, H100) == pytest.approx(388, abs=1)
    assert critical_context(LLAMA, RTX) == pytest.approx(1082, abs=1)


def test_at_the_critical_context_reading_the_cache_takes_as_long_as_the_products():
    tokens = critical_context(TOY, TOY_GPU)
    assert tokens * kv_bytes_per_token(TOY) / 10.0 == pytest.approx(2 * read_params(TOY) / 100.0)


# ---- decode_rate


def test_decode_rate_is_batch_over_step_time():
    assert decode_rate(TOY, TOY_GPU, 4, 6) == pytest.approx(4 / step_bound(decode_work(TOY, [6] * 4), TOY_GPU).total_s)


def test_decode_rate_grows_with_the_batch_up_to_the_critical_one_and_then_stays():
    at = {batch: decode_rate(LLAMA, H100, batch, 1024) for batch in (64, 128, 296, 600, 5000)}
    assert at[64] < at[128] < at[296]
    assert at[600] == pytest.approx(at[296], rel=5e-3) and at[5000] == pytest.approx(at[600])


def test_the_limit_of_the_rate_adds_compute_and_cache_time():
    token_s = 2 * read_params(LLAMA) / H100.peak_flops + 131_072 * 1024 / H100.bandwidth
    assert decode_rate(LLAMA, H100, 5000, 1024) == pytest.approx(1 / token_s)


def test_at_the_critical_context_half_of_the_peak_rate_is_left():
    context = round(critical_context(LLAMA, H100))
    ratio = decode_rate(LLAMA, H100, 5000, context) / decode_rate(LLAMA, H100, 5000, 0)
    assert ratio == pytest.approx(0.5, abs=1e-3)


@pytest.mark.parametrize(("batch", "cached"), [(0, 5), (-1, 5), (2, -1)])
def test_decode_rate_rejects_bad_arguments(batch, cached):
    with pytest.raises(ValueError):
        decode_rate(TOY, TOY_GPU, batch, cached)


# ---- max_sequences


def test_max_sequences_counts_all_the_weights_also_the_embedding():
    # 100 000 - 1 000 reserved - 2 000 of weights = 97 000 bytes; a sequence of 10 tokens takes 720
    assert max_sequences(TOY, TOY_GPU, 10, 1000) == 134


def test_smaller_weights_leave_room_for_more_sequences():
    # 100 000 - 1 000 reserved - 1 000 of weights = 98 000 bytes; a sequence of 10 tokens takes 720
    assert max_sequences(dataclasses.replace(TOY, bytes_per_weight=1), TOY_GPU, 10, 1000) == 136


def test_max_sequences_includes_the_one_that_fits_exactly():
    gpu = dataclasses.replace(TOY_GPU, memory_bytes=2000 + 3 * 720)
    assert max_sequences(TOY, gpu, 10, 0) == 3
    assert max_sequences(TOY, gpu, 10, 1) == 2


def test_max_sequences_is_zero_when_the_weights_do_not_fit():
    assert max_sequences(LLAMA, dataclasses.replace(RTX, memory_bytes=10**10), 1024, 0) == 0


def test_max_sequences_of_llama_on_h100():
    assert max_sequences(LLAMA, H100, 8192, 4 * 1024**3) == 60


@pytest.mark.parametrize(("tokens", "reserved"), [(0, 0), (10, -1)])
def test_max_sequences_rejects_bad_arguments(tokens, reserved):
    with pytest.raises(ValueError):
        max_sequences(TOY, TOY_GPU, tokens, reserved)


# ---- generation_bound


def test_generation_bound_sums_the_decode_steps():
    bound = generation_bound(TOY, TOY_GPU, 2, 5, 4)
    steps = [step_bound(decode_work(TOY, [cached, cached]), TOY_GPU).total_s for cached in (5, 6, 7)]
    assert bound.ttft_s == pytest.approx(step_bound(prefill_work(TOY, 2, 5), TOY_GPU).total_s)
    assert bound.tpot_s == pytest.approx(sum(steps) / 3)
    assert bound.total_s == pytest.approx(bound.ttft_s + sum(steps))


def test_the_prefill_gives_the_first_token():
    bound = generation_bound(TOY, TOY_GPU, 1, 5, 1)
    assert bound.tpot_s is None and bound.total_s == bound.ttft_s


def test_total_is_ttft_plus_the_gaps():
    bound = generation_bound(LLAMA, H100, 4, 512, 100)
    assert bound.tpot_s is not None
    assert bound.total_s == pytest.approx(bound.ttft_s + 99 * bound.tpot_s)


def test_longer_prompts_slow_down_every_token():
    short, long = (generation_bound(LLAMA, H100, 32, prompt, 64) for prompt in (128, 8192))
    assert short.tpot_s is not None and long.tpot_s is not None
    assert long.ttft_s > 60 * short.ttft_s and long.tpot_s > 2.5 * short.tpot_s


@pytest.mark.parametrize("arguments", [(0, 5, 5), (1, 0, 5), (1, 5, 0)])
def test_generation_bound_rejects_sizes_below_one(arguments):
    with pytest.raises(ValueError):
        generation_bound(TOY, TOY_GPU, *arguments)
