import itertools
import math

import numpy as np
import pytest
from cost import (
    MoEConfig,
    ParamCounts,
    arithmetic_intensity,
    attention_params_per_layer,
    decode_step_bytes,
    expected_distinct_experts,
    flops_per_token,
    param_counts,
    simulate_distinct_experts,
    swiglu_params,
)

# MLA attention of DeepSeek-V3 per layer: q_a, q_a_norm, q_b, kv_a, kv_a_norm, kv_b, o
MLA = 1536 * 7168 + 1536 + 24576 * 1536 + 576 * 7168 + 512 + 32768 * 512 + 7168 * 16384
MIXTRAL = MoEConfig(32000, 4096, 32, 32, 8, 128, n_experts=8, top_k=2, moe_d_ff=14336)
QWEN_MOE = MoEConfig(
    151936,
    2048,
    24,
    16,
    16,
    128,
    n_experts=60,
    top_k=4,
    moe_d_ff=1408,
    n_shared=1,
    shared_d_ff=5632,
    shared_gate=True,
    qkv_bias=True,
)
DEEPSEEK_V3 = MoEConfig(
    129280,
    7168,
    61,
    128,
    128,
    128,
    n_experts=256,
    top_k=8,
    moe_d_ff=2048,
    n_dense_layers=3,
    dense_d_ff=18432,
    n_shared=1,
    shared_d_ff=2048,
    attn_params=MLA,
)
SMALL = MoEConfig(
    50, 8, 3, 2, 1, 4, n_experts=6, top_k=2, moe_d_ff=5, n_dense_layers=1, dense_d_ff=12, n_shared=2, shared_d_ff=3
)

GQA_BIAS = MoEConfig(50, 8, 2, 4, 2, 2, n_experts=4, top_k=2, moe_d_ff=6, qkv_bias=True)


def ref_params(cfg):
    """Layer by layer, matrix by matrix."""
    d = cfg.d_model
    total = active = 0
    emb = [(cfg.vocab_size, d)] + ([] if cfg.tie_embeddings else [(d, cfg.vocab_size)])
    for a, b in emb:
        total += a * b
        active += a * b
    for layer in range(cfg.n_layers):
        mats = []
        if cfg.attn_params is None:
            hq, hkv = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim
            mats += [(d, hq), (d, hkv), (d, hkv), (hq, d)]
            if cfg.qkv_bias:
                mats += [(1, hq), (1, hkv), (1, hkv)]
        else:
            mats.append((1, cfg.attn_params))
        mats += [(1, d), (1, d)]
        if layer < cfg.n_dense_layers:
            mats += [(d, cfg.dense_d_ff)] * 2 + [(cfg.dense_d_ff, d)]
        else:
            mats.append((d, cfg.n_experts))
            for _ in range(cfg.n_shared):
                mats += [(d, cfg.shared_d_ff)] * 2 + [(cfg.shared_d_ff, d)]
            if cfg.shared_gate:
                mats.append((d, 1))
            one = 2 * d * cfg.moe_d_ff + cfg.moe_d_ff * d
            total += cfg.n_experts * one
            active += cfg.top_k * one
        n = sum(a * b for a, b in mats)
        total += n
        active += n
    return total + d, active + d


# ---------------------------------------------------------------- parameters
def test_swiglu_params():
    assert swiglu_params(4096, 14336) == 176_160_768


def test_attention_params_gqa_bias_override():
    assert attention_params_per_layer(MIXTRAL) == 41_943_040
    assert attention_params_per_layer(QWEN_MOE) == 4 * 2048 * 2048 + 3 * 2048
    assert attention_params_per_layer(DEEPSEEK_V3) == 187_107_328


def test_qkv_bias_uses_kv_heads_for_k_and_v():
    assert attention_params_per_layer(GQA_BIAS) == 2 * 8 * 8 + 2 * 8 * 4 + 8 + 2 * 4
    p = param_counts(GQA_BIAS)
    assert (p.total, p.active) == ref_params(GQA_BIAS)


@pytest.mark.parametrize(
    "cfg, total, active",
    [
        (MIXTRAL, 46_702_792_704, 12_879_925_248),
        (QWEN_MOE, 14_315_784_192, 2_689_173_504),
        (DEEPSEEK_V3, 671_026_404_352, 37_552_282_624),
    ],
)
def test_real_models_match_transformers_counts(cfg, total, active):
    # totals measured by instantiating the transformers 5.27.1 default configs on the meta device
    p = param_counts(cfg)
    assert isinstance(p, ParamCounts)
    assert (p.total, p.active) == (total, active)
    assert (p.total, p.active) == ref_params(cfg)


def test_component_breakdown_mixtral():
    p = param_counts(MIXTRAL)
    assert p.embedding == 2 * 32000 * 4096
    assert p.attention == 32 * 41_943_040
    assert p.norms == 65 * 4096
    assert p.dense_mlp == 0 and p.shared == 0
    assert p.router == 32 * 8 * 4096
    assert p.routed_total == 32 * 8 * 176_160_768
    assert p.routed_active == 32 * 2 * 176_160_768
    parts = p.embedding + p.attention + p.norms + p.dense_mlp + p.router + p.shared + p.routed_total
    assert p.total == parts and p.active == p.total - p.routed_total + p.routed_active


def test_component_breakdown_deepseek():
    p = param_counts(DEEPSEEK_V3)
    assert p.dense_mlp == 3 * 3 * 7168 * 18432
    assert p.router == 58 * 256 * 7168
    assert p.shared == 58 * 3 * 7168 * 2048
    assert p.routed_active == 58 * 8 * 3 * 7168 * 2048


def test_qwen_shared_gate_counted():
    p = param_counts(QWEN_MOE)
    assert p.shared == 24 * (3 * 2048 * 5632 + 2048)


@pytest.mark.parametrize("cfg", [SMALL, MoEConfig(10, 4, 2, 2, 2, 2, 3, 1, 7, tie_embeddings=True)])
def test_small_configs_match_reference(cfg):
    p = param_counts(cfg)
    assert (p.total, p.active) == ref_params(cfg)


def test_tied_embedding_counted_once():
    untied = MoEConfig(100, 8, 2, 2, 2, 4, 4, 1, 6)
    tied = MoEConfig(100, 8, 2, 2, 2, 4, 4, 1, 6, tie_embeddings=True)
    assert param_counts(untied).total - param_counts(tied).total == 800


def test_all_experts_active_when_k_equals_e():
    cfg = MoEConfig(30, 8, 2, 2, 2, 4, n_experts=4, top_k=4, moe_d_ff=6)
    p = param_counts(cfg)
    assert p.active == p.total


# ---------------------------------------------------------------- FLOPs
def test_flops_mixtral():
    p = param_counts(MIXTRAL)
    expected = 2 * (p.active - 32000 * 4096 - p.norms)
    assert flops_per_token(MIXTRAL) == expected == 25_497_174_016


def test_flops_deepseek_and_tied():
    p = param_counts(DEEPSEEK_V3)
    assert flops_per_token(DEEPSEEK_V3) == 2 * (p.active - 129280 * 7168 - p.norms)
    tied = MoEConfig(100, 8, 2, 2, 2, 4, 4, 1, 6, tie_embeddings=True)
    pt = param_counts(tied)
    assert flops_per_token(tied) == 2 * (pt.active - pt.norms)  # the tied matrix is still multiplied as lm_head


def test_flops_scale_with_k_not_e():
    a = MoEConfig(100, 8, 2, 2, 2, 4, n_experts=4, top_k=2, moe_d_ff=6)
    b = MoEConfig(100, 8, 2, 2, 2, 4, n_experts=64, top_k=2, moe_d_ff=6)
    assert flops_per_token(b) - flops_per_token(a) == 2 * 2 * 8 * 60  # only the router grows


# ---------------------------------------------------------------- distinct experts
def test_expected_distinct_formula_values():
    assert expected_distinct_experts(8, 2, 1) == pytest.approx(2.0)
    assert expected_distinct_experts(8, 2, 4) == pytest.approx(8 * (1 - 0.75**4))
    assert expected_distinct_experts(256, 8, 64) == pytest.approx(256 * (1 - (31 / 32) ** 64))
    assert expected_distinct_experts(4, 4, 3) == pytest.approx(4.0)


def test_expected_distinct_matches_enumeration():
    e, k, b = 5, 2, 3
    subsets = list(itertools.combinations(range(e), k))
    counts = [len(set().union(*combo)) for combo in itertools.product(subsets, repeat=b)]
    assert expected_distinct_experts(e, k, b) == pytest.approx(sum(counts) / len(counts), rel=1e-12)


def test_expected_distinct_monotone_and_bounded():
    values = [expected_distinct_experts(60, 4, b) for b in range(1, 300)]
    assert all(x < y or y == pytest.approx(60.0) for x, y in itertools.pairwise(values))
    assert values[-1] <= 60 and values[-1] == pytest.approx(60.0, abs=1e-6)


@pytest.mark.parametrize("args", [(0, 1, 1), (4, 0, 1), (4, 5, 1), (4, 2, 0)])
def test_expected_distinct_errors(args):
    with pytest.raises(ValueError):
        expected_distinct_experts(*args)


# ---------------------------------------------------------------- bytes and intensity
def test_decode_bytes_batch_one_is_active_weights():
    p = param_counts(MIXTRAL)
    assert decode_step_bytes(MIXTRAL, 1) == pytest.approx(2 * (p.active - 32000 * 4096), rel=1e-12)


def test_decode_bytes_large_batch_reads_every_expert():
    p = param_counts(DEEPSEEK_V3)
    full = 2 * (p.total - 129280 * 7168)
    assert decode_step_bytes(DEEPSEEK_V3, 100_000) == pytest.approx(full, rel=1e-12)
    assert decode_step_bytes(DEEPSEEK_V3, 64) < 0.9 * full


def test_decode_bytes_formula_and_dtype_scaling():
    p = param_counts(QWEN_MOE)
    always = p.total - p.routed_total - 151936 * 2048
    expected = always + 24 * expected_distinct_experts(60, 4, 16) * swiglu_params(2048, 1408)
    assert decode_step_bytes(QWEN_MOE, 16, 1.0) == pytest.approx(expected, rel=1e-12)
    assert decode_step_bytes(QWEN_MOE, 16, 0.5) == pytest.approx(expected / 2, rel=1e-12)


def test_decode_bytes_tied_counts_lm_head():
    tied = MoEConfig(100, 8, 2, 2, 2, 4, 4, 4, 6, tie_embeddings=True)
    assert decode_step_bytes(tied, 3, 1.0) == pytest.approx(param_counts(tied).total, rel=1e-12)


def test_decode_bytes_errors():
    with pytest.raises(ValueError):
        decode_step_bytes(MIXTRAL, 0)
    with pytest.raises(ValueError):
        decode_step_bytes(MIXTRAL, 1, 0.0)


def test_intensity_values():
    for b in (1, 8, 64, 1024):
        expected = b * flops_per_token(MIXTRAL) / decode_step_bytes(MIXTRAL, b)
        assert arithmetic_intensity(MIXTRAL, b) == pytest.approx(expected, rel=1e-12)
    assert arithmetic_intensity(MIXTRAL, 1) == pytest.approx(1.0, abs=1e-3)
    assert arithmetic_intensity(MIXTRAL, 1, 1.0) == pytest.approx(2.0, abs=2e-3)


def test_intensity_tends_to_active_over_total_fraction():
    p = param_counts(MIXTRAL)
    ratio = flops_per_token(MIXTRAL) / (2 * (p.total - 32000 * 4096))
    assert arithmetic_intensity(MIXTRAL, 4096) / 4096 == pytest.approx(ratio, rel=1e-9)
    assert ratio < 0.3


# ---------------------------------------------------------------- simulation
def ref_simulate(probs, k, b, trials, seed):
    rng = np.random.default_rng(seed)
    with np.errstate(divide="ignore"):
        lp = np.log(np.asarray(probs, dtype=np.float64))
    out = []
    for _ in range(trials):
        g = rng.gumbel(size=(b, lp.size))
        chosen = set()
        for row in lp + g:
            chosen.update(sorted(range(lp.size), key=lambda i: -row[i])[:k])
        out.append(len(chosen))
    return sum(out) / trials


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_simulation_exact_procedure(seed):
    p = np.array([0.4, 0.2, 0.15, 0.1, 0.1, 0.05])
    got = simulate_distinct_experts(p, 2, 5, 50, np.random.default_rng(seed))
    assert got == pytest.approx(ref_simulate(p, 2, 5, 50, seed), abs=1e-12)


def test_simulation_uniform_matches_formula():
    p = np.full(16, 1 / 16)
    got = simulate_distinct_experts(p, 2, 8, 4000, np.random.default_rng(3))
    expected = expected_distinct_experts(16, 2, 8)
    # standard deviation of one trial is below 2, so 4000 trials give a standard error below 0.032
    assert abs(got - expected) < 0.15


def test_simulation_skew_touches_fewer_experts():
    ranks = np.arange(1, 33)
    p = 1.0 / ranks / (1.0 / ranks).sum()
    skewed = simulate_distinct_experts(p, 4, 8, 1000, np.random.default_rng(4))
    assert skewed < expected_distinct_experts(32, 4, 8) - 2


def test_simulation_zero_probability_never_chosen():
    p = np.array([0.5, 0.0, 0.25, 0.0, 0.25])
    assert simulate_distinct_experts(p, 3, 20, 30, np.random.default_rng(5)) == pytest.approx(3.0)
    assert simulate_distinct_experts(p, 1, 1, 30, np.random.default_rng(5)) == pytest.approx(1.0)


def test_simulation_does_not_mutate_probs():
    p = np.array([0.3, 0.3, 0.4])
    p0 = p.copy()
    simulate_distinct_experts(p, 2, 3, 5, np.random.default_rng(0))
    assert np.array_equal(p, p0)


@pytest.mark.parametrize(
    "probs, k, b, trials",
    [
        (np.full((2, 2), 0.25), 1, 1, 1),
        (np.array([0.5, 0.6]), 1, 1, 1),
        (np.array([1.2, -0.2]), 1, 1, 1),
        (np.array([1.0, 0.0, 0.0]), 2, 1, 1),
        (np.array([0.5, 0.5]), 0, 1, 1),
        (np.array([0.5, 0.5]), 1, 0, 1),
        (np.array([0.5, 0.5]), 1, 1, 0),
    ],
)
def test_simulation_errors(probs, k, b, trials):
    with pytest.raises(ValueError):
        simulate_distinct_experts(probs, k, b, trials, np.random.default_rng(0))


# ---------------------------------------------------------------- provided config checks
@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_k": 9},
        {"n_dense_layers": 1},
        {"n_shared": 1},
        {"shared_gate": True},
        {"attn_params": 0},
        {"d_model": 0},
    ],
)
def test_config_validation(kwargs):
    base = {
        "vocab_size": 10,
        "d_model": 4,
        "n_layers": 2,
        "n_heads": 2,
        "n_kv_heads": 2,
        "head_dim": 2,
        "n_experts": 8,
        "top_k": 2,
        "moe_d_ff": 4,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        MoEConfig(**base)


def test_numbers_are_exact_integers():
    p = param_counts(DEEPSEEK_V3)
    assert all(isinstance(v, int) for v in vars(p).values())
    assert isinstance(flops_per_token(DEEPSEEK_V3), int)
    assert math.isclose(p.total / p.active, 17.869, rel_tol=1e-4)
