import math

import numpy as np
import pytest
from budget import (
    MemoryBreakdown,
    ModelConfig,
    RunResult,
    attention_flops_per_token,
    checkpoint_bytes,
    gpu_hours,
    model_flops_utilization,
    param_count,
    simulate_run,
    training_flops,
    training_memory,
    young_interval,
)

LLAMA3_8B = ModelConfig(128256, 4096, 32, 32, 8, 128, 14336)
LLAMA32_1B = ModelConfig(128256, 2048, 16, 32, 8, 64, 8192, tie_embeddings=True)
LLAMA3_405B = ModelConfig(128256, 16384, 126, 128, 8, 128, 53248)
SMALL = ModelConfig(100, 8, 2, 4, 2, 2, 12)


def ref_params(cfg):
    """Matrix by matrix."""
    d = cfg.d_model
    mats = [(cfg.vocab_size, d)] + ([] if cfg.tie_embeddings else [(d, cfg.vocab_size)]) + [(1, d)]
    for _ in range(cfg.n_layers):
        q, kv = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim
        mats += [(d, q), (d, kv), (d, kv), (q, d), (d, cfg.d_ff), (d, cfg.d_ff), (cfg.d_ff, d), (1, d), (1, d)]
    return sum(a * b for a, b in mats)


def ref_attention_flops(cfg, n):
    """Forward per position i (1-based) sees i keys: 4 * H * hd * i per layer; times 3 for training; mean over i."""
    total = sum(4 * cfg.n_heads * cfg.head_dim * i for i in range(1, n + 1)) * cfg.n_layers * 3
    return total / n


def ref_simulate(work, tau, delta, restart, failures):
    """Second, independent implementation: a clock that advances event by event."""
    fails = sorted(failures)
    t, saved, lost, k, nf, nc = 0.0, 0.0, 0.0, 0, 0, 0
    while saved < work:
        seg = min(tau, work - saved)
        last = saved + seg >= work
        dur = seg + (0.0 if last else delta)
        while k < len(fails) and fails[k] < t:
            k += 1
        if k < len(fails) and fails[k] < t + dur:
            f = fails[k]
            k += 1
            nf += 1
            lost += min(f - t, seg)
            t = f
            busy_until = t + restart
            while k < len(fails) and fails[k] < busy_until:
                t = fails[k]
                k += 1
                nf += 1
                busy_until = t + restart
            t = busy_until
        else:
            t += dur
            saved += seg
            nc += 0 if last else 1
    return t, nf, nc, lost


# ------------------------------------------------------------------ parameters and FLOPs
def test_llama3_8b_parameters():
    assert param_count(LLAMA3_8B) == 8_030_261_248


def test_llama32_1b_tied_parameters():
    assert param_count(LLAMA32_1B) == 1_235_814_400


def test_parameters_match_matrix_count():
    for cfg in (LLAMA3_8B, LLAMA32_1B, LLAMA3_405B, SMALL, ModelConfig(50, 6, 3, 3, 1, 4, 10, tie_embeddings=True)):
        assert param_count(cfg) == ref_params(cfg)
        assert isinstance(param_count(cfg), int)


def test_config_validation():
    with pytest.raises(ValueError):
        ModelConfig(100, 8, 2, 4, 3, 2, 12)
    with pytest.raises(ValueError):
        ModelConfig(100, 0, 2, 4, 2, 2, 12)


def test_attention_flops_formula_and_reference():
    assert attention_flops_per_token(LLAMA3_8B, 8192) == 6 * 32 * 32 * 128 * 8193
    for n in (1, 7, 64):
        assert attention_flops_per_token(SMALL, n) == pytest.approx(ref_attention_flops(SMALL, n), rel=1e-12)
    with pytest.raises(ValueError):
        attention_flops_per_token(SMALL, 0)


def test_training_flops_llama3_8b():
    c = training_flops(LLAMA3_8B, 15e12, 8192)
    assert c == pytest.approx(15e12 * (6 * 8_030_261_248 + 6 * 32 * 32 * 128 * 8193), rel=1e-12)
    assert c / (6 * 8_030_261_248 * 15e12) == pytest.approx(1.1337, abs=1e-4)


def test_attention_share_shrinks_with_width():
    share_8b = attention_flops_per_token(LLAMA3_8B, 8192) / (6 * param_count(LLAMA3_8B))
    share_405b = attention_flops_per_token(LLAMA3_405B, 8192) / (6 * param_count(LLAMA3_405B))
    assert share_405b < share_8b / 3


def test_recompute_adds_one_forward():
    base = training_flops(SMALL, 1000, 16)
    assert training_flops(SMALL, 1000, 16, recompute=True) == pytest.approx(base * 4 / 3, rel=1e-12)
    with pytest.raises(ValueError):
        training_flops(SMALL, 0, 16)


def test_gpu_hours_and_inverse():
    assert gpu_hours(3.6e18, 1e15, 0.5) == pytest.approx(2.0)
    c = 3.14e23
    hours = gpu_hours(c, 125e12, 24.6 / 125)
    assert hours == pytest.approx(c / 24.6e12 / 3600, rel=1e-12)
    for bad in ((-1, 1e12, 0.5), (1, 0, 0.5), (1, 1e12, 0), (1, 1e12, 1.5)):
        with pytest.raises(ValueError):
            gpu_hours(*bad)


def test_mfu_of_palm_540b():
    mfu = model_flops_utilization(238.3e3, 6 * 540e9, 6144, 275e12)
    assert mfu == pytest.approx(0.457, abs=5e-4)
    with pytest.raises(ValueError):
        model_flops_utilization(0, 1, 1, 1)


def test_mfu_and_gpu_hours_agree():
    tokens, per_token, gpus, peak = 2e12, 5e10, 512, 989.5e12
    rate = 1.2e6
    mfu = model_flops_utilization(rate, per_token, gpus, peak)
    wall_hours = tokens / rate / 3600
    assert gpu_hours(tokens * per_token, peak, mfu) == pytest.approx(wall_hours * gpus, rel=1e-12)


# ------------------------------------------------------------------ memory and checkpoints
def test_memory_defaults_sixteen_bytes():
    m = training_memory(8_030_261_248)
    assert isinstance(m, MemoryBreakdown)
    assert (m.weights, m.grads, m.master, m.optimizer) == (
        2 * 8_030_261_248,
        2 * 8_030_261_248,
        4 * 8_030_261_248,
        8 * 8_030_261_248,
    )
    assert m.total == 16 * 8_030_261_248
    assert m.total / 2**30 == pytest.approx(119.66, abs=0.01)


def test_memory_custom_bytes_and_errors():
    m = training_memory(1000, weight_bytes=4, grad_bytes=4, master_bytes=0, optimizer_bytes=8)
    assert m.total == 16_000 and m.master == 0
    with pytest.raises(ValueError):
        training_memory(-1)
    with pytest.raises(ValueError):
        training_memory(10, grad_bytes=-2)


def test_checkpoint_bytes():
    assert checkpoint_bytes(405_853_388_800) == 12 * 405_853_388_800
    assert checkpoint_bytes(10, master_bytes=2, optimizer_bytes=0) == 20
    with pytest.raises(ValueError):
        checkpoint_bytes(-5)


def test_young_interval():
    assert young_interval(60.0, 86_400.0) == pytest.approx(math.sqrt(2 * 60 * 86_400))
    with pytest.raises(ValueError):
        young_interval(0.0, 10.0)
    with pytest.raises(ValueError):
        young_interval(10.0, -1.0)


def test_young_interval_minimises_first_order_waste():
    delta, mtbf = 45.0, 20_000.0
    taus = np.linspace(100, 5000, 20_000)
    waste = delta / taus + taus / (2 * mtbf)
    assert young_interval(delta, mtbf) == pytest.approx(taus[np.argmin(waste)], rel=1e-3)


# ------------------------------------------------------------------ simulation
def test_run_without_failures():
    r = simulate_run(1000.0, 300.0, 10.0, 50.0, [])
    assert isinstance(r, RunResult)
    assert r.wall_time == pytest.approx(1030.0)  # 3 checkpoints after 300, 600, 900; none after the end
    assert (r.n_failures, r.n_checkpoints, r.lost_work) == (0, 3, 0.0)
    assert r.goodput == pytest.approx(1000 / 1030)


def test_failure_during_compute_hand_example():
    # segment 1: [0, 100) compute, [100, 110) checkpoint; segment 2 starts at 110, failure at 150
    r = simulate_run(200.0, 100.0, 10.0, 20.0, [150.0])
    assert r.lost_work == pytest.approx(40.0)
    assert r.wall_time == pytest.approx(150 + 20 + 100)
    assert (r.n_failures, r.n_checkpoints) == (1, 1)


def test_failure_during_checkpoint_loses_the_segment():
    r = simulate_run(200.0, 100.0, 10.0, 0.0, [105.0])
    assert r.lost_work == pytest.approx(100.0)
    assert r.wall_time == pytest.approx(105 + 110 + 100)
    assert r.n_checkpoints == 1


def test_failure_during_restart_restarts_again():
    r = simulate_run(100.0, 100.0, 5.0, 30.0, [10.0, 25.0, 60.0])
    # fail at 10 (lose 10), restart 10..40 interrupted at 25, restart 25..55, compute 55..155 hit at 60
    assert r.n_failures == 3
    assert r.lost_work == pytest.approx(10.0 + 5.0)
    assert r.wall_time == pytest.approx(60 + 30 + 100)


def test_failure_exactly_at_segment_end_is_harmless():
    # 50.0 is the end of segment 1 (saved) and the start of segment 2 (hit, nothing lost); 110.0 is the end of the run
    r = simulate_run(100.0, 50.0, 0.0, 10.0, [50.0, 110.0])
    assert (r.n_failures, r.n_checkpoints, r.lost_work) == (1, 1, 0.0)
    assert r.wall_time == pytest.approx(50 + 10 + 50)


def test_unsorted_and_late_failure_times():
    a = simulate_run(500.0, 120.0, 6.0, 15.0, [700.0, 40.0, 300.0])
    b = simulate_run(500.0, 120.0, 6.0, 15.0, [40.0, 300.0, 700.0])
    assert a == b
    late = simulate_run(100.0, 100.0, 1.0, 1.0, [1e9])
    assert late.n_failures == 0


def test_simulation_matches_reference_on_random_runs():
    rng = np.random.default_rng(0)
    for _ in range(200):
        work = float(rng.uniform(100, 5000))
        tau = float(rng.uniform(10, 800))
        delta, restart = float(rng.uniform(0, 30)), float(rng.uniform(0, 60))
        fails = np.cumsum(rng.exponential(float(rng.uniform(100, 3000)), size=30)).tolist()
        r = simulate_run(work, tau, delta, restart, fails)
        t, nf, nc, lost = ref_simulate(work, tau, delta, restart, fails)
        assert r.wall_time == pytest.approx(t, rel=1e-9, abs=1e-9)
        assert (r.n_failures, r.n_checkpoints) == (nf, nc)
        assert r.lost_work == pytest.approx(lost, rel=1e-9, abs=1e-9)


def test_wall_time_accounting_identity():
    rng = np.random.default_rng(3)
    fails = np.cumsum(rng.exponential(900.0, size=60)).tolist()
    work, tau, delta, restart = 6000.0, 400.0, 20.0, 45.0
    r = simulate_run(work, tau, delta, restart, fails)
    # every second is useful work, lost work, a completed or interrupted checkpoint, or restart time
    assert r.wall_time >= work + r.lost_work + r.n_checkpoints * delta
    assert r.wall_time <= work + r.lost_work + (r.n_checkpoints + r.n_failures) * delta + r.n_failures * restart + 1e-9


def test_young_interval_is_near_the_simulated_optimum():
    delta, mtbf, restart, work = 60.0, 10_000.0, 300.0, 3 * 86_400.0
    taus = [250.0, 500.0, young_interval(delta, mtbf), 2200.0, 4400.0]
    means = []
    for tau in taus:
        goodputs = []
        for seed in range(40):
            fails = np.cumsum(np.random.default_rng(seed).exponential(mtbf, size=200)).tolist()
            goodputs.append(simulate_run(work, tau, delta, restart, fails).goodput)
        means.append(np.mean(goodputs))
    assert int(np.argmax(means)) == 2


def test_simulation_errors_and_no_mutation():
    fails = [30.0, 10.0]
    simulate_run(100.0, 20.0, 1.0, 1.0, fails)
    assert fails == [30.0, 10.0]
    for bad in ((0.0, 1.0, 1.0, 1.0), (10.0, 0.0, 1.0, 1.0), (10.0, 1.0, -1.0, 1.0), (10.0, 1.0, 1.0, -1.0)):
        with pytest.raises(ValueError):
            simulate_run(*bad, [])
    with pytest.raises(ValueError):
        simulate_run(10.0, 1.0, 1.0, 1.0, [float("nan")])


def test_llama3_405b_parameters():
    assert param_count(LLAMA3_405B) == 405_853_388_800


def test_training_flops_linear_in_tokens():
    assert training_flops(SMALL, 3000, 32) == pytest.approx(3 * training_flops(SMALL, 1000, 32), rel=1e-12)


def test_attention_flops_do_not_depend_on_mlp_or_vocab():
    wide = ModelConfig(5000, 8, 2, 4, 2, 2, 999)
    assert attention_flops_per_token(wide, 33) == attention_flops_per_token(SMALL, 33)


def test_gpt3_gpu_hours_on_v100():
    assert gpu_hours(6 * 174.6e9 * 300e9, 125e12, 24.6 / 125) / 1e6 == pytest.approx(3.549, abs=1e-3)


def test_utilisation_implied_by_published_gpu_hours():
    # Llama 3.1 405B: 3.8e25 FLOPs and 30.84M H100 GPU-hours; BF16 dense peak 989.5 TFLOP/s
    mfu = 3.8e25 / (30.84e6 * 3600 * 989.5e12)
    assert gpu_hours(3.8e25, 989.5e12, mfu) == pytest.approx(30.84e6, rel=1e-12)
    assert mfu == pytest.approx(0.346, abs=1e-3)


def test_checkpoint_is_master_plus_optimizer_part_of_memory():
    m = training_memory(123_456)
    assert checkpoint_bytes(123_456) == m.master + m.optimizer
    assert training_memory(0).total == 0


def test_young_interval_scales_with_square_root():
    assert young_interval(30.0, 4 * 5000.0) == pytest.approx(2 * young_interval(30.0, 5000.0))
    assert young_interval(4 * 30.0, 5000.0) == pytest.approx(2 * young_interval(30.0, 5000.0))


def test_no_checkpoints_when_interval_covers_the_run():
    r = simulate_run(500.0, 1000.0, 50.0, 20.0, [300.0])
    assert r.n_checkpoints == 0
    assert r.lost_work == pytest.approx(300.0)
    assert r.wall_time == pytest.approx(300 + 20 + 500)


def test_each_failure_loses_at_most_one_interval():
    rng = np.random.default_rng(8)
    fails = np.cumsum(rng.exponential(500.0, size=80)).tolist()
    r = simulate_run(5000.0, 150.0, 0.0, 5.0, fails)
    assert r.lost_work <= r.n_failures * 150.0 + 1e-9
    assert 0 < r.goodput <= 1 and r.goodput == pytest.approx(5000.0 / r.wall_time)


def test_results_are_frozen():
    r = simulate_run(10.0, 5.0, 1.0, 1.0, [])
    with pytest.raises(AttributeError):
        r.wall_time = 0.0  # type: ignore[misc]


def test_attention_uses_heads_times_head_dim_not_d_model():
    cfg = ModelConfig(50, 6, 3, 3, 1, 4, 10)  # n_heads * head_dim = 12, d_model = 6
    assert attention_flops_per_token(cfg, 9) == pytest.approx(ref_attention_flops(cfg, 9), rel=1e-12)


def test_failures_before_time_zero_are_ignored():
    r = simulate_run(100.0, 50.0, 10.0, 20.0, [-5.0, 30.0])
    assert (r.n_failures, r.n_checkpoints) == (1, 1)
    assert r.lost_work == pytest.approx(30.0)
    assert r.wall_time == pytest.approx(30 + 20 + 60 + 50)


def test_simultaneous_failures_both_count():
    r = simulate_run(100.0, 100.0, 0.0, 10.0, [50.0, 50.0])
    assert r.n_failures == 2 and r.lost_work == pytest.approx(50.0)
    assert r.wall_time == pytest.approx(50 + 10 + 100)


def test_boundaries():
    assert gpu_hours(0.0, 1e15, 0.5) == 0.0
    assert gpu_hours(3.6e18, 1e15, 1.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        simulate_run(10.0, 1.0, 1.0, 1.0, [float("inf")])
    with pytest.raises(ValueError):
        checkpoint_bytes(10, optimizer_bytes=-1)
