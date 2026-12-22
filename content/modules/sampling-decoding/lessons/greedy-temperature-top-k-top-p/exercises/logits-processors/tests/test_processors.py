import math
import warnings

import numpy as np
import pytest
from processors import (
    Sample,
    SamplingConfig,
    apply_frequency_presence,
    apply_logit_bias,
    apply_repetition_penalty,
    apply_temperature,
    min_p_filter,
    process_logits,
    sample_token,
    top_k_filter,
    top_p_filter,
)

NEG_INF = -math.inf
# 99.99th percentile of the chi-square distribution, by degrees of freedom
CHI2_9999 = {1: 15.14, 2: 18.42, 3: 21.11, 4: 23.51, 5: 25.74, 6: 27.86, 7: 29.88, 8: 31.83, 9: 33.72}


@pytest.fixture(autouse=True)
def no_numpy_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def random_logits(seed, shape=(9,), scale=2.0):
    return np.random.default_rng(seed).normal(0.0, scale, size=shape)


# ---------- independent references, one token at a time in plain Python ----------


def ref_softmax(row):
    finite = [v for v in row if v != NEG_INF]
    m = max(finite)
    e = [0.0 if v == NEG_INF else math.exp(v - m) for v in row]
    s = sum(e)
    return [x / s for x in e]


def ref_top_k(row, k):
    if k >= len(row):
        return list(row)
    kth = sorted(row, reverse=True)[k - 1]
    return [v if v >= kth else NEG_INF for v in row]


def ref_top_p(row, top_p):
    if top_p == 1:
        return list(row)
    p = ref_softmax(row)
    out = []
    for i, v in enumerate(row):
        above = sum(p[j] for j in range(len(row)) if row[j] > v)
        out.append(v if above < top_p else NEG_INF)
    return out


def ref_min_p(row, min_p):
    p = ref_softmax(row)
    top = max(p)
    return [v if p[i] >= min_p * top - 1e-15 else NEG_INF for i, v in enumerate(row)]


def ref_pipeline(row, cfg, prompt, output):
    z = [float(v) for v in row]
    for t, b in cfg.logit_bias.items():
        z[t] += b
    if cfg.repetition_penalty != 1:
        for t in set(prompt) | set(output):
            z[t] = z[t] / cfg.repetition_penalty if z[t] > 0 else z[t] * cfg.repetition_penalty
    for t in range(len(z)):
        c = output.count(t)
        z[t] -= cfg.frequency_penalty * c + cfg.presence_penalty * (c > 0)
    if cfg.temperature == 0:
        return z
    z = [v / cfg.temperature for v in z]
    if cfg.top_k:
        z = ref_top_k(z, cfg.top_k)
    z = ref_top_p(z, cfg.top_p)
    if cfg.min_p:
        z = ref_min_p(z, cfg.min_p)
    return z


def same_support(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.array_equal(np.isneginf(a), np.isneginf(b))


def assert_close_logits(got, want):
    got, want = np.asarray(got), np.asarray(want)
    assert same_support(got, want), f"kept tokens differ: {np.isfinite(got)} vs {np.isfinite(want)}"
    np.testing.assert_allclose(got[np.isfinite(got)], want[np.isfinite(want)], rtol=1e-12, atol=1e-12)


def chi_square(samples, probs):
    probs = np.asarray(probs, dtype=np.float64)
    observed = np.bincount(samples, minlength=probs.size)
    assert np.all(observed[probs == 0] == 0), "sampled a token of probability 0"
    support = probs > 0
    expected = samples.size * probs[support]
    chi2 = float(((observed[support] - expected) ** 2 / expected).sum())
    df = int(support.sum()) - 1
    if df > 0:
        assert chi2 < CHI2_9999[df], f"chi-square {chi2:.1f} with {df} dof; frequencies {observed / samples.size}"


# ---------- logit bias and penalties ----------


class TestBiasAndPenalties:
    def test_logit_bias_adds_and_bans(self):
        z = np.array([1.0, 2.0, -1.0, 0.5])
        out = apply_logit_bias(z, {0: 3.0, 2: NEG_INF, 3: -0.5})
        assert out.tolist() == [4.0, 2.0, NEG_INF, 0.0]

    def test_logit_bias_errors(self):
        z = np.zeros(4)
        with pytest.raises(ValueError):
            apply_logit_bias(z, {4: 1.0})
        with pytest.raises(ValueError):
            apply_logit_bias(z, {-1: 1.0})
        with pytest.raises(ValueError):
            apply_logit_bias(z, {0: math.inf})
        with pytest.raises(ValueError):
            apply_logit_bias(z, {0: math.nan})

    def test_repetition_divides_positive_and_multiplies_negative(self):
        z = np.array([2.0, -2.0, 0.0, 3.0, -1.0])
        out = apply_repetition_penalty(z, [0, 1, 2, 0, 0], 2.0)
        assert out.tolist() == [1.0, -4.0, 0.0, 3.0, -1.0]

    def test_repetition_counts_each_token_once(self):
        z = random_logits(1)
        once = apply_repetition_penalty(z, [3], 1.3)
        many = apply_repetition_penalty(z, [3, 3, 3, 3], 1.3)
        assert once.tolist() == many.tolist()

    def test_repetition_matches_reference_on_random_logits(self):
        z = random_logits(2, (50,))
        ctx = [1, 7, 7, 30, 49, 0, 12]
        want = [v / 1.5 if (i in ctx and v > 0) else (v * 1.5 if i in ctx else v) for i, v in enumerate(z)]
        np.testing.assert_allclose(apply_repetition_penalty(z, ctx, 1.5), want, rtol=0, atol=0)

    def test_repetition_keeps_minus_inf_and_validates(self):
        z = np.array([NEG_INF, 1.0, 2.0])
        assert apply_repetition_penalty(z, [0, 1], 1.2)[0] == NEG_INF
        for bad in [0.0, -1.0, math.inf, math.nan]:
            with pytest.raises(ValueError):
                apply_repetition_penalty(z, [0], bad)
        with pytest.raises(ValueError):
            apply_repetition_penalty(z, [3], 1.2)

    def test_frequency_and_presence_follow_the_openai_formula(self):
        z = np.array([1.0, 1.0, 1.0, 1.0])
        out = apply_frequency_presence(z, [0, 0, 0, 2], 0.5, 0.25)
        assert out.tolist() == [1.0 - 1.5 - 0.25, 1.0, 1.0 - 0.5 - 0.25, 1.0]
        with pytest.raises(ValueError):
            apply_frequency_presence(np.zeros(3), [3], 0.1, 0.0)
        with pytest.raises(ValueError):
            apply_frequency_presence(np.zeros(3), [0], math.nan, 0.0)


# ---------- temperature and filters ----------


class TestTemperature:
    def test_divides_every_logit(self):
        z = random_logits(3, (2, 6))
        np.testing.assert_array_equal(apply_temperature(z, 0.5), z / 0.5)

    def test_rejects_bad_temperature(self):
        for t in [0.0, -1.0, math.inf, math.nan]:
            with pytest.raises(ValueError):
                apply_temperature(np.zeros(3), t)

    def test_entropy_decreases_as_temperature_drops(self):
        z = random_logits(4, (40,))
        entropies = []
        for t in [3.0, 1.0, 0.5, 0.1]:
            p = np.array(ref_softmax(apply_temperature(z, t)))
            entropies.append(-(p[p > 0] * np.log(p[p > 0])).sum())
        assert np.all(np.diff(entropies) < 0)


class TestTopK:
    def test_matches_reference(self):
        z = random_logits(5)
        for k in [1, 2, 5, 9, 20]:
            assert_close_logits(top_k_filter(z, k), ref_top_k(z.tolist(), k))

    def test_keeps_ties_with_the_kth_logit(self):
        z = np.array([3.0, 1.0, 1.0, 1.0, 0.0])
        out = top_k_filter(z, 2)
        assert np.isfinite(out).tolist() == [True, True, True, True, False]

    def test_works_row_wise_on_a_batch(self):
        z = random_logits(6, (4, 9))
        out = top_k_filter(z, 3)
        for row_in, row_out in zip(z, out):
            assert_close_logits(row_out, ref_top_k(row_in.tolist(), 3))

    def test_rejects_k_below_one(self):
        with pytest.raises(ValueError):
            top_k_filter(np.zeros(3), 0)


class TestTopP:
    def test_dyadic_boundaries_are_exact(self):
        z = np.log(np.array([0.5, 0.25, 0.125, 0.125]))
        assert np.isfinite(top_p_filter(z, 0.5)).tolist() == [True, False, False, False]
        assert np.isfinite(top_p_filter(z, 0.75)).tolist() == [True, True, False, False]
        assert np.isfinite(top_p_filter(z, 0.76)).tolist() == [True, True, True, True]

    def test_ties_are_kept_or_removed_together(self):
        z = np.log(np.array([0.5, 0.25, 0.25]))
        assert np.isfinite(top_p_filter(z, 0.6)).tolist() == [True, True, True]
        assert np.isfinite(top_p_filter(z, 0.5)).tolist() == [True, False, False]

    def test_matches_reference_on_a_batch(self):
        z = random_logits(7, (5, 12))
        z[0, 3] = NEG_INF
        for top_p in [0.05, 0.3, 0.6, 0.9, 0.99]:
            out = top_p_filter(z, top_p)
            for row_in, row_out in zip(z, out):
                assert_close_logits(row_out, ref_top_p(row_in.tolist(), top_p))

    def test_always_keeps_the_most_likely_token(self):
        z = np.array([10.0, 0.0, 0.0])
        assert np.isfinite(top_p_filter(z, 1e-9)).tolist() == [True, False, False]

    def test_one_is_a_no_op_even_for_a_vanishing_tail(self):
        z = np.array([0.0, -40.0])
        np.testing.assert_array_equal(top_p_filter(z, 1.0), z)

    def test_rejects_bad_top_p(self):
        for top_p in [0.0, -0.1, 1.5]:
            with pytest.raises(ValueError):
                top_p_filter(np.zeros(3), top_p)


class TestMinP:
    def test_threshold_is_relative_to_the_top_probability(self):
        z = np.log(np.array([0.5, 0.3, 0.1, 0.05, 0.05]))
        assert np.isfinite(min_p_filter(z, 0.15)).tolist() == [True, True, True, False, False]
        assert np.isfinite(min_p_filter(z, 0.09)).tolist() == [True, True, True, True, True]

    def test_matches_reference_and_works_on_a_batch(self):
        z = random_logits(8, (3, 15))
        out = min_p_filter(z, 0.15)
        for row_in, row_out in zip(z, out):
            assert_close_logits(row_out, ref_min_p(row_in.tolist(), 0.15))

    def test_commutes_with_top_k(self):
        z = random_logits(9, (6, 20))
        for k in [1, 3, 8]:
            assert same_support(min_p_filter(top_k_filter(z, k), 0.1), top_k_filter(min_p_filter(z, 0.1), k))

    def test_one_keeps_exactly_the_top_tokens(self):
        assert np.isfinite(min_p_filter(np.array([1.0, 1.0, 0.0]), 1.0)).tolist() == [True, True, False]

    def test_rejects_bad_min_p(self):
        with pytest.raises(ValueError):
            min_p_filter(np.zeros(3), 1.5)


def test_top_k_then_top_p_differs_from_top_p_then_top_k():
    z = np.log(np.array([0.4, 0.3, 0.2, 0.1]))
    k_then_p = top_p_filter(top_k_filter(z, 2), 0.5)
    p_then_k = top_k_filter(top_p_filter(z, 0.5), 2)
    assert np.isfinite(k_then_p).tolist() == [True, False, False, False]
    assert np.isfinite(p_then_k).tolist() == [True, True, False, False]


def test_filters_reject_bad_logits():
    bad_inputs = [
        np.array([]),
        np.array(1.0),
        np.array([0.0, math.nan]),
        np.array([math.inf, 0.0]),
        np.full(3, NEG_INF),
    ]
    for bad in bad_inputs:
        for fn in (lambda z: top_k_filter(z, 1), lambda z: top_p_filter(z, 0.5), lambda z: min_p_filter(z, 0.1)):
            with pytest.raises(ValueError):
                fn(bad)


# ---------- pipeline and sampler ----------

FULL = SamplingConfig(
    temperature=0.8,
    top_k=6,
    top_p=0.85,
    min_p=0.05,
    repetition_penalty=1.3,
    frequency_penalty=0.2,
    presence_penalty=0.1,
    logit_bias={2: 1.5, 4: -2.0},
)


class TestPipeline:
    def test_matches_reference(self):
        configs = [
            FULL,
            SamplingConfig(),
            SamplingConfig(temperature=0.0, repetition_penalty=1.5, logit_bias={1: 0.7}),
            SamplingConfig(temperature=1.7, top_p=0.6),
            SamplingConfig(top_k=3, min_p=0.3, presence_penalty=-0.5),
        ]
        prompt, output = [0, 3, 3, 9], [2, 5, 5, 5, 3]
        for cfg in configs:
            for seed in range(5):
                z = random_logits(seed + 20, (10,))
                got = process_logits(z, cfg, prompt, output)
                assert_close_logits(got, ref_pipeline(z.tolist(), cfg, prompt, output))

    def test_bias_comes_before_the_repetition_penalty(self):
        z = np.array([1.0, 0.0])
        cfg = SamplingConfig(temperature=0.0, repetition_penalty=2.0, logit_bias={0: 3.0})
        assert process_logits(z, cfg, [0], []).tolist() == [2.0, 0.0]

    def test_penalties_come_before_temperature(self):
        z = np.array([1.0, 0.0])
        cfg = SamplingConfig(temperature=0.5, frequency_penalty=1.0)
        assert process_logits(z, cfg, [], [0]).tolist() == [0.0, 0.0]

    def test_frequency_ignores_the_prompt_but_repetition_does_not(self):
        z = np.array([1.0, 1.0, 1.0])
        cfg = SamplingConfig(temperature=0.0, frequency_penalty=0.5)
        assert process_logits(z, cfg, [0, 0], [1]).tolist() == [1.0, 0.5, 1.0]
        cfg = SamplingConfig(temperature=0.0, repetition_penalty=2.0)
        assert process_logits(z, cfg, [0, 0], [1]).tolist() == [0.5, 0.5, 1.0]

    def test_top_p_comes_before_min_p(self):
        z = np.log(np.array([0.4, 0.3, 0.2, 0.1]))
        cfg = SamplingConfig(top_p=0.75, min_p=0.3)
        assert np.isfinite(process_logits(z, cfg, [], [])).tolist() == [True, True, True, False]

    def test_raises_when_everything_is_banned(self):
        cfg = SamplingConfig(logit_bias={0: NEG_INF, 1: NEG_INF})
        with pytest.raises(ValueError):
            process_logits(np.zeros(2), cfg, [], [])
        greedy = SamplingConfig(temperature=0.0, logit_bias={0: NEG_INF, 1: NEG_INF})
        with pytest.raises(ValueError):
            process_logits(np.zeros(2), greedy, [], [])

    def test_inputs_are_not_mutated(self):
        z = random_logits(30)
        prompt, output = [1, 2], [3, 3]
        copies = (z.copy(), list(prompt), list(output))
        process_logits(z, FULL, prompt, output)
        sample_token(z, FULL, prompt, output, np.random.default_rng(0))
        top_p_filter(z, 0.5)
        top_k_filter(z, 2)
        min_p_filter(z, 0.5)
        apply_repetition_penalty(z, prompt, 2.0)
        apply_logit_bias(z, {0: 1.0, 3: NEG_INF})
        apply_frequency_presence(z, output, 0.5, 0.5)
        apply_temperature(z, 2.0)
        np.testing.assert_array_equal(z, copies[0])
        assert prompt == copies[1] and output == copies[2]


class TestSampleToken:
    def test_greedy_takes_the_lowest_index_of_the_max_and_draws_nothing(self):
        z = np.array([1.0, 3.0, 3.0, 0.0])
        rng = np.random.default_rng(5)
        state = rng.bit_generator.state
        s = sample_token(z, SamplingConfig(temperature=0.0), [], [], rng)
        assert s.token == 1
        assert rng.bit_generator.state == state

    def test_greedy_sees_the_penalties(self):
        z = np.array([2.0, 1.9, 0.0])
        s = sample_token(z, SamplingConfig(temperature=0.0, repetition_penalty=1.2), [0], [], np.random.default_rng(0))
        assert s.token == 1

    def test_exact_inverse_cdf_procedure(self):
        z = random_logits(40, (12,))
        for seed in range(30):
            got = sample_token(z, FULL, [1], [2, 2], np.random.default_rng(seed))
            p = np.array(ref_softmax(ref_pipeline(z.tolist(), FULL, [1], [2, 2])))
            cdf = np.cumsum(p)
            u = np.random.default_rng(seed).random()
            want = min(int(np.searchsorted(cdf, u * cdf[-1], side="right")), int(np.flatnonzero(p > 0)[-1]))
            assert got.token == want, f"seed {seed}"

    def test_draws_exactly_one_number_per_step(self):
        rng = np.random.default_rng(11)
        sample_token(random_logits(41), SamplingConfig(), [], [], rng)
        expected = np.random.default_rng(11)
        expected.random()
        assert rng.random() == expected.random()

    def test_never_samples_a_trailing_banned_token(self):
        class Largest:
            def random(self, *args, **kwargs):
                return np.nextafter(1.0, 0.0)

        z = np.array([0.0, 0.0, 0.0, 5.0])
        cfg = SamplingConfig(logit_bias={3: NEG_INF})
        assert sample_token(z, cfg, [], [], Largest()).token == 2

    def test_never_returns_an_index_past_the_support(self):
        # either scaling u by cdf[-1] or capping the index at the last p > 0 passes
        class Largest:
            def random(self, *args, **kwargs):
                return np.nextafter(1.0, 0.0)

        z = np.array([0.0] * 10 + [NEG_INF])  # ten probabilities of 0.1 whose float sum is below 1
        assert sample_token(z, SamplingConfig(), [], [], Largest()).token == 9

    def test_logprobs_before_and_after_processing(self):
        z = np.log(np.array([0.5, 0.3, 0.2]))
        s = sample_token(z, SamplingConfig(top_k=1), [], [], np.random.default_rng(0))
        assert isinstance(s, Sample)
        assert s.token == 0
        assert s.logprob == pytest.approx(0.0, abs=1e-12)
        assert s.raw_logprob == pytest.approx(math.log(0.5), abs=1e-12)

    @pytest.mark.parametrize(
        "cfg",
        [FULL, SamplingConfig(temperature=1.4, min_p=0.08), SamplingConfig(top_k=4, top_p=0.9)],
    )
    def test_distribution_by_chi_square(self, cfg):
        z = random_logits(50, (9,), scale=1.2)
        rng = np.random.default_rng(123)
        tokens = np.array([sample_token(z, cfg, [4], [0, 1], rng).token for _ in range(6000)])
        chi_square(tokens, ref_softmax(ref_pipeline(z.tolist(), cfg, [4], [0, 1])))

    def test_same_seed_same_tokens(self):
        z = random_logits(60)
        a = [sample_token(z, FULL, [], [], np.random.default_rng(s)).token for s in range(20)]
        np.random.seed(999)
        b = [sample_token(z, FULL, [], [], np.random.default_rng(s)).token for s in range(20)]
        assert a == b


def test_config_validation():
    bad = [{"temperature": -0.1}, {"top_k": -1}, {"top_p": 0.0}, {"min_p": 1.1}, {"repetition_penalty": 0.0}]
    for kwargs in bad:
        with pytest.raises(ValueError):
            SamplingConfig(**kwargs)
