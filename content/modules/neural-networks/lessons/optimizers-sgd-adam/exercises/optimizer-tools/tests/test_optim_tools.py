import ast
from pathlib import Path

import numpy as np
import pytest
from optim_tools import (
    AdafactorState,
    LRRangeResult,
    NoiseScale,
    adafactor_accumulate,
    adafactor_init,
    adafactor_v_hat,
    lion_step,
    lr_range_test,
    noise_scale,
    round_to_bf16,
    training_bytes_per_param,
)

# torch 2.16: torch.tensor(BF16_IN, dtype=torch.float32).to(torch.bfloat16).to(torch.float32)
# fmt: off
BF16_IN = [1.0, 1.001, 1.004, 1 + 2**-8, 1 + 3 * 2**-8, -1 - 2**-8, 3.14159265, -2.71828, 1e-3, 1e-40, 65504.0,
           3.3e38, -3.3e38, 1e10, 0.1, -0.0]
BF16_OUT = [1.0, 1.0, 1.0078125, 1.0, 1.015625, -1.0, 3.140625, -2.71875, 0.00099945068359375, 9.183549615799121e-41,
            65536.0, 3.2964854295465914e+38, -3.2964854295465914e+38, 9999220736.0, 0.10009765625, -0.0]
# fmt: on


def quadratic(curvature):
    """loss(w) = 0.5 * sum(curvature * w**2): plain SGD diverges once lr > 2 / max(curvature)."""
    c = np.asarray(curvature, dtype=np.float64)

    def loss_and_grad(w):
        return 0.5 * float(np.sum(c * w**2)), c * w

    return loss_and_grad


def scripted(losses):
    """loss_and_grad that returns the given losses in order and a zero gradient."""
    it = iter(losses)
    return lambda w: (next(it), np.zeros_like(w))


def reference_range_test(f, w, lr_min, lr_max, n, beta, factor):
    lrs, sm, avg, best = [], [], 0.0, np.inf
    for i in range(n):
        lr = lr_min * (lr_max / lr_min) ** (i / (n - 1))
        loss, grad = f(w)
        if not np.isfinite(loss):
            break
        avg = beta * avg + (1 - beta) * loss
        s = avg / (1 - beta ** (i + 1))
        lrs.append(lr)
        sm.append(s)
        if i > 0 and s > factor * best:
            break
        best = min(best, s)
        w = w - lr * grad
    return np.array(lrs), np.array(sm)


def bf16_by_neighbours(x):
    """Independent reference: pick the nearer of the two bf16 neighbours of each float32, ties to an even mantissa."""
    f = np.asarray(x, dtype=np.float32)
    bits = f.view(np.uint32).astype(np.uint64)
    lo = bits & 0xFFFF0000
    hi = lo + 0x10000
    lo_v = lo.astype(np.uint32).view(np.float32).astype(np.float64)
    hi_v = hi.astype(np.uint32).view(np.float32).astype(np.float64)
    d_lo, d_hi = np.abs(f - lo_v), np.abs(hi_v - f)
    take_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (((lo >> 16) & 1) == 1))
    return np.where(take_hi, hi_v, lo_v).astype(np.float32)


class TestLRRangeTest:
    def test_matches_reference_procedure(self):
        f = quadratic([1.0, 10.0, 100.0])
        w0 = np.array([1.0, -2.0, 0.5])
        got = lr_range_test(f, w0, 1e-4, 1.0, 60)
        lrs, sm = reference_range_test(f, w0.copy(), 1e-4, 1.0, 60, 0.98, 4.0)
        assert isinstance(got, LRRangeResult)
        np.testing.assert_allclose(got.lrs, lrs, rtol=1e-12)
        np.testing.assert_allclose(got.smoothed_losses, sm, rtol=1e-12)
        assert got.suggested_lr == pytest.approx(lrs[np.argmin(sm)] / 10)

    def test_stops_after_divergence(self):
        # max curvature 100: SGD diverges for lr > 0.02, so the test must stop well before lr_max
        got = lr_range_test(quadratic([1.0, 100.0]), [1.0, 1.0], 1e-4, 10.0, 200)
        assert got.lrs.size < 200
        assert got.smoothed_losses[-1] > 4 * got.smoothed_losses[:-1].min()
        assert 0.002 < got.suggested_lr < 0.02  # the suggestion lands below the stability limit 2/100

    def test_stops_before_recording_a_non_finite_loss(self):
        calls = []

        def f(w):
            calls.append(1)
            return (float("nan"), w) if len(calls) == 4 else (1.0, np.zeros_like(w))

        got = lr_range_test(f, [0.0], 1e-3, 1.0, 10)
        assert got.lrs.size == 3
        np.testing.assert_allclose(got.smoothed_losses, 1.0)

    def test_geometric_schedule_covers_both_ends(self):
        # rising slowly: never 4x, minimum at step 0
        got = lr_range_test(scripted([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]), [0.0], 1e-6, 1.0, 7)
        np.testing.assert_allclose(got.lrs, np.logspace(-6, 0, 7), rtol=1e-12)
        assert got.suggested_lr == pytest.approx(1e-7)

    def test_suggestion_uses_the_first_minimum(self):
        # beta = 0 makes the smoothed loss equal to the raw loss
        got = lr_range_test(scripted([2.0, 1.0, 3.0, 1.0, 2.0]), [0.0], 1e-4, 1.0, 5, beta=0.0)
        np.testing.assert_array_equal(got.smoothed_losses, [2.0, 1.0, 3.0, 1.0, 2.0])
        assert got.suggested_lr == pytest.approx(got.lrs[1] / 10)

    def test_divergence_uses_strict_inequality_on_the_smoothed_loss(self):
        got = lr_range_test(scripted([1.0, 4.0, 1.0]), [0.0], 1e-3, 1.0, 3, beta=0.0)
        assert got.lrs.size == 3  # 4.0 is not > 4 * 1.0
        # a raw spike that the smoothing absorbs does not stop the test: smoothed after [1, 1, 5] is about 2.36
        got = lr_range_test(scripted([1.0, 1.0, 5.0, 1.0, 1.0]), [0.0], 1e-3, 1.0, 5)
        assert got.lrs.size == 5

    def test_bias_correction_makes_first_smoothed_value_the_loss(self):
        got = lr_range_test(lambda w: (3.5, np.zeros_like(w)), [0.0], 1e-3, 1.0, 3, beta=0.9)
        np.testing.assert_allclose(got.smoothed_losses, [3.5, 3.5, 3.5])

    def test_does_not_mutate_w0(self):
        w0 = np.array([1.0, 2.0])
        lr_range_test(quadratic([1.0, 1.0]), w0, 1e-3, 1.0, 20)
        np.testing.assert_array_equal(w0, [1.0, 2.0])

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"lr_min": 0.0, "lr_max": 1.0, "n_steps": 10},
            {"lr_min": 1.0, "lr_max": 0.1, "n_steps": 10},
            {"lr_min": 1e-3, "lr_max": 1.0, "n_steps": 1},
            {"lr_min": 1e-3, "lr_max": 1.0, "n_steps": 10, "beta": 1.0},
            {"lr_min": 1e-3, "lr_max": 1.0, "n_steps": 10, "diverge_factor": 1.0},
        ],
    )
    def test_rejects_invalid(self, kwargs):
        with pytest.raises(ValueError):
            lr_range_test(quadratic([1.0]), [1.0], **kwargs)

    def test_rejects_non_finite_first_loss(self):
        with pytest.raises(ValueError):
            lr_range_test(lambda w: (float("inf"), w), [1.0], 1e-3, 1.0, 5)


class TestNoiseScale:
    def test_formulas(self):
        got = noise_scale(5.0, 1.25, 8, 128)
        assert isinstance(got, NoiseScale)
        g2 = (128 * 1.25 - 8 * 5.0) / 120
        tr = (5.0 - 1.25) / (1 / 8 - 1 / 128)
        assert got.grad_sq == pytest.approx(g2)
        assert got.trace_cov == pytest.approx(tr)
        assert got.b_simple == pytest.approx(tr / g2)

    def test_recovers_exact_expectations(self):
        # E|G_B|^2 = |G|^2 + tr(Sigma)/B, so exact expectations give exact answers
        g2, tr = 0.4, 300.0
        got = noise_scale(g2 + tr / 4, g2 + tr / 1000, 4, 1000)
        assert got.grad_sq == pytest.approx(g2)
        assert got.trace_cov == pytest.approx(tr)
        assert got.b_simple == pytest.approx(750.0)

    def test_on_sampled_gradients(self):
        rng = np.random.default_rng(0)
        mean = rng.standard_normal(50) * 0.2
        per_example = mean + rng.standard_normal((20_000, 50))  # tr(Sigma) = 50

        def mean_sq(b, reps, chunk=50):
            idx = np.random.default_rng([b, 1]).integers(0, len(per_example), (reps, b))
            sq = [np.sum(per_example[part].mean(axis=1) ** 2, axis=1) for part in np.split(idx, reps // chunk)]
            return float(np.mean(np.concatenate(sq)))

        got = noise_scale(mean_sq(4, 4000), mean_sq(256, 400), 4, 256)
        assert got.trace_cov == pytest.approx(50, rel=0.1)
        assert got.b_simple == pytest.approx(50 / float(mean @ mean), rel=0.25)

    @pytest.mark.parametrize(
        "args", [(1.0, 0.5, 8, 8), (1.0, 0.5, 0, 8), (1.0, -0.5, 8, 64), (float("nan"), 0.5, 8, 64), (1.0, 0.0, 8, 64)]
    )
    def test_rejects_invalid(self, args):
        with pytest.raises(ValueError):
            noise_scale(*args)


class TestLion:
    def test_hand_example(self):
        p, m = lion_step([1.0, -2.0, 0.5], [0.5, 0.0, -3.0], [-1.0, 0.0, 1.0], lr=0.1, weight_decay=0.5)
        # decay: p * 0.95 = [0.95, -1.9, 0.475]; c = 0.9m + 0.1g = [-0.85, 0, 0.6] -> sign [-1, 0, 1]
        np.testing.assert_allclose(p, [1.05, -1.9, 0.375])
        np.testing.assert_allclose(m, [-0.985, 0.0, 0.96])

    def test_matches_loop_over_steps(self):
        rng = np.random.default_rng(1)
        p, m = rng.standard_normal(20), np.zeros(20)
        p_ref, m_ref = p.copy(), m.copy()
        for t in range(5):
            g = rng.standard_normal(20)
            p, m = lion_step(p, g, m, lr=3e-3, betas=(0.95, 0.98), weight_decay=0.1)
            p_ref = p_ref * (1 - 3e-4)
            p_ref = p_ref - 3e-3 * np.sign(0.95 * m_ref + 0.05 * g)
            m_ref = 0.98 * m_ref + 0.02 * g
        np.testing.assert_allclose(p, p_ref, rtol=1e-14)
        np.testing.assert_allclose(m, m_ref, rtol=1e-14)

    def test_every_coordinate_moves_by_lr(self):
        g = np.array([1e-9, -5.0, 300.0])
        p, _ = lion_step(np.zeros(3), g, np.zeros(3), lr=0.01)
        np.testing.assert_allclose(np.abs(p), 0.01)

    def test_does_not_mutate(self):
        p, g, m = np.ones(3), np.ones(3), np.ones(3)
        lion_step(p, g, m, lr=0.1, weight_decay=0.1)
        for a in (p, g, m):
            np.testing.assert_array_equal(a, np.ones(3))

    def test_rejects_invalid(self):
        with pytest.raises(ValueError):
            lion_step(np.ones(3), np.ones(2), np.ones(3), lr=0.1)
        with pytest.raises(ValueError):
            lion_step(np.ones(3), np.ones(3), np.ones(3), lr=0.0)
        with pytest.raises(ValueError):
            lion_step(np.ones(3), np.ones(3), np.ones(3), lr=0.1, betas=(0.9, 1.0))
        with pytest.raises(ValueError):
            lion_step(np.ones(3), np.ones(3), np.ones(3), lr=0.1, betas=(1.0, 0.99))
        with pytest.raises(ValueError):
            lion_step(np.ones(3), np.ones(3), np.ones(3), lr=0.1, weight_decay=-0.1)


class TestAdafactor:
    def test_accumulates_row_and_column_sums(self):
        g = np.array([[1.0, 2.0, 0.0], [3.0, -1.0, 1.0]])
        s = adafactor_accumulate(adafactor_init((2, 3)), g, beta2=0.9)
        assert isinstance(s, AdafactorState) and s.step == 1
        np.testing.assert_allclose(s.row, 0.1 * np.array([5.0, 11.0]))
        np.testing.assert_allclose(s.col, 0.1 * np.array([10.0, 5.0, 1.0]))

    def test_exact_for_rank_one_squared_gradients(self):
        rng = np.random.default_rng(2)
        a, b = rng.random(4) + 0.1, rng.random(6) + 0.1
        s = adafactor_init((4, 6))
        for _ in range(3):
            s = adafactor_accumulate(s, np.sqrt(np.outer(a, b)), beta2=0.8)
        np.testing.assert_allclose(adafactor_v_hat(s, 0.8), np.outer(a, b), rtol=1e-12)

    def test_matches_full_second_moment_row_and_column_sums(self):
        rng = np.random.default_rng(3)
        s, v = adafactor_init((5, 7)), np.zeros((5, 7))
        for _ in range(4):
            g = rng.standard_normal((5, 7))
            s, v = adafactor_accumulate(s, g, 0.99), 0.99 * v + 0.01 * g**2
        v_hat_full = v / (1 - 0.99**4)
        v_hat = adafactor_v_hat(s, 0.99)
        np.testing.assert_allclose(v_hat.sum(axis=1), v_hat_full.sum(axis=1), rtol=1e-12)
        np.testing.assert_allclose(v_hat.sum(axis=0), v_hat_full.sum(axis=0), rtol=1e-12)
        assert not np.allclose(v_hat, v_hat_full)  # a general matrix is only approximated

    def test_zero_gradient_gives_zero_v_hat(self):
        s = adafactor_accumulate(adafactor_init((2, 2)), np.zeros((2, 2)), 0.9)
        np.testing.assert_array_equal(adafactor_v_hat(s, 0.9), np.zeros((2, 2)))

    def test_does_not_mutate_state(self):
        s0 = adafactor_init((2, 3))
        adafactor_accumulate(s0, np.ones((2, 3)), 0.9)
        np.testing.assert_array_equal(s0.row, 0.0)
        assert s0.step == 0

    def test_rejects_invalid(self):
        with pytest.raises(ValueError):
            adafactor_init((3,))
        with pytest.raises(ValueError):
            adafactor_init((0, 3))
        with pytest.raises(ValueError):
            adafactor_accumulate(adafactor_init((2, 3)), np.ones((2, 3)), 1.0)
        with pytest.raises(ValueError):
            adafactor_accumulate(adafactor_init((2, 3)), np.ones((3, 2)), 0.9)
        with pytest.raises(ValueError):
            adafactor_v_hat(adafactor_init((2, 3)), 0.9)


class TestBf16:
    def test_matches_torch(self):
        got = round_to_bf16(np.array(BF16_IN, dtype=np.float32))
        assert got.dtype == np.float32
        np.testing.assert_array_equal(got, np.array(BF16_OUT, dtype=np.float32))
        assert np.signbit(got[-1])

    def test_matches_nearest_neighbour_reference(self):
        rng = np.random.default_rng(4)
        x = (rng.standard_normal(5000) * 10.0 ** rng.integers(-30, 30, 5000)).astype(np.float32)
        np.testing.assert_array_equal(round_to_bf16(x), bf16_by_neighbours(x))

    def test_small_updates_are_lost(self):
        w = np.float32(1.0)
        assert round_to_bf16(w + np.float32(1e-3)) == 1.0
        assert round_to_bf16(w + np.float32(0.004)) == np.float32(1.0078125)

    def test_special_values(self):
        got = round_to_bf16([np.inf, -np.inf, np.nan, 3.4e38])
        assert got[0] == np.inf and got[1] == -np.inf and np.isnan(got[2])
        assert got[3] == np.inf  # above the largest bf16 (about 3.39e38), rounds up to inf

    def test_overflow_only_from_the_rounding_midpoint(self):
        largest = np.array([0x7F7F0000], dtype=np.uint32).view(np.float32)[0]  # largest finite bf16, about 3.3895e38
        below_mid = np.array([0x7F7F7FFF], dtype=np.uint32).view(np.float32)  # just under the midpoint to inf
        np.testing.assert_array_equal(round_to_bf16([3.39e38, -3.395e38]), [largest, -largest])
        assert round_to_bf16(below_mid)[0] == largest
        assert round_to_bf16(np.array([0x7F7F8000], dtype=np.uint32).view(np.float32))[0] == np.inf  # tie -> even

    def test_nan_payloads_stay_nan(self):
        # NaNs whose payload sits in the low 16 bits would round to +-inf (or carry into the sign) without a NaN branch
        bits = np.array([0x7F800001, 0x7F807FFF, 0x7FFFFFFF, 0xFF800001], dtype=np.uint32)
        assert np.isnan(round_to_bf16(bits.view(np.float32))).all()

    def test_converts_to_float32_before_rounding(self):
        # 1 + 2**-8 + 2**-30 becomes the tie 1 + 2**-8 in float32, which rounds to even (1.0)
        assert round_to_bf16(np.array([1 + 2**-8 + 2**-30]))[0] == np.float32(1.0)

    def test_idempotent_and_keeps_shape(self):
        x = np.random.default_rng(5).standard_normal((3, 4)).astype(np.float32)
        once = round_to_bf16(x)
        assert once.shape == (3, 4)
        np.testing.assert_array_equal(round_to_bf16(once), once)


class TestMemory:
    @pytest.mark.parametrize(
        ("optimizer", "want"), [("sgd", 8), ("sgd_momentum", 12), ("adamw", 16), ("adamw_8bit", 10), ("lion", 12)]
    )
    def test_bytes_per_param(self, optimizer, want):
        assert training_bytes_per_param(optimizer) == want

    def test_rejects_unknown(self):
        with pytest.raises(ValueError):
            training_bytes_per_param("adafactor")


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "optim_tools.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    allowed = {"__future__", "collections", "dataclasses", "math", "numpy", "typing"}
    assert modules <= allowed, f"do not import {sorted(modules)}"
