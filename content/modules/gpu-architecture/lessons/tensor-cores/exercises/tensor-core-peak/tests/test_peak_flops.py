import math

import numpy as np
import pytest
from peak_flops import (
    H100_SXM,
    RTX_5060_TI,
    GpuSpec,
    Rate,
    flop_per_clock,
    machine_balance,
    matmul_flops,
    peak_flops,
    round_to_tf32,
    share_of_peak,
    tiled_matmul_flops,
)

# RTX 5080 column of NVIDIA's Blackwell whitepaper: 84 SMs at 2 617 MHz, dense peaks in TFLOP/s.
RTX_5080_PRINTED = {"fp32": (56.3, 256), "tf32": (56.3, 256), "bf16": (112.6, 512), "fp8": (225.1, 1024)}
TOY = GpuSpec("toy", 3, {"a": Rate(10, 2.0), "b": Rate(40, 5.0)}, bandwidth=8.0)


def tf32_reference(value: float) -> float:
    """Exact rounding through Python integers: 11 significant bits, ties to even."""
    if value == 0 or math.isinf(value) or math.isnan(value):
        return value
    exponent = max(math.frexp(value)[1] - 1, -126)
    unit = math.ldexp(1.0, exponent - 10)
    rounded = round(value / unit) * unit  # value / unit is exact, and round() breaks ties to even
    return math.copysign(math.inf, value) if abs(rounded) >= 2.0**128 else rounded


class TestPeak:
    def test_is_sms_times_rate_times_clock(self):
        assert peak_flops(TOY, "a") == pytest.approx(3 * 10 * 2.0)

    def test_each_type_uses_its_own_clock(self):
        assert peak_flops(TOY, "b") == pytest.approx(3 * 40 * 5.0)

    @pytest.mark.parametrize(
        ("spec", "dtype", "tflops"),
        [
            (H100_SXM, "bf16", 989.4),
            (H100_SXM, "fp32", 66.9),
            (H100_SXM, "tf32", 494.7),
            (RTX_5060_TI, "bf16", 47.4),
            (RTX_5060_TI, "fp32", 23.7),
            (RTX_5060_TI, "tf32", 23.7),
        ],
    )
    def test_known_gpus(self, spec, dtype, tflops):
        assert peak_flops(spec, dtype) / 1e12 == pytest.approx(tflops, abs=0.06)

    def test_a_given_clock_replaces_the_rated_one(self):
        assert peak_flops(TOY, "a", 7.0) == pytest.approx(3 * 10 * 7.0)

    def test_unknown_type_is_an_error(self):
        with pytest.raises(ValueError):
            peak_flops(RTX_5060_TI, "fp64")

    @pytest.mark.parametrize("clock", [0.0, -1.0])
    def test_clock_must_be_positive(self, clock):
        with pytest.raises(ValueError):
            peak_flops(TOY, "a", clock)


class TestMachineBalance:
    def test_divides_peak_by_bandwidth(self):
        assert machine_balance(TOY, "b") == pytest.approx(600.0 / 8.0)

    @pytest.mark.parametrize(("spec", "balance"), [(H100_SXM, 295.4), (RTX_5060_TI, 105.8)])
    def test_known_gpus_in_bf16(self, spec, balance):
        assert machine_balance(spec, "bf16") == pytest.approx(balance, abs=0.1)

    def test_unknown_type_is_an_error(self):
        with pytest.raises(ValueError):
            machine_balance(TOY, "c")

    def test_uses_the_type_it_is_asked_for(self):
        assert machine_balance(RTX_5060_TI, "fp32") == pytest.approx(52.9, abs=0.1)


class TestFlopPerClock:
    @pytest.mark.parametrize("dtype", sorted(RTX_5080_PRINTED))
    def test_rtx_5080_whitepaper(self, dtype):
        printed, rate = RTX_5080_PRINTED[dtype]
        assert flop_per_clock(printed * 1e12, 84, 2.617e9) == pytest.approx(rate, rel=2e-3)

    def test_sparse_figure_is_halved(self):
        assert flop_per_clock(1979e12, 132, 1.83e9, with_sparsity=True) == pytest.approx(4096, rel=2e-3)

    def test_dense_is_the_default(self):
        assert flop_per_clock(100.0, 5, 4.0) == pytest.approx(5.0)

    def test_the_result_is_not_rounded(self):
        assert flop_per_clock(33.0, 3, 2.0) == pytest.approx(5.5)

    def test_undoes_peak_flops(self):
        assert flop_per_clock(peak_flops(H100_SXM, "fp8"), 132, 1.83e9) == pytest.approx(8192)

    @pytest.mark.parametrize(
        "args", [(0.0, 1, 1.0), (1.0, 0, 1.0), (1.0, 1, 0.0), (-1.0, 1, 1.0), (1.0, -1, 1.0), (1.0, 1, -1.0)]
    )
    def test_bad_input(self, args):
        with pytest.raises(ValueError):
            flop_per_clock(*args)


class TestShareOfPeak:
    def test_against_the_rated_clock(self):
        assert share_of_peak(120.0, 4.0, TOY, "a") == pytest.approx(30.0 / 60.0)

    def test_against_the_running_clock(self):
        assert share_of_peak(120.0, 4.0, TOY, "a", 4.0) == pytest.approx(30.0 / 120.0)

    def test_can_exceed_one_when_the_card_runs_above_its_rated_clock(self):
        assert share_of_peak(48.2e12, 1.0, RTX_5060_TI, "bf16") == pytest.approx(1.017, abs=1e-3)
        assert share_of_peak(48.2e12, 1.0, RTX_5060_TI, "bf16", 2.67e9) == pytest.approx(0.979, abs=1e-3)

    def test_no_work_is_zero(self):
        assert share_of_peak(0.0, 1.0, TOY, "a") == 0.0

    @pytest.mark.parametrize(("flop", "seconds"), [(-1.0, 1.0), (1.0, 0.0), (1.0, -1.0)])
    def test_bad_input(self, flop, seconds):
        with pytest.raises(ValueError):
            share_of_peak(flop, seconds, TOY, "a")


class TestRoundToTf32:
    def test_matches_an_exact_reference(self):
        rng = np.random.default_rng(0)
        x = np.concatenate([rng.standard_normal(4000), np.exp(rng.uniform(-80, 80, 4000))]).astype(np.float32)
        x[::3] *= -1
        expected = np.array([tf32_reference(float(v)) for v in x], dtype=np.float32)
        np.testing.assert_array_equal(round_to_tf32(x), expected)

    def test_ties_go_to_the_even_mantissa(self):
        unit = 2.0**-10
        got = round_to_tf32([1 + 0.5 * unit, 1 + 1.5 * unit, 1 + 2.5 * unit, -(1 + 1.5 * unit)])
        np.testing.assert_array_equal(got, np.float32([1.0, 1 + 2 * unit, 1 + 2 * unit, -(1 + 2 * unit)]))

    def test_just_above_a_tie_rounds_up(self):
        assert round_to_tf32([1 + 2.0**-11 + 2.0**-23])[0] == np.float32(1 + 2.0**-10)

    def test_can_carry_into_the_exponent(self):
        assert round_to_tf32([np.nextafter(np.float32(2), np.float32(0))])[0] == 2.0

    def test_rounds_past_the_largest_value_to_infinity(self):
        top = np.finfo(np.float32).max
        np.testing.assert_array_equal(round_to_tf32([top, -top]), np.float32([np.inf, -np.inf]))

    def test_subnormals_follow_the_same_rule(self):
        smallest = 2.0**-149
        unit = 2**13 * smallest
        got = round_to_tf32([0.5 * unit, 1.5 * unit, -3.0 * unit, 2.25 * unit, smallest])
        np.testing.assert_array_equal(got, np.float32([0.0, 2 * unit, -3 * unit, 2 * unit, 0.0]))

    def test_special_values_stay(self):
        got = round_to_tf32(np.float32([np.inf, -np.inf, 0.0, -0.0, np.nan]))
        np.testing.assert_array_equal(got[:4], np.float32([np.inf, -np.inf, 0.0, 0.0]))
        assert np.signbit(got[3]) and not np.signbit(got[2]) and np.isnan(got[4])

    @pytest.mark.parametrize("bits", [0x7F800001, 0x7FFFFFFF, 0xFFFFFFFF])
    def test_nan_stays_nan_whatever_its_mantissa(self, bits):
        assert np.isnan(round_to_tf32(np.array([bits], dtype=np.uint32).view(np.float32))[0])

    def test_rounding_twice_changes_nothing(self):
        x = np.random.default_rng(1).standard_normal(1000).astype(np.float32)
        once = round_to_tf32(x)
        np.testing.assert_array_equal(round_to_tf32(once), once)

    def test_relative_error_is_at_most_half_a_step(self):
        x = np.random.default_rng(2).uniform(1, 1000, 5000).astype(np.float32)
        assert np.max(np.abs(round_to_tf32(x) / x.astype(np.float64) - 1)) <= 2.0**-11

    def test_keeps_shape_and_type(self):
        got = round_to_tf32(np.ones((2, 3)))
        assert got.shape == (2, 3) and got.dtype == np.float32
        assert round_to_tf32(1.0).shape == ()

    def test_does_not_change_its_input(self):
        x = np.random.default_rng(3).standard_normal(10).astype(np.float32)
        before = x.copy()
        round_to_tf32(x)
        np.testing.assert_array_equal(x, before)


class TestTiles:
    def test_matmul_flops(self):
        assert matmul_flops(2, 3, 5) == 60
        assert matmul_flops(3**12, 3**12, 3**12) == 2 * 3**36  # an exact integer, beyond 2**53

    def test_multiples_of_the_tile_cost_nothing_extra(self):
        assert tiled_matmul_flops(8, 12, 10, (4, 6, 5)) == matmul_flops(8, 12, 10)

    def test_each_dimension_has_its_own_tile(self):
        assert tiled_matmul_flops(5, 7, 9, (4, 6, 5)) == 2 * 8 * 12 * 10

    def test_one_element_too_many_costs_a_whole_tile(self):
        extra = tiled_matmul_flops(4097, 4096, 4096, (64, 64, 64)) / matmul_flops(4097, 4096, 4096)
        assert extra == pytest.approx(4160 / 4097)

    def test_padding_hurts_small_matrices_most(self):
        overheads = [tiled_matmul_flops(n, n, n, (64, 64, 64)) / matmul_flops(n, n, n) for n in (65, 1025, 4097)]
        assert overheads[0] == pytest.approx((128 / 65) ** 3)
        assert overheads == sorted(overheads, reverse=True)

    @pytest.mark.parametrize("sizes", [(0, 1, 1), (1, 0, 1), (1, 1, -1)])
    def test_bad_matrix(self, sizes):
        with pytest.raises(ValueError):
            matmul_flops(*sizes)
        with pytest.raises(ValueError):
            tiled_matmul_flops(*sizes, (1, 1, 1))

    @pytest.mark.parametrize("tile", [(4, 0, 4), (4, 4, -4)])
    def test_bad_tile(self, tile):
        with pytest.raises(ValueError):
            tiled_matmul_flops(4, 4, 4, tile)
