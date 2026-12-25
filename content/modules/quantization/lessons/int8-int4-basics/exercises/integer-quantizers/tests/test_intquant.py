import numpy as np
import pytest
from intquant import (
    Grid,
    bits_per_weight,
    code_matmul,
    dequantize,
    fit_grid,
    int8_matmul,
    outlier_columns,
    quantize,
    round_groups,
    smoothing_factors,
    split_matmul,
)


def rng(seed=0):
    return np.random.default_rng(seed)


def round_trip(x, bits, symmetric, axis):
    grid = fit_grid(x, bits, symmetric, axis)
    return dequantize(quantize(x, grid), grid)


def relative_error(approx, exact):
    return np.linalg.norm(approx - exact) / np.linalg.norm(exact)


def layer(seed=0, tokens=24, d_in=48, d_out=10):
    g = rng(seed)
    return g.normal(size=(tokens, d_in)), g.normal(scale=0.02, size=(d_out, d_in))


# ---------------------------------------------------------------- fit_grid, quantize, dequantize
def test_symmetric_grid_by_hand():
    x = np.array([0.31, -0.70, 0.04, 0.18])
    grid = fit_grid(x, 4, True, None)
    assert (grid.qmin, grid.qmax) == (-7, 7)
    np.testing.assert_allclose(grid.scale, 0.1)
    np.testing.assert_array_equal(quantize(x, grid), [3, -7, 0, 2])
    np.testing.assert_allclose(dequantize(quantize(x, grid), grid), [0.3, -0.7, 0.0, 0.2])


def test_affine_grid_by_hand():
    x = np.array([-0.32, 1.18, 0.42])
    grid = fit_grid(x, 4, False, None)
    assert (grid.qmin, grid.qmax) == (0, 15)
    np.testing.assert_allclose(grid.scale, 0.1)
    np.testing.assert_array_equal(grid.zero_point, [3])
    np.testing.assert_array_equal(quantize(x, grid), [0, 15, 7])


def test_affine_range_is_stretched_to_hold_zero():
    positive = fit_grid(np.array([2.0, 5.0]), 8, False, None)
    negative = fit_grid(np.array([-5.0, -2.0]), 8, False, None)
    np.testing.assert_allclose([positive.scale[0], negative.scale[0]], 5 / 255)
    assert positive.zero_point[0] == 0 and negative.zero_point[0] == 255


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_zero_is_represented_exactly(bits, symmetric):
    x = np.append(rng(bits).normal(loc=0.7, size=30), 0.0)
    assert round_trip(x, bits, symmetric, None)[-1] == 0.0


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_error_is_at_most_half_a_step(bits, symmetric):
    x = rng(1).normal(loc=0.4, size=(6, 200))
    grid = fit_grid(x, bits, symmetric, axis=1)
    error = np.abs(dequantize(quantize(x, grid), grid) - x)
    assert (error <= grid.scale * (0.5 + 1e-9)).all(), "some value is further than half a step from its code"


def test_codes_are_int32_inside_the_range_even_for_values_outside_the_fitted_data():
    grid = fit_grid(np.array([-1.0, 1.0]), 8, True, None)
    codes = quantize(np.array([-9.0, 9.0, 0.5]), grid)
    assert codes.dtype == np.int32
    np.testing.assert_array_equal(codes, [-127, 127, 64])


def test_ties_go_to_the_even_code_before_the_zero_point_is_added():
    grid = Grid(np.array([0.5]), np.array([3]), 0, 15)
    np.testing.assert_array_equal(quantize(np.array([0.25, 0.75, -0.25, 1.25]), grid), [3, 5, 3, 5])


def test_axis_selects_which_values_share_a_step():
    x = np.array([[1.0, -2.0, 0.5], [10.0, 4.0, -3.0]])
    assert fit_grid(x, 8, True, None).scale.shape == (1, 1)
    np.testing.assert_allclose(fit_grid(x, 8, True, 1).scale, [[2 / 127], [10 / 127]])
    np.testing.assert_allclose(fit_grid(x, 8, True, 0).scale, [[10 / 127, 4 / 127, 3 / 127]])


def test_all_zero_slice_gets_scale_one_and_stays_zero():
    x = np.array([[0.0, 0.0], [1.0, -3.0]])
    for symmetric in (True, False):
        grid = fit_grid(x, 4, symmetric, axis=1)
        assert grid.scale[0, 0] == 1.0
        np.testing.assert_array_equal(dequantize(quantize(x, grid), grid)[0], [0.0, 0.0])


def test_constant_slice_is_exact():
    for value in (3.5, -3.5):
        np.testing.assert_allclose(round_trip(np.full(5, value), 4, False, None), value)
        np.testing.assert_allclose(round_trip(np.full(5, value), 4, True, None), value)


def test_affine_wins_on_one_sided_data():
    x = np.abs(rng(2).normal(size=4000))
    symmetric = np.mean((round_trip(x, 4, True, None) - x) ** 2)
    affine = np.mean((round_trip(x, 4, False, None) - x) ** 2)
    assert 3.5 < symmetric / affine < 5.5, "15 levels over [0, max] against 7: the squared error differs by (15/7)**2"


@pytest.mark.parametrize("bits", [1, 9])
def test_unsupported_bits_raise(bits):
    with pytest.raises(ValueError):
        fit_grid(np.ones(3), bits, True, None)


@pytest.mark.parametrize("x", [np.array([]), np.array([1.0, np.nan]), np.array([np.inf, 1.0])])
def test_empty_or_non_finite_input_raises(x):
    with pytest.raises(ValueError):
        fit_grid(x, 8, True, None)


# ---------------------------------------------------------------- groups and storage
def test_each_group_has_its_own_step():
    weight = np.array([[0.7, -0.33, 7.0, 3.3], [70.0, 21.0, 0.07, -0.02]])
    expected = [[0.7, -0.3, 7.0, 3.0], [70.0, 20.0, 0.07, -0.02]]
    np.testing.assert_allclose(round_groups(weight, 4, 2, True), expected)


@pytest.mark.parametrize("symmetric", [True, False])
def test_groups_match_a_loop_over_slices(symmetric):
    weight = rng(3).normal(size=(5, 24))
    expected = np.empty_like(weight)
    for row in range(5):
        for start in range(0, 24, 8):
            expected[row, start : start + 8] = round_trip(weight[row, start : start + 8], 3, symmetric, None)
    np.testing.assert_allclose(round_groups(weight, 3, 8, symmetric), expected)


def test_a_large_weight_only_hurts_its_own_group():
    weight = rng(4).normal(size=(3, 32))
    spoiled = weight.copy()
    spoiled[1, 5] = 1000.0
    clean, dirty = round_groups(weight, 4, 8, True), round_groups(spoiled, 4, 8, True)
    changed = clean != dirty
    assert changed[1, :8].any()
    changed[1, :8] = False
    assert not changed.any()


@pytest.mark.parametrize("group_size", [0, 5, 64])
def test_group_size_must_divide_the_row(group_size):
    with pytest.raises(ValueError):
        round_groups(np.ones((2, 32)), 4, group_size, True)


def test_group_quantization_needs_a_matrix():
    with pytest.raises(ValueError):
        round_groups(np.ones(8), 4, 4, True)


def test_bits_per_weight_counts_steps_and_zero_points():
    assert bits_per_weight(4, 32, True, 16) == pytest.approx(4.5)
    assert bits_per_weight(4, 32, False, 16) == pytest.approx(4.625)
    assert bits_per_weight(4, 128, True, 16) == pytest.approx(4.125)
    assert bits_per_weight(2, 64, False, 32) == pytest.approx(2 + 34 / 64)
    with pytest.raises(ValueError):
        bits_per_weight(4, 0, True, 16)


# ---------------------------------------------------------------- integer products
def test_code_matmul_by_hand():
    product = code_matmul(np.array([[7, 0, 15]]), np.array([[3]]), np.array([[2, -5, 1], [0, 1, -1]]))
    np.testing.assert_array_equal(product, [[35, -15]])
    assert product.dtype == np.int32


def test_code_matmul_accepts_narrow_integer_types():
    g = rng(5)
    x = g.integers(0, 256, size=(7, 300), dtype=np.uint8)
    w = g.integers(-127, 128, size=(4, 300), dtype=np.int8)
    zero = g.integers(0, 256, size=(7, 1))
    expected = [
        [sum((int(a) - int(z)) * int(b) for a, b in zip(r, c, strict=True)) for c in w]
        for r, z in zip(x, zero[:, 0], strict=True)
    ]
    np.testing.assert_array_equal(code_matmul(x, zero, w), expected)


def test_code_matmul_takes_one_zero_point_for_all_tokens():
    g = rng(6)
    x, w = g.integers(0, 256, size=(5, 9)), g.integers(-7, 8, size=(3, 9))
    np.testing.assert_array_equal(code_matmul(x, np.array([[100]]), w), (x - 100) @ w.T)


def test_int32_overflow_raises_instead_of_wrapping():
    fits = 2**31 // 127**2
    row = np.full((1, fits), 127)
    assert code_matmul(row, np.zeros((1, 1), dtype=np.int64), row)[0, 0] == fits * 127**2
    longer = np.full((1, fits + 1), 127)
    with pytest.raises(ValueError):
        code_matmul(longer, np.zeros((1, 1), dtype=np.int64), longer)


@pytest.mark.parametrize(
    "x, zero, w",
    [
        ([[2**30, 2**30]], 2**30, [[1, 1]]),  # the product does not fit, the result (0) does
        ([[0, 0]], 2**30, [[-1, -1]]),  # the product (0) fits, the result does not
        ([[2**30, 2**30]], 0, [[-2, -1]]),  # too negative
        ([[2**30, 2**30]], 2**30, [[-2, -1]]),  # the product is too negative, the result (0) fits
    ],
)
def test_product_and_result_are_both_checked_on_both_sides(x, zero, w):
    with pytest.raises(ValueError):
        code_matmul(np.array(x), np.array([[zero]]), np.array(w))


def test_both_ends_of_int32_are_allowed():
    x, zero = np.array([[2**30, 2**30, 1]]), np.array([[0]])
    np.testing.assert_array_equal(code_matmul(x, zero, np.array([[1, 1, -1], [-1, -1, 0]])), [[2**31 - 1, -(2**31)]])


def test_int8_matmul_matches_dequantize_then_multiply():
    x, weight = layer()
    expected = round_trip(x, 8, True, 1) @ round_trip(weight, 8, True, 1).T
    np.testing.assert_allclose(int8_matmul(x, weight), expected, atol=1e-12)


def test_int8_matmul_is_close_to_the_float_product():
    x, weight = layer(7, tokens=40, d_in=256)
    assert relative_error(int8_matmul(x, weight), x @ weight.T) < 0.02


def test_one_token_does_not_change_another_tokens_result():
    x, weight = layer(8)
    louder = x.copy()
    louder[3] *= 1000
    before, after = int8_matmul(x, weight), int8_matmul(louder, weight)
    np.testing.assert_allclose(np.delete(after, 3, axis=0), np.delete(before, 3, axis=0))


@pytest.mark.parametrize("x_shape, w_shape", [((4, 6), (3, 5)), ((6,), (3, 6)), ((4, 6), (6,))])
def test_layer_shapes_are_checked(x_shape, w_shape):
    for product in (int8_matmul, lambda x, w: split_matmul(x, w, 6.0)):
        with pytest.raises(ValueError):
            product(np.ones(x_shape), np.ones(w_shape))


# ---------------------------------------------------------------- outlier columns
def test_outlier_columns_use_magnitude_and_a_strict_threshold():
    x = np.array([[0.0, 6.0, -7.0, 1.0], [6.5, -6.0, 0.0, 2.0]])
    np.testing.assert_array_equal(outlier_columns(x, 6.0), [0, 2])
    assert outlier_columns(x, 100.0).size == 0


def planted(factor=300.0):
    """The same float function as a plain layer: column 5 of x is multiplied, column 5 of weight divided."""
    x, weight = layer(9, tokens=32, d_in=64)
    x, weight = np.clip(x, -5, 5), weight.copy()
    x[:, 5] = 2.0 + 0.1 * x[:, 5]
    x[:, 5] *= factor
    weight[:, 5] /= factor
    return x, weight


def test_split_recovers_what_one_outlier_column_destroys():
    x, weight = planted()
    exact = x @ weight.T
    assert relative_error(int8_matmul(x, weight), exact) > 0.2
    assert relative_error(split_matmul(x, weight, 6.0), exact) < 0.02


def test_split_is_float_on_outliers_plus_int8_on_the_rest():
    x, weight = planted()
    keep = np.arange(64) != 5
    expected = np.outer(x[:, 5], weight[:, 5]) + int8_matmul(x[:, keep], weight[:, keep])
    np.testing.assert_allclose(split_matmul(x, weight, 6.0), expected, atol=1e-12)


def test_weight_step_ignores_the_outlier_column_too():
    x, weight = planted()
    weight[:, 5] = 50.0
    exact = x @ weight.T
    rest = np.delete(x, 5, axis=1) @ np.delete(weight, 5, axis=1).T
    assert np.abs(split_matmul(x, weight, 6.0) - exact).max() < 0.05 * np.abs(rest).max()


def test_split_without_outliers_is_int8_and_with_only_outliers_is_float():
    x, weight = layer(10)
    np.testing.assert_allclose(split_matmul(x, weight, np.inf), int8_matmul(x, weight), atol=1e-12)
    np.testing.assert_allclose(split_matmul(np.abs(x) + 1, weight, 0.5), (np.abs(x) + 1) @ weight.T, atol=1e-12)


def test_threshold_zero_sends_every_nonzero_column_to_the_float_product():
    x, weight = layer(13)
    np.testing.assert_allclose(split_matmul(x, weight, 0.0), x @ weight.T, atol=1e-12)


@pytest.mark.parametrize("threshold", [-1.0, np.nan])
def test_bad_threshold_raises(threshold):
    x, weight = layer()
    with pytest.raises(ValueError):
        split_matmul(x, weight, threshold)


# ---------------------------------------------------------------- smoothing
def test_smoothing_factors_by_hand():
    x_max, w_max = np.array([16.0, 1.0, 9.0]), np.array([0.25, 1.0, 1.0])
    np.testing.assert_allclose(smoothing_factors(x_max, w_max, 0.5), [8.0, 1.0, 3.0])
    np.testing.assert_allclose(smoothing_factors(x_max, w_max, 1.0), x_max)
    np.testing.assert_allclose(smoothing_factors(x_max, w_max, 0.0), 1 / w_max)


def test_half_strength_gives_both_sides_the_same_maximum():
    x_max, w_max = np.exp(rng(11).normal(size=20)), np.exp(rng(12).normal(size=20))
    factors = smoothing_factors(x_max, w_max, 0.5)
    np.testing.assert_allclose(x_max / factors, w_max * factors)


def test_channels_that_are_never_used_keep_factor_one():
    factors = smoothing_factors(np.array([0.0, 4.0, 4.0]), np.array([1.0, 0.0, 1.0]), 0.5)
    np.testing.assert_allclose(factors, [1.0, 1.0, 2.0])


def test_smoothing_keeps_the_function_and_removes_the_outlier():
    x, weight = planted()
    exact = x @ weight.T
    factors = smoothing_factors(np.abs(x).max(axis=0), np.abs(weight).max(axis=0), 0.5)
    np.testing.assert_allclose((x / factors) @ (weight * factors).T, exact, atol=1e-12)
    assert relative_error(int8_matmul(x / factors, weight * factors), exact) < 0.03


@pytest.mark.parametrize(
    "x_max, w_max, strength",
    [
        ([1.0], [1.0], -0.1),
        ([1.0], [1.0], 1.1),
        ([1.0, 2.0], [1.0], 0.5),
        ([-1.0], [1.0], 0.5),
        ([1.0], [-1.0], 0.5),
        ([1.0], [1.0], np.nan),
        ([[1.0]], [[1.0]], 0.5),
    ],
)
def test_bad_smoothing_input_raises(x_max, w_max, strength):
    with pytest.raises(ValueError):
        smoothing_factors(np.array(x_max), np.array(w_max), strength)


# ---------------------------------------------------------------- contracts
def test_inputs_are_not_modified():
    x, weight = planted()
    x_before, weight_before = x.copy(), weight.copy()
    grid = fit_grid(x, 8, False, axis=1)
    assert isinstance(grid, Grid)
    dequantize(quantize(x, grid), grid)
    round_groups(weight, 4, 8, False)
    int8_matmul(x, weight)
    split_matmul(x, weight, 6.0)
    np.testing.assert_array_equal(x, x_before)
    np.testing.assert_array_equal(weight, weight_before)
