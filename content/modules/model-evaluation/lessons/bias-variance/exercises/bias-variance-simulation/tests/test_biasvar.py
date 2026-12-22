import numpy as np
import pytest
from biasvar import (
    BiasVariance,
    Curve,
    decompose,
    knn_fit_predict,
    learning_curve,
    polynomial_fit_predict,
    simulate_predictions,
    validation_curve,
)

SIGMA = 0.2
X_TRAIN = np.linspace(0, 1, 20)
X_TEST = np.linspace(0, 1, 101)


def f(x):
    return np.sin(2 * np.pi * x)


def noisy(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    return x, f(x) + SIGMA * rng.standard_normal(n)


def mean_predictor(x_train, y_train, x_test):
    return np.full(len(x_test), np.mean(y_train))


class TestPolynomial:
    @pytest.mark.parametrize("degree", [0, 1, 3, 6])
    def test_matches_polyfit(self, degree):
        x, y = noisy(0, 30)
        got = polynomial_fit_predict(degree)(x, y, X_TEST)
        np.testing.assert_allclose(got, np.polyval(np.polyfit(x, y, degree), X_TEST), atol=1e-8)

    def test_underdetermined_fit_interpolates_with_minimum_norm(self):
        x, y = noisy(1, 4)
        fp = polynomial_fit_predict(6)
        np.testing.assert_allclose(fp(x, y, x), y, atol=1e-9)
        design = np.vander(x, 7, increasing=True)
        np.testing.assert_allclose(fp(x, y, X_TEST), np.vander(X_TEST, 7, increasing=True) @ np.linalg.pinv(design) @ y)

    def test_rejects_negative_degree(self):
        with pytest.raises(ValueError):
            polynomial_fit_predict(-1)


class TestKnn:
    def test_averages_the_k_nearest_with_ties_to_the_lower_index(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([10.0, 20.0, 30.0, 40.0])
        # 1.5 is equally far from 1 and 2: k=1 takes index 1; k=3 takes 1, 2 then 0 (dist 1.5) before 3 (dist 1.5)
        np.testing.assert_allclose(knn_fit_predict(1)(x, y, np.array([1.5])), [20.0])
        np.testing.assert_allclose(knn_fit_predict(3)(x, y, np.array([1.5])), [20.0])
        np.testing.assert_allclose(knn_fit_predict(2)(x, y, np.array([-5.0, 2.9])), [15.0, 35.0])

    def test_k_equal_n_predicts_the_mean(self):
        x, y = noisy(2, 15)
        np.testing.assert_allclose(knn_fit_predict(15)(x, y, X_TEST), np.full(X_TEST.size, y.mean()))

    def test_rejects_bad_k(self):
        with pytest.raises(ValueError):
            knn_fit_predict(0)
        with pytest.raises(ValueError):
            knn_fit_predict(5)(np.arange(3.0), np.arange(3.0), np.arange(2.0))


class TestSimulate:
    def test_follows_the_specified_noise_draws(self):
        fp = polynomial_fit_predict(3)
        got = simulate_predictions(fp, X_TRAIN, f(X_TRAIN), X_TEST, SIGMA, 5, seed=7)
        rng = np.random.default_rng(7)
        want = np.array([fp(X_TRAIN, f(X_TRAIN) + SIGMA * rng.standard_normal(20), X_TEST) for _ in range(5)])
        assert got.shape == (5, 101)
        np.testing.assert_allclose(got, want)

    def test_zero_noise_gives_identical_rows(self):
        got = simulate_predictions(knn_fit_predict(3), X_TRAIN, f(X_TRAIN), X_TEST, 0.0, 4, seed=0)
        assert np.ptp(got, axis=0).max() == 0

    @pytest.mark.parametrize(
        ("f_train", "noise_sd", "n_repeats"), [(np.zeros(19), 0.1, 5), (np.zeros(20), -0.1, 5), (np.zeros(20), 0.1, 1)]
    )
    def test_rejects_bad_settings(self, f_train, noise_sd, n_repeats):
        with pytest.raises(ValueError):
            simulate_predictions(mean_predictor, X_TRAIN, f_train, X_TEST, noise_sd, n_repeats, seed=0)


class TestDecompose:
    def test_hand_example(self):
        preds = np.array([[1.0, 2.0], [3.0, 2.0]])
        got = decompose(preds, np.array([1.0, 1.0]), 0.5)
        assert isinstance(got, BiasVariance)
        # mean predictions (2, 2): bias² = mean(1, 1) = 1; variances (1, 0): mean 0.5
        assert (got.bias_sq, got.variance, got.noise, got.expected_mse) == pytest.approx((1.0, 0.5, 0.25, 1.75))

    def test_bias_plus_variance_is_the_mean_squared_error_to_the_truth(self):
        preds = simulate_predictions(polynomial_fit_predict(5), X_TRAIN, f(X_TRAIN), X_TEST, SIGMA, 200, seed=1)
        got = decompose(preds, f(X_TEST), SIGMA)
        assert got.bias_sq + got.variance == pytest.approx(np.mean((preds - f(X_TEST)) ** 2), rel=1e-12)
        assert got.expected_mse == pytest.approx(got.bias_sq + got.variance + SIGMA**2)

    def test_expected_mse_matches_error_on_fresh_noisy_targets(self):
        preds = simulate_predictions(knn_fit_predict(5), X_TRAIN, f(X_TRAIN), X_TEST, SIGMA, 3000, seed=2)
        got = decompose(preds, f(X_TEST), SIGMA)
        targets = f(X_TEST) + SIGMA * np.random.default_rng(3).standard_normal(preds.shape)
        assert np.mean((preds - targets) ** 2) == pytest.approx(got.expected_mse, rel=0.02)

    def test_mean_predictor_has_variance_sigma_squared_over_n(self):
        preds = simulate_predictions(mean_predictor, X_TRAIN, f(X_TRAIN), X_TEST, SIGMA, 4000, seed=4)
        got = decompose(preds, f(X_TEST), SIGMA)
        assert got.variance == pytest.approx(SIGMA**2 / 20, rel=0.06)
        assert got.bias_sq == pytest.approx(np.mean((f(X_TRAIN).mean() - f(X_TEST)) ** 2), rel=0.01)

    @pytest.mark.parametrize("degree", [1, 4, 9])
    def test_least_squares_variance_at_the_training_points_is_sigma_squared_p_over_n(self, degree):
        cubic = 0.5 * X_TRAIN - X_TRAIN**2  # exactly representable from degree 2 up, so bias is zero there
        preds = simulate_predictions(polynomial_fit_predict(degree), X_TRAIN, cubic, X_TRAIN, SIGMA, 3000, seed=5)
        got = decompose(preds, cubic, SIGMA)
        assert got.variance == pytest.approx(SIGMA**2 * (degree + 1) / 20, rel=0.06)
        if degree >= 2:
            assert got.bias_sq < 1e-4

    @pytest.mark.parametrize("k", [1, 4, 10])
    def test_knn_variance_at_distinct_training_points_is_sigma_squared_over_k(self, k):
        preds = simulate_predictions(knn_fit_predict(k), X_TRAIN, f(X_TRAIN), X_TRAIN, SIGMA, 3000, seed=6)
        assert decompose(preds, f(X_TRAIN), SIGMA).variance == pytest.approx(SIGMA**2 / k, rel=0.06)

    def test_capacity_trades_bias_for_variance(self):
        results = []
        for degree in (1, 3, 9):
            preds = simulate_predictions(polynomial_fit_predict(degree), X_TRAIN, f(X_TRAIN), X_TEST, SIGMA, 500, 8)
            results.append(decompose(preds, f(X_TEST), SIGMA))
        assert results[0].bias_sq > results[1].bias_sq > results[2].bias_sq
        assert results[0].variance < results[1].variance < results[2].variance
        assert results[1].expected_mse < min(results[0].expected_mse, results[2].expected_mse)

    @pytest.mark.parametrize(
        ("preds", "f_test", "noise_sd"),
        [
            (np.zeros((1, 3)), np.zeros(3), 0.1),
            (np.zeros((4, 3)), np.zeros(2), 0.1),
            (np.zeros((4, 3)), np.zeros(3), -1),
        ],
    )
    def test_rejects_bad_input(self, preds, f_test, noise_sd):
        with pytest.raises(ValueError):
            decompose(preds, f_test, noise_sd)


class TestLearningCurve:
    def test_matches_fits_on_prefixes(self):
        x, y = noisy(9, 60)
        xv, yv = noisy(10, 200)
        fp = polynomial_fit_predict(3)
        curve = learning_curve(fp, x, y, xv, yv, [5, 10, 30, 60])
        assert isinstance(curve, Curve)
        np.testing.assert_array_equal(curve.values, [5, 10, 30, 60])
        for size, tr, va in zip(curve.values, curve.train_mse, curve.val_mse, strict=True):
            assert tr == pytest.approx(np.mean((fp(x[:size], y[:size], x[:size]) - y[:size]) ** 2))
            assert va == pytest.approx(np.mean((fp(x[:size], y[:size], xv) - yv) ** 2))

    def test_gap_closes_as_data_grows(self):
        x, y = noisy(11, 2000)
        xv, yv = noisy(12, 2000)
        curve = learning_curve(polynomial_fit_predict(5), x, y, xv, yv, [10, 100, 2000])
        gaps = curve.val_mse - curve.train_mse
        assert gaps[0] > gaps[1] > abs(gaps[2]) and abs(gaps[2]) < 0.005
        assert curve.train_mse[0] < SIGMA**2 < curve.val_mse[0]

    @pytest.mark.parametrize("sizes", [[], [0, 5], [5, 5], [10, 5], [5, 61], [2.5]])
    def test_rejects_bad_sizes(self, sizes):
        x, y = noisy(13, 60)
        with pytest.raises(ValueError):
            learning_curve(polynomial_fit_predict(1), x, y, x, y, sizes)


class TestValidationCurve:
    def test_matches_one_fit_per_parameter(self):
        x, y = noisy(14, 40)
        xv, yv = noisy(15, 300)
        curve = validation_curve(polynomial_fit_predict, [1, 3, 12], x, y, xv, yv)
        for degree, tr, va in zip([1, 3, 12], curve.train_mse, curve.val_mse, strict=True):
            fp = polynomial_fit_predict(degree)
            assert tr == pytest.approx(np.mean((fp(x, y, x) - y) ** 2))
            assert va == pytest.approx(np.mean((fp(x, y, xv) - yv) ** 2))
        assert np.all(np.diff(curve.train_mse) < 0)
        assert curve.val_mse[1] < curve.val_mse[0]

    def test_knn_training_error_is_zero_at_k_one(self):
        x, y = noisy(16, 50)
        curve = validation_curve(knn_fit_predict, [1, 5, 25], x, y, x, y)
        assert curve.train_mse[0] == 0.0 and np.all(np.diff(curve.train_mse) > 0)

    def test_rejects_empty_params(self):
        x, y = noisy(17, 10)
        with pytest.raises(ValueError):
            validation_curve(knn_fit_predict, [], x, y, x, y)


def test_functions_do_not_modify_their_inputs():
    x, y = noisy(18, 30)
    xv, yv = noisy(19, 30)
    f_train, preds = f(x), np.random.default_rng(20).normal(size=(5, 30))
    copies = [a.copy() for a in (x, y, xv, yv, f_train, preds)]
    simulate_predictions(knn_fit_predict(3), x, f_train, xv, SIGMA, 3, seed=0)
    decompose(preds, f_train, SIGMA)
    learning_curve(polynomial_fit_predict(2), x, y, xv, yv, [10, 30])
    validation_curve(knn_fit_predict, [1, 3], x, y, xv, yv)
    for original, copy in zip((x, y, xv, yv, f_train, preds), copies, strict=True):
        np.testing.assert_array_equal(original, copy)


def test_rejects_non_finite_predictions():
    with pytest.raises(ValueError):
        decompose(np.array([[0.0, np.nan], [1.0, 2.0]]), np.zeros(2), 0.1)


def test_knn_ties_on_a_regular_grid_take_lower_indices():
    x = np.arange(40.0)  # integer spacing: tied distances are exactly equal
    y = x**2
    # at each training point the 2nd and 3rd neighbours are equally far on both sides: the lower index comes first
    got = knn_fit_predict(2)(x, y, x[1:-1])
    np.testing.assert_allclose(got, (y[1:-1] + y[:-2]) / 2)


def test_learning_curve_rejects_mismatched_lengths():
    x = np.linspace(0, 1, 10)
    with pytest.raises(ValueError):
        learning_curve(polynomial_fit_predict(1), x, np.zeros(9), x, np.zeros(10), [5])


def test_validation_curve_reports_params_as_values():
    x = np.linspace(0, 1, 10)
    curve = validation_curve(knn_fit_predict, [1, 3], x, x, x, x)
    np.testing.assert_array_equal(curve.values, [1, 3])
