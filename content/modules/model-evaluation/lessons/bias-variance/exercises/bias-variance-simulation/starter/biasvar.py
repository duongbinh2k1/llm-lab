"""Measure bias², variance and noise by simulation, and compute learning and validation curves."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

# fit_predict(x_train, y_train, x_test) -> predictions at x_test
FitPredict = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
MIN_REPEATS = 2


@dataclass(frozen=True)
class BiasVariance:
    bias_sq: float  # mean over test points of (mean prediction - f)²
    variance: float  # mean over test points of the variance of the prediction across training sets (ddof=0)
    noise: float  # noise_sd²
    expected_mse: float  # bias_sq + variance + noise


@dataclass(frozen=True)
class Curve:
    values: np.ndarray  # training sizes (learning curve) or parameter values (validation curve)
    train_mse: np.ndarray
    val_mse: np.ndarray


def as_1d(name: str, values: object) -> np.ndarray:
    """A finite, non-empty 1-D float64 copy; ValueError otherwise."""
    arr = np.array(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite, non-empty 1-D array")
    return arr


def mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((np.asarray(pred) - target) ** 2))


def polynomial_fit_predict(degree: int) -> FitPredict:
    """A FitPredict that fits sum_{j=0..degree} c_j x^j by least squares (np.linalg.lstsq on the increasing-power
    Vandermonde matrix, so an underdetermined fit gives the minimum-norm coefficients). ValueError if degree < 0.
    """
    raise NotImplementedError


def knn_fit_predict(k: int) -> FitPredict:
    """A FitPredict that predicts the mean y of the k training points nearest to each test point (distance |x - x_i|,
    ties broken by the lower training index). ValueError if k < 1, and from the returned function if k > n_train.
    """
    raise NotImplementedError


def simulate_predictions(
    fit_predict: FitPredict,
    x_train: object,
    f_train: object,
    x_test: object,
    noise_sd: float,
    n_repeats: int,
    seed: int,
) -> np.ndarray:
    """Predictions at x_test for n_repeats training sets on the fixed inputs x_train, shape (n_repeats, len(x_test)).
    One rng = np.random.default_rng(seed); repeat r draws y = f_train + noise_sd * rng.standard_normal(len(x_train))
    and stores fit_predict(x_train, y, x_test). ValueError for n_repeats < 2, noise_sd < 0, or x_train and f_train of
    different lengths.
    """
    raise NotImplementedError


def decompose(predictions: object, f_test: object, noise_sd: float) -> BiasVariance:
    """Bias², variance and noise of predictions (n_repeats, m) against the true values f_test (m,). bias_sq is the
    mean over test points of (mean over repeats - f_test)², variance the mean over test points of the variance over
    repeats (ddof=0), noise = noise_sd². ValueError for mismatched shapes, fewer than 2 repeats, non-finite
    predictions or noise_sd < 0.
    """
    raise NotImplementedError


def learning_curve(
    fit_predict: FitPredict, x_train: object, y_train: object, x_val: object, y_val: object, sizes: Sequence[int]
) -> Curve:
    """For each size m: fit on the first m training rows, return MSE on those m rows and on the validation set.
    ValueError for inputs and targets of different lengths, and unless sizes is a non-empty, strictly increasing
    sequence of integers in [1, len(x_train)].
    """
    raise NotImplementedError


def validation_curve(
    make_fit_predict: Callable[[int], FitPredict],
    params: Sequence[int],
    x_train: object,
    y_train: object,
    x_val: object,
    y_val: object,
) -> Curve:
    """For each parameter value v (e.g. a degree or k): fit make_fit_predict(v) on all training rows and return MSE on
    the training rows and on the validation set. ValueError for an empty params or mismatched lengths.
    """
    raise NotImplementedError
