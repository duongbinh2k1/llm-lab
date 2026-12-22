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
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")

    def fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
        design = np.vander(np.asarray(x_train, dtype=np.float64), degree + 1, increasing=True)
        coef = np.linalg.lstsq(design, np.asarray(y_train, dtype=np.float64), rcond=None)[0]
        return np.vander(np.asarray(x_test, dtype=np.float64), degree + 1, increasing=True) @ coef

    return fit_predict


def knn_fit_predict(k: int) -> FitPredict:
    """A FitPredict that predicts the mean y of the k training points nearest to each test point (distance |x - x_i|,
    ties broken by the lower training index). ValueError if k < 1, and from the returned function if k > n_train.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    def fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
        x_train = np.asarray(x_train, dtype=np.float64)
        if k > x_train.size:
            raise ValueError(f"k={k} exceeds the {x_train.size} training points")
        distance = np.abs(np.asarray(x_test, dtype=np.float64)[:, None] - x_train[None, :])
        nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
        return np.asarray(y_train, dtype=np.float64)[nearest].mean(axis=1)

    return fit_predict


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
    x_tr, f_tr, x_te = as_1d("x_train", x_train), as_1d("f_train", f_train), as_1d("x_test", x_test)
    if x_tr.shape != f_tr.shape:
        raise ValueError("x_train and f_train must have the same length")
    if n_repeats < MIN_REPEATS or noise_sd < 0:
        raise ValueError("need n_repeats >= 2 and noise_sd >= 0")
    rng = np.random.default_rng(seed)
    predictions = np.empty((n_repeats, x_te.size))
    for r in range(n_repeats):
        y = f_tr + noise_sd * rng.standard_normal(x_tr.size)
        predictions[r] = fit_predict(x_tr, y, x_te)
    return predictions


def decompose(predictions: object, f_test: object, noise_sd: float) -> BiasVariance:
    """Bias², variance and noise of predictions (n_repeats, m) against the true values f_test (m,). bias_sq is the
    mean over test points of (mean over repeats - f_test)², variance the mean over test points of the variance over
    repeats (ddof=0), noise = noise_sd². ValueError for mismatched shapes, fewer than 2 repeats, non-finite
    predictions or noise_sd < 0.
    """
    p = np.array(predictions, dtype=np.float64)
    f = as_1d("f_test", f_test)
    if p.ndim != 2 or p.shape[0] < MIN_REPEATS or p.shape[1] != f.size or not np.isfinite(p).all():
        raise ValueError(f"predictions must be finite with shape (>=2, {f.size}), got {p.shape}")
    if noise_sd < 0:
        raise ValueError("noise_sd must be >= 0")
    bias_sq = float(np.mean((p.mean(axis=0) - f) ** 2))
    variance = float(np.mean(p.var(axis=0)))
    noise = float(noise_sd**2)
    return BiasVariance(bias_sq, variance, noise, bias_sq + variance + noise)


def learning_curve(
    fit_predict: FitPredict, x_train: object, y_train: object, x_val: object, y_val: object, sizes: Sequence[int]
) -> Curve:
    """For each size m: fit on the first m training rows, return MSE on those m rows and on the validation set.
    ValueError for inputs and targets of different lengths, and unless sizes is a non-empty, strictly increasing
    sequence of integers in [1, len(x_train)].
    """
    x_tr, y_tr = as_1d("x_train", x_train), as_1d("y_train", y_train)
    x_va, y_va = as_1d("x_val", x_val), as_1d("y_val", y_val)
    if x_tr.shape != y_tr.shape or x_va.shape != y_va.shape:
        raise ValueError("inputs and targets must have matching lengths")
    m = np.array(sizes)
    if m.ndim != 1 or m.size == 0 or not np.issubdtype(m.dtype, np.integer):
        raise ValueError("sizes must be a non-empty 1-D sequence of integers")
    if m[0] < 1 or m[-1] > x_tr.size or (np.diff(m) <= 0).any():
        raise ValueError(f"sizes must increase strictly within [1, {x_tr.size}]")
    train_mse, val_mse = np.empty(m.size), np.empty(m.size)
    for i, size in enumerate(m):
        xs, ys = x_tr[:size], y_tr[:size]
        train_mse[i] = mse(fit_predict(xs, ys, xs), ys)
        val_mse[i] = mse(fit_predict(xs, ys, x_va), y_va)
    return Curve(m, train_mse, val_mse)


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
    x_tr, y_tr = as_1d("x_train", x_train), as_1d("y_train", y_train)
    x_va, y_va = as_1d("x_val", x_val), as_1d("y_val", y_val)
    if x_tr.shape != y_tr.shape or x_va.shape != y_va.shape:
        raise ValueError("inputs and targets must have matching lengths")
    values = np.array(params)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("params must be a non-empty 1-D sequence")
    train_mse, val_mse = np.empty(values.size), np.empty(values.size)
    for i, value in enumerate(values.tolist()):
        fit_predict = make_fit_predict(value)
        train_mse[i] = mse(fit_predict(x_tr, y_tr, x_tr), y_tr)
        val_mse[i] = mse(fit_predict(x_tr, y_tr, x_va), y_va)
    return Curve(values, train_mse, val_mse)
