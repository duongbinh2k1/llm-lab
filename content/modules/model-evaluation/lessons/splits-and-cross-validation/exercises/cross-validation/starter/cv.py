"""K-fold, stratified, group and time-series split generators, cross-validated ridge, and nested cross-validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_FOLDS = 2
RANK_TOL = 1e-12  # singular values <= RANK_TOL * s_max count as zero


@dataclass(frozen=True)
class Split:
    train: np.ndarray  # sorted row indices used for fitting
    test: np.ndarray  # sorted row indices used for scoring


@dataclass(frozen=True)
class CVScore:
    fold_mse: np.ndarray  # one test MSE per split, in split order
    mean: float  # plain mean of fold_mse
    se: float  # std(fold_mse, ddof=1) / sqrt(number of splits)


@dataclass(frozen=True)
class NestedCVResult:
    outer_mse: np.ndarray  # test MSE of each outer fold
    chosen_lambdas: np.ndarray  # lambda selected by the inner loop of each outer fold
    mean: float  # plain mean of outer_mse


@dataclass(frozen=True)
class RidgeModel:
    coef: np.ndarray
    intercept: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) @ self.coef + self.intercept


def as_xy(X: object, y: object) -> tuple[np.ndarray, np.ndarray]:
    """Float64 copies of a finite (n, p) matrix with n >= 2 and a finite length-n vector; ValueError otherwise."""
    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0] or X.shape[0] < 2:
        raise ValueError(f"need X of shape (n, p) and y of shape (n,) with n >= 2, got {X.shape} and {y.shape}")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite")
    return X, y


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> RidgeModel:
    """Minimizer of ||y - X w - b||² + lam ||w||² with an unpenalized intercept, using only the rows it is given.

    Solved from one SVD of the centered X, like ridge_path in the regularization lesson:
    w = V diag(s / (s² + lam)) Uᵀ (y - ȳ). A zero singular value (below RANK_TOL * s_max) contributes nothing, so
    lam = 0 gives the minimum-norm least-squares solution.
    """
    x_mean, y_mean = X.mean(axis=0), y.mean()
    u, s, vt = np.linalg.svd(X - x_mean, full_matrices=False)
    s = np.where(s > RANK_TOL * s.max(initial=0.0), s, 0.0)
    denom = s**2 + lam
    d = np.divide(s, denom, out=np.zeros_like(denom), where=s > 0)
    coef = vt.T @ (d * (u.T @ (y - y_mean)))
    return RidgeModel(coef, float(y_mean - x_mean @ coef))


def _split_from_test(n: int, test: np.ndarray) -> Split:
    mask = np.zeros(n, dtype=bool)
    mask[test] = True
    return Split(train=np.flatnonzero(~mask), test=np.flatnonzero(mask))


def kfold_splits(n: int, k: int, seed: int | None = None) -> list[Split]:
    """k folds of range(n). Order rows as arange(n) (seed None) or np.random.default_rng(seed).permutation(n).

    The first n % k folds hold n // k + 1 consecutive rows of that order, the rest n // k. Fold i is the test set of
    split i; every other row is its training set. ValueError unless 2 <= k <= n.
    """
    raise NotImplementedError


def stratified_kfold_splits(y: object, k: int, seed: int | None = None) -> list[Split]:
    """k folds in which every class is spread as evenly as possible.

    Take the classes in sorted order (np.unique); list each class's row indices ascending, or, when seed is given,
    as rng.permutation of that list with one rng = np.random.default_rng(seed) used class after class. Concatenate the
    lists in class order; the element at position i of the concatenation goes to fold i % k. ValueError unless y is
    1-D, k >= 2 and every class has at least k rows.
    """
    raise NotImplementedError


def group_kfold_splits(groups: object, k: int) -> list[Split]:
    """k folds that never split a group. Visit groups by size descending (ties: smaller group label first) and put each
    into the fold with the fewest rows so far (ties: lowest fold index). ValueError unless groups is 1-D, k >= 2 and
    there are at least k distinct groups.
    """
    raise NotImplementedError


def time_series_splits(n: int, n_splits: int, gap: int = 0) -> list[Split]:
    """Forward-chaining splits of n time-ordered rows. test_size = n // (n_splits + 1); split i (0-based) tests rows
    [start, start + test_size) with start = n - (n_splits - i) * test_size and trains on rows [0, start - gap).
    ValueError when n_splits < 1, gap < 0, test_size < 1 or the first training set would be empty.
    """
    raise NotImplementedError


def _check_splits(splits: list[Split], n: int) -> None:
    if len(splits) < MIN_FOLDS:
        raise ValueError("need at least 2 splits")
    for split in splits:
        train, test = np.asarray(split.train), np.asarray(split.test)
        if train.size == 0 or test.size == 0:
            raise ValueError("every split needs non-empty train and test sets")
        both = np.concatenate([train, test])
        if both.min() < 0 or both.max() >= n:
            raise ValueError("split index out of range")
        if np.intersect1d(train, test).size:
            raise ValueError("train and test of a split overlap")


def cross_val_mse(X: object, y: object, splits: list[Split], lam: float) -> CVScore:
    """For each split: fit_ridge on the train rows only, MSE on the test rows. ValueError for fewer than 2 splits, an
    empty train or test set, an index outside [0, n), overlapping train and test, or lam < 0.
    """
    raise NotImplementedError


def select_lambda(X: object, y: object, splits: list[Split], lambdas: object) -> tuple[float, np.ndarray]:
    """(the lambda with the smallest mean CV MSE, mean CV MSE of every lambda). Ties go to the earliest lambda in the
    given order. ValueError for an empty or non 1-D lambdas, or any lambda < 0.
    """
    raise NotImplementedError


def nested_cv_mse(
    X: object, y: object, lambdas: object, outer_k: int, inner_k: int, seed: int | None = None
) -> NestedCVResult:
    """Honest error of "pick lambda by CV, then fit". Outer splits = kfold_splits(n, outer_k, seed). For each outer
    split, the inner splits are kfold_splits(len(train), inner_k, seed) over the rows of the outer training set (indices
    into X[train]); select_lambda on them, refit fit_ridge on the whole outer training set with that lambda, and score
    MSE on the outer test rows.
    """
    raise NotImplementedError
