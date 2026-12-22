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
    if not MIN_FOLDS <= k <= n:
        raise ValueError(f"need 2 <= k <= n, got k={k}, n={n}")
    order = np.arange(n) if seed is None else np.random.default_rng(seed).permutation(n)
    sizes = np.full(k, n // k)
    sizes[: n % k] += 1
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    return [_split_from_test(n, order[bounds[i] : bounds[i + 1]]) for i in range(k)]


def stratified_kfold_splits(y: object, k: int, seed: int | None = None) -> list[Split]:
    """k folds in which every class is spread as evenly as possible.

    Take the classes in sorted order (np.unique); list each class's row indices ascending, or, when seed is given,
    as rng.permutation of that list with one rng = np.random.default_rng(seed) used class after class. Concatenate the
    lists in class order; the element at position i of the concatenation goes to fold i % k. ValueError unless y is
    1-D, k >= 2 and every class has at least k rows.
    """
    labels = np.array(y)
    if labels.ndim != 1 or k < MIN_FOLDS:
        raise ValueError("need a 1-D y and k >= 2")
    classes, counts = np.unique(labels, return_counts=True)
    if counts.min() < k:
        raise ValueError(f"every class needs at least k={k} rows, smallest has {counts.min()}")
    rng = None if seed is None else np.random.default_rng(seed)
    per_class = [np.flatnonzero(labels == c) for c in classes]
    if rng is not None:
        per_class = [rng.permutation(rows) for rows in per_class]
    dealt = np.concatenate(per_class)
    fold_of = np.empty(labels.size, dtype=np.int64)
    fold_of[dealt] = np.arange(labels.size) % k
    return [_split_from_test(labels.size, np.flatnonzero(fold_of == i)) for i in range(k)]


def group_kfold_splits(groups: object, k: int) -> list[Split]:
    """k folds that never split a group. Visit groups by size descending (ties: smaller group label first) and put each
    into the fold with the fewest rows so far (ties: lowest fold index). ValueError unless groups is 1-D, k >= 2 and
    there are at least k distinct groups.
    """
    labels = np.array(groups)
    if labels.ndim != 1 or k < MIN_FOLDS:
        raise ValueError("need a 1-D groups array and k >= 2")
    names, inverse, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    if names.size < k:
        raise ValueError(f"need at least k={k} distinct groups, got {names.size}")
    fold_rows = np.zeros(k, dtype=np.int64)
    fold_of_group = np.empty(names.size, dtype=np.int64)
    for g in np.argsort(-sizes, kind="stable"):
        target = int(np.argmin(fold_rows))
        fold_of_group[g] = target
        fold_rows[target] += sizes[g]
    fold_of = fold_of_group[inverse]
    return [_split_from_test(labels.size, np.flatnonzero(fold_of == i)) for i in range(k)]


def time_series_splits(n: int, n_splits: int, gap: int = 0) -> list[Split]:
    """Forward-chaining splits of n time-ordered rows. test_size = n // (n_splits + 1); split i (0-based) tests rows
    [start, start + test_size) with start = n - (n_splits - i) * test_size and trains on rows [0, start - gap).
    ValueError when n_splits < 1, gap < 0, test_size < 1 or the first training set would be empty.
    """
    if n_splits < 1 or gap < 0:
        raise ValueError("need n_splits >= 1 and gap >= 0")
    test_size = n // (n_splits + 1)
    first_start = n - n_splits * test_size
    if test_size < 1 or first_start - gap < 1:
        raise ValueError(f"n={n} is too small for {n_splits} splits with gap {gap}")
    splits = []
    for i in range(n_splits):
        start = n - (n_splits - i) * test_size
        splits.append(Split(train=np.arange(start - gap), test=np.arange(start, start + test_size)))
    return splits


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
    X, y = as_xy(X, y)
    if lam < 0:
        raise ValueError(f"lam must be >= 0, got {lam}")
    _check_splits(splits, y.size)
    fold_mse = np.empty(len(splits))
    for i, split in enumerate(splits):
        model = fit_ridge(X[split.train], y[split.train], lam)
        fold_mse[i] = np.mean((model.predict(X[split.test]) - y[split.test]) ** 2)
    return CVScore(fold_mse, float(fold_mse.mean()), float(fold_mse.std(ddof=1) / np.sqrt(fold_mse.size)))


def select_lambda(X: object, y: object, splits: list[Split], lambdas: object) -> tuple[float, np.ndarray]:
    """(the lambda with the smallest mean CV MSE, mean CV MSE of every lambda). Ties go to the earliest lambda in the
    given order. ValueError for an empty or non 1-D lambdas, or any lambda < 0.
    """
    grid = np.array(lambdas, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all() or (grid < 0).any():
        raise ValueError("lambdas must be a non-empty 1-D array of finite values >= 0")
    means = np.array([cross_val_mse(X, y, splits, float(lam)).mean for lam in grid])
    return float(grid[int(np.argmin(means))]), means


def nested_cv_mse(
    X: object, y: object, lambdas: object, outer_k: int, inner_k: int, seed: int | None = None
) -> NestedCVResult:
    """Honest error of "pick lambda by CV, then fit". Outer splits = kfold_splits(n, outer_k, seed). For each outer
    split, the inner splits are kfold_splits(len(train), inner_k, seed) over the rows of the outer training set (indices
    into X[train]); select_lambda on them, refit fit_ridge on the whole outer training set with that lambda, and score
    MSE on the outer test rows.
    """
    X, y = as_xy(X, y)
    outer = kfold_splits(y.size, outer_k, seed)
    outer_mse = np.empty(outer_k)
    chosen = np.empty(outer_k)
    for i, split in enumerate(outer):
        X_train, y_train = X[split.train], y[split.train]
        inner = kfold_splits(y_train.size, inner_k, seed)
        chosen[i], _ = select_lambda(X_train, y_train, inner, lambdas)
        model = fit_ridge(X_train, y_train, chosen[i])
        outer_mse[i] = np.mean((model.predict(X[split.test]) - y[split.test]) ** 2)
    return NestedCVResult(outer_mse, chosen, float(outer_mse.mean()))
