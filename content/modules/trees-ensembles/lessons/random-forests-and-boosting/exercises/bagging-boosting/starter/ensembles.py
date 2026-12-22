"""Bagging with out-of-bag error, and gradient boosting for squared and logistic loss with Newton leaf values."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from trees import RegressionTree, fit_tree, tree_apply, tree_predict, with_values  # noqa: F401 (for you to use)

LOSSES = ("squared", "logistic")


@dataclass(frozen=True)
class BaggingModel:
    trees: tuple[RegressionTree, ...]
    indices: np.ndarray  # int64 (n_estimators, n): the bootstrap rows of each tree
    oob_prediction: np.ndarray  # float64 (n,): mean over the trees that did not see the row, nan if none
    oob_mse: float  # over the rows with at least one out-of-bag tree


@dataclass(frozen=True)
class BoostingModel:
    loss: str
    init: float  # the constant raw score F_0
    learning_rate: float
    trees: tuple[RegressionTree, ...]  # kept trees; leaf values are unscaled Newton steps
    train_loss: np.ndarray  # mean loss on the training rows after 0, 1, ..., M stages (all stages run)
    val_loss: np.ndarray | None  # same on the validation set, None without one


def as_xy(X: object, y: object) -> tuple[np.ndarray, np.ndarray]:
    """Float64 copies of a finite (n, p) X with n >= 2, p >= 1 and a finite length-n y; ValueError otherwise."""
    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1 or y.shape != (X.shape[0],):
        raise ValueError(f"need X of shape (n, p) with n >= 2 and y of shape (n,), got {X.shape} and {y.shape}")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite")
    return X, y


def check_loss(loss: str, y: np.ndarray) -> None:
    """ValueError for an unknown loss, or for "logistic" targets that are not all 0 or 1."""
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")
    if loss == "logistic" and not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("logistic loss needs targets in {0, 1}")


def bootstrap_indices(n: int, n_estimators: int, seed: int) -> np.ndarray:
    """np.random.default_rng(seed).integers(0, n, size=(n_estimators, n)); ValueError if n < 1 or n_estimators < 1."""
    raise NotImplementedError


def oob_mask(indices: np.ndarray, n: int) -> np.ndarray:
    """Boolean (n_estimators, n): True where row i does not appear in the bootstrap sample of tree b."""
    raise NotImplementedError


def fit_bagging(
    X: object,
    y: object,
    n_estimators: int = 50,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    max_features: int | None = None,
    seed: int = 0,
) -> BaggingModel:
    """Bagged regression trees (a random forest when max_features < p), with out-of-bag predictions.

    Rows come from bootstrap_indices(n, n_estimators, seed); tree b is fit_tree(X[rows_b], y[rows_b], max_depth,
    min_samples_leaf, max_features, rng=np.random.default_rng([seed, b])). RuntimeError if no row is out of bag for
    any tree; ValueError for bad X / y or max_features outside [1, p].
    """
    raise NotImplementedError


def bagging_predict(model: BaggingModel, X: object) -> np.ndarray:
    """Mean of the trees' predictions, shape (n,)."""
    raise NotImplementedError


def sigmoid(z: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-z)) without overflow."""
    return np.exp(-np.logaddexp(0.0, -z))


def initial_score(loss: str, y: np.ndarray) -> float:
    """F_0: mean(y) for "squared", log(p / (1 - p)) with p = mean(y) for "logistic" (ValueError if p is 0 or 1)."""
    raise NotImplementedError


def mean_loss(loss: str, y: np.ndarray, raw: np.ndarray) -> float:
    """mean(0.5 (y - F)²) for "squared"; mean(log(1 + e^F) - y F) for "logistic", computed without overflow."""
    raise NotImplementedError


def gradients(loss: str, y: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(g, h): the negative gradient and the second derivative of the loss in F, per row.

    "squared": g = y - F, h = 1. "logistic": g = y - sigmoid(F), h = sigmoid(F) (1 - sigmoid(F)).
    """
    raise NotImplementedError


def newton_leaf_values(
    tree: RegressionTree, leaf: np.ndarray, g: np.ndarray, h: np.ndarray, reg_lambda: float
) -> np.ndarray:
    """Per node: sum of g over its rows / (sum of h over its rows + reg_lambda); 0 for nodes no row ends in.

    leaf[i] is the node row i ends in (tree_apply). ValueError for reg_lambda < 0.
    """
    raise NotImplementedError


def stage_rows(n: int, subsample: float, rng: np.random.Generator) -> np.ndarray:
    """All rows when subsample == 1, else np.sort(rng.choice(n, max(1, int(subsample * n)), replace=False))."""
    if subsample == 1.0:
        return np.arange(n)
    return np.sort(rng.choice(n, max(1, int(subsample * n)), replace=False))


def as_validation(X_val: object, y_val: object, loss: str, p: int) -> tuple[np.ndarray, np.ndarray] | None:
    """None when X_val is None, else checked copies (as_xy, check_loss, p columns); ValueError otherwise."""
    if X_val is None:
        return None
    X_val, y_val = as_xy(X_val, y_val)
    check_loss(loss, y_val)
    if X_val.shape[1] != p:
        raise ValueError(f"X_val must have {p} columns, got {X_val.shape[1]}")
    return X_val, y_val


def fit_stage(
    X: np.ndarray,
    y: np.ndarray,
    raw: np.ndarray,
    loss: str,
    max_depth: int,
    min_samples_leaf: int,
    reg_lambda: float,
) -> RegressionTree:
    """One boosting stage on the given rows: the tree's structure and its Newton leaf values (not yet scaled).

    (g, h) = gradients(loss, y, raw); tree = fit_tree(X, g, max_depth, min_samples_leaf); node values become
    newton_leaf_values(tree, tree_apply(tree, X), g, h, reg_lambda).
    """
    raise NotImplementedError


def fit_gradient_boosting(
    X: object,
    y: object,
    loss: str = "squared",
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    min_samples_leaf: int = 1,
    reg_lambda: float = 0.0,
    subsample: float = 1.0,
    X_val: object = None,
    y_val: object = None,
    early_stopping_rounds: int | None = None,
    seed: int = 0,
) -> BoostingModel:
    """Gradient boosting: F = initial_score, then stages m = 1, ..., n_estimators.

    Stage m: rows = stage_rows(n, subsample, rng) with one rng = np.random.default_rng(seed) for the whole fit;
    tree = fit_stage(X[rows], y[rows], F[rows], ...); F += learning_rate * tree_predict(tree, X) on every row (and
    on the validation rows). Losses are recorded after every stage. With early_stopping_rounds: stop once the best
    validation loss (0 trees included, a later stage must be strictly lower to become best) is early_stopping_rounds
    stages old, and keep only the trees up to the best stage. ValueError for bad arguments.
    """
    raise NotImplementedError


def boosting_raw(model: BoostingModel, X: object, n_trees: int | None = None) -> np.ndarray:
    """F_0 + learning_rate * sum of the first n_trees trees (all kept trees if None); ValueError if out of range."""
    raise NotImplementedError
