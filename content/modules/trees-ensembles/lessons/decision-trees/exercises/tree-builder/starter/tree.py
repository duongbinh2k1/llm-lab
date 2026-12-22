"""A CART-style decision tree: best split by sorting and prefix sums, a depth-limited builder, and importances."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CRITERIA = ("mse", "gini")
LEAF = -1  # marks "no feature" and "no child" in the node arrays


@dataclass(frozen=True)
class SplitRule:
    feature: int
    threshold: float
    gain: float  # impurity decrease in sum units: sum ||S_L||²/n_L + ||S_R||²/n_R - ||S||²/n


@dataclass(frozen=True)
class Tree:
    """Nodes in preorder (a node, then its whole left subtree, then its right subtree); node 0 is the root."""

    criterion: str
    n_features: int
    feature: np.ndarray  # int64 (n_nodes,), LEAF at leaves
    threshold: np.ndarray  # float64 (n_nodes,), nan at leaves; rows with x[feature] <= threshold go left
    left: np.ndarray  # int64 (n_nodes,), LEAF at leaves
    right: np.ndarray  # int64 (n_nodes,), LEAF at leaves
    value: np.ndarray  # float64 (n_nodes, k): the mean of y (k = 1) or the class proportions (k = n_classes)
    n_samples: np.ndarray  # int64 (n_nodes,)
    gain: np.ndarray  # float64 (n_nodes,), the split's gain, 0 at leaves


def as_features(X: object) -> np.ndarray:
    """A float64 copy of a finite (n, p) matrix with n >= 1 and p >= 1; ValueError otherwise."""
    X = np.array(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1 or not np.isfinite(X).all():
        raise ValueError(f"X must be a finite 2-D array with at least one row and column, got shape {X.shape}")
    return X


def as_targets(y: object, n_rows: int, criterion: str, n_classes: int | None = None) -> tuple[np.ndarray, int]:
    """(y as float64 for "mse" or int64 labels for "gini", k) where k = 1 or the number of classes.

    ValueError for an unknown criterion, a length other than n_rows, non-finite values, or labels that are not
    integers in [0, n_classes); n_classes defaults to max(label) + 1.
    """
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}, got {criterion!r}")
    values = np.array(y, dtype=np.float64)
    if values.shape != (n_rows,) or not np.isfinite(values).all():
        raise ValueError(f"y must be a finite vector of length {n_rows}, got shape {values.shape}")
    if criterion == "mse":
        return values, 1
    if (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("gini needs integer class labels >= 0")
    labels = values.astype(np.int64)
    k = int(labels.max()) + 1 if n_classes is None else n_classes
    if k < 1 or labels.max() >= k:
        raise ValueError(f"labels must lie in [0, {k})")
    return labels, k


def target_matrix(y: np.ndarray, criterion: str, k: int) -> np.ndarray:
    """The (n, k) statistics whose prefix sums score a split: centered y for "mse", one-hot labels for "gini"."""
    if criterion == "mse":
        return (y - y.mean())[:, None]
    return np.eye(k)[y]


def node_value(y: np.ndarray, criterion: str, k: int) -> np.ndarray:
    """A node's prediction: [mean of y] for "mse", class proportions of length k for "gini"."""
    if criterion == "mse":
        return np.array([y.mean()])
    return np.bincount(y, minlength=k) / y.size


def best_split_on_feature(x: np.ndarray, Y: np.ndarray, min_samples_leaf: int = 1) -> tuple[float, float] | None:
    """(threshold, gain) of the best split of one feature, or None if no valid split exists.

    Sort x stably; a split after sorted position i (left = the first i rows) is valid when x_(i) < x_(i+1) and both
    sides keep >= min_samples_leaf rows. With prefix sums S_L of the rows of Y and S_R = S - S_L, its gain is
    ||S_L||²/n_L + ||S_R||²/n_R - ||S||²/n. The largest gain wins, ties to the smallest threshold. The threshold is
    the midpoint (a + b) / 2 of the two neighbouring values, or a when the midpoint rounds to b.
    """
    raise NotImplementedError


def best_split(X: np.ndarray, Y: np.ndarray, min_samples_leaf: int = 1) -> SplitRule | None:
    """The best split over all features: features in order, a later feature wins only with a strictly larger gain."""
    raise NotImplementedError


def build_tree(
    X: object,
    y: object,
    criterion: str = "mse",
    max_depth: int = 3,
    min_samples_leaf: int = 1,
    n_classes: int | None = None,
) -> Tree:
    """Grow a tree greedily, depth first in preorder (root at depth 0).

    A node becomes a leaf when depth == max_depth, it has fewer than 2 * min_samples_leaf rows, its y values are all
    equal, or best_split finds no split with gain > 0. Otherwise rows with x[feature] <= threshold go left. Each
    node's statistics (target_matrix) are computed from its own rows. ValueError for max_depth < 0, min_samples_leaf
    < 1, or bad X / y (as_features, as_targets).
    """
    raise NotImplementedError


def apply(tree: Tree, X: object) -> np.ndarray:
    """Index of the leaf each row of X ends in; ValueError if X is not finite with tree.n_features columns."""
    raise NotImplementedError


def predict(tree: Tree, X: object) -> np.ndarray:
    """Leaf means (float64) for "mse"; for "gini" the leaf's most frequent class (int64, ties to the smallest)."""
    raise NotImplementedError


def impurity_importance(tree: Tree) -> np.ndarray:
    """Total gain of the splits on each feature, divided by the total gain of all splits (zeros if no split)."""
    raise NotImplementedError


def prediction_loss(tree: Tree, X: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error for "mse", error rate for "gini"."""
    pred = predict(tree, X)
    if tree.criterion == "mse":
        return float(np.mean((pred - y) ** 2))
    return float(np.mean(pred != y))


def permutation_importance(tree: Tree, X: object, y: object, n_repeats: int = 5, seed: int = 0) -> np.ndarray:
    """Mean increase of prediction_loss when one column is shuffled, shape (n_features,).

    rng = np.random.default_rng(seed); for each repeat, for j = 0, ..., p-1 in order: perm = rng.permutation(n), a copy
    of X gets column j replaced by X[perm, j], and the increase over the unshuffled loss is recorded. ValueError for
    n_repeats < 1 or bad X / y.
    """
    raise NotImplementedError
