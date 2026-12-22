import itertools
import time

import numpy as np
import pytest
from tree import (
    LEAF,
    SplitRule,
    Tree,
    apply,
    best_split,
    best_split_on_feature,
    build_tree,
    impurity_importance,
    permutation_importance,
    predict,
    target_matrix,
)


def sse(y):
    return float(((y - y.mean()) ** 2).sum()) if y.size else 0.0


def gini_sum(labels, k):
    """n * Gini impurity = n - sum(c²) / n."""
    counts = np.bincount(labels, minlength=k)
    return labels.size - (counts**2).sum() / labels.size


def brute_force(x, y, criterion, k=1, min_leaf=1):
    """Every threshold between distinct sorted values, scored by recomputing impurities from scratch: O(n²)."""
    impurity = sse if criterion == "mse" else (lambda labels: gini_sum(labels, k))
    values = np.unique(x)
    best = None
    for a, b in itertools.pairwise(values):
        threshold = (a + b) / 2
        left, right = y[x <= threshold], y[x > threshold]
        if left.size < min_leaf or right.size < min_leaf:
            continue
        gain = impurity(y) - impurity(left) - impurity(right)
        if best is None or gain > best[1] + 1e-9:
            best = (threshold, gain)
    return best


def regression_data(seed, n=60, p=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    return X, np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0, 0.2, n)


def class_data(seed, n=80, p=3, k=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    labels = np.digitize(X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.3, n), [-0.5, 0.5][: k - 1])
    return X, labels


def depths(tree):
    depth = np.zeros(tree.feature.size, dtype=int)
    for node in range(tree.feature.size):
        if tree.feature[node] != LEAF:
            depth[tree.left[node]] = depth[tree.right[node]] = depth[node] + 1
    return depth


def best_time(fn, *args, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - start)
    return best


class TestBestSplitOnFeature:
    @pytest.mark.parametrize("seed", [0, 1])
    def test_matches_brute_force_for_regression(self, seed):
        X, y = regression_data(seed)
        threshold, gain = best_split_on_feature(X[:, 0], target_matrix(y, "mse", 1))
        want = brute_force(X[:, 0], y, "mse")
        assert threshold == pytest.approx(want[0], rel=1e-12)
        assert gain == pytest.approx(want[1], rel=1e-9)

    def test_matches_brute_force_for_gini(self):
        X, labels = class_data(3)
        for j in range(3):
            threshold, gain = best_split_on_feature(X[:, j], target_matrix(labels, "gini", 3))
            want = brute_force(X[:, j], labels, "gini", k=3)
            assert threshold == pytest.approx(want[0], rel=1e-12)
            assert gain == pytest.approx(want[1], rel=1e-9)

    def test_never_separates_equal_values(self):
        rng = np.random.default_rng(4)
        x = rng.integers(0, 6, 50).astype(float)
        y = x**2 + rng.normal(0, 1, 50)
        threshold, gain = best_split_on_feature(x, target_matrix(y, "mse", 1))
        assert threshold not in set(x)
        assert threshold == pytest.approx(brute_force(x, y, "mse")[0])
        assert gain == pytest.approx(brute_force(x, y, "mse")[1], rel=1e-9)

    def test_equal_gains_go_to_the_smallest_threshold(self):
        x = np.array([3.0, 0.0, 2.0, 1.0])
        y = np.array([0.0, 0.0, 1.0, 1.0])  # by x: 0, 1, 1, 0; splits at 0.5 and 2.5 tie
        threshold, gain = best_split_on_feature(x, target_matrix(y, "mse", 1))
        assert threshold == 0.5
        assert gain == pytest.approx(1 / 3)

    def test_respects_min_samples_leaf(self):
        x = np.arange(10.0)
        y = np.array([9.0] + [0.0] * 9)  # the best unrestricted split isolates the first row
        assert best_split_on_feature(x, target_matrix(y, "mse", 1))[0] == 0.5
        threshold, gain = best_split_on_feature(x, target_matrix(y, "mse", 1), min_samples_leaf=3)
        assert threshold == 2.5
        assert gain == pytest.approx(brute_force(x, y, "mse", min_leaf=3)[1])
        assert best_split_on_feature(x, target_matrix(y, "mse", 1), min_samples_leaf=6) is None

    def test_constant_feature_has_no_split(self):
        assert best_split_on_feature(np.full(5, 2.0), target_matrix(np.arange(5.0), "mse", 1)) is None

    def test_one_feature_costs_about_one_sort(self):
        rng = np.random.default_rng(25)
        x = rng.normal(size=20_000)
        Y = target_matrix(rng.normal(size=20_000), "mse", 1)
        sort_time = best_time(np.argsort, x)
        split_time = best_time(best_split_on_feature, x, Y, repeats=3)
        assert split_time < 20 * sort_time, f"{split_time / sort_time:.0f}x a sort: no Python loop over the rows"

    def test_midpoint_that_rounds_up_falls_back_to_the_lower_value(self):
        a = np.nextafter(1.0, 2.0)
        b = np.nextafter(a, 2.0)  # (a + b) / 2 rounds to b in float64
        threshold, _ = best_split_on_feature(np.array([b, a]), target_matrix(np.array([1.0, 0.0]), "mse", 1))
        assert threshold == a

    def test_row_order_does_not_matter(self):
        X, y = regression_data(5)
        perm = np.random.default_rng(6).permutation(y.size)
        first = best_split_on_feature(X[:, 1], target_matrix(y, "mse", 1))
        second = best_split_on_feature(X[perm, 1], target_matrix(y[perm], "mse", 1))
        assert first[0] == second[0]
        assert first[1] == pytest.approx(second[1], rel=1e-12)

    def test_does_not_modify_its_inputs(self):
        X, y = regression_data(7)
        x, Y = X[:, 0].copy(), target_matrix(y, "mse", 1)
        copies = x.copy(), Y.copy()
        best_split_on_feature(x, Y)
        np.testing.assert_array_equal(x, copies[0])
        np.testing.assert_array_equal(Y, copies[1])


class TestBestSplit:
    def test_picks_the_feature_with_the_largest_gain(self):
        X, y = regression_data(8)
        split = best_split(X, target_matrix(y, "mse", 1))
        assert isinstance(split, SplitRule)
        gains = [brute_force(X[:, j], y, "mse")[1] for j in range(3)]
        assert split.feature == int(np.argmax(gains))
        assert split.gain == pytest.approx(max(gains), rel=1e-9)

    def test_equal_gains_go_to_the_smallest_feature_index(self):
        X, y = regression_data(9)
        twins = np.column_stack([X[:, 2], X[:, 0], X[:, 0]])
        assert best_split(twins, target_matrix(y, "mse", 1)).feature == 1

    def test_no_split_when_every_feature_is_constant(self):
        assert best_split(np.ones((6, 2)), target_matrix(np.arange(6.0), "mse", 1)) is None


SMALL_X = np.arange(1.0, 9.0)[:, None]
SMALL_Y = np.array([0.0, 0.0, 2.0, 2.0, 5.0, 5.0, 9.0, 9.0])


class TestBuildTree:
    def test_lays_out_nodes_in_preorder(self):
        tree = build_tree(SMALL_X, SMALL_Y, max_depth=2)
        assert isinstance(tree, Tree)
        np.testing.assert_array_equal(tree.feature, [0, 0, LEAF, LEAF, 0, LEAF, LEAF])
        np.testing.assert_array_equal(tree.threshold, [4.5, 2.5, np.nan, np.nan, 6.5, np.nan, np.nan])
        np.testing.assert_array_equal(tree.left, [1, 2, LEAF, LEAF, 5, LEAF, LEAF])
        np.testing.assert_array_equal(tree.right, [4, 3, LEAF, LEAF, 6, LEAF, LEAF])
        np.testing.assert_allclose(tree.value[:, 0], [4.0, 1.0, 0.0, 2.0, 7.0, 5.0, 9.0])
        np.testing.assert_array_equal(tree.n_samples, [8, 4, 2, 2, 4, 2, 2])
        np.testing.assert_allclose(tree.gain, [72.0, 4.0, 0.0, 0.0, 16.0, 0.0, 0.0])
        assert tree.criterion == "mse" and tree.n_features == 1

    def test_adjacent_floats_split_on_the_lower_value_and_both_children_get_a_row(self):
        a = np.nextafter(1.0, 2.0)
        b = np.nextafter(a, 2.0)
        tree = build_tree([[b], [a]], [1.0, 0.0], max_depth=1)
        assert tree.threshold[0] == a
        np.testing.assert_array_equal(tree.n_samples, [2, 1, 1])
        np.testing.assert_array_equal(tree.value[:, 0], [0.5, 0.0, 1.0])
        assert apply(tree, [[a], [b]]).tolist() == [1, 2]

    def test_depth_zero_is_one_leaf_with_the_mean(self):
        tree = build_tree(SMALL_X, SMALL_Y, max_depth=0)
        np.testing.assert_array_equal(tree.feature, [LEAF])
        assert tree.value.shape == (1, 1) and tree.value[0, 0] == pytest.approx(4.0)

    @pytest.mark.parametrize("max_depth", [2, 5])
    def test_never_grows_deeper_than_max_depth(self, max_depth):
        X, y = regression_data(10, n=200)
        tree = build_tree(X, y, max_depth=max_depth)
        assert depths(tree).max() == max_depth

    def test_children_partition_their_parent(self):
        X, y = regression_data(11, n=150)
        tree = build_tree(X, y, max_depth=4, min_samples_leaf=7)
        internal = np.flatnonzero(tree.feature != LEAF)
        np.testing.assert_array_equal(tree.left[internal], internal + 1)
        np.testing.assert_array_equal(
            tree.n_samples[internal], tree.n_samples[tree.left[internal]] + tree.n_samples[tree.right[internal]]
        )
        assert tree.n_samples[tree.feature == LEAF].min() >= 7

    def test_each_split_is_the_best_split_of_its_own_rows(self):
        X, y = regression_data(12, n=120)
        tree = build_tree(X, y, max_depth=3)
        for node in np.flatnonzero(tree.feature != LEAF):
            rows = np.ones(y.size, dtype=bool)
            parent, child = 0, node
            path = []
            while child != 0:  # walk up: find the parent whose child is `child`
                parent = int(np.flatnonzero((tree.left == child) | (tree.right == child))[0])
                path.append((parent, tree.left[parent] == child))
                child = parent
            for at, went_left in path:
                goes_left = X[:, tree.feature[at]] <= tree.threshold[at]
                rows &= goes_left if went_left else ~goes_left
            want = best_split(X[rows], target_matrix(y[rows], "mse", 1))
            assert (tree.feature[node], tree.threshold[node]) == (want.feature, want.threshold)
            assert tree.gain[node] == pytest.approx(want.gain, rel=1e-9)

    def test_each_node_centers_its_own_targets(self):
        rng = np.random.default_rng(24)
        X = rng.normal(size=(200, 2))
        y = 1e9 * (X[:, 0] > 0) + (X[:, 1] > 0.3) + rng.normal(0, 0.01, 200)  # far-apart levels, small steps
        tree = build_tree(X, y, max_depth=2)
        assert (tree.feature[0], tree.left[0]) == (0, 1)
        for child, rows in ((1, X[:, 0] <= tree.threshold[0]), (tree.right[0], X[:, 0] > tree.threshold[0])):
            want = brute_force(X[rows, 1], y[rows], "mse")
            assert tree.feature[child] == 1
            assert tree.threshold[child] == pytest.approx(want[0], rel=1e-12)

    def test_gains_add_up_to_the_impurity_removed(self):
        X, y = regression_data(13, n=100)
        tree = build_tree(X, y, max_depth=4)
        leaves = apply(tree, X)
        removed = sse(y) - sum(sse(y[leaves == leaf]) for leaf in np.unique(leaves))
        assert tree.gain.sum() == pytest.approx(removed, rel=1e-9)

    def test_unlimited_depth_memorizes_distinct_rows(self):
        X, y = regression_data(14, n=64)
        tree = build_tree(X, y, max_depth=64)
        np.testing.assert_allclose(predict(tree, X), y, atol=1e-12)
        assert (tree.feature == LEAF).sum() == 64

    def test_pure_node_and_xor_stay_single_leaves(self):
        assert build_tree(SMALL_X, np.full(8, 3.0), max_depth=5).feature.size == 1
        xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        tree = build_tree(xor, [0, 1, 1, 0], "gini", max_depth=2)
        np.testing.assert_array_equal(tree.feature, [LEAF])  # every root split has gain exactly 0
        np.testing.assert_allclose(tree.value, [[0.5, 0.5]])

    def test_gini_values_are_class_proportions(self):
        X, labels = class_data(15, k=3)
        tree = build_tree(X, labels, "gini", max_depth=2, n_classes=5)
        assert tree.value.shape[1] == 5
        np.testing.assert_allclose(tree.value.sum(axis=1), 1.0)
        np.testing.assert_allclose(tree.value[0, :3], np.bincount(labels) / labels.size)
        np.testing.assert_array_equal(tree.value[:, 3:], 0.0)

    @pytest.mark.parametrize(
        ("y", "kwargs"),
        [
            (SMALL_Y, {"criterion": "entropy"}),
            (SMALL_Y, {"max_depth": -1}),
            (SMALL_Y, {"min_samples_leaf": 0}),
            (SMALL_Y[:-1], {}),
            (np.where(SMALL_Y > 4, np.nan, SMALL_Y), {}),
            ([0, 1, 0, 1, 0, 1, 0, -1], {"criterion": "gini"}),
            ([0, 1, 0, 1, 0, 1, 0, 0.5], {"criterion": "gini"}),
            ([0, 1, 2, 1, 0, 1, 0, 1], {"criterion": "gini", "n_classes": 2}),
        ],
    )
    def test_rejects_bad_input(self, y, kwargs):
        with pytest.raises(ValueError):
            build_tree(SMALL_X, y, **kwargs)

    def test_rejects_non_finite_features(self):
        X = SMALL_X.copy()
        X[3, 0] = np.inf
        with pytest.raises(ValueError):
            build_tree(X, SMALL_Y)

    def test_does_not_modify_its_inputs(self):
        X, y = regression_data(16)
        copies = X.copy(), y.copy()
        build_tree(X, y, max_depth=3)
        np.testing.assert_array_equal(X, copies[0])
        np.testing.assert_array_equal(y, copies[1])


class TestApplyAndPredict:
    def test_apply_matches_a_node_by_node_walk(self):
        X, y = regression_data(17, n=100)
        tree = build_tree(X, y, max_depth=4)
        X_new = np.random.default_rng(18).normal(size=(50, 3))
        for row, leaf in zip(X_new, apply(tree, X_new), strict=True):
            node = 0
            while tree.feature[node] != LEAF:
                node = tree.left[node] if row[tree.feature[node]] <= tree.threshold[node] else tree.right[node]
            assert leaf == node

    def test_a_value_equal_to_the_threshold_goes_left(self):
        tree = build_tree(SMALL_X, SMALL_Y, max_depth=1)
        assert apply(tree, [[4.5], [4.5000001]]).tolist() == [1, 2]

    def test_regression_predicts_the_training_mean_of_the_leaf(self):
        X, y = regression_data(19, n=120)
        tree = build_tree(X, y, max_depth=3)
        leaves = apply(tree, X)
        pred = predict(tree, X)
        assert pred.dtype == np.float64
        for leaf in np.unique(leaves):
            np.testing.assert_allclose(pred[leaves == leaf], y[leaves == leaf].mean())

    def test_classification_predicts_the_majority_class_with_ties_to_the_smallest(self):
        X = np.array([[0.0], [0.0], [1.0], [1.0], [1.0]])
        tree = build_tree(X, [2, 1, 0, 1, 1], "gini", max_depth=1)
        pred = predict(tree, [[0.0], [1.0]])
        assert pred.dtype == np.int64
        assert pred.tolist() == [1, 1]

    def test_rejects_a_wrong_number_of_columns(self):
        tree = build_tree(SMALL_X, SMALL_Y, max_depth=2)
        with pytest.raises(ValueError):
            apply(tree, np.ones((3, 2)))


class TestImportance:
    def test_impurity_importance_is_the_normalized_gain_per_feature(self):
        X, y = regression_data(20, n=200, p=4)
        tree = build_tree(X, y, max_depth=3)
        importance = impurity_importance(tree)
        want = np.array([tree.gain[tree.feature == j].sum() for j in range(4)])
        np.testing.assert_allclose(importance, want / want.sum())
        assert importance.sum() == pytest.approx(1.0)

    def test_impurity_importance_of_a_single_leaf_is_zero(self):
        np.testing.assert_array_equal(impurity_importance(build_tree(SMALL_X, SMALL_Y, max_depth=0)), [0.0])

    def test_permutation_importance_follows_the_specified_shuffles(self):
        X, y = regression_data(21, n=80)
        tree = build_tree(X, y, max_depth=3)
        rng = np.random.default_rng(7)
        base = np.mean((predict(tree, X) - y) ** 2)
        want = np.zeros(3)
        for _ in range(3):
            for j in range(3):
                shuffled = X.copy()
                shuffled[:, j] = X[rng.permutation(80), j]
                want[j] += np.mean((predict(tree, shuffled) - y) ** 2) - base
        np.testing.assert_allclose(permutation_importance(tree, X, y, n_repeats=3, seed=7), want / 3, rtol=1e-12)

    def test_permutation_importance_uses_the_error_rate_for_gini(self):
        X = np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
        tree = build_tree(X, [0, 0, 1, 1], "gini", max_depth=1)
        importance = permutation_importance(tree, X, [0, 0, 1, 1], n_repeats=3, seed=0)
        rng = np.random.default_rng(0)
        want = []
        for _ in range(3):
            perm = rng.permutation(4)
            rng.permutation(4)  # the shuffle of column 1, which the tree never reads
            want.append(np.mean((X[perm, 0] > 1.5).astype(int) != [0, 0, 1, 1]))
        assert importance[0] == pytest.approx(np.mean(want))
        assert importance[1] == 0.0

    def test_noise_feature_looks_important_by_impurity_but_not_by_permutation_on_new_data(self):
        rng = np.random.default_rng(22)

        def sample(n):
            signal = rng.integers(0, 2, n).astype(float)
            return np.column_stack([signal, rng.uniform(size=n)]), 2.0 * signal + rng.normal(0, 1, n)

        X, y = sample(600)
        X_new, y_new = sample(600)
        tree = build_tree(X, y, max_depth=20)
        assert impurity_importance(tree)[1] > 0.3
        on_new = permutation_importance(tree, X_new, y_new, n_repeats=5, seed=1)
        assert on_new[0] > 1.0 and on_new[1] < 0.2 * on_new[0]

    def test_rejects_zero_repeats_and_does_not_modify_inputs(self):
        X, y = regression_data(23)
        tree = build_tree(X, y, max_depth=2)
        with pytest.raises(ValueError):
            permutation_importance(tree, X, y, n_repeats=0)
        copies = X.copy(), y.copy()
        permutation_importance(tree, X, y, n_repeats=2)
        np.testing.assert_array_equal(X, copies[0])
        np.testing.assert_array_equal(y, copies[1])
