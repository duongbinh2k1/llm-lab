import numpy as np
import pytest
from cv import (
    CVScore,
    NestedCVResult,
    Split,
    cross_val_mse,
    fit_ridge,
    group_kfold_splits,
    kfold_splits,
    nested_cv_mse,
    select_lambda,
    stratified_kfold_splits,
    time_series_splits,
)


def make_regression(seed=0, n=60, p=4, noise=1.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    return X, X @ rng.normal(size=p) + 2.0 + rng.normal(0, noise, n)


def assert_partition(splits, n):
    tests = np.concatenate([s.test for s in splits])
    np.testing.assert_array_equal(np.sort(tests), np.arange(n))
    for s in splits:
        assert np.intersect1d(s.train, s.test).size == 0
        np.testing.assert_array_equal(np.sort(np.concatenate([s.train, s.test])), np.arange(n))
        np.testing.assert_array_equal(s.train, np.sort(s.train))
        np.testing.assert_array_equal(s.test, np.sort(s.test))
        assert np.issubdtype(s.train.dtype, np.integer) and np.issubdtype(s.test.dtype, np.integer)


def reference_kfold(n, k, seed):
    order = np.arange(n) if seed is None else np.random.default_rng(seed).permutation(n)
    sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    out, start = [], 0
    for size in sizes:
        test = np.sort(order[start : start + size])
        out.append((np.setdiff1d(np.arange(n), test), test))
        start += size
    return out


def manual_cv(X, y, folds, lam):
    errors = []
    for train, test in folds:
        model = fit_ridge(X[train], y[train], lam)
        errors.append(np.mean((model.predict(X[test]) - y[test]) ** 2))
    return np.array(errors)


class TestKFold:
    @pytest.mark.parametrize(("n", "k"), [(10, 2), (23, 5), (7, 7), (100, 10)])
    def test_folds_partition_the_rows(self, n, k):
        splits = kfold_splits(n, k, seed=1)
        assert len(splits) == k and all(isinstance(s, Split) for s in splits)
        assert_partition(splits, n)

    def test_first_folds_take_the_remainder(self):
        sizes = [s.test.size for s in kfold_splits(23, 5)]
        assert sizes == [5, 5, 5, 4, 4]

    def test_without_seed_folds_are_consecutive_blocks(self):
        splits = kfold_splits(7, 3)
        assert [s.test.tolist() for s in splits] == [[0, 1, 2], [3, 4], [5, 6]]
        assert splits[1].train.tolist() == [0, 1, 2, 5, 6]

    @pytest.mark.parametrize("seed", [0, 7, 123])
    def test_seeded_folds_follow_the_specified_permutation(self, seed):
        for got, (train, test) in zip(kfold_splits(31, 4, seed), reference_kfold(31, 4, seed), strict=True):
            np.testing.assert_array_equal(got.test, test)
            np.testing.assert_array_equal(got.train, train)

    def test_same_seed_same_folds_and_other_seed_other_folds(self):
        a, b, c = kfold_splits(40, 4, 5), kfold_splits(40, 4, 5), kfold_splits(40, 4, 6)
        assert all(np.array_equal(x.test, y.test) for x, y in zip(a, b, strict=True))
        assert not all(np.array_equal(x.test, z.test) for x, z in zip(a, c, strict=True))

    @pytest.mark.parametrize(("n", "k"), [(10, 1), (5, 6), (1, 2), (10, 0)])
    def test_rejects_impossible_fold_counts(self, n, k):
        with pytest.raises(ValueError):
            kfold_splits(n, k)


def reference_stratified(y, k, seed):
    rng = None if seed is None else np.random.default_rng(seed)
    lists = []
    for c in np.unique(y):
        rows = np.flatnonzero(y == c)
        lists.append(rows if rng is None else rng.permutation(rows))
    dealt = np.concatenate(lists)
    fold = np.empty(len(y), dtype=int)
    fold[dealt] = np.arange(len(y)) % k
    return [np.flatnonzero(fold == i) for i in range(k)]


class TestStratified:
    def test_every_class_is_spread_within_one_row(self):
        rng = np.random.default_rng(0)
        y = rng.choice([0, 1, 2], size=203, p=[0.8, 0.15, 0.05])
        splits = stratified_kfold_splits(y, 5, seed=3)
        assert_partition(splits, y.size)
        for c in np.unique(y):
            counts = [np.sum(y[s.test] == c) for s in splits]
            assert max(counts) - min(counts) <= 1
        sizes = [s.test.size for s in splits]
        assert max(sizes) - min(sizes) <= 1

    @pytest.mark.parametrize("seed", [None, 0, 11])
    def test_matches_the_round_robin_contract(self, seed):
        y = np.array([2, 0, 0, 1, 2, 0, 1, 1, 0, 2, 0, 1, 0, 2, 0])
        got = stratified_kfold_splits(y, 3, seed)
        for split, want in zip(got, reference_stratified(y, 3, seed), strict=True):
            np.testing.assert_array_equal(split.test, want)

    def test_unseeded_small_example(self):
        # class 0 rows [1, 3, 4] then class 1 rows [0, 2, 5], dealt to folds 0, 1, 2, 0, 1, 2
        y = np.array([1, 0, 1, 0, 0, 1])
        assert [s.test.tolist() for s in stratified_kfold_splits(y, 3)] == [[0, 1], [2, 3], [4, 5]]

    def test_accepts_string_labels(self):
        y = np.array(["spam", "ham", "ham", "spam", "ham", "ham"])
        splits = stratified_kfold_splits(y, 2, seed=0)
        assert [int(np.sum(y[s.test] == "spam")) for s in splits] == [1, 1]

    def test_rejects_a_class_smaller_than_k(self):
        with pytest.raises(ValueError):
            stratified_kfold_splits([0, 0, 0, 0, 1], 2)

    def test_rejects_bad_shapes_and_k(self):
        with pytest.raises(ValueError):
            stratified_kfold_splits([[0, 1], [1, 0]], 2)
        with pytest.raises(ValueError):
            stratified_kfold_splits([0, 1, 0, 1], 1)


class TestGroupKFold:
    def test_no_group_is_split_and_every_row_is_tested_once(self):
        rng = np.random.default_rng(2)
        groups = rng.integers(0, 40, size=300)
        splits = group_kfold_splits(groups, 5)
        assert_partition(splits, groups.size)
        for s in splits:
            assert np.intersect1d(groups[s.train], groups[s.test]).size == 0

    def test_greedy_assignment_is_exact(self):
        groups = np.array(["a"] * 5 + ["b"] * 3 + ["c"] * 3 + ["d"] * 2 + ["e"])
        splits = group_kfold_splits(groups, 2)
        # a(5) -> fold 0; b(3) -> fold 1; c(3) -> fold 1 (3 < 5); d(2) -> fold 0 (5 < 6); e(1) -> fold 1 (6 < 7)
        assert sorted(set(groups[splits[0].test])) == ["a", "d"]
        assert sorted(set(groups[splits[1].test])) == ["b", "c", "e"]

    def test_ties_in_size_go_to_the_smaller_label_first(self):
        groups = np.array([3, 3, 1, 1, 2, 2])
        splits = group_kfold_splits(groups, 3)
        assert [sorted(set(groups[s.test].tolist())) for s in splits] == [[1], [2], [3]]

    def test_fold_sizes_are_balanced_for_many_small_groups(self):
        groups = np.repeat(np.arange(100), 10)
        assert [s.test.size for s in group_kfold_splits(groups, 4)] == [250] * 4

    def test_rejects_fewer_groups_than_folds(self):
        with pytest.raises(ValueError):
            group_kfold_splits([0, 0, 1, 1], 3)


class TestTimeSeries:
    def test_exact_forward_chaining_indices(self):
        splits = time_series_splits(10, 3)
        assert [s.test.tolist() for s in splits] == [[4, 5], [6, 7], [8, 9]]
        assert [s.train.tolist() for s in splits] == [[0, 1, 2, 3], [0, 1, 2, 3, 4, 5], list(range(8))]

    def test_gap_removes_rows_before_each_test_block(self):
        splits = time_series_splits(12, 2, gap=2)
        assert [s.test.tolist() for s in splits] == [[4, 5, 6, 7], [8, 9, 10, 11]]
        assert [s.train.tolist() for s in splits] == [[0, 1], [0, 1, 2, 3, 4, 5]]

    def test_training_rows_always_precede_test_rows(self):
        for s in time_series_splits(101, 5, gap=3):
            assert s.train.max() + 3 < s.test.min()

    @pytest.mark.parametrize(("n", "n_splits", "gap"), [(3, 3, 0), (10, 0, 0), (10, 3, -1), (6, 2, 2)])
    def test_rejects_impossible_settings(self, n, n_splits, gap):
        with pytest.raises(ValueError):
            time_series_splits(n, n_splits, gap)


class TestCrossValMse:
    def test_matches_a_manual_loop_that_fits_on_train_only(self):
        X, y = make_regression()
        splits = kfold_splits(60, 5, seed=0)
        score = cross_val_mse(X, y, splits, 0.5)
        assert isinstance(score, CVScore)
        want = manual_cv(X, y, reference_kfold(60, 5, 0), 0.5)
        np.testing.assert_allclose(score.fold_mse, want, rtol=1e-10)
        assert score.mean == pytest.approx(want.mean())
        assert score.se == pytest.approx(want.std(ddof=1) / np.sqrt(5))

    def test_test_labels_never_influence_the_fit(self):
        X, y = make_regression(1)
        splits = kfold_splits(60, 3, seed=1)
        base = cross_val_mse(X, y, splits, 1.0).fold_mse
        y2 = y.copy()
        y2[splits[0].test] += 100.0
        changed = cross_val_mse(X, y2, splits, 1.0).fold_mse
        # Fold 0 only changes through its test labels: same predictions, so its error rises by a known amount.
        model = fit_ridge(X[splits[0].train], y[splits[0].train], 1.0)
        r = model.predict(X[splits[0].test]) - y[splits[0].test]
        assert changed[0] == pytest.approx(np.mean((r - 100.0) ** 2))
        assert changed[1] != pytest.approx(base[1])

    @pytest.mark.parametrize(
        "splits",
        [
            [Split(np.arange(5, 20), np.arange(5))],
            [Split(np.arange(3, 20), np.arange(4)), Split(np.arange(5), np.arange(5, 20))],
            [Split(np.arange(5, 20), np.arange(0)), Split(np.arange(5), np.arange(5, 20))],
            [Split(np.arange(5, 21), np.arange(5)), Split(np.arange(5), np.arange(5, 20))],
        ],
    )
    def test_rejects_malformed_splits(self, splits):
        X, y = make_regression(n=20)
        with pytest.raises(ValueError):
            cross_val_mse(X, y, splits, 1.0)

    def test_rejects_negative_lambda(self):
        X, y = make_regression(n=20)
        with pytest.raises(ValueError):
            cross_val_mse(X, y, kfold_splits(20, 4), -1.0)

    def test_screening_features_on_all_rows_makes_noise_look_predictable(self):
        rng = np.random.default_rng(4)
        X, y = rng.normal(size=(50, 1000)), rng.normal(size=50)
        top = np.argsort(-np.abs((X - X.mean(0)).T @ (y - y.mean())))[:10]
        leaky = cross_val_mse(X[:, top], y, kfold_splits(50, 5, seed=0), 1.0).mean
        model = fit_ridge(X[:, top], y, 1.0)
        X_new, y_new = rng.normal(size=(5000, 1000)), rng.normal(size=5000)
        honest = np.mean((model.predict(X_new[:, top]) - y_new) ** 2)
        assert leaky < 0.75 * np.var(y) and honest > 1.0


class TestSelectLambda:
    def test_returns_the_argmin_of_the_mean_cv_errors(self):
        X, y = make_regression(5, n=40, p=8, noise=3.0)
        splits = kfold_splits(40, 5, seed=2)
        grid = [0.0, 1.0, 10.0, 100.0, 1000.0]
        best, means = select_lambda(X, y, splits, grid)
        want = np.array([cross_val_mse(X, y, splits, lam).mean for lam in grid])
        np.testing.assert_allclose(means, want)
        assert best == grid[int(np.argmin(want))]

    def test_ties_go_to_the_first_lambda(self):
        # constant features: every lambda predicts the training mean, so all CV scores tie
        _, y = make_regression(6)
        X = np.ones((60, 3))
        best, means = select_lambda(X, y, kfold_splits(60, 3), [5.0, 1.0, 3.0])
        assert best == 5.0 and np.ptp(means) == 0

    def test_prefers_heavy_shrinkage_on_pure_noise(self):
        rng = np.random.default_rng(7)
        X, y = rng.normal(size=(40, 20)), rng.normal(size=40)
        best, _ = select_lambda(X, y, kfold_splits(40, 5, seed=0), [0.0, 1.0, 1e4])
        assert best == 1e4

    @pytest.mark.parametrize("grid", [[], [-1.0], [[1.0]], [np.nan]])
    def test_rejects_bad_grids(self, grid):
        X, y = make_regression(n=20)
        with pytest.raises(ValueError):
            select_lambda(X, y, kfold_splits(20, 4), grid)


def reference_nested(X, y, grid, outer_k, inner_k, seed):
    errors, chosen = [], []
    for train, test in reference_kfold(len(y), outer_k, seed):
        Xt, yt = X[train], y[train]
        inner = reference_kfold(len(yt), inner_k, seed)
        means = [manual_cv(Xt, yt, inner, lam).mean() for lam in grid]
        lam = grid[int(np.argmin(means))]
        model = fit_ridge(Xt, yt, lam)
        errors.append(np.mean((model.predict(X[test]) - y[test]) ** 2))
        chosen.append(lam)
    return np.array(errors), np.array(chosen)


class TestNestedCV:
    def test_matches_the_specified_procedure(self):
        X, y = make_regression(8, n=50, p=10, noise=2.0)
        grid = [0.0, 3.0, 30.0, 300.0]
        result = nested_cv_mse(X, y, grid, outer_k=5, inner_k=4, seed=3)
        assert isinstance(result, NestedCVResult)
        errors, chosen = reference_nested(X, y, grid, 5, 4, 3)
        np.testing.assert_allclose(result.outer_mse, errors, rtol=1e-10)
        np.testing.assert_array_equal(result.chosen_lambdas, chosen)
        assert result.mean == pytest.approx(errors.mean())

    def test_reporting_the_inner_minimum_is_optimistic(self):
        gaps = []
        for seed in range(6):
            rng = np.random.default_rng(100 + seed)
            X, y = rng.normal(size=(40, 30)), rng.normal(size=40)
            grid = np.geomspace(1e-2, 1e3, 12)
            _, means = select_lambda(X, y, kfold_splits(40, 5, seed), grid)
            gaps.append(nested_cv_mse(X, y, grid, 5, 5, seed).mean - means.min())
        assert np.mean(gaps) > 0


def test_functions_do_not_modify_their_inputs():
    X, y = make_regression(9, n=30)
    groups = np.repeat(np.arange(10), 3)
    labels = np.tile([0, 1, 1], 10)
    grid = np.array([0.1, 1.0])
    copies = [a.copy() for a in (X, y, groups, labels, grid)]
    splits = kfold_splits(30, 3, seed=0)
    kept = [(s.train.copy(), s.test.copy()) for s in splits]
    group_kfold_splits(groups, 3)
    stratified_kfold_splits(labels, 3, seed=1)
    cross_val_mse(X, y, splits, 1.0)
    select_lambda(X, y, splits, grid)
    nested_cv_mse(X, y, grid, 3, 3, seed=0)
    for original, copy in zip((X, y, groups, labels, grid), copies, strict=True):
        np.testing.assert_array_equal(original, copy)
    for s, (train, test) in zip(splits, kept, strict=True):
        np.testing.assert_array_equal(s.train, train)
        np.testing.assert_array_equal(s.test, test)


def test_equal_size_groups_follow_label_order():
    groups = np.repeat(np.arange(40), 3)[::-1].copy()  # 40 groups of 3 rows, labels in reverse row order
    splits = group_kfold_splits(groups, 4)
    for i, s in enumerate(splits):
        assert sorted(set(groups[s.test].tolist())) == list(range(i, 40, 4))


def test_ties_go_to_the_first_lambda_not_the_largest():
    _, y = make_regression(6)
    best, _ = select_lambda(np.ones((60, 3)), y, kfold_splits(60, 3), [3.0, 5.0, 1.0])
    assert best == 3.0


def test_mean_is_the_plain_mean_over_unequal_folds():
    X, y = make_regression(2, n=23)
    score = cross_val_mse(X, y, kfold_splits(23, 5, seed=4), 0.5)
    assert score.mean == pytest.approx(np.mean(score.fold_mse), rel=1e-12)
    assert score.mean != pytest.approx(np.average(score.fold_mse, weights=[5, 5, 5, 4, 4]), rel=1e-9)


@pytest.mark.parametrize("grid", [[np.inf], [1.0, -np.inf]])
def test_rejects_infinite_lambdas(grid):
    X, y = make_regression(n=20)
    with pytest.raises(ValueError):
        select_lambda(X, y, kfold_splits(20, 4), grid)


def test_inner_splits_use_the_same_seed_on_a_sensitive_grid():
    X, y = make_regression(8, n=50, p=10, noise=2.0)
    grid = np.geomspace(0.01, 1000, 40)
    result = nested_cv_mse(X, y, grid, outer_k=5, inner_k=4, seed=3)
    for i, (train, _) in enumerate(reference_kfold(50, 5, 3)):
        Xt, yt = X[train], y[train]
        means = [manual_cv(Xt, yt, reference_kfold(len(yt), 4, 3), lam).mean() for lam in grid]
        assert result.chosen_lambdas[i] == grid[int(np.argmin(means))]
