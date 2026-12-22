import numpy as np
import pytest
from ensembles import (
    BaggingModel,
    BoostingModel,
    bagging_predict,
    boosting_raw,
    bootstrap_indices,
    fit_bagging,
    fit_gradient_boosting,
    fit_stage,
    gradients,
    initial_score,
    mean_loss,
    newton_leaf_values,
    oob_mask,
    sigmoid,
    stage_rows,
)
from trees import fit_tree, tree_apply, tree_predict


def friedman(seed, n=200, noise=1.0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, size=(n, 5))
    f = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
    return X, f + rng.normal(0, noise, n)


def binary(seed, n=300):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    p = sigmoid(2 * X[:, 0] - X[:, 1] * X[:, 2])
    return X, (rng.uniform(size=n) < p).astype(float)


def mse(a, b):
    return float(np.mean((a - b) ** 2))


class TestBootstrap:
    def test_indices_come_from_one_rng_call(self):
        indices = bootstrap_indices(7, 4, seed=3)
        np.testing.assert_array_equal(indices, np.random.default_rng(3).integers(0, 7, size=(4, 7)))

    def test_rejects_empty_sizes(self):
        for n, b in ((0, 3), (5, 0)):
            with pytest.raises(ValueError):
                bootstrap_indices(n, b, seed=0)

    def test_oob_mask_marks_rows_a_tree_never_drew(self):
        mask = oob_mask(np.array([[0, 0, 2], [1, 2, 1]]), 3)
        assert mask.dtype == bool
        np.testing.assert_array_equal(mask, [[False, True, False], [True, False, False]])

    def test_about_e_inverse_of_the_rows_are_out_of_bag(self):
        mask = oob_mask(bootstrap_indices(1000, 200, seed=1), 1000)
        assert mask.mean() == pytest.approx(np.exp(-1), abs=0.005)


class TestBagging:
    @pytest.mark.parametrize("max_features", [None, 2, 5])
    def test_trees_follow_the_specified_bootstrap_and_rngs(self, max_features):
        X, y = friedman(0, n=60)
        model = fit_bagging(X, y, n_estimators=4, max_depth=3, max_features=max_features, seed=5)
        assert isinstance(model, BaggingModel) and len(model.trees) == 4
        np.testing.assert_array_equal(model.indices, bootstrap_indices(60, 4, seed=5))
        for b, (tree, rows) in enumerate(zip(model.trees, model.indices, strict=True)):
            want = fit_tree(X[rows], y[rows], 3, 1, max_features, rng=np.random.default_rng([5, b]))
            np.testing.assert_array_equal(tree_predict(tree, X), tree_predict(want, X))

    def test_oob_prediction_averages_only_the_trees_that_did_not_see_the_row(self):
        X, y = friedman(1, n=40)
        model = fit_bagging(X, y, n_estimators=3, max_depth=2, seed=2)
        mask = oob_mask(model.indices, 40)
        preds = np.array([tree_predict(tree, X) for tree in model.trees])
        for i in range(40):
            if mask[:, i].any():
                assert model.oob_prediction[i] == pytest.approx(preds[mask[:, i], i].mean())
            else:
                assert np.isnan(model.oob_prediction[i])
        covered = mask.any(axis=0)
        assert not covered.all(), "with 3 trees some rows are in every bootstrap sample"
        assert model.oob_mse == pytest.approx(mse(model.oob_prediction[covered], y[covered]))

    def test_prediction_is_the_mean_of_the_trees(self):
        X, y = friedman(2, n=50)
        model = fit_bagging(X, y, n_estimators=5, max_depth=3, seed=0)
        X_new, _ = friedman(3, n=20)
        want = np.mean([tree_predict(tree, X_new) for tree in model.trees], axis=0)
        np.testing.assert_allclose(bagging_predict(model, X_new), want)

    def test_averaging_beats_a_single_tree_and_oob_tracks_new_data(self):
        X, y = friedman(4, n=200)
        X_new, y_new = friedman(5, n=2000)
        single = fit_tree(X, y, None, 5)
        model = fit_bagging(X, y, n_estimators=40, min_samples_leaf=5, seed=1)
        held_out = mse(bagging_predict(model, X_new), y_new)
        assert held_out < 0.75 * mse(tree_predict(single, X_new), y_new)
        assert 0.7 < model.oob_mse / held_out < 1.5  # an estimate from 200 rows, a little pessimistic

    def test_fails_when_no_row_is_ever_out_of_bag(self):
        seed = next(s for s in range(100) if set(bootstrap_indices(2, 1, s)[0]) == {0, 1})
        with pytest.raises(RuntimeError):
            fit_bagging([[0.0], [1.0]], [0.0, 1.0], n_estimators=1, seed=seed)

    @pytest.mark.parametrize("kwargs", [{"max_features": 0}, {"max_features": 6}])
    def test_rejects_bad_max_features(self, kwargs):
        X, y = friedman(6, n=30)
        with pytest.raises(ValueError):
            fit_bagging(X, y, n_estimators=2, **kwargs)

    def test_rejects_bad_data(self):
        X, y = friedman(7, n=30)
        with pytest.raises(ValueError):
            fit_bagging(X, y[:-1], n_estimators=2)
        X[0, 0] = np.nan
        with pytest.raises(ValueError):
            fit_bagging(X, y, n_estimators=2)

    def test_does_not_modify_its_inputs(self):
        X, y = friedman(8, n=40)
        copies = X.copy(), y.copy()
        fit_bagging(X, y, n_estimators=3, max_depth=2)
        np.testing.assert_array_equal(X, copies[0])
        np.testing.assert_array_equal(y, copies[1])


class TestLossPieces:
    def test_initial_score_is_the_constant_minimizer(self):
        y = np.array([0.0, 1.0, 1.0, 1.0])
        assert initial_score("squared", np.array([1.0, 2.0, 6.0])) == pytest.approx(3.0)
        assert initial_score("logistic", y) == pytest.approx(np.log(3.0))
        for bad in ([1.0, 1.0, 1.0], [0.0, 2.0, 1.0]):
            with pytest.raises(ValueError):
                initial_score("logistic", np.array(bad))

    @pytest.mark.parametrize("loss", ["squared", "logistic"])
    def test_gradients_match_finite_differences(self, loss):
        y = np.array([0.0, 1.0, 1.0, 0.0, 1.0])
        raw = np.array([-1.5, -0.2, 0.0, 0.7, 2.5])
        g, h = gradients(loss, y, raw)
        eps = 1e-5
        for i in range(5):
            step = np.zeros(5)
            step[i] = eps
            plus, minus = mean_loss(loss, y, raw + step), mean_loss(loss, y, raw - step)
            centre = mean_loss(loss, y, raw)
            assert -5 * (plus - minus) / (2 * eps) == pytest.approx(g[i], abs=1e-6)
            assert 5 * (plus - 2 * centre + minus) / eps**2 == pytest.approx(h[i], abs=1e-3)

    def test_losses_at_known_points(self):
        assert mean_loss("squared", np.array([1.0, 3.0]), np.array([0.0, 0.0])) == pytest.approx(2.5)
        assert mean_loss("logistic", np.array([1.0, 0.0]), np.zeros(2)) == pytest.approx(np.log(2.0))

    def test_logistic_loss_and_gradients_stay_finite_for_huge_scores(self):
        y = np.array([1.0, 0.0, 1.0, 0.0])
        raw = np.array([800.0, -800.0, -800.0, 800.0])
        assert mean_loss("logistic", y, raw) == pytest.approx(400.0)  # two rows right (loss 0), two wrong by 800
        g, h = gradients("logistic", y, raw)
        np.testing.assert_allclose(g, [0.0, 0.0, 1.0, -1.0])
        assert np.isfinite(h).all()

    def test_newton_leaf_values_by_hand(self):
        tree = fit_tree(np.arange(6.0)[:, None], np.array([0.0, 0, 0, 1, 1, 1]), max_depth=1)  # nodes 0, 1, 2
        leaf = np.array([1, 1, 2, 2, 2])
        g = np.array([1.0, 2.0, -1.0, -1.0, 0.5])
        h = np.array([0.5, 0.5, 1.0, 1.0, 1.0])
        np.testing.assert_allclose(newton_leaf_values(tree, leaf, g, h, 0.0), [0.0, 3.0, -0.5])
        np.testing.assert_allclose(newton_leaf_values(tree, leaf, g, h, 1.0), [0.0, 1.5, -0.375])
        with pytest.raises(ValueError):
            newton_leaf_values(tree, leaf, g, h, -0.1)


class TestStage:
    def test_squared_loss_without_penalty_keeps_the_leaf_mean_of_the_residuals(self):
        X, y = friedman(9, n=80)
        raw = y.mean() + np.random.default_rng(0).normal(0, 2, 80)  # a non-constant score, as after a few stages
        tree = fit_stage(X, y, raw, "squared", 3, 1, 0.0)
        np.testing.assert_allclose(tree_predict(tree, X), tree_predict(fit_tree(X, y - raw, 3), X), atol=1e-12)

    def test_penalty_divides_by_count_plus_lambda(self):
        X, y = friedman(10, n=80)
        raw = y.mean() + np.random.default_rng(1).normal(0, 2, 80)
        tree = fit_stage(X, y, raw, "squared", 2, 1, 4.0)
        leaf = tree_apply(tree, X)
        for node in np.unique(leaf):
            rows = leaf == node
            assert tree.value[node] == pytest.approx((y - raw)[rows].sum() / (rows.sum() + 4.0))

    def test_logistic_leaf_is_one_newton_step(self):
        X, y = binary(11, n=60)
        raw = np.random.default_rng(2).normal(0, 1, 60)
        tree = fit_stage(X, y, raw, "logistic", 2, 1, 0.0)
        leaf = tree_apply(tree, X)
        p = sigmoid(raw)
        structure = fit_tree(X, y - p, 2)  # least squares on the negative gradient, not on the Newton targets
        np.testing.assert_array_equal(tree.feature, structure.feature)
        np.testing.assert_array_equal(tree.threshold, structure.threshold)
        for node in np.unique(leaf):
            rows = leaf == node
            assert tree.value[node] == pytest.approx((y - p)[rows].sum() / (p * (1 - p))[rows].sum())


class TestBoosting:
    def test_one_full_step_of_squared_loss_gives_the_leaf_means_of_y(self):
        X = np.arange(8.0)[:, None]
        y = np.array([1.0, 1.0, 2.0, 2.0, 7.0, 9.0, 9.0, 9.0])
        model = fit_gradient_boosting(X, y, n_estimators=1, learning_rate=1.0, max_depth=1)
        assert isinstance(model, BoostingModel)
        assert model.init == pytest.approx(5.0)
        np.testing.assert_allclose(boosting_raw(model, X), [1.5, 1.5, 1.5, 1.5, 8.5, 8.5, 8.5, 8.5])

    def test_one_full_step_of_logistic_loss_by_hand(self):
        X = np.arange(6.0)[:, None]
        y = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        model = fit_gradient_boosting(X, y, "logistic", n_estimators=1, learning_rate=1.0, max_depth=1)
        f0 = np.log(2.0)  # p = 2/3
        p, w = 2 / 3, 2 / 3 * 1 / 3
        left, right = (0 - p) * 2 / (2 * w), (1 - p) * 4 / (4 * w)  # root splits at 1.5
        np.testing.assert_allclose(boosting_raw(model, X), f0 + np.array([left] * 2 + [right] * 4))

    def test_follows_the_specified_stages(self):
        X, y = friedman(12, n=70)
        model = fit_gradient_boosting(X, y, n_estimators=3, learning_rate=0.5, max_depth=2, reg_lambda=1.0)
        raw = np.full(70, y.mean())
        losses = [mean_loss("squared", y, raw)]
        for tree in model.trees:
            want = fit_stage(X, y, raw, "squared", 2, 1, 1.0)
            np.testing.assert_allclose(tree.value, want.value, atol=1e-12)
            raw = raw + 0.5 * tree_predict(want, X)
            losses.append(mean_loss("squared", y, raw))
        np.testing.assert_allclose(boosting_raw(model, X), raw)
        np.testing.assert_allclose(model.train_loss, losses)
        assert model.val_loss is None

    def test_subsampling_draws_rows_from_one_rng(self):
        X, y = binary(13, n=90)
        model = fit_gradient_boosting(X, y, "logistic", n_estimators=3, max_depth=2, subsample=0.5, seed=4)
        rng = np.random.default_rng(4)
        raw = np.full(90, model.init)
        for tree in model.trees:
            rows = stage_rows(90, 0.5, rng)
            want = fit_stage(X[rows], y[rows], raw[rows], "logistic", 2, 1, 0.0)
            np.testing.assert_allclose(tree.value, want.value, atol=1e-12)
            raw = raw + 0.1 * tree_predict(want, X)
        np.testing.assert_allclose(boosting_raw(model, X), raw)

    @pytest.mark.parametrize("learning_rate", [1.0, 0.3])
    def test_squared_training_loss_never_increases(self, learning_rate):
        X, y = friedman(14, n=120)
        model = fit_gradient_boosting(X, y, n_estimators=40, learning_rate=learning_rate, max_depth=2)
        assert len(model.train_loss) == 41
        assert np.all(np.diff(model.train_loss) <= 1e-12)

    def test_logistic_training_loss_goes_down(self):
        X, y = binary(15)
        model = fit_gradient_boosting(X, y, "logistic", n_estimators=30, max_depth=2)
        assert np.all(np.diff(model.train_loss) < 0)
        assert model.train_loss[0] == pytest.approx(mean_loss("logistic", y, np.full(y.size, model.init)))

    @pytest.mark.parametrize("rounds", [1, 10])
    def test_early_stopping_keeps_the_trees_up_to_the_best_validation_stage(self, rounds):
        X, y = friedman(16, n=150)
        X_val, y_val = friedman(17, n=150)
        kwargs = {"n_estimators": 400, "learning_rate": 0.5, "max_depth": 3, "early_stopping_rounds": rounds}
        model = fit_gradient_boosting(X, y, X_val=X_val, y_val=y_val, **kwargs)
        best = int(np.argmin(model.val_loss))
        assert best > 0
        assert len(model.trees) == best
        assert len(model.val_loss) == len(model.train_loss) == best + rounds + 1
        np.testing.assert_allclose(mean_loss("squared", y_val, boosting_raw(model, X_val)), model.val_loss[best])

    def test_keeps_no_tree_when_the_first_one_already_hurts(self):
        X = np.linspace(0, 1, 40)[:, None]
        model = fit_gradient_boosting(
            X, X[:, 0], n_estimators=50, max_depth=1, X_val=X, y_val=-X[:, 0], early_stopping_rounds=3
        )
        assert len(model.trees) == 0 and len(model.val_loss) == 4
        np.testing.assert_allclose(boosting_raw(model, X), 0.5)

    def test_a_validation_plateau_does_not_move_the_best_stage(self):
        X = np.arange(8.0)[:, None]
        y = np.array([0.0] * 4 + [1.0] * 4)
        model = fit_gradient_boosting(
            X, y, n_estimators=20, learning_rate=1.0, max_depth=1, X_val=X, y_val=y, early_stopping_rounds=3
        )
        # stage 1 fits y exactly; every later tree is one leaf of value 0, so the validation loss stays 0
        np.testing.assert_array_equal(model.val_loss, [0.125, 0.0, 0.0, 0.0, 0.0])
        assert len(model.trees) == 1

    def test_without_early_stopping_every_tree_is_kept(self):
        X = np.linspace(0, 1, 40)[:, None]
        model = fit_gradient_boosting(X, X[:, 0], n_estimators=12, max_depth=1, X_val=X, y_val=-X[:, 0])
        assert int(np.argmin(model.val_loss)) == 0  # the validation loss only gets worse, yet no tree is dropped
        assert len(model.trees) == 12 and model.val_loss.shape == (13,)

    def test_shrinkage_with_more_trees_beats_full_steps_on_new_data(self):
        X, y = friedman(19, n=200)
        X_val, y_val = friedman(20, n=500)
        full = fit_gradient_boosting(X, y, n_estimators=150, learning_rate=1.0, X_val=X_val, y_val=y_val)
        small = fit_gradient_boosting(X, y, n_estimators=150, learning_rate=0.1, X_val=X_val, y_val=y_val)
        assert small.val_loss.min() < 0.8 * full.val_loss.min()

    def test_raw_score_with_a_prefix_of_the_trees(self):
        X, y = friedman(21, n=50)
        model = fit_gradient_boosting(X, y, n_estimators=5, learning_rate=0.2, max_depth=2)
        np.testing.assert_allclose(boosting_raw(model, X, 0), y.mean())
        partial = y.mean() + 0.2 * sum(tree_predict(tree, X) for tree in model.trees[:2])
        np.testing.assert_allclose(boosting_raw(model, X, 2), partial)
        for bad in (-1, 6):
            with pytest.raises(ValueError):
                boosting_raw(model, X, bad)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"loss": "huber"},
            {"n_estimators": 0},
            {"learning_rate": 1.5},
            {"subsample": 0.0},
            {"reg_lambda": -1.0},
            {"early_stopping_rounds": 5},
            {"early_stopping_rounds": 0, "X_val": "same", "y_val": "same"},
            {"X_val": np.ones((5, 2)), "y_val": np.ones(5)},
            {"loss": "logistic"},
        ],
    )
    def test_rejects_bad_arguments(self, kwargs):
        X, y = friedman(22, n=30)
        kwargs = {
            key: (X if key == "X_val" else y) if isinstance(value, str) and value == "same" else value
            for key, value in kwargs.items()
        }
        with pytest.raises(ValueError):
            fit_gradient_boosting(X, y, n_estimators=kwargs.pop("n_estimators", 3), **kwargs)

    def test_does_not_modify_its_inputs(self):
        X, y = binary(23, n=80)
        X_val, y_val = binary(24, n=40)
        copies = X.copy(), y.copy(), X_val.copy(), y_val.copy()
        fit_gradient_boosting(X, y, "logistic", n_estimators=5, subsample=0.7, X_val=X_val, y_val=y_val)
        for original, copy in zip((X, y, X_val, y_val), copies, strict=True):
            np.testing.assert_array_equal(original, copy)
