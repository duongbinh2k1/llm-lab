import time

import numpy as np
import pandas as pd
import pytest
from eval_report import accuracy_table, latency_summary, regressions, relative_latency


def best_time(f, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return min(times)


def make_runs(rows):
    return pd.DataFrame(rows, columns=["model", "task", "sample_id", "correct", "latency_ms", "output_tokens"])


@pytest.fixture
def small():
    return make_runs(
        [
            ("beta", "math", 1, True, 100.0, 10),
            ("beta", "math", 2, False, 300.0, 30),
            ("beta", "code", 1, True, 200.0, 20),
            ("alpha", "math", 1, True, 50.0, 100),
            ("alpha", "math", 2, True, 150.0, 300),
            ("alpha", "math", 3, False, 1000.0, 100),
            ("alpha", "qa", 1, False, 400.0, 40),
        ]
    )


def random_runs(n, n_models=4, n_tasks=6, n_samples=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "model": rng.choice([f"m{i}" for i in range(n_models)], n),
            "task": rng.choice([f"t{i}" for i in range(n_tasks)], n),
            "sample_id": rng.integers(0, n_samples, n),
            "correct": rng.random(n) < 0.6,
            "latency_ms": rng.lognormal(5.0, 0.5, n),
            "output_tokens": rng.integers(1, 500, n),
        }
    )


def test_accuracy_table_by_hand(small):
    table = accuracy_table(small)
    assert list(table.index) == ["alpha", "beta"], "models sorted"
    assert list(table.columns) == ["code", "math", "qa", "macro"], "tasks sorted, then macro"
    assert (table.dtypes == np.float64).all()
    assert table.loc["alpha", "math"] == pytest.approx(2 / 3) and table.loc["beta", "math"] == 0.5
    assert np.isnan(table.loc["alpha", "code"]) and np.isnan(table.loc["beta", "qa"]), "a pair never run is NaN, not 0"
    assert table.loc["alpha", "macro"] == pytest.approx((2 / 3 + 0.0) / 2), "macro averages only the tasks run"
    assert table.loc["beta", "macro"] == pytest.approx((1.0 + 0.5) / 2)


def test_accuracy_table_matches_a_loop():
    runs = random_runs(20_000)
    table = accuracy_table(runs)
    for (model, task), group in runs.groupby(["model", "task"]):
        assert table.loc[model, task] == pytest.approx(group["correct"].mean())
    per_model = runs.groupby(["model", "task"])["correct"].mean().groupby("model").mean()
    assert np.allclose(table["macro"].to_numpy(), per_model.sort_index().to_numpy())


def test_latency_summary_by_hand(small):
    summary = latency_summary(small)
    assert list(summary.index) == ["alpha", "beta"]
    assert list(summary.columns) == ["n", "p50_ms", "p95_ms", "tokens_per_s"]
    alpha = summary.loc["alpha"]
    assert alpha["n"] == 4 and alpha["p50_ms"] == pytest.approx(275.0)
    assert alpha["p95_ms"] == pytest.approx(np.quantile([50.0, 150.0, 1000.0, 400.0], 0.95))
    assert alpha["tokens_per_s"] == pytest.approx(540 / 1.6), "total tokens over total seconds, not a mean of ratios"
    assert summary.loc["beta", "tokens_per_s"] == pytest.approx(60 / 0.6)


def test_relative_latency_keeps_the_index_and_the_input(small):
    runs = small.set_index(pd.Index([70, 10, 50, 30, 20, 60, 40], name="run")).sample(frac=1.0, random_state=0)
    before = runs.copy()
    rel = relative_latency(runs)
    assert isinstance(rel, pd.Series) and rel.index.equals(runs.index), "aligned with runs.index, in the same order"
    assert rel.loc[10] == pytest.approx(300.0 / 200.0), "beta/math median is 200"
    assert rel.loc[60] == pytest.approx(1000.0 / 150.0) and rel.loc[40] == pytest.approx(1.0)
    pd.testing.assert_frame_equal(runs, before, obj="runs must not be modified")


def test_regressions_compare_paired_samples_only():
    rows = []
    for sid in range(10):  # baseline gets 8/10 on math, candidate 5/10
        rows.append(("base", "math", sid, sid < 8, 100.0, 10))
        rows.append(("cand", "math", sid, sid < 5, 100.0, 10))
    for sid in range(10):  # code: both 7/10, but the candidate also ran 10 extra samples it always failed
        rows.append(("base", "code", sid, sid < 7, 100.0, 10))
        rows.append(("cand", "code", sid, sid < 7, 100.0, 10))
        rows.append(("cand", "code", 100 + sid, False, 100.0, 10))
    rows.append(("other", "math", 0, False, 100.0, 10))
    result = regressions(make_runs(rows), "base", "cand", 0.1)
    assert list(result.columns) == ["task", "baseline", "candidate", "delta", "n"]
    assert result["task"].tolist() == ["math"], "code is a tie on the paired samples, not a drop from 0.7 to 0.35"
    row = result.iloc[0]
    assert (row["baseline"], row["candidate"], row["n"]) == (pytest.approx(0.8), pytest.approx(0.5), 10)
    assert row["delta"] == pytest.approx(-0.3)


def test_regressions_need_a_drop_larger_than_min_drop():
    rows = [("base", "qa", sid, sid < 3, 100.0, 10) for sid in range(4)]
    rows += [("cand", "qa", sid, sid < 1, 100.0, 10) for sid in range(4)]  # 0.75 -> 0.25: a drop of exactly 0.5
    assert regressions(make_runs(rows), "base", "cand", 0.5).empty, "a drop equal to min_drop is not a regression"
    assert len(regressions(make_runs(rows), "base", "cand", 0.25)) == 1


def test_regressions_threshold_and_order():
    runs = random_runs(30_000, n_models=2, n_tasks=8, seed=1)
    result = regressions(runs, "m0", "m1", 0.0)
    assert result["delta"].is_monotonic_increasing and (result["delta"] < 0).all()
    assert regressions(runs, "m0", "m1", 1.0).empty
    assert list(regressions(runs, "m0", "m1", 1.0).columns) == ["task", "baseline", "candidate", "delta", "n"]


def test_missing_columns_are_rejected(small):
    for f in (accuracy_table, latency_summary, relative_latency):
        with pytest.raises(ValueError):
            f(small.drop(columns="latency_ms" if f is not accuracy_table else "correct"))
    with pytest.raises(ValueError):
        regressions(small.drop(columns="sample_id"), "alpha", "beta", 0.0)


def test_empty_runs_give_empty_tables(small):
    empty = small.iloc[0:0]
    assert accuracy_table(empty).empty
    summary = latency_summary(empty)
    assert summary.empty and list(summary.columns) == ["n", "p50_ms", "p95_ms", "tokens_per_s"]
    assert relative_latency(empty).empty


def test_group_operations_are_vectorized():
    runs = random_runs(300_000, n_models=50, n_tasks=40, seed=2)  # 2000 (model, task) groups

    def per_group_python():
        return runs.groupby(["model", "task"])["latency_ms"].apply(lambda s: s / s.median())

    slow = best_time(per_group_python, repeats=1)
    mine = best_time(lambda: relative_latency(runs))
    assert mine < slow / 5, f"{mine * 1e3:.0f} ms vs {slow * 1e3:.0f} ms with a Python function per group: transform"
