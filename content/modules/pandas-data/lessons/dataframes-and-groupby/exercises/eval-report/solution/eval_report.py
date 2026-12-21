"""Summaries of an evaluation log: one row per (model, task, sample) run, built with groupby, pivot and transform."""

from __future__ import annotations

import pandas as pd

COLUMNS = ("model", "task", "sample_id", "correct", "latency_ms", "output_tokens")


def check_runs(runs: pd.DataFrame) -> None:
    """Raise ValueError unless runs has every column the summaries need."""
    missing = [c for c in COLUMNS if c not in runs.columns]
    if missing:
        raise ValueError(f"runs is missing columns {missing}")


def accuracy_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Accuracy per model (rows, sorted) and task (columns, sorted), plus "macro": the unweighted mean over tasks."""
    check_runs(runs)
    table = runs.pivot_table(index="model", columns="task", values="correct", aggfunc="mean").astype("float64")
    table = table.sort_index().sort_index(axis=1)
    table.columns.name = None
    return table.assign(macro=table.mean(axis=1))  # NaN for a task the model never ran is skipped, not counted as 0


def latency_summary(runs: pd.DataFrame) -> pd.DataFrame:
    """Per model: run count, p50 and p95 latency, and throughput as total tokens over total seconds."""
    check_runs(runs)
    by_model = runs.groupby("model")
    totals = by_model.agg(n=("latency_ms", "size"), tokens=("output_tokens", "sum"), ms=("latency_ms", "sum"))
    quantiles = by_model["latency_ms"].quantile([0.5, 0.95]).unstack()  # built-in, no Python call per group
    quantiles = quantiles.reindex(columns=[0.5, 0.95])  # an empty runs has no quantile columns at all
    return pd.DataFrame(
        {
            "n": totals["n"],
            "p50_ms": quantiles[0.5],
            "p95_ms": quantiles[0.95],
            # a ratio of sums, not a mean of per-run ratios: a 10-token run must not weigh as much as a 1000-token one
            "tokens_per_s": totals["tokens"] / (totals["ms"] / 1000.0),
        }
    )


def relative_latency(runs: pd.DataFrame) -> pd.Series:
    """Each run's latency divided by the median latency of its (model, task) group, aligned with runs.index."""
    check_runs(runs)
    medians = runs.groupby(["model", "task"])["latency_ms"].transform("median")
    return (runs["latency_ms"] / medians).rename("relative_latency")


def regressions(runs: pd.DataFrame, baseline: str, candidate: str, min_drop: float) -> pd.DataFrame:
    """Tasks where candidate is less accurate than baseline by more than min_drop, on the samples both ran."""
    check_runs(runs)
    pair = runs[runs["model"].isin([baseline, candidate])]
    per_sample = pair.pivot_table(index=["task", "sample_id"], columns="model", values="correct", aggfunc="mean")
    per_sample = per_sample.reindex(columns=[baseline, candidate]).dropna()  # paired: only samples both models ran
    per_task = per_sample.groupby(level="task").agg(
        baseline=(baseline, "mean"), candidate=(candidate, "mean"), n=(baseline, "size")
    )
    per_task["delta"] = per_task["candidate"] - per_task["baseline"]
    worse = per_task[per_task["delta"] < -min_drop].sort_values("delta", kind="stable")  # ties stay in task order
    return worse.reset_index()[["task", "baseline", "candidate", "delta", "n"]]
