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
    raise NotImplementedError


def latency_summary(runs: pd.DataFrame) -> pd.DataFrame:
    """Per model: run count, p50 and p95 latency, and throughput as total tokens over total seconds."""
    raise NotImplementedError


def relative_latency(runs: pd.DataFrame) -> pd.Series:
    """Each run's latency divided by the median latency of its (model, task) group, aligned with runs.index."""
    raise NotImplementedError


def regressions(runs: pd.DataFrame, baseline: str, candidate: str, min_drop: float) -> pd.DataFrame:
    """Tasks where candidate is less accurate than baseline by more than min_drop, on the samples both ran."""
    raise NotImplementedError
