"""Request logs bigger than memory: compact dtypes, and per-endpoint statistics merged chunk by chunk."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

STATS_COLUMNS = ("count", "mean_ms", "std_ms", "max_ms", "error_rate")


def shrink_dtypes(df: pd.DataFrame, max_unique_ratio: float = 0.5) -> pd.DataFrame:
    """Same values, less memory: repetitive strings become category, integers the smallest type that holds them."""
    raise NotImplementedError


def chunk_stats(chunk: pd.DataFrame) -> pd.DataFrame:
    """Mergeable per-endpoint partials of one chunk: count, mean, M2 (sum of squared deviations), max, errors."""
    raise NotImplementedError


def merge_stats(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Chan et al.: combine two sets of partials without revisiting the data; endpoints missing on one side are 0."""
    raise NotImplementedError


def endpoint_stats(path: str | Path, chunksize: int = 100_000) -> pd.DataFrame:
    """Per-endpoint request statistics of a CSV log, reading at most chunksize rows at a time."""
    raise NotImplementedError


def slowest_requests(path: str | Path, k: int, chunksize: int = 100_000) -> pd.DataFrame:
    """The k slowest requests of a CSV log (all its columns), slowest first, index 0..k-1, reading chunk by chunk."""
    raise NotImplementedError
