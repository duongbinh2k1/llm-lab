"""Request logs bigger than memory: compact dtypes, and per-endpoint statistics merged chunk by chunk."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STATS_COLUMNS = ("count", "mean_ms", "std_ms", "max_ms", "error_rate")


def shrink_dtypes(df: pd.DataFrame, max_unique_ratio: float = 0.5) -> pd.DataFrame:
    """Same values, less memory: repetitive strings become category, integers the smallest type that holds them."""
    columns = {}
    for name, col in df.items():
        if pd.api.types.is_string_dtype(col) and col.nunique(dropna=False) <= max_unique_ratio * len(col):
            columns[name] = col.astype("category")
        elif pd.api.types.is_integer_dtype(col) and not isinstance(col.dtype, pd.api.extensions.ExtensionDtype):
            unsigned = len(col) == 0 or col.min() >= 0
            columns[name] = pd.to_numeric(col, downcast="unsigned" if unsigned else "integer")
        else:
            columns[name] = col  # floats, bools, datetimes and unique strings are kept as they are
    return pd.DataFrame(columns, index=df.index)


def chunk_stats(chunk: pd.DataFrame) -> pd.DataFrame:
    """Mergeable per-endpoint partials of one chunk: count, mean, M2 (sum of squared deviations), max, errors."""
    by_endpoint = chunk.groupby("endpoint", sort=False)
    partial = by_endpoint["latency_ms"].agg(count="size", mean="mean", max="max")
    deviation = chunk["latency_ms"] - by_endpoint["latency_ms"].transform("mean")
    partial["m2"] = (deviation**2).groupby(chunk["endpoint"], sort=False).sum()
    partial["errors"] = (chunk["status"] >= 500).groupby(chunk["endpoint"], sort=False).sum()
    return partial


def merge_stats(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Chan et al.: combine two sets of partials without revisiting the data; endpoints missing on one side are 0."""
    a, b = a.align(b, join="outer", fill_value=0)
    a["max"] = a["max"].where(a["count"] > 0, -np.inf)
    b["max"] = b["max"].where(b["count"] > 0, -np.inf)
    count = a["count"] + b["count"]
    delta = b["mean"] - a["mean"]
    return pd.DataFrame(
        {
            "count": count,
            "mean": a["mean"] + delta * b["count"] / count,
            "m2": a["m2"] + b["m2"] + delta**2 * a["count"] * b["count"] / count,
            "max": np.maximum(a["max"], b["max"]),
            "errors": a["errors"] + b["errors"],
        }
    )


def endpoint_stats(path: str | Path, chunksize: int = 100_000) -> pd.DataFrame:
    """Per-endpoint request statistics of a CSV log, reading at most chunksize rows at a time."""
    total: pd.DataFrame | None = None
    reader = pd.read_csv(
        path,
        usecols=["endpoint", "status", "latency_ms"],
        dtype={"endpoint": "str", "status": "float64", "latency_ms": "float64"},  # float: a blank cell is NaN
        chunksize=chunksize,
    )
    for chunk in reader:
        partial = chunk_stats(chunk.dropna(subset=["latency_ms"]))  # a request without a latency is skipped
        total = partial if total is None else merge_stats(total, partial)
    if total is None:
        return pd.DataFrame(columns=list(STATS_COLUMNS), index=pd.Index([], name="endpoint"))
    total = total.sort_index()
    variance = total["m2"] / (total["count"] - 1)  # sample variance; NaN for a single request (0 / 0)
    return pd.DataFrame(
        {
            "count": total["count"].astype("int64"),
            "mean_ms": total["mean"],
            "std_ms": np.sqrt(variance.where(total["count"] > 1)),
            "max_ms": total["max"],
            "error_rate": total["errors"] / total["count"],
        },
        index=total.index.rename("endpoint"),
    )


def slowest_requests(path: str | Path, k: int, chunksize: int = 100_000) -> pd.DataFrame:
    """The k slowest requests of a CSV log (all its columns), slowest first, index 0..k-1, reading chunk by chunk."""
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    best: pd.DataFrame | None = None
    for chunk in pd.read_csv(path, chunksize=chunksize):
        if chunk.empty:
            continue
        candidates = chunk if best is None else pd.concat([best, chunk], ignore_index=True)
        best = candidates.nlargest(k, "latency_ms", keep="first")  # earlier rows win ties
    if best is None or best.empty:
        return pd.read_csv(path, nrows=0)  # no rows: an empty frame that still has every column
    return best.reset_index(drop=True)
