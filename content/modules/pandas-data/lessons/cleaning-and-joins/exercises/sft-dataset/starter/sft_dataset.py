"""Cleaning raw prompt/response records into a fine-tuning set: types, text, dedup, labels and a leak-free split."""

from __future__ import annotations

import pandas as pd

RAW_COLUMNS = ("id", "prompt", "response", "created_at", "rating")
HASH_BUCKETS = 10_000
ID_PATTERN = r"\d{1,18}"  # plain digits; 18 of them always fit in int64


def normalize_text(text: pd.Series) -> pd.Series:
    """Trim and collapse every run of whitespace into one space; missing text becomes the empty string."""
    return text.astype("str").fillna("").str.replace(r"\s+", " ", regex=True).str.strip()


def clean_samples(raw: pd.DataFrame) -> pd.DataFrame:
    """Typed, normalized, deduplicated records sorted by id; rows without a usable id, prompt or response are dropped."""
    raise NotImplementedError


def attach_labels(samples: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Left-join one label per sample id; also return, sorted, the label ids that match no sample.

    Ids must be unique on both sides (MergeError, a ValueError, otherwise); label ids may arrive as strings.
    The result keeps the rows of samples in their order.
    """
    raise NotImplementedError


def split_by_hash(samples: pd.DataFrame, val_fraction: float) -> pd.Series:
    """True for validation rows, chosen by a hash of the normalized prompt: stable across runs and row order."""
    raise NotImplementedError
