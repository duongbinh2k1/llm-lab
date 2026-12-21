"""Cleaning raw prompt/response records into a fine-tuning set: types, text, dedup, labels and a leak-free split."""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_COLUMNS = ("id", "prompt", "response", "created_at", "rating")
HASH_BUCKETS = 10_000
ID_PATTERN = r"\d{1,18}"  # plain digits; 18 of them always fit in int64


def normalize_text(text: pd.Series) -> pd.Series:
    """Trim and collapse every run of whitespace into one space; missing text becomes the empty string."""
    return text.astype("str").fillna("").str.replace(r"\s+", " ", regex=True).str.strip()


def clean_samples(raw: pd.DataFrame) -> pd.DataFrame:
    """Typed, normalized, deduplicated records sorted by id; rows without a usable id, prompt or response are dropped."""
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"raw is missing columns {missing}")
    id_text = raw["id"].astype("str").str.strip()
    valid_id = id_text.str.fullmatch(ID_PATTERN).fillna(False).astype(bool)
    df = pd.DataFrame(
        {
            "id": id_text,
            "prompt": normalize_text(raw["prompt"]),
            "response": normalize_text(raw["response"]),
            "created_at": pd.to_datetime(raw["created_at"], errors="coerce", utc=True, format="ISO8601"),
            "rating": pd.to_numeric(raw["rating"], errors="coerce"),
        }
    )
    usable = valid_id & (df["prompt"] != "") & (df["response"] != "")
    df = df[usable].astype({"id": "int64"})  # parse the digits directly: no float64 detour that rounds large ids
    rating = df["rating"]
    df["rating"] = rating.where((rating % 1 == 0) & rating.between(1, 5)).astype("Int64")  # 4.5 or 9 is no rating
    # one row per prompt, case-insensitively: keep the newest (a missing time counts as the oldest), first on ties
    df = df.assign(_key=df["prompt"].str.casefold())
    df = df.sort_values("created_at", ascending=False, na_position="last", kind="stable")
    df = df.drop_duplicates("_key", keep="first").drop(columns="_key")
    return df.sort_values("id", kind="stable").reset_index(drop=True)


def attach_labels(samples: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Left-join one label per sample id; also return, sorted, the label ids that match no sample.

    Ids must be unique on both sides (MergeError, a ValueError, otherwise); label ids may arrive as strings.
    The result keeps the rows of samples in their order.
    """
    id_text = labels["id"].astype("str").str.strip()
    if not id_text.str.fullmatch(ID_PATTERN).fillna(False).all():
        raise ValueError("every label id must be a non-negative integer")
    labels = pd.DataFrame({"id": id_text.astype("int64"), "label": labels["label"]})
    # a left merge keeps the left order (an outer merge would sort the keys)
    merged = samples.merge(labels, on="id", how="left", validate="one_to_one")
    unmatched = sorted(labels.loc[~labels["id"].isin(samples["id"]), "id"].tolist())
    return merged, unmatched


def split_by_hash(samples: pd.DataFrame, val_fraction: float) -> pd.Series:
    """True for validation rows, chosen by a hash of the normalized prompt: stable across runs and row order."""
    if not 0.0 <= val_fraction <= 1.0:
        raise ValueError(f"val_fraction must be in [0, 1], got {val_fraction}")
    key = normalize_text(samples["prompt"]).str.casefold()
    hashes = pd.util.hash_pandas_object(key, index=False).to_numpy()  # uint64, does not depend on PYTHONHASHSEED
    bucket = hashes % np.uint64(HASH_BUCKETS)
    return pd.Series(bucket < round(val_fraction * HASH_BUCKETS), index=samples.index, name="is_val")
