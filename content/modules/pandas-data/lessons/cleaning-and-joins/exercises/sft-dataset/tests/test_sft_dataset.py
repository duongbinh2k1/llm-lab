import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import sft_dataset
from sft_dataset import attach_labels, clean_samples, split_by_hash

HERE = os.path.dirname(os.path.abspath(sft_dataset.__file__))  # run the subprocess where the module lives


def raw_frame(rows):
    return pd.DataFrame(rows, columns=["id", "prompt", "response", "created_at", "rating"], dtype=object)


@pytest.fixture
def raw():
    return raw_frame(
        [
            ("3", "  What is   a GPU?\n", "A processor.", "2026-03-01T10:00:00+07:00", "4"),
            (" 12 ", "Explain\tbackprop", " Chain rule. ", "2026-03-01T03:30:00Z", " 5"),
            ("007", "Name a prime", "7", "not a date", "n/a"),
            ("abc", "Bad id", "x", "2026-03-02T00:00:00Z", "3"),
            ("4.5", "Fractional id", "x", "2026-03-02T00:00:00Z", "3"),
            ("", "No id", "x", "2026-03-02T00:00:00Z", "3"),
            ("20", "   ", "Empty prompt", "2026-03-02T00:00:00Z", "3"),
            ("21", "No response", None, "2026-03-02T00:00:00Z", "3"),
            ("30", "Rate me", "ok", "2026-03-02T00:00:00Z", "4.5"),
            ("31", "Rate me again", "ok", "2026-03-02T00:00:00Z", "9"),
            ("32", "Rate me once more", "ok", "2026-03-02T00:00:00Z", ""),
            ("33", "Rating zero", "ok", "2026-03-02T00:00:00Z", "0"),
            ("34", "Rating six", "ok", "2026-03-02T00:00:00Z", "6"),
            ("35", "Rating negative", "ok", "2026-03-02T00:00:00Z", "-1"),
            ("36", "Rating one", "ok", "2026-03-02T00:00:00Z", "1"),
            ("37", "Rating five", "ok", "2026-03-02T00:00:00Z", "5 "),
            ("9007199254740993", "Huge id", "ok", "2026-03-02T00:00:00Z", "3"),
            ("1e3", "Exponent id", "ok", "2026-03-02T00:00:00Z", "3"),
            ("+6", "Signed id", "ok", "2026-03-02T00:00:00Z", "3"),
            ("4.0", "Float id", "ok", "2026-03-02T00:00:00Z", "3"),
            ("99999999999999999999", "Too big id", "ok", "2026-03-02T00:00:00Z", "3"),
        ]
    )


def test_types(raw):
    df = clean_samples(raw)
    assert list(df.columns) == ["id", "prompt", "response", "created_at", "rating"]
    assert df["id"].dtype == np.int64
    assert isinstance(df["created_at"].dtype, pd.DatetimeTZDtype) and str(df["created_at"].dt.tz) == "UTC"
    assert df["rating"].dtype == pd.Int64Dtype(), (
        "a nullable integer column: missing ratings must not turn it into float"
    )


def test_rows_and_values(raw):
    df = clean_samples(raw)
    assert df["id"].tolist() == [3, 7, 12, 30, 31, 32, 33, 34, 35, 36, 37, 9007199254740993], (
        "sorted by id; unusable ids, prompts and responses dropped; a 16-digit id must stay exact (no float64 detour)"
    )
    assert isinstance(df.index, pd.RangeIndex) and df.index.start == 0
    row = df.set_index("id")
    assert row.loc[3, "prompt"] == "What is a GPU?" and row.loc[12, "prompt"] == "Explain backprop"
    assert row.loc[12, "response"] == "Chain rule."
    assert row.loc[3, "created_at"] == pd.Timestamp("2026-03-01T03:00:00Z"), "convert every offset to UTC"
    assert row.loc[12, "created_at"] == pd.Timestamp("2026-03-01T03:30:00Z")
    assert pd.isna(row.loc[7, "created_at"]), "an unparseable time is NaT, the row stays"
    assert row.loc[3, "rating"] == 4 and row.loc[12, "rating"] == 5
    assert row.loc[36, "rating"] == 1 and row.loc[37, "rating"] == 5
    for i in (7, 30, 31, 32, 33, 34, 35):
        assert pd.isna(row.loc[i, "rating"]), f"id {i}: a missing, fractional or out-of-range rating is <NA>"


def test_input_is_not_modified(raw):
    before = raw.copy()
    clean_samples(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_duplicates_keep_the_newest(raw):
    dupes = raw_frame(
        [
            ("40", "Same question", "old", "2026-01-01T00:00:00Z", "1"),
            ("41", "  same   QUESTION ", "new", "2026-02-01T00:00:00Z", "2"),
            ("42", "SAME question", "no time", None, "3"),
            ("50", "Tie", "first", "2026-01-01T00:00:00Z", "1"),
            ("51", "tie", "second", "2026-01-01T00:00:00Z", "2"),
            ("60", "Undated", "first", None, "1"),
            ("61", "undated", "second", "garbage", "2"),
        ]
    )
    df = clean_samples(pd.concat([raw, dupes], ignore_index=True)).set_index("id")
    assert 41 in df.index and 40 not in df.index and 42 not in df.index, "keep the newest; a missing time is oldest"
    assert 50 in df.index and 51 not in df.index, "on equal times keep the row that came first"
    assert 60 in df.index and 61 not in df.index, "when no copy has a time, keep the first"
    assert df.loc[41, "prompt"] == "same QUESTION", "deduplicate case-insensitively but keep the text as written"


def test_ties_keep_the_first_row_at_scale():
    rng = np.random.default_rng(3)
    n = 3_000
    times = pd.Series(pd.to_datetime("2026-01-01T00:00:00Z") + pd.to_timedelta(rng.integers(0, 3, n), unit="D"))
    rows = pd.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            "prompt": [f"prompt {i % 40}" for i in range(n)],
            "response": "r",
            "created_at": times.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "rating": "3",
        }
    )
    expected = rows.assign(t=times).sort_values("t", ascending=False, kind="stable").drop_duplicates("prompt")
    got = clean_samples(rows)
    assert sorted(got["id"].tolist()) == sorted(int(i) for i in expected["id"]), "stable sort: first row wins ties"


def test_missing_columns(raw):
    with pytest.raises(ValueError):
        clean_samples(raw.drop(columns="rating"))


@pytest.fixture
def samples(raw):
    return clean_samples(raw)


def test_attach_labels(samples):
    labels = pd.DataFrame({"id": ["12", "3", "99", "5"], "label": ["good", "bad", "good", "bad"]})
    merged, unmatched = attach_labels(samples, labels)
    assert len(merged) == len(samples) and merged["id"].tolist() == samples["id"].tolist()
    assert merged.set_index("id").loc[[3, 12], "label"].tolist() == ["bad", "good"]
    assert merged.set_index("id")["label"].drop([3, 12]).isna().all(), "samples without a label keep a missing label"
    assert unmatched == [5, 99]
    assert list(merged.columns) == [*samples.columns, "label"]


def test_attach_labels_keeps_the_sample_order(samples):
    shuffled = samples.sample(frac=1.0, random_state=1).reset_index(drop=True)
    labels = pd.DataFrame({"id": [7, 99], "label": ["x", "y"], "annotator": ["a", "b"]})
    merged, unmatched = attach_labels(shuffled, labels)
    assert merged["id"].tolist() == shuffled["id"].tolist(), "same rows, same order as samples"
    assert list(merged.columns) == [*samples.columns, "label"], "only the label column is added"
    assert unmatched == [99]


def test_attach_labels_rejects_bad_keys(samples):
    for labels in (
        pd.DataFrame({"id": [3, 3], "label": ["a", "b"]}),  # two labels for one sample would duplicate it
        pd.DataFrame({"id": ["3", "x"], "label": ["a", "b"]}),
        pd.DataFrame({"id": ["3.5"], "label": ["a"]}),
    ):
        with pytest.raises(ValueError):
            attach_labels(samples, labels)
    with pytest.raises(ValueError):
        attach_labels(pd.concat([samples, samples.iloc[:1]]), pd.DataFrame({"id": [3], "label": ["a"]}))


def prompts(n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"prompt": [f"question {i} about {w}" for i, w in enumerate(rng.integers(0, 10**9, n))]})


def test_split_fraction_and_bounds():
    df = prompts(20_000)
    is_val = split_by_hash(df, 0.1)
    assert is_val.dtype == bool and is_val.index.equals(df.index)
    assert 0.09 < is_val.mean() < 0.11
    assert not split_by_hash(df, 0.0).any() and split_by_hash(df, 1.0).all()
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            split_by_hash(df, bad)


def test_split_ignores_row_order_and_index():
    df = prompts(2_000, seed=1)
    is_val = split_by_hash(df, 0.2)
    shuffled = df.sample(frac=1.0, random_state=0).set_index(pd.Index(np.arange(2_000) * 7 + 3))
    again = split_by_hash(shuffled, 0.2)
    assert again.index.equals(shuffled.index)
    assert np.array_equal(again.to_numpy(), is_val.loc[df.sample(frac=1.0, random_state=0).index].to_numpy())


def test_split_keeps_near_duplicates_together():
    base = prompts(500, seed=2)["prompt"]
    variants = pd.DataFrame({"prompt": pd.concat([base, "  " + base.str.upper() + " ", base.str.replace(" ", "\t ")])})
    is_val = split_by_hash(variants, 0.5).to_numpy().reshape(3, 500)
    assert (is_val == is_val[0]).all(), "copies that differ only in case or spacing must land on the same side"


def test_split_is_stable_across_processes():
    script = (
        "import pandas as pd; from sft_dataset import split_by_hash; "
        "df = pd.DataFrame({'prompt': [f'prompt number {i}' for i in range(300)]}); "
        "print(''.join('1' if v else '0' for v in split_by_hash(df, 0.5)))"
    )
    outputs = set()
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        result = subprocess.run(
            [sys.executable, "-c", script], env=env, cwd=HERE, capture_output=True, text=True, check=True
        )
        outputs.add(result.stdout.strip())
    assert len(outputs) == 1, "hash() of a str changes with PYTHONHASHSEED: use a stable hash"
