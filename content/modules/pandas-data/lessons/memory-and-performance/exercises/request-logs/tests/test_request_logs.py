import tracemalloc

import numpy as np
import pandas as pd
import pytest
from request_logs import endpoint_stats, shrink_dtypes, slowest_requests

ENDPOINTS = ["/v1/chat", "/v1/embed", "/v1/models", "/health", "/v1/complete"]


def make_logs(n, seed=0, base_latency=0.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "ts": pd.Timestamp("2026-06-01T00:00:00Z") + pd.to_timedelta(np.arange(n) * 7, unit="ms"),
            "endpoint": rng.choice(ENDPOINTS, n, p=[0.5, 0.2, 0.1, 0.15, 0.05]),
            "status": rng.choice([200, 201, 400, 429, 500, 503], n, p=[0.8, 0.05, 0.05, 0.04, 0.04, 0.02]),
            "latency_ms": base_latency + rng.lognormal(4.0, 1.0, n),
            "bytes": rng.integers(100, 100_000, n),
        }
    )


def reference_stats(logs):
    g = logs.groupby("endpoint")
    return pd.DataFrame(
        {
            "count": g.size(),
            "mean_ms": g["latency_ms"].mean(),
            "std_ms": g["latency_ms"].std(ddof=1),
            "max_ms": g["latency_ms"].max(),
            "error_rate": g["status"].apply(lambda s: (s >= 500).mean()),
        }
    )


@pytest.fixture(scope="module")
def big_log(tmp_path_factory):
    path = tmp_path_factory.mktemp("logs") / "big.csv"
    logs = make_logs(400_000, seed=1)
    logs.to_csv(path, index=False)
    return path, logs


# shrink_dtypes


@pytest.fixture
def frame():
    rng = np.random.default_rng(2)
    n = 50_000
    return pd.DataFrame(
        {
            "endpoint": rng.choice(ENDPOINTS, n),
            "request_id": [f"req-{i:08d}" for i in range(n)],
            "status": rng.choice([200, 404, 500], n).astype(np.int64),
            "user_id": rng.integers(0, 1_000_000, n),
            "delta": rng.integers(-100, 101, n),
            "latency_ms": rng.random(n),
            "cached": rng.random(n) < 0.3,
            "retries": pd.array(rng.integers(0, 3, n), dtype="Int64"),
        }
    )


def test_shrink_dtypes_types(frame):
    small = shrink_dtypes(frame)
    assert isinstance(small["endpoint"].dtype, pd.CategoricalDtype), "5 distinct values in 50 000 rows: category"
    assert not isinstance(small["request_id"].dtype, pd.CategoricalDtype), "unique strings gain nothing as category"
    assert small["status"].dtype == np.uint16 and small["user_id"].dtype == np.uint32
    assert small["delta"].dtype == np.int8, "negative values need a signed type"
    assert small["latency_ms"].dtype == np.float64, "floats are not narrowed: that would lose precision"
    assert small["cached"].dtype == np.bool_ and small["retries"].dtype == pd.Int64Dtype()
    assert list(small.columns) == list(frame.columns) and small.index.equals(frame.index)


def test_shrink_dtypes_keeps_values_and_saves_memory(frame):
    before = frame.copy()
    small = shrink_dtypes(frame)
    pd.testing.assert_frame_equal(frame, before, obj="the input must not be modified")
    pd.testing.assert_frame_equal(small.astype(frame.dtypes.to_dict()), frame, obj="values must be unchanged")
    saved = frame.memory_usage(deep=True).sum() / small.memory_usage(deep=True).sum()
    assert saved > 1.5, f"only {saved:.2f}x smaller"


def test_shrink_dtypes_threshold():
    df = pd.DataFrame({"a": ["x", "y", "x", "y"], "b": ["x", "y", "z", "x"]})
    small = shrink_dtypes(df, max_unique_ratio=0.5)
    assert isinstance(small["a"].dtype, pd.CategoricalDtype), "2 distinct of 4 is at the threshold: category"
    assert not isinstance(small["b"].dtype, pd.CategoricalDtype)


# endpoint_stats


def test_endpoint_stats_match_a_full_read(big_log):
    path, logs = big_log
    got = endpoint_stats(path, chunksize=60_000)
    expected = reference_stats(logs)
    assert list(got.columns) == ["count", "mean_ms", "std_ms", "max_ms", "error_rate"]
    assert got.index.name == "endpoint" and got.index.tolist() == sorted(ENDPOINTS)
    assert got["count"].dtype == np.int64 and got["count"].tolist() == expected["count"].tolist()
    for col in ("mean_ms", "std_ms", "max_ms", "error_rate"):
        assert np.allclose(got[col], expected[col], rtol=1e-9), col


def test_endpoint_stats_with_uneven_chunks(tmp_path):
    logs = make_logs(1_000, seed=3)
    logs.loc[999, "endpoint"] = "/v1/rare"  # one request, in the last chunk only: std is NaN
    logs.to_csv(tmp_path / "small.csv", index=False)
    expected = reference_stats(logs)
    for chunksize in (1, 7, 333, 5_000):
        got = endpoint_stats(tmp_path / "small.csv", chunksize=chunksize)
        assert got.loc["/v1/rare", "count"] == 1 and np.isnan(got.loc["/v1/rare", "std_ms"])
        pd.testing.assert_frame_equal(got, expected.rename_axis("endpoint"), check_dtype=False, rtol=1e-9)


def test_endpoint_stats_are_numerically_stable(tmp_path):
    logs = make_logs(20_000, seed=4)
    logs["latency_ms"] = 1e9 + logs["latency_ms"] / 1e3  # a tiny spread on a huge offset
    logs.to_csv(tmp_path / "offset.csv", index=False, float_format="%.6f")
    logs = pd.read_csv(tmp_path / "offset.csv")
    got = endpoint_stats(tmp_path / "offset.csv", chunksize=1_000)
    expected = reference_stats(logs)
    assert np.allclose(got["std_ms"], expected["std_ms"], rtol=1e-6), "sum of squares cancels: merge means and M2"


def test_endpoint_stats_skip_requests_without_a_latency(tmp_path):
    logs = make_logs(200, seed=6)
    logs.loc[logs.index % 7 == 0, "latency_ms"] = np.nan
    logs.loc[3, "status"] = np.nan
    logs.to_csv(tmp_path / "gaps.csv", index=False)
    expected = reference_stats(logs.dropna(subset=["latency_ms"]))
    for chunksize in (1, 2, 50, 1_000):
        got = endpoint_stats(tmp_path / "gaps.csv", chunksize=chunksize)
        pd.testing.assert_frame_equal(got, expected.rename_axis("endpoint"), check_dtype=False, rtol=1e-9)


def test_endpoint_stats_read_the_file_once_in_chunks(big_log, monkeypatch):
    path, _ = big_log
    calls = []
    real_read_csv = pd.read_csv

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    endpoint_stats(path, chunksize=123_457)
    assert len(calls) == 1, f"read_csv called {len(calls)} times: merge the chunk partials instead of a second pass"
    assert calls[0].get("chunksize") == 123_457, "pass the chunksize argument on to read_csv"
    assert set(calls[0].get("usecols") or []) <= {"endpoint", "status", "latency_ms"} and calls[0].get("usecols"), (
        "read only the columns you need (usecols)"
    )


def test_endpoint_stats_of_an_empty_log(tmp_path):
    (tmp_path / "empty.csv").write_text("ts,endpoint,status,latency_ms,bytes\n")
    got = endpoint_stats(tmp_path / "empty.csv")
    assert got.empty and list(got.columns) == ["count", "mean_ms", "std_ms", "max_ms", "error_rate"]


def traced_peak(f):
    tracemalloc.start()
    try:
        f()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_endpoint_stats_never_loads_the_whole_file(big_log):
    path, _ = big_log
    peak = traced_peak(lambda: endpoint_stats(path, chunksize=20_000))
    assert peak < 3_000_000, f"peak {peak / 1e6:.1f} MB: read with chunksize and only the columns you need"


# slowest_requests


def test_slowest_requests_match_a_full_read(big_log):
    path, _ = big_log
    got = slowest_requests(path, 25, chunksize=70_000)
    expected = pd.read_csv(path).nlargest(25, "latency_ms").reset_index(drop=True)
    pd.testing.assert_frame_equal(got, expected)


def test_slowest_requests_ties_keep_the_earliest(tmp_path):
    logs = make_logs(100, seed=5)
    logs["latency_ms"] = 1.0
    logs.loc[[10, 40, 70, 95], "latency_ms"] = 9.0
    logs.to_csv(tmp_path / "ties.csv", index=False)
    got = slowest_requests(tmp_path / "ties.csv", 3, chunksize=30)
    assert got["bytes"].tolist() == logs.loc[[10, 40, 70], "bytes"].tolist(), "on equal latency the earlier row wins"
    assert isinstance(got.index, pd.RangeIndex) and got.index.tolist() == [0, 1, 2]
    one_chunk = slowest_requests(tmp_path / "ties.csv", 3, chunksize=1_000)
    assert one_chunk.index.tolist() == [0, 1, 2], "index 0..k-1, not the row numbers of the file"
    assert len(slowest_requests(tmp_path / "ties.csv", 500, chunksize=30)) == 100, "k above the row count: every row"


def test_slowest_requests_of_an_empty_log(tmp_path):
    (tmp_path / "empty.csv").write_text("ts,endpoint,status,latency_ms,bytes\n")
    got = slowest_requests(tmp_path / "empty.csv", 5)
    assert got.empty and list(got.columns) == ["ts", "endpoint", "status", "latency_ms", "bytes"]


def test_slowest_requests_validates_and_streams(big_log):
    path, _ = big_log
    with pytest.raises(ValueError):
        slowest_requests(path, 0)
    peak = traced_peak(lambda: slowest_requests(path, 10, chunksize=20_000))
    assert peak < 6_000_000, f"peak {peak / 1e6:.1f} MB: keep only the current top k between chunks"
