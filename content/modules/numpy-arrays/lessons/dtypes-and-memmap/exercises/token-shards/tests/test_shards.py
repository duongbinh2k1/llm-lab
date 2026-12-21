import os
import tracemalloc

import numpy as np
import pytest
from shards import HEADER_BYTES, MAGIC, VERSION, get_batch, open_shard, token_dtype, write_shard


def test_token_dtype_is_the_smallest_that_fits():
    assert token_dtype(256) == np.dtype("<u2")
    assert token_dtype(65_536) == np.dtype("<u2"), "ids 0..65535 fit in uint16"
    assert token_dtype(65_537) == np.dtype("<u4")
    assert token_dtype(2**32) == np.dtype("<u4")
    for bad in (0, 2**32 + 1):
        with pytest.raises(ValueError):
            token_dtype(bad)


def test_round_trip(tmp_path):
    tokens = np.random.default_rng(0).integers(0, 50_257, 10_000)
    write_shard(tmp_path / "a.bin", tokens, 50_257)
    shard = open_shard(tmp_path / "a.bin")
    assert isinstance(shard, np.memmap) and shard.dtype == np.dtype("<u2") and shard.shape == (10_000,)
    assert np.array_equal(shard, tokens)
    assert not shard.flags.writeable, "open the shard read-only"


def test_file_layout_is_exact_and_little_endian(tmp_path):
    tokens = np.array([1, 2, 70_000, 3])
    write_shard(tmp_path / "b.bin", tokens, 100_277)
    raw = (tmp_path / "b.bin").read_bytes()
    assert len(raw) == HEADER_BYTES + 4 * 4, "100 277 ids need 4 bytes per token"
    header = np.frombuffer(raw[:HEADER_BYTES], dtype="<i8")
    assert header[:5].tolist() == [MAGIC, VERSION, 4, 4, 100_277] and not header[5:].any()
    assert raw[HEADER_BYTES:] == tokens.astype("<u4").tobytes()


def test_small_vocab_uses_two_bytes(tmp_path):
    write_shard(tmp_path / "c.bin", np.arange(1000) % 50_257, 50_257)
    assert (tmp_path / "c.bin").stat().st_size == HEADER_BYTES + 2 * 1000


def test_empty_shard(tmp_path):
    write_shard(tmp_path / "e.bin", np.array([], dtype=np.int64), 10)
    assert open_shard(tmp_path / "e.bin").shape == (0,)


def test_write_validates_tokens(tmp_path):
    bad = [(np.array([0, 10]), 10), (np.array([-1]), 10), (np.array([[1]]), 10), (np.array([0.5]), 10)]
    bad += [(np.array([0]), 0), (np.array([0]), 2**32 + 1)]
    for tokens, vocab in bad:
        with pytest.raises(ValueError):
            write_shard(tmp_path / "bad.bin", tokens, vocab)
    assert list(tmp_path.iterdir()) == [], "a rejected write must not leave any file behind"


def test_a_failed_write_keeps_the_old_shard(tmp_path):
    path = tmp_path / "d.bin"
    write_shard(path, np.arange(5), 10)
    with pytest.raises(ValueError):
        write_shard(path, np.array([3, 99]), 10)
    assert np.array_equal(open_shard(path), np.arange(5))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["d.bin"], "no temporary file may be left behind"


def test_write_goes_through_a_temporary_file(tmp_path, monkeypatch):
    path = tmp_path / "f.bin"
    write_shard(path, np.arange(5), 10)

    def crash(src, dst):
        raise OSError("simulated crash before the rename")

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(OSError):
        write_shard(path, np.arange(7), 10)
    monkeypatch.undo()
    assert np.array_equal(open_shard(path), np.arange(5)), (
        "write to a temporary file, then os.replace it over the shard"
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.bin"], "clean up the temporary file when the write fails"


def corrupt(path, offset, *values):
    data = bytearray(path.read_bytes())
    data[offset : offset + 8 * len(values)] = np.array(values, dtype="<i8").tobytes()
    path.write_bytes(bytes(data))


def test_open_rejects_bad_files(tmp_path):
    path = tmp_path / "s.bin"
    write_shard(path, np.arange(100), 1000)
    good = path.read_bytes()
    cases = {
        "magic": lambda: corrupt(path, 0, 12345),
        "version": lambda: corrupt(path, 8, 2),
        "itemsize": lambda: corrupt(path, 16, 8, 25),  # 25 eight-byte tokens: the file size still matches
        "count": lambda: corrupt(path, 24, 101),
        "truncated": lambda: path.write_bytes(good[:-2]),
        "trailing bytes": lambda: path.write_bytes(good + bytes(2)),
        "no header": lambda: path.write_bytes(good[:100]),
    }
    for name, damage in cases.items():
        path.write_bytes(good)
        damage()
        try:
            open_shard(path)
        except ValueError:
            continue
        pytest.fail(f"accepted a shard with a bad {name}")


@pytest.fixture
def numbered(tmp_path):
    """A shard whose token at position i is i, so every window reveals where it starts."""
    write_shard(tmp_path / "n.bin", np.arange(300), 65_536)
    return open_shard(tmp_path / "n.bin")


def test_batch_targets_are_inputs_shifted_by_one(numbered):
    x, y = get_batch(numbered, 16, 8, np.random.default_rng(1))
    assert x.shape == y.shape == (16, 8) and x.dtype == y.dtype == np.int64
    assert np.array_equal(x, x[:, :1] + np.arange(8)), "each row is 8 consecutive tokens"
    assert np.array_equal(y, x + 1), "y is x shifted one token to the left"


def test_batch_starts_cover_every_valid_position(numbered):
    x, _ = get_batch(numbered, 20_000, 8, np.random.default_rng(2))
    starts = x[:, 0]
    assert starts.min() == 0 and starts.max() == 300 - 8 - 1, "the last window ends exactly at the last token"


def test_batch_is_reproducible(numbered):
    a = get_batch(numbered, 4, 8, np.random.default_rng(3))
    b = get_batch(numbered, 4, 8, np.random.default_rng(3))
    assert all(np.array_equal(p, q) for p, q in zip(a, b))


def test_batch_with_exactly_one_window(numbered):
    x, y = get_batch(numbered, 3, 299, np.random.default_rng(5))
    assert np.array_equal(x, np.tile(np.arange(299), (3, 1))) and np.array_equal(y, x + 1)


def test_batch_validates(numbered):
    for batch, block in ((0, 8), (4, 0), (4, 300), (4, 301)):
        with pytest.raises(ValueError):
            get_batch(numbered, batch, block, np.random.default_rng(0))


def test_reading_a_batch_does_not_load_the_shard(tmp_path):
    n = 20_000_000  # 40 MB on disk
    write_shard(tmp_path / "big.bin", np.zeros(n, dtype=np.uint16), 50_257)
    tracemalloc.start()
    try:
        shard = open_shard(tmp_path / "big.bin")
        get_batch(shard, 32, 512, np.random.default_rng(4))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2_000_000, f"peak {peak / 1e6:.1f} MB: memory-map the file instead of reading it"
