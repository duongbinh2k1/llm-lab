import math

import numpy as np
import pytest
from online_softmax import attention_row, online_softmax, online_stats


def stable_softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


class Tiles:
    """
    Blocks streamed like tiles through on-chip memory: one buffer, overwritten for every block, readable once.
    Code that keeps the blocks around instead of consuming each one sees only the last block's data.
    """

    def __init__(self, x, size):
        self._x = np.asarray(x, dtype=np.float64)
        self._size = size
        self._used = False

    def __iter__(self):
        assert not self._used, "the blocks were read twice: online code must make a single pass"
        self._used = True
        buffer = np.empty((self._size, *self._x.shape[1:]))
        for start in range(0, len(self._x), self._size):
            block = self._x[start : start + self._size]
            buffer[: len(block)] = block
            yield buffer[: len(block)]
            buffer.fill(np.nan)  # the tile is reused: a block kept after this point is garbage


def blocks_of(x, size):
    return Tiles(x, size)


def blocks(*arrays):
    """Explicit blocks of possibly different lengths, streamed the same way."""
    size = max(len(a) for a in arrays)
    return Tiles(np.concatenate([np.pad(np.asarray(a, dtype=float), (0, size - len(a)), constant_values=np.nan) for a in arrays]), size) if False else _Explicit(arrays)


class _Explicit:
    def __init__(self, arrays):
        self._arrays = [np.asarray(a, dtype=np.float64) for a in arrays]
        self._used = False

    def __iter__(self):
        assert not self._used, "the blocks were read twice: online code must make a single pass"
        self._used = True
        for a in self._arrays:
            buffer = a.copy()
            yield buffer
            buffer.fill(np.nan)


def test_stats_of_the_worked_example():
    m, d = online_stats(blocks([1.0], [3.0], [2.0]))
    assert m == 3.0, f"max of [1, 3, 2] is 3, got {m}"
    assert math.isclose(d, math.exp(-2) + 1 + math.exp(-1)), f"d should be e^-2 + e^0 + e^-1 ≈ 1.5032, got {d}"


@pytest.mark.parametrize("block_size", [1, 3, 7, 64, 1000])
def test_stats_match_logsumexp_for_any_block_size(block_size):
    x = np.random.default_rng(block_size).normal(scale=20.0, size=500)
    m, d = online_stats(blocks_of(x, block_size))
    expected = np.max(x) + math.log(np.sum(np.exp(x - np.max(x))))
    assert m == np.max(x), f"m must be the max of all logits, got {m}, expected {np.max(x)}"
    assert math.isclose(m + math.log(d), expected, rel_tol=1e-12), f"m + log d must be log-sum-exp ({expected}), got {m + math.log(d)}"


def test_stats_survive_huge_logits_and_a_rising_max():
    x = np.array([-1000.0, 0.0, 500.0, 1000.0])  # the max grows at every block
    m, d = online_stats(blocks_of(x, 1))
    assert m == 1000.0 and math.isclose(d, 1.0 + math.exp(-500.0)), f"expected (1000, ≈1), got ({m}, {d})"


def test_stats_skip_fully_masked_blocks():
    m, d = online_stats(blocks([-math.inf, -math.inf], [0.0, -math.inf], [-math.inf]))
    assert (m, d) == (0.0, 1.0), f"masked logits contribute nothing; expected (0, 1), got ({m}, {d})"


@pytest.mark.parametrize("block_size", [1, 4, 50])
def test_online_softmax_matches_the_stable_one(block_size):
    x = np.random.default_rng(0).normal(scale=300.0, size=200)
    got = online_softmax(x, block_size)
    assert np.all(np.isfinite(got)), "online softmax produced inf or nan"
    assert np.allclose(got, stable_softmax(x), rtol=1e-10, atol=1e-300), "online softmax differs from the stable softmax"


def test_online_softmax_with_masked_entries():
    x = np.array([2.0, -math.inf, 1.0, -math.inf, -math.inf, 0.0])
    got = online_softmax(x, 2)
    assert got[1] == 0.0 and got[3] == 0.0, f"masked positions get probability 0, got {got}"
    assert np.allclose(got, stable_softmax(x)), f"expected {stable_softmax(x)}, got {got}"


@pytest.mark.parametrize("block_size", [1, 5, 16, 100])
def test_attention_row_matches_full_attention(block_size):
    rng = np.random.default_rng(block_size)
    scores = rng.normal(scale=10.0, size=100)
    values = rng.normal(size=(100, 8))
    expected = stable_softmax(scores) @ values
    got = attention_row(blocks_of(scores, block_size), blocks_of(values, block_size))
    assert got.shape == (8,), f"one query gives one output vector of shape (8,), got {got.shape}"
    assert np.allclose(got, expected, rtol=1e-10), f"attention output differs from softmax(s) @ V; max error {np.max(np.abs(got - expected)):.2e}"


def test_attention_row_with_a_causally_masked_tail():
    scores = np.array([0.5, 2.0, 1.0, -math.inf, -math.inf, -math.inf])
    values = np.arange(12.0).reshape(6, 2)
    got = attention_row(blocks_of(scores, 3), blocks_of(values, 3))
    expected = stable_softmax(scores[:3]) @ values[:3]
    assert np.allclose(got, expected), f"a fully masked block must not change the output; expected {expected}, got {got}"


def test_attention_row_with_large_scores():
    scores = np.array([1000.0, 1001.0, 999.0])
    values = np.eye(3)
    got = attention_row(blocks_of(scores, 1), blocks_of(values, 1))
    assert np.allclose(got, stable_softmax(scores)), f"with V = I the output is softmax(s) itself; got {got}"


def test_online_softmax_goes_through_online_stats(monkeypatch):
    import online_softmax as module

    calls = []
    real = module.online_stats

    def spy(stream):
        calls.append(True)
        return real(stream)

    monkeypatch.setattr(module, "online_stats", spy)
    module.online_softmax(np.array([1.0, 2.0, 3.0]), 2)
    assert calls, "online_softmax must compute its statistics with online_stats"
