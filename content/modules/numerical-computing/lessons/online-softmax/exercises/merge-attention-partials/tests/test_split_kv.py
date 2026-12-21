import itertools
import math

import numpy as np
import pytest
import split_kv
from split_kv import merge_partials, partial_attention, split_kv_attention

RNG = np.random.default_rng(31)


def full_attention(scores, values):
    m = np.max(scores)
    w = np.exp(scores - m)
    return w @ values / w.sum(), m + math.log(w.sum())


def test_worked_example_of_the_lesson():
    scores = np.array([1.0, 3.0, 2.0, 5.0])
    values = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    a = partial_attention(scores[:2], values[:2])
    b = partial_attention(scores[2:], values[2:])
    np.testing.assert_allclose(a[0], [0.11920292, 0.88079708], rtol=1e-7)
    assert a[1] == pytest.approx(3.12692801, rel=1e-8)
    out, lse = merge_partials([a, b])
    np.testing.assert_allclose(out, [1.71849545, 0.15382791], rtol=1e-7)
    assert lse == pytest.approx(5.18518245, rel=1e-8)


@pytest.mark.parametrize("n_splits", [1, 2, 3, 7, 40, 64])
def test_split_attention_matches_one_pass(n_splits):
    scores = RNG.standard_normal(40) * 4
    values = RNG.standard_normal((40, 6))
    np.testing.assert_allclose(
        split_kv_attention(scores, values, n_splits), full_attention(scores, values)[0], atol=1e-12
    )


def test_partial_lse_is_the_log_sum_exp():
    scores = RNG.standard_normal(9) * 3
    _, lse = partial_attention(scores, RNG.standard_normal((9, 2)))
    assert lse == pytest.approx(float(np.logaddexp.reduce(scores)), abs=1e-12)


def test_huge_and_very_negative_scores():
    scores = np.array([1000.0, 999.0, -1000.0, 1001.0, 998.0])
    values = RNG.standard_normal((5, 3))
    out, lse = partial_attention(scores, values)
    ref_out, ref_lse = full_attention(scores, values)
    np.testing.assert_allclose(out, ref_out, atol=1e-12)
    assert lse == pytest.approx(ref_lse, abs=1e-9)
    for n in (2, 3, 5):
        np.testing.assert_allclose(split_kv_attention(scores, values, n), ref_out, atol=1e-12)
    out, lse = merge_partials([(np.ones(2), 5000.0), (np.zeros(2), -5000.0)])
    np.testing.assert_allclose(out, np.ones(2), atol=1e-12)
    assert lse == pytest.approx(5000.0)


def test_masked_and_empty_chunks_contribute_nothing():
    values = RNG.standard_normal((6, 2))
    masked = np.array([-np.inf, -np.inf, -np.inf, 0.5, 1.5, -np.inf])
    out, lse = partial_attention(masked[:3], values[:3])
    np.testing.assert_array_equal(out, np.zeros(2))
    assert lse == -math.inf
    out, lse = partial_attention(np.array([]), np.zeros((0, 2)))
    np.testing.assert_array_equal(out, np.zeros(2))
    assert lse == -math.inf
    with np.errstate(all="raise"):  # no -inf - (-inf) anywhere
        got = split_kv_attention(masked, values, 3)
    keep = np.isfinite(masked)
    np.testing.assert_allclose(got, full_attention(masked[keep], values[keep])[0], atol=1e-12)


def test_everything_masked_gives_zeros_not_nan():
    out, lse = merge_partials([(np.zeros(3), -math.inf), (np.zeros(3), -math.inf)])
    np.testing.assert_array_equal(out, np.zeros(3))
    assert lse == -math.inf


def test_merging_one_part_changes_nothing():
    part = partial_attention(RNG.standard_normal(5), RNG.standard_normal((5, 4)))
    out, lse = merge_partials([part])
    np.testing.assert_allclose(out, part[0], atol=1e-15)
    assert lse == pytest.approx(part[1], abs=1e-15)


def test_merge_order_and_tree_shape_do_not_matter():
    scores = RNG.standard_normal(32) * 3
    values = RNG.standard_normal((32, 4))
    parts = [partial_attention(s, v) for s, v in zip(np.array_split(scores, 4), np.array_split(values, 4), strict=True)]
    flat = merge_partials(parts)
    for order in itertools.permutations(parts):
        out, lse = merge_partials(list(order))
        np.testing.assert_allclose(out, flat[0], atol=1e-12)
        assert lse == pytest.approx(flat[1], abs=1e-12)
    tree = merge_partials([merge_partials(parts[:2]), merge_partials(parts[2:])])
    np.testing.assert_allclose(tree[0], flat[0], atol=1e-12)
    assert tree[1] == pytest.approx(flat[1], abs=1e-12)
    np.testing.assert_allclose(flat[0], full_attention(scores, values)[0], atol=1e-12)


def test_merge_does_not_modify_its_inputs():
    parts = [(np.array([1.0, 2.0]), 0.5), (np.array([3.0, 4.0]), 1.5)]
    copies = [(o.copy(), lse) for o, lse in parts]
    merge_partials(parts)
    for (o, lse), (c, clse) in zip(parts, copies, strict=True):
        np.testing.assert_array_equal(o, c)
        assert lse == clse


def test_split_attention_goes_through_the_merge(monkeypatch):
    calls = []
    original = split_kv.merge_partials

    def spy(parts):
        calls.append(len(parts))
        return original(parts)

    monkeypatch.setattr(split_kv, "merge_partials", spy)
    scores = RNG.standard_normal(12)
    values = RNG.standard_normal((12, 3))
    got = split_kv.split_kv_attention(scores, values, 4)
    assert calls == [4], "split_kv_attention must merge the n_splits partial results with merge_partials"
    np.testing.assert_allclose(got, full_attention(scores, values)[0], atol=1e-12)


def test_invalid_split_count():
    with pytest.raises(ValueError):
        split_kv_attention(np.zeros(3), np.zeros((3, 1)), 0)
