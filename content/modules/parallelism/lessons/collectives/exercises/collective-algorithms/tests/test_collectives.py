from __future__ import annotations

import math

import collectives as c
import numpy as np
import pytest
from comm import Fabric

ALPHA_S = 1e-5
LINK = 5e10


def random_buffers(p: int, n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(n) for _ in range(p)]


def integer_buffers(p: int, n: int) -> list[np.ndarray]:
    """Integers in float64: every order of addition gives the same exact sum."""
    rng = np.random.default_rng(1)
    return [rng.integers(-1000, 1000, n).astype(np.float64) for _ in range(p)]


def reference_slices(n: int, p: int) -> list[np.ndarray]:
    return np.array_split(np.arange(n), p)


class RecordingFabric(Fabric):
    """Keeps (src, dst) of every round, so that the prescribed order of messages can be checked."""

    def __init__(self, p: int, ranks_per_node: int | None = None) -> None:
        super().__init__(p, ranks_per_node)
        self.routes: list[set[tuple[int, int]]] = []

    def exchange(self, messages):
        batch = list(messages)
        self.routes.append({(m.src, m.dst) for m in batch})
        return super().exchange(batch)


class LossyFabric(Fabric):
    """Counts like a Fabric but delivers zeros, so that data read behind the back of the network shows up."""

    def exchange(self, messages):
        return {dst: np.zeros_like(payload) for dst, payload in super().exchange(messages).items()}


# --- chunk_slices ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("n", "p"), [(12, 4), (10, 4), (3, 5), (0, 3), (7, 1), (17, 16)])
def test_chunk_slices_match_array_split(n: int, p: int) -> None:
    got = [np.arange(n)[cut] for cut in c.chunk_slices(n, p)]
    expected = reference_slices(n, p)
    assert len(got) == p
    for i in range(p):
        assert got[i].tolist() == expected[i].tolist(), f"chunk {i} of n={n}, p={p}"


@pytest.mark.parametrize(("n", "p"), [(-1, 2), (4, 0)])
def test_chunk_slices_reject_bad_sizes(n: int, p: int) -> None:
    with pytest.raises(ValueError):
        c.chunk_slices(n, p)


# --- reduce-scatter and all-gather ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("p", "n"), [(1, 6), (2, 6), (3, 7), (4, 8), (5, 3), (8, 41)])
def test_reduce_scatter_gives_rank_r_chunk_r_of_the_sum(p: int, n: int) -> None:
    buffers = integer_buffers(p, n)
    total = np.sum(buffers, axis=0)
    result = c.ring_reduce_scatter(Fabric(p), buffers)
    for rank, positions in enumerate(reference_slices(n, p)):
        assert result[rank].tolist() == total[positions].tolist(), f"rank {rank} of {p}"


def test_reduce_scatter_sends_one_chunk_per_round_to_the_next_rank() -> None:
    fabric = RecordingFabric(4)
    c.ring_reduce_scatter(fabric, random_buffers(4, 8))
    assert fabric.routes == [{(0, 1), (1, 2), (2, 3), (3, 0)}] * 3
    assert fabric.bytes_sent == [3 * 2 * 8] * 4


def test_reduce_scatter_adds_along_the_ring_in_the_prescribed_order() -> None:
    # Chunk 0 starts at rank 1, then rank 2 and rank 0 add to it: (1 + 1e16) - 1e16 = 0 in float64, any order that
    # adds the two large numbers first gives 1.
    buffers = [np.array([-1e16, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([1e16, 0.0, 0.0])]
    assert c.ring_reduce_scatter(Fabric(3), buffers)[0].tolist() == [0.0]


def test_reduce_scatter_keeps_groups_apart_and_runs_them_together() -> None:
    fabric = Fabric(6)
    buffers = integer_buffers(6, 5)
    groups = [[0, 2, 4], [5, 3, 1]]
    result = c.ring_reduce_scatter(fabric, buffers, groups)
    assert fabric.rounds == 2, "both groups must share the rounds"
    for group in groups:
        total = np.sum([buffers[rank] for rank in group], axis=0)
        for position, rank in enumerate(group):
            assert result[rank].tolist() == total[reference_slices(5, 3)[position]].tolist()


@pytest.mark.parametrize("p", [1, 2, 3, 5])
def test_all_gather_joins_chunks_of_different_lengths(p: int) -> None:
    chunks = [np.full(rank + 1, float(rank)) for rank in range(p)]
    expected = np.concatenate(chunks).tolist()
    for rank, joined in enumerate(c.ring_all_gather(Fabric(p), chunks)):
        assert joined.tolist() == expected, f"rank {rank}"


def test_all_gather_forwards_every_chunk_once_around_the_ring() -> None:
    fabric = RecordingFabric(4)
    c.ring_all_gather(fabric, [np.zeros(3)] * 4)
    assert fabric.routes == [{(0, 1), (1, 2), (2, 3), (3, 0)}] * 3
    assert fabric.bytes_sent == [3 * 3 * 8] * 4


def test_all_gather_uses_group_order() -> None:
    chunks = [np.array([float(rank)]) for rank in range(4)]
    result = c.ring_all_gather(Fabric(4), chunks, [[2, 0], [1, 3]])
    assert [joined.tolist() for joined in result] == [[2.0, 0.0], [1.0, 3.0], [2.0, 0.0], [1.0, 3.0]]


# --- all-reduce -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("p", "n"), [(1, 5), (2, 9), (3, 9), (6, 4), (8, 100)])
def test_ring_all_reduce_equals_the_sum(p: int, n: int) -> None:
    buffers = random_buffers(p, n)
    for result in c.ring_all_reduce(Fabric(p), buffers):
        np.testing.assert_allclose(result, np.sum(buffers, axis=0), rtol=0, atol=1e-13)


@pytest.mark.parametrize("p", [2, 4, 8])
def test_ring_all_reduce_sends_two_times_p_minus_one_over_p(p: int) -> None:
    fabric = Fabric(p)
    n = 16 * p
    c.ring_all_reduce(fabric, random_buffers(p, n))
    assert fabric.rounds == 2 * (p - 1)
    assert fabric.messages_sent == [2 * (p - 1)] * p
    assert fabric.bytes_sent == [2 * (p - 1) * 16 * 8] * p


def test_ring_all_reduce_with_groups_sums_each_group() -> None:
    buffers = integer_buffers(4, 6)
    result = c.ring_all_reduce(Fabric(4), buffers, [[0, 3], [1, 2]])
    assert result[0].tolist() == result[3].tolist() == (buffers[0] + buffers[3]).tolist()
    assert result[1].tolist() == result[2].tolist() == (buffers[1] + buffers[2]).tolist()


@pytest.mark.parametrize("p", [1, 2, 4, 8])
def test_doubling_all_reduce_swaps_whole_buffers(p: int) -> None:
    fabric = Fabric(p)
    buffers = random_buffers(p, 10)
    for result in c.doubling_all_reduce(fabric, buffers):
        np.testing.assert_allclose(result, np.sum(buffers, axis=0), rtol=0, atol=1e-13)
    assert fabric.rounds == int(math.log2(p))
    assert fabric.bytes_sent == [int(math.log2(p)) * 80] * p


def test_doubling_partner_is_rank_xor_power_of_two() -> None:
    fabric = RecordingFabric(4)
    c.doubling_all_reduce(fabric, random_buffers(4, 2))
    assert fabric.routes == [{(0, 1), (1, 0), (2, 3), (3, 2)}, {(0, 2), (2, 0), (1, 3), (3, 1)}]


@pytest.mark.parametrize("p", [3, 6])
def test_doubling_rejects_other_rank_counts(p: int) -> None:
    with pytest.raises(ValueError):
        c.doubling_all_reduce(Fabric(p), random_buffers(p, 4))


@pytest.mark.parametrize("name", ["ring_all_reduce", "doubling_all_reduce", "hierarchical_all_reduce"])
def test_all_ranks_hold_the_same_bits(name: str) -> None:
    rng = np.random.default_rng(3)
    buffers = [rng.standard_normal(2000).astype(np.float32) for _ in range(8)]
    results = getattr(c, name)(Fabric(8, ranks_per_node=4), buffers)
    for rank in range(1, 8):
        assert results[rank].dtype == np.float32
        assert results[rank].tobytes() == results[0].tobytes(), f"rank {rank} differs from rank 0"


# --- two levels -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("p", "per_node", "n"), [(8, 4, 32), (6, 3, 10), (6, 2, 3), (4, 4, 9), (4, 1, 9)])
def test_hierarchical_all_reduce_equals_the_sum(p: int, per_node: int, n: int) -> None:
    buffers = integer_buffers(p, n)
    expected = np.sum(buffers, axis=0).tolist()
    for rank, result in enumerate(c.hierarchical_all_reduce(Fabric(p, per_node), buffers)):
        assert result.tolist() == expected, f"rank {rank}"


def test_hierarchical_all_reduce_sends_only_shards_between_nodes() -> None:
    n_bytes = 64 * 8
    fabric = Fabric(8, ranks_per_node=4)
    c.hierarchical_all_reduce(fabric, random_buffers(8, 64))
    # Two nodes: each of the 8 ranks sends 2 (2 - 1) / 2 of its quarter of the buffer.
    assert fabric.inter_node_bytes == 8 * n_bytes // 4
    assert fabric.rounds == 3 + 2 + 3


# --- all-to-all -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("p", [1, 2, 5])
def test_all_to_all_transposes_the_outbox(p: int) -> None:
    outbox = [[np.full((src + 1, 2), 10.0 * src + dst) for dst in range(p)] for src in range(p)]
    inbox = c.all_to_all(Fabric(p), outbox)
    for dst in range(p):
        for src in range(p):
            assert inbox[dst][src].tolist() == outbox[src][dst].tolist(), f"{src} -> {dst}"


def test_all_to_all_pairs_ranks_by_a_growing_shift_and_keeps_local_data_local() -> None:
    fabric = RecordingFabric(4)
    c.all_to_all(fabric, [[np.zeros(2)] * 4 for _ in range(4)])
    assert fabric.routes == [{(r, (r + shift) % 4) for r in range(4)} for shift in (1, 2, 3)]
    assert fabric.bytes_sent == [3 * 16] * 4


def test_all_to_all_returns_copies_of_local_data() -> None:
    outbox = [[np.zeros(1), np.zeros(1)], [np.zeros(1), np.zeros(1)]]
    inbox = c.all_to_all(Fabric(2), outbox)
    inbox[0][0][0] = 7.0
    assert outbox[0][0][0] == 0.0


@pytest.mark.parametrize("outbox", [[[np.zeros(1)] * 2], [[np.zeros(1)] * 2, [np.zeros(1)]]])
def test_all_to_all_rejects_an_incomplete_outbox(outbox: list[list[np.ndarray]]) -> None:
    with pytest.raises(ValueError):
        c.all_to_all(Fabric(2), outbox)


# --- everything travels over the network ------------------------------------------------------------------------------


def test_reduce_scatter_adds_only_what_arrived() -> None:
    buffers = [np.full(4, 10.0**rank) for rank in range(4)]
    result = c.ring_reduce_scatter(LossyFabric(4), buffers)
    assert [chunk.tolist() for chunk in result] == [[1.0], [10.0], [100.0], [1000.0]]


def test_all_gather_joins_only_what_arrived() -> None:
    result = c.ring_all_gather(LossyFabric(3), [np.full(1, rank + 1.0) for rank in range(3)])
    assert [joined.tolist() for joined in result] == [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]


def test_all_to_all_returns_only_what_arrived() -> None:
    inbox = c.all_to_all(LossyFabric(3), [[np.ones(1)] * 3 for _ in range(3)])
    assert [[part.tolist() for part in row] for row in inbox] == [
        [[float(src == dst)] for src in range(3)] for dst in range(3)
    ]


@pytest.mark.parametrize("name", ["ring_all_reduce", "doubling_all_reduce", "hierarchical_all_reduce"])
def test_ranks_disagree_when_the_network_loses_everything(name: str) -> None:
    results = getattr(c, name)(LossyFabric(4, ranks_per_node=2), random_buffers(4, 8))
    for rank in range(1, 4):
        assert results[rank].tolist() != results[0].tolist(), f"rank {rank} knows data that never reached it"


# --- cost model -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("p", [1, 2, 4, 8])
def test_cost_formulas_agree_with_the_simulated_rounds(p: int) -> None:
    buffers = random_buffers(p, 64 * p)
    message_bytes = buffers[0].nbytes
    ring, doubling = Fabric(p), Fabric(p)
    c.ring_all_reduce(ring, buffers)
    c.doubling_all_reduce(doubling, buffers)
    assert c.ring_time(message_bytes, p, ALPHA_S, LINK) == pytest.approx(ring.time_s(ALPHA_S, LINK))
    assert c.doubling_time(message_bytes, p, ALPHA_S, LINK) == pytest.approx(doubling.time_s(ALPHA_S, LINK))


def test_ring_time_by_hand_for_a_rank_count_that_is_not_a_power_of_two() -> None:
    # p = 3, m = 3 MB: 4 rounds of 10 us + 1 MB / 50 GB/s = 4 * 30 us.
    assert c.ring_time(3e6, 3, ALPHA_S, LINK) == pytest.approx(1.2e-4)


@pytest.mark.parametrize("p", [4, 8, 64])
def test_crossover_is_where_both_algorithms_take_the_same_time(p: int) -> None:
    size = c.crossover_bytes(p, ALPHA_S, LINK)
    assert size is not None
    assert c.ring_time(size, p, ALPHA_S, LINK) == pytest.approx(c.doubling_time(size, p, ALPHA_S, LINK))
    assert c.ring_time(size / 2, p, ALPHA_S, LINK) > c.doubling_time(size / 2, p, ALPHA_S, LINK)
    assert c.ring_time(size * 2, p, ALPHA_S, LINK) < c.doubling_time(size * 2, p, ALPHA_S, LINK)


def test_crossover_for_eight_ranks_by_hand() -> None:
    assert c.crossover_bytes(8, ALPHA_S, LINK) == pytest.approx(8.8 * ALPHA_S * LINK)


@pytest.mark.parametrize("p", [1, 2])
def test_no_crossover_when_doubling_is_never_slower(p: int) -> None:
    assert c.crossover_bytes(p, ALPHA_S, LINK) is None


@pytest.mark.parametrize("p", [0, 3, 12])
def test_doubling_costs_reject_other_rank_counts(p: int) -> None:
    with pytest.raises(ValueError):
        c.doubling_time(1e6, p, ALPHA_S, LINK)
    with pytest.raises(ValueError):
        c.crossover_bytes(p, ALPHA_S, LINK)


# --- inputs -----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ring_reduce_scatter", "ring_all_reduce", "doubling_all_reduce"])
def test_unequal_buffers_are_rejected(name: str) -> None:
    with pytest.raises(ValueError):
        getattr(c, name)(Fabric(2), [np.zeros(3), np.zeros(4)])
    with pytest.raises(ValueError):
        getattr(c, name)(Fabric(2), [np.zeros(3)])


def test_groups_must_cover_every_rank_once() -> None:
    for groups in ([[0, 1], [2]], [[0, 1], [1, 2]], [[0, 1]]):
        with pytest.raises(ValueError):
            c.ring_all_reduce(Fabric(4 if len(groups) == 1 else 3), random_buffers(3, 4), groups)


@pytest.mark.parametrize("name", ["ring_all_reduce", "doubling_all_reduce", "hierarchical_all_reduce"])
def test_inputs_are_not_changed(name: str) -> None:
    buffers = random_buffers(4, 9)
    before = [buffer.copy() for buffer in buffers]
    for result in getattr(c, name)(Fabric(4, 2), buffers):
        result[:] = 0.0
    for old, new in zip(before, buffers, strict=True):
        assert old.tolist() == new.tolist()


@pytest.mark.parametrize("name", ["ring_reduce_scatter", "ring_all_gather", "doubling_all_reduce"])
def test_a_single_rank_gets_a_copy_without_any_message(name: str) -> None:
    buffer, fabric = np.arange(4.0), Fabric(1)
    result = getattr(c, name)(fabric, [buffer])[0]
    assert result.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert fabric.rounds == 0
    result[:] = -1.0
    assert buffer.tolist() == [0.0, 1.0, 2.0, 3.0]
