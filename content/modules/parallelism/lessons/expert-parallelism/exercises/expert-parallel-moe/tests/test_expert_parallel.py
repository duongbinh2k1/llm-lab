from __future__ import annotations

from collections.abc import Callable

import expert_parallel as ep
import numpy as np
import pytest
from comm import Fabric

D_MODEL, N_EXPERTS, TOP_K = 3, 8, 2


class CountingExpert:
    """A nonlinear expert that remembers the rows of every call."""

    def __init__(self, weight: np.ndarray) -> None:
        self.weight = weight
        self.calls: list[np.ndarray] = []

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.calls.append(x.copy())
        return np.tanh(x @ self.weight).astype(x.dtype)


def make_layer(tokens: list[int], seed: int = 0) -> tuple[list[np.ndarray], list[ep.Routes], list[CountingExpert]]:
    """Tokens per rank -> inputs, random routes with gates that sum to 1, and experts."""
    rng = np.random.default_rng(seed)
    xs = [rng.standard_normal((n, D_MODEL)) for n in tokens]
    routes = []
    for n in tokens:
        chosen = np.argsort(rng.random((n, N_EXPERTS)), axis=1)[:, :TOP_K]
        gates = rng.random((n, TOP_K)) + 0.1
        routes.append(ep.Routes(chosen, gates / gates.sum(axis=1, keepdims=True)))
    return xs, routes, [CountingExpert(rng.standard_normal((D_MODEL, D_MODEL))) for _ in range(N_EXPERTS)]


def dense_reference(x: np.ndarray, route: ep.Routes, experts: list[CountingExpert]) -> np.ndarray:
    """Token by token on one GPU, without any batching."""
    out = np.zeros_like(x)
    for t in range(len(x)):
        for expert, gate in zip(route.experts[t], route.gates[t], strict=True):
            out[t] += gate * np.tanh(x[t] @ experts[expert].weight)
    return out


def spread(p: int) -> np.ndarray:
    return np.arange(N_EXPERTS) % p


class LossyFabric(Fabric):
    """Counts like a Fabric but delivers zeros, so that data read behind the back of the network shows up."""

    def exchange(self, messages):
        return {dst: np.zeros_like(payload) for dst, payload in super().exchange(messages).items()}


# --- node_limited_topk ------------------------------------------------------------------------------------------------


def test_without_a_limit_the_choice_is_plain_top_k() -> None:
    scores = np.random.default_rng(0).random((50, 12))
    expected = np.argsort(-scores, axis=1)[:, :4]
    assert ep.node_limited_topk(scores, 4, experts_per_node=3, max_nodes=4).tolist() == expected.tolist()


def test_a_node_is_scored_by_its_best_experts_not_by_all_or_one() -> None:
    # k / max_nodes = 2 experts count: node 0 has 0.9 + 0.0, node 1 has 0.6 + 0.5, node 2 has 0.4 + 0.4 (+ 0.4).
    scores = np.array([[0.9, 0.0, 0.0, 0.6, 0.5, 0.0, 0.4, 0.4, 0.4]])
    assert ep.node_limited_topk(scores, 2, experts_per_node=3, max_nodes=1).tolist() == [[3, 4]]


def test_limit_holds_and_matches_a_token_by_token_search() -> None:
    scores = np.random.default_rng(1).random((200, 32))
    chosen = ep.node_limited_topk(scores, 8, experts_per_node=4, max_nodes=4)
    for t, row in enumerate(scores):
        node_scores = [sum(sorted(row[4 * j : 4 * j + 4])[-2:]) for j in range(8)]
        nodes = sorted(range(8), key=lambda j: (-node_scores[j], j))[:4]
        candidates = [e for e in range(32) if e // 4 in nodes]
        assert chosen[t].tolist() == sorted(candidates, key=lambda e: (-row[e], e))[:8], f"token {t}"


def test_scores_may_be_negative_and_are_not_changed() -> None:
    scores = np.array([[-1.0, -2.0, -9.0, -0.5]])  # logits: node 0 has -3, node 1 has -9.5
    assert ep.node_limited_topk(scores, 2, experts_per_node=2, max_nodes=1).tolist() == [[0, 1]]
    assert scores.tolist() == [[-1.0, -2.0, -9.0, -0.5]]


def test_ties_go_to_the_lower_node_and_the_lower_expert() -> None:
    assert ep.node_limited_topk(np.zeros((1, 256)), 8, experts_per_node=32, max_nodes=4).tolist() == [[*range(8)]]
    assert ep.node_limited_topk(np.zeros((1, 6)), 2, experts_per_node=2, max_nodes=1).tolist() == [[0, 1]]
    assert ep.node_limited_topk(np.zeros((1, 6)), 2, experts_per_node=2, max_nodes=2).tolist() == [[0, 1]]


@pytest.mark.parametrize(
    ("k", "experts_per_node", "max_nodes"),
    [(2, 5, 1), (2, 0, 1), (3, 2, 2), (4, 2, 1), (2, 2, 0), (8, 2, 8), (0, 2, 1)],
)
def test_impossible_limits_are_rejected(k: int, experts_per_node: int, max_nodes: int) -> None:
    with pytest.raises(ValueError):
        ep.node_limited_topk(np.zeros((1, 8)), k, experts_per_node, max_nodes)


# --- dispatch ---------------------------------------------------------------------------------------------------------


def test_destination_rows_lists_each_token_once_in_order() -> None:
    owner = np.array([0, 0, 1, 1])
    experts = np.array([[1, 0], [2, 3], [3, 0], [0, 1]])
    assert ep.destination_rows(experts, owner, 0).tolist() == [0, 2, 3]
    assert ep.destination_rows(experts, owner, 1).tolist() == [1, 2]
    assert ep.destination_rows(experts, owner, 2).tolist() == []


def test_packets_carry_only_the_experts_of_their_destination() -> None:
    owner = np.array([0, 1, 1])
    routes = [
        ep.Routes(np.array([[2, 0], [1, 2]]), np.array([[0.7, 0.3], [0.6, 0.4]])),
        ep.Routes(np.array([[0, 1]]), np.array([[0.9, 0.1]])),
    ]
    xs = [np.array([[1.0], [2.0]]), np.array([[3.0]])]
    inbox = ep.dispatch(Fabric(2), xs, routes, owner)
    packet = inbox[1][0]
    assert packet.x.tolist() == [[1.0], [2.0]]
    assert packet.experts.tolist() == [[2, ep.NOT_HERE], [1, 2]]
    assert packet.gates.tolist() == [[0.7, 0.0], [0.6, 0.4]]
    assert inbox[0][0].experts.tolist() == [[ep.NOT_HERE, 0]]
    assert inbox[0][1].x.tolist() == [[3.0]]
    assert inbox[0][1].gates.tolist() == [[0.9, 0.0]]


@pytest.mark.parametrize("p", [2, 4])
def test_dispatch_sends_one_row_per_token_and_destination(p: int) -> None:
    xs, routes, _ = make_layer([5] * p)
    fabric, owner = Fabric(p), spread(p)
    ep.dispatch(fabric, xs, routes, owner)
    row_bytes = 8 * (D_MODEL + 2 * TOP_K)
    for rank, route in enumerate(routes):
        remote = sum(len({int(owner[e]) for e in chosen} - {rank}) for chosen in route.experts)
        assert fabric.bytes_sent[rank] == remote * row_bytes, f"rank {rank}"
    assert fabric.rounds == 3 * (p - 1)


def test_dispatch_sends_x_then_ids_then_gates_and_uses_only_what_arrived() -> None:
    kinds: list[tuple[str, int]] = []

    class RecordingFabric(LossyFabric):
        def exchange(self, messages):
            batch = list(messages)
            kinds.extend((m.payload.dtype.kind, m.payload.shape[1]) for m in batch[:1])
            return super().exchange(batch)

    xs, routes, _ = make_layer([5, 5])
    inbox = ep.dispatch(RecordingFabric(2), xs, routes, spread(2))
    assert kinds == [("f", D_MODEL), ("i", TOP_K), ("f", TOP_K)]
    for rank in range(2):
        packet = inbox[rank][1 - rank]
        assert not any(part.any() for part in (packet.x, packet.experts, packet.gates))


# --- run_local_experts ------------------------------------------------------------------------------------------------


def test_each_needed_expert_runs_once_on_all_its_rows() -> None:
    _, _, experts = make_layer([1])
    here = ep.NOT_HERE
    packets = [
        ep.Packet(np.eye(3)[:2], np.array([[4, 1], [here, 4]]), np.array([[0.5, 0.5], [0.0, 0.25]])),
        ep.Packet(np.eye(3)[2:], np.array([[4, here]]), np.array([[1.0, 0.0]])),
    ]
    partials, pairs = ep.run_local_experts(packets, experts)
    assert pairs == 4
    assert [len(expert.calls) for expert in experts] == [0, 1, 0, 0, 1, 0, 0, 0]
    assert experts[4].calls[0].tolist() == np.eye(3).tolist()
    assert experts[1].calls[0].tolist() == np.eye(3)[:1].tolist()
    assert [partial.shape for partial in partials] == [(2, 3), (1, 3)]
    f1, f4 = np.tanh(experts[1].weight), np.tanh(experts[4].weight)
    np.testing.assert_allclose(partials[0], [0.5 * f4[0] + 0.5 * f1[0], 0.25 * f4[1]], rtol=1e-14)
    np.testing.assert_allclose(partials[1], [f4[2]], rtol=1e-14)


# --- the whole layer --------------------------------------------------------------------------------------------------


def random_owner(p: int) -> np.ndarray:
    return np.random.default_rng(p).integers(0, p, N_EXPERTS)


@pytest.mark.parametrize("place", [spread, random_owner, lambda p: np.full(N_EXPERTS, p - 1)])
@pytest.mark.parametrize("tokens", [[7], [4, 6], [5, 0, 3], [1, 9, 2, 4]])
def test_layer_equals_the_dense_reference(tokens: list[int], place: Callable[[int], np.ndarray]) -> None:
    xs, routes, experts = make_layer(tokens)
    result = ep.expert_parallel_moe(Fabric(len(tokens)), xs, routes, experts, place(len(tokens)))
    assert len(result.outputs) == len(tokens)
    for rank, output in enumerate(result.outputs):
        expected = dense_reference(xs[rank], routes[rank], experts)
        assert output.shape == expected.shape, f"rank {rank}"
        np.testing.assert_allclose(output, expected, rtol=0, atol=1e-12, err_msg=f"rank {rank}")


def test_layer_keeps_single_precision() -> None:
    xs, routes, experts = make_layer([3, 3])
    xs = [x.astype(np.float32) for x in xs]
    result = ep.expert_parallel_moe(Fabric(2), xs, routes, experts, spread(2))
    assert [output.dtype for output in result.outputs] == [np.float32] * 2


def test_layer_makes_four_all_to_all_and_uses_only_what_arrived() -> None:
    xs, routes, experts = make_layer([5, 0, 5])
    fabric = LossyFabric(3)
    result = ep.expert_parallel_moe(fabric, xs, routes, experts, np.full(N_EXPERTS, 1))
    assert fabric.rounds == 4 * 2
    assert not any(output.any() for output in result.outputs), "every expert is on rank 1, and nothing arrived"


def test_pairs_per_rank_count_the_work_of_each_rank() -> None:
    xs, routes, experts = make_layer([20, 20])
    owner = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    result = ep.expert_parallel_moe(Fabric(2), xs, routes, experts, owner)
    all_chosen = np.concatenate([route.experts for route in routes])
    assert result.pairs_per_rank == [int((all_chosen < 6).sum()), int((all_chosen >= 6).sum())]


def test_combine_sends_one_row_of_d_per_token_and_destination() -> None:
    xs, routes, experts = make_layer([6, 6, 6])
    owner = spread(3)
    inbox = ep.dispatch(Fabric(3), xs, routes, owner)
    partials = [ep.run_local_experts(packets, experts)[0] for packets in inbox]
    fabric = Fabric(3)
    ep.combine(fabric, partials, routes, owner)
    remote_rows = [sum(len(partials[rank][src]) for src in range(3) if src != rank) for rank in range(3)]
    assert fabric.bytes_sent == [rows * D_MODEL * 8 for rows in remote_rows]
    assert fabric.rounds == 2


class NoisyFabric(Fabric):
    """Adds 1 to everything that crosses the network, so that data read behind its back shows up."""

    def exchange(self, messages):
        return {dst: payload + 1 for dst, payload in super().exchange(messages).items()}


def test_combine_adds_what_arrived_over_the_network() -> None:
    owner = np.array([0, 1, 2])
    routes = [
        ep.Routes(np.array([[0, 1], [1, 2]]), np.full((2, 2), 0.5)),
        ep.Routes(np.array([[1, 0]]), np.full((1, 2), 0.5)),
        ep.Routes(np.zeros((0, 2), dtype=np.int64), np.zeros((0, 2))),
    ]
    rows = [[len(ep.destination_rows(route.experts, owner, rank)) for route in routes] for rank in range(3)]
    partials = [[np.zeros((n, 1)) for n in row] for row in rows]
    outputs = ep.combine(NoisyFabric(3), partials, routes, owner)
    # Token (0, 1) of rank 0 has one remote destination, token (1, 2) two, the token of rank 1 one.
    assert [output.tolist() for output in outputs] == [[[1.0], [2.0]], [[1.0]], []]


def test_layer_does_not_change_its_inputs() -> None:
    xs, routes, experts = make_layer([3, 4])
    kept = [array.copy() for array in (*xs, *(r.experts for r in routes), *(r.gates for r in routes))]
    ep.expert_parallel_moe(Fabric(2), xs, routes, experts, spread(2))
    for old, new in zip(kept, (*xs, *(r.experts for r in routes), *(r.gates for r in routes)), strict=True):
        assert old.tolist() == new.tolist()


# --- placement --------------------------------------------------------------------------------------------------------


def test_extra_slots_follow_the_load_per_replica() -> None:
    # 12 -> 6 -> 4 per replica: expert 1 gets two extra slots before expert 2 (load 5) gets one.
    assert ep.replicate_experts(np.array([1.0, 12.0, 5.0]), 6).tolist() == [0, 1, 2, 1, 1, 2]


def test_replication_ties_go_to_the_lower_expert() -> None:
    assert ep.replicate_experts(np.array([2.0, 2.0]), 4).tolist() == [0, 1, 0, 1]


def test_replication_needs_a_slot_per_expert() -> None:
    assert ep.replicate_experts(np.array([3.0, 1.0]), 2).tolist() == [0, 1]
    with pytest.raises(ValueError):
        ep.replicate_experts(np.ones(3), 2)


def test_packing_by_hand() -> None:
    # 9 -> rank 0, 7 -> rank 1, 6 -> rank 1 (13), 5 -> rank 0 (14), 4 -> rank 1 (17, now full), 1 -> rank 0.
    assert ep.pack_slots(np.array([1.0, 9.0, 4.0, 7.0, 6.0, 5.0]), 2).tolist() == [0, 0, 1, 1, 1, 0]


def test_packing_fills_every_rank_equally_even_when_loads_do_not() -> None:
    ranks = ep.pack_slots(np.array([100.0, 1.0, 1.0, 1.0]), 2)
    assert ranks.tolist() == [0, 1, 1, 0]


def test_packing_prefers_the_lighter_rank_not_the_emptier_one() -> None:
    assert ep.pack_slots(np.array([10.0, 1.0, 1.0, 1.0, 1.0, 1.0]), 2).tolist() == [0, 1, 1, 1, 0, 0]


def test_packing_ties_go_to_the_lower_slot_and_rank() -> None:
    assert ep.pack_slots(np.ones(6), 3).tolist() == [0, 1, 2, 0, 1, 2]


@pytest.mark.parametrize("p", [0, 4])
def test_packing_needs_equal_shares(p: int) -> None:
    with pytest.raises(ValueError):
        ep.pack_slots(np.ones(6), p)


def test_replicas_lower_the_largest_load_that_packing_cannot() -> None:
    loads = np.array([40.0, 4.0, 4.0, 4.0, 4.0, 4.0, 2.0, 2.0])  # mean per rank: 16 on 4 ranks, one expert has 40
    packed = np.bincount(ep.pack_slots(loads, 4), loads, minlength=4)
    slots = ep.replicate_experts(loads, 12)
    slot_loads = (loads / np.bincount(slots))[slots]
    replicated = np.bincount(ep.pack_slots(slot_loads, 4), slot_loads, minlength=4)
    assert packed.max() >= 40.0
    assert replicated.max() < 20.0
    assert replicated.sum() == pytest.approx(loads.sum())


# --- overlap ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("compute_s", "comm_s"), [(2.0, 1.0), (1.0, 1.0), (1.0, 3.0)])
def test_one_microbatch_cannot_overlap_anything(compute_s: float, comm_s: float) -> None:
    assert ep.overlapped_makespan(compute_s, comm_s, 5, 1) == pytest.approx(5 * (compute_s + comm_s))


def test_two_microbatches_by_hand() -> None:
    # compute 2, comm 1. Layer 1: A 0-2, comm 2-3; B 2-4, comm 4-5. Layer 2: A 4-6, comm 6-7; B 6-8, comm 8-9.
    assert ep.overlapped_makespan(2.0, 1.0, 2, 2) == pytest.approx(9.0)


@pytest.mark.parametrize(("compute_s", "comm_s"), [(2.0, 1.0), (1.0, 1.0), (1.0, 3.0)])
def test_two_microbatches_cost_the_larger_time_per_layer(compute_s: float, comm_s: float) -> None:
    longer = ep.overlapped_makespan(compute_s, comm_s, 101, 2) - ep.overlapped_makespan(compute_s, comm_s, 1, 2)
    assert longer / 100 == pytest.approx(2 * max(compute_s, comm_s))


def test_three_microbatches_by_hand() -> None:
    # compute 1, comm 2. Layer 1: compute ends at 1, 2, 3; comm at 3, 5, 7. Layer 2: compute 4, 6, 8; comm 9, 11, 13.
    assert ep.overlapped_makespan(1.0, 2.0, 2, 3) == pytest.approx(13.0)


def test_a_stage_may_take_no_time() -> None:
    assert ep.overlapped_makespan(0.0, 2.0, 3, 2) == pytest.approx(12.0)
    assert ep.overlapped_makespan(2.0, 0.0, 3, 2) == pytest.approx(12.0)


@pytest.mark.parametrize("arguments", [(-1.0, 1.0, 1, 1), (1.0, -1.0, 1, 1), (1.0, 1.0, 0, 1), (1.0, 1.0, 1, 0)])
def test_overlap_rejects_bad_arguments(arguments: tuple[float, float, int, int]) -> None:
    with pytest.raises(ValueError):
        ep.overlapped_makespan(*arguments)
