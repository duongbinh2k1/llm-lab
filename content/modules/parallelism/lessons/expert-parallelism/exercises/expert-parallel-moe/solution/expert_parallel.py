"""One MoE layer whose experts live on different ranks: routing limits, dispatch, combine, placement, overlap."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from collectives import all_to_all
from comm import Array, Fabric

NOT_HERE = -1  # marks, inside a packet, a chosen expert that lives on another rank

Expert = Callable[[Array], Array]  # (rows, d) -> (rows, d)


@dataclass(frozen=True)
class Routes:
    """Router output for the tokens of one rank: chosen experts and their gates, both (tokens, k)."""

    experts: Array
    gates: Array


@dataclass(frozen=True)
class Packet:
    """Rows sent from one rank to another: one row per token that needs at least one expert there.

    `x` is (rows, d). `experts` and `gates` are (rows, k) with NOT_HERE and 0.0 for experts of other ranks.
    """

    x: Array
    experts: Array
    gates: Array


@dataclass(frozen=True)
class MoEResult:
    """`outputs[r]` belongs to the tokens of rank r; `pairs_per_rank[r]` counts the (token, expert) pairs r computed."""

    outputs: list[Array]
    pairs_per_rank: list[int]


def node_limited_topk(scores: Array, k: int, experts_per_node: int, max_nodes: int) -> Array:
    """Choose k experts per token from at most `max_nodes` nodes; return their ids (tokens, k), best score first.

    Experts [j * experts_per_node, (j + 1) * experts_per_node) live on node j. The score of a node is the sum of its
    k / max_nodes best expert scores; the `max_nodes` best nodes are kept, then the k best experts inside them. Ties
    go to the lower id. Raises ValueError unless experts_per_node divides the number of experts, max_nodes is between
    1 and the number of nodes and divides k, and one node holds at least k / max_nodes experts.
    """
    tokens, n_experts = scores.shape
    if experts_per_node < 1 or n_experts % experts_per_node != 0:
        raise ValueError(f"{n_experts} experts do not fill nodes of {experts_per_node}")
    n_nodes = n_experts // experts_per_node
    if not 1 <= max_nodes <= n_nodes or k < 1 or k % max_nodes != 0 or k // max_nodes > experts_per_node:
        raise ValueError(f"cannot choose {k} experts from {max_nodes} of {n_nodes} nodes of {experts_per_node}")
    by_node = scores.reshape(tokens, n_nodes, experts_per_node)
    node_scores = np.sort(by_node, axis=2)[:, :, experts_per_node - k // max_nodes :].sum(axis=2)
    allowed = np.zeros((tokens, n_nodes), dtype=bool)
    np.put_along_axis(allowed, _best_first(node_scores)[:, :max_nodes], True, axis=1)
    limited = np.where(np.repeat(allowed, experts_per_node, axis=1), scores, -np.inf)
    return _best_first(limited)[:, :k]


def _best_first(scores: Array) -> Array:
    return np.argsort(-scores, axis=1, kind="stable")


def destination_rows(experts: Array, owner: Array, rank: int) -> Array:
    """Ascending indices of the tokens that chose at least one expert of `rank`; `owner[e]` is the rank of expert e."""
    return np.flatnonzero((owner[experts] == rank).any(axis=1))


def dispatch(fabric: Fabric, xs: Sequence[Array], routes: Sequence[Routes], owner: Array) -> list[list[Packet]]:
    """Send each token once to every rank that holds one of its experts; return `inbox[rank][src]`.

    Uses three all-to-all: the rows of x, the expert ids, the gates.
    """
    ranks = range(fabric.p)
    outbox = [[_packet(x, route, owner, dst) for dst in ranks] for x, route in zip(xs, routes, strict=True)]
    received_x = all_to_all(fabric, [[packet.x for packet in row] for row in outbox])
    received_experts = all_to_all(fabric, [[packet.experts for packet in row] for row in outbox])
    received_gates = all_to_all(fabric, [[packet.gates for packet in row] for row in outbox])
    return [
        [Packet(received_x[dst][src], received_experts[dst][src], received_gates[dst][src]) for src in ranks]
        for dst in ranks
    ]


def _packet(x: Array, route: Routes, owner: Array, dst: int) -> Packet:
    rows = destination_rows(route.experts, owner, dst)
    here = owner[route.experts[rows]] == dst
    return Packet(x[rows], np.where(here, route.experts[rows], NOT_HERE), np.where(here, route.gates[rows], 0.0))


def run_local_experts(packets: Sequence[Packet], experts: Sequence[Expert]) -> tuple[list[Array], int]:
    """Compute on one rank, for every row of every packet, the sum of gate * expert(x) over the experts present.

    Each needed expert is called exactly once, on all its rows from all packets (packet order, then row order); the
    other experts are not called. Returns one (rows, d) array per packet, and the number of (token, expert) pairs.
    """
    x = np.concatenate([packet.x for packet in packets])
    chosen = np.concatenate([packet.experts for packet in packets])
    gates = np.concatenate([packet.gates for packet in packets])
    partial = np.zeros_like(x)
    for expert in np.unique(chosen[chosen != NOT_HERE]):
        rows, slots = np.nonzero(chosen == expert)
        partial[rows] += gates[rows, slots, None] * experts[expert](x[rows])
    ends = np.cumsum([len(packet.x) for packet in packets])
    return np.split(partial, ends[:-1]), int((chosen != NOT_HERE).sum())


def combine(fabric: Fabric, partials: Sequence[Sequence[Array]], routes: Sequence[Routes], owner: Array) -> list[Array]:
    """Return the partial sums `partials[rank][src]` to the ranks that sent the tokens, and add them there.

    One all-to-all. The result of rank src has one row per token of `routes[src]`, in the original order.
    """
    received = all_to_all(fabric, partials)
    outputs = []
    for src, route in enumerate(routes):
        total = np.zeros((len(route.experts), received[src][0].shape[1]), dtype=received[src][0].dtype)
        for rank in range(fabric.p):
            total[destination_rows(route.experts, owner, rank)] += received[src][rank]
        outputs.append(total)
    return outputs


def expert_parallel_moe(
    fabric: Fabric, xs: Sequence[Array], routes: Sequence[Routes], experts: Sequence[Expert], owner: Array
) -> MoEResult:
    """Dispatch, run each rank's experts, combine. Rank r starts with tokens `xs[r]` (n_r, d) and `routes[r]`."""
    computed = [run_local_experts(packets, experts) for packets in dispatch(fabric, xs, routes, owner)]
    outputs = combine(fabric, [partial for partial, _ in computed], routes, owner)
    return MoEResult(outputs, [pairs for _, pairs in computed])


def replicate_experts(loads: Array, n_slots: int) -> Array:
    """Return the expert held by each of `n_slots` slots: first one slot per expert, in order, then the extra ones.

    Each extra slot goes to the expert with the largest load per replica so far; ties to the lower id. Raises
    ValueError if there are fewer slots than experts.
    """
    if n_slots < len(loads):
        raise ValueError(f"{n_slots} slots cannot hold {len(loads)} experts")
    replicas = np.ones(len(loads), dtype=np.int64)
    slots = list(range(len(loads)))
    for _ in range(n_slots - len(loads)):
        hottest = int(np.argmax(loads / replicas))
        slots.append(hottest)
        replicas[hottest] += 1
    return np.array(slots)


def pack_slots(slot_loads: Array, p: int) -> Array:
    """Assign equally many slots to each of p ranks, heavy slots first, and return the rank of every slot.

    Slots are taken by decreasing load (ties: lower index); each goes to the least loaded rank that still has room
    (ties: lower rank). Raises ValueError if p does not divide the number of slots.
    """
    if p < 1 or len(slot_loads) % p != 0:
        raise ValueError(f"{len(slot_loads)} slots cannot be shared equally by {p} ranks")
    room = [len(slot_loads) // p] * p
    totals = [0.0] * p
    ranks = np.zeros(len(slot_loads), dtype=np.int64)
    for slot in np.argsort(-slot_loads, kind="stable"):
        rank = min((r for r in range(p) if room[r] > 0), key=lambda r: totals[r])
        ranks[slot] = rank
        totals[rank] += float(slot_loads[slot])
        room[rank] -= 1
    return ranks


def overlapped_makespan(compute_s: float, comm_s: float, layers: int, microbatches: int) -> float:
    """Seconds until all microbatches have passed all layers, when compute and communication may overlap.

    Every layer of every microbatch computes, then communicates. The GPU computes for one microbatch at a time and
    the link serves one at a time; both take the work layer by layer, microbatch 0 first. Work starts as soon as its
    resource is free and the previous stage of the same microbatch is done. Raises ValueError for negative times or
    fewer than one layer or microbatch.
    """
    if compute_s < 0 or comm_s < 0 or layers < 1 or microbatches < 1:
        raise ValueError("need non-negative times, at least one layer and at least one microbatch")
    gpu_free = link_free = 0.0
    ready = [0.0] * microbatches
    for _ in range(layers):
        for index in range(microbatches):
            gpu_free = max(gpu_free, ready[index]) + compute_s
            link_free = max(link_free, gpu_free) + comm_s
            ready[index] = link_free
    return max(ready)


def main() -> None:
    """Eight experts on four ranks with one hot expert, before and after replicas, and two overlapping microbatches."""

    def scaling_expert(factor: float) -> Expert:
        return lambda x: factor * x

    p, d, rng = 4, 8, np.random.default_rng(0)
    owner = np.repeat(np.arange(p), 2)
    scores = [rng.normal(size=(16, 8)) + 2.0 * (np.arange(8) == 0) for _ in range(p)]
    routes = [Routes(node_limited_topk(s, 2, 1, 2), np.full((16, 2), 0.5)) for s in scores]
    experts = [scaling_expert(e + 1.0) for e in range(8)]
    fabric = Fabric(p)
    result = expert_parallel_moe(fabric, [rng.normal(size=(16, d)) for _ in range(p)], routes, experts, owner)
    print(f"(token, expert) pairs per rank: {result.pairs_per_rank}; {sum(fabric.bytes_sent)} bytes sent")

    loads = np.bincount(np.concatenate([route.experts.ravel() for route in routes]), minlength=8)
    slots = replicate_experts(loads, 12)
    slot_loads = (loads / np.bincount(slots))[slots]
    print(f"with 4 extra slots: {np.bincount(pack_slots(slot_loads, p), weights=slot_loads)}")
    print(f"32 layers, 1 ms each of compute and network, 2 microbatches: {overlapped_makespan(1.0, 1.0, 32, 2):.0f} ms")


if __name__ == "__main__":
    main()
