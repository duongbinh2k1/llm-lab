"""One MoE layer whose experts live on different ranks: routing limits, dispatch, combine, placement, overlap."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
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
    raise NotImplementedError


def destination_rows(experts: Array, owner: Array, rank: int) -> Array:
    """Ascending indices of the tokens that chose at least one expert of `rank`; `owner[e]` is the rank of expert e."""
    raise NotImplementedError


def dispatch(fabric: Fabric, xs: Sequence[Array], routes: Sequence[Routes], owner: Array) -> list[list[Packet]]:
    """Send each token once to every rank that holds one of its experts; return `inbox[rank][src]`.

    Uses three all-to-all: the rows of x, the expert ids, the gates.
    """
    raise NotImplementedError


def run_local_experts(packets: Sequence[Packet], experts: Sequence[Expert]) -> tuple[list[Array], int]:
    """Compute on one rank, for every row of every packet, the sum of gate * expert(x) over the experts present.

    Each needed expert is called exactly once, on all its rows from all packets (packet order, then row order); the
    other experts are not called. Returns one (rows, d) array per packet, and the number of (token, expert) pairs.
    """
    raise NotImplementedError


def combine(fabric: Fabric, partials: Sequence[Sequence[Array]], routes: Sequence[Routes], owner: Array) -> list[Array]:
    """Return the partial sums `partials[rank][src]` to the ranks that sent the tokens, and add them there.

    One all-to-all. The result of rank src has one row per token of `routes[src]`, in the original order.
    """
    raise NotImplementedError


def expert_parallel_moe(
    fabric: Fabric, xs: Sequence[Array], routes: Sequence[Routes], experts: Sequence[Expert], owner: Array
) -> MoEResult:
    """Dispatch, run each rank's experts, combine. Rank r starts with tokens `xs[r]` (n_r, d) and `routes[r]`."""
    raise NotImplementedError


def replicate_experts(loads: Array, n_slots: int) -> Array:
    """Return the expert held by each of `n_slots` slots: first one slot per expert, in order, then the extra ones.

    Each extra slot goes to the expert with the largest load per replica so far; ties to the lower id. Raises
    ValueError if there are fewer slots than experts.
    """
    raise NotImplementedError


def pack_slots(slot_loads: Array, p: int) -> Array:
    """Assign equally many slots to each of p ranks, heavy slots first, and return the rank of every slot.

    Slots are taken by decreasing load (ties: lower index); each goes to the least loaded rank that still has room
    (ties: lower rank). Raises ValueError if p does not divide the number of slots.
    """
    raise NotImplementedError


def overlapped_makespan(compute_s: float, comm_s: float, layers: int, microbatches: int) -> float:
    """Seconds until all microbatches have passed all layers, when compute and communication may overlap.

    Every layer of every microbatch computes, then communicates. The GPU computes for one microbatch at a time and
    the link serves one at a time; both take the work layer by layer, microbatch 0 first. Work starts as soon as its
    resource is free and the previous stage of the same microbatch is done. Raises ValueError for negative times or
    fewer than one layer or microbatch.
    """
    raise NotImplementedError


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
