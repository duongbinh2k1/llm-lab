"""Collectives built from point-to-point messages, and what they cost."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from comm import Array, Fabric

Groups = Sequence[Sequence[int]]


def resolve_groups(fabric: Fabric, buffers: Sequence[Array], groups: Groups | None) -> list[list[int]]:
    """Return the groups (default: all ranks in one), or raise ValueError if they or the buffers are inconsistent.

    Groups must split 0..p-1 into parts of equal size, and buffers of one group must be 1-D, of one length and dtype.
    """
    resolved = [list(range(fabric.p))] if groups is None else [list(group) for group in groups]
    if sorted(rank for group in resolved for rank in group) != list(range(fabric.p)):
        raise ValueError("groups must contain every rank exactly once")
    if len({len(group) for group in resolved}) != 1:
        raise ValueError("groups must have the same size")
    if len(buffers) != fabric.p:
        raise ValueError(f"need one buffer per rank: got {len(buffers)} for {fabric.p} ranks")
    for group in resolved:
        if any(buffers[rank].ndim != 1 for rank in group):
            raise ValueError("buffers must be 1-D")
        if len({(buffers[rank].size, buffers[rank].dtype) for rank in group}) != 1:
            raise ValueError("buffers of one group must have the same length and dtype")
    return resolved


def chunk_slices(n: int, p: int) -> list[slice]:
    """Cut range(n) into p consecutive slices; the first n % p of them are one element longer."""
    raise NotImplementedError


def ring_reduce_scatter(fabric: Fabric, buffers: Sequence[Array], groups: Groups | None = None) -> list[Array]:
    """Sum the buffers of each group; the rank at position i of its group returns chunk i of the sum.

    All groups run at the same time. In round s = 0..g-2 (g = group size) position i sends its running sum of chunk
    (i - s - 1) % g to position (i + 1) % g, which adds it to its own.
    """
    raise NotImplementedError


def ring_all_gather(fabric: Fabric, chunks: Sequence[Array], groups: Groups | None = None) -> list[Array]:
    """Every rank returns the chunks of its group joined in group order. Chunks may differ in length.

    In round s = 0..g-2 position i forwards chunk (i - s) % g to position (i + 1) % g.
    """
    raise NotImplementedError


def ring_all_reduce(fabric: Fabric, buffers: Sequence[Array], groups: Groups | None = None) -> list[Array]:
    """Every rank returns the sum of the buffers of its group: a reduce-scatter, then an all-gather."""
    raise NotImplementedError


def doubling_all_reduce(fabric: Fabric, buffers: Sequence[Array]) -> list[Array]:
    """Every rank returns the sum of all buffers. In round j rank r swaps its whole running sum with r XOR 2^j.

    Raises ValueError unless p is a power of two.
    """
    raise NotImplementedError


def hierarchical_all_reduce(fabric: Fabric, buffers: Sequence[Array]) -> list[Array]:
    """All-reduce that sends only shards between nodes.

    Reduce-scatter inside each node, all-reduce between the ranks with the same position in their node, all-gather
    inside each node.
    """
    raise NotImplementedError


def all_to_all(fabric: Fabric, outbox: Sequence[Sequence[Array]]) -> list[list[Array]]:
    """`outbox[r][q]` goes from rank r to rank q; return `inbox[q][r]`.

    In round s = 1..p-1 rank r sends to (r + s) % p. The part a rank keeps for itself is copied, not sent.
    """
    raise NotImplementedError


def ring_time(message_bytes: float, p: int, alpha_s: float, link_bytes_per_s: float) -> float:
    """Seconds of a ring all-reduce of m bytes: 2 (p - 1) (alpha + m / (p W_link))."""
    raise NotImplementedError


def doubling_time(message_bytes: float, p: int, alpha_s: float, link_bytes_per_s: float) -> float:
    """Seconds of a recursive-doubling all-reduce: log2(p) (alpha + m / W_link). ValueError unless p = 2^j."""
    raise NotImplementedError


def crossover_bytes(p: int, alpha_s: float, link_bytes_per_s: float) -> float | None:
    """The message size at which both algorithms take the same time, or None if doubling is never slower.

    Raises ValueError unless p is a power of two.
    """
    raise NotImplementedError


def main() -> None:
    """The gradient of 8 ranks in 2 nodes summed in three ways, and where doubling stops being faster on NVLink."""
    p, n = 8, 1000
    buffers = [np.full(n, float(rank)) for rank in range(p)]
    for all_reduce in (ring_all_reduce, doubling_all_reduce, hierarchical_all_reduce):
        fabric = Fabric(p, ranks_per_node=4)
        total = all_reduce(fabric, buffers)[0]
        print(
            f"{all_reduce.__name__}: sum {total[0]:.0f}, {fabric.rounds} rounds, {fabric.bytes_sent[0]} bytes from "
            f"rank 0, {fabric.inter_node_bytes} bytes between nodes"
        )
    print(f"ring and doubling take the same time at {(crossover_bytes(p, 2e-6, 450e9) or 0) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
