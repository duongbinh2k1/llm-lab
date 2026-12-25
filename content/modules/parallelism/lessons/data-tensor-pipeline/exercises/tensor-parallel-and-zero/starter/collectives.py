"""Collectives built from point-to-point messages, and what they cost."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from comm import Array, Fabric, Message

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
    if n < 0 or p < 1:
        raise ValueError(f"need n >= 0 and p >= 1, got n={n}, p={p}")
    base, longer = divmod(n, p)
    starts = [i * base + min(i, longer) for i in range(p + 1)]
    return [slice(starts[i], starts[i + 1]) for i in range(p)]


def ring_reduce_scatter(fabric: Fabric, buffers: Sequence[Array], groups: Groups | None = None) -> list[Array]:
    """Sum the buffers of each group; the rank at position i of its group returns chunk i of the sum.

    All groups run at the same time. In round s = 0..g-2 (g = group size) position i sends its running sum of chunk
    (i - s - 1) % g to position (i + 1) % g, which adds it to its own.
    """
    resolved = resolve_groups(fabric, buffers, groups)
    size = len(resolved[0])
    parts = [[buffer[cut].copy() for cut in chunk_slices(buffer.size, size)] for buffer in buffers]
    for step in range(size - 1):
        received = fabric.exchange(
            Message(rank, group[(i + 1) % size], parts[rank][(i - step - 1) % size])
            for group in resolved
            for i, rank in enumerate(group)
        )
        for group in resolved:
            for i, rank in enumerate(group):
                chunk = (i - step - 2) % size
                parts[rank][chunk] = parts[rank][chunk] + received[rank]
    own: list[Array] = [np.empty(0)] * fabric.p
    for group in resolved:
        for i, rank in enumerate(group):
            own[rank] = parts[rank][i]
    return own


def ring_all_gather(fabric: Fabric, chunks: Sequence[Array], groups: Groups | None = None) -> list[Array]:
    """Every rank returns the chunks of its group joined in group order. Chunks may differ in length.

    In round s = 0..g-2 position i forwards chunk (i - s) % g to position (i + 1) % g.
    """
    if len(chunks) != fabric.p:
        raise ValueError(f"need one chunk per rank: got {len(chunks)} for {fabric.p} ranks")
    # Chunk lengths may differ, so only the groups are checked, on empty stand-ins.
    resolved = resolve_groups(fabric, [np.empty(0)] * fabric.p, groups)
    size = len(resolved[0])
    held: list[dict[int, Array]] = [{} for _ in chunks]
    for group in resolved:
        for i, rank in enumerate(group):
            held[rank] = {i: chunks[rank]}
    for step in range(size - 1):
        received = fabric.exchange(
            Message(rank, group[(i + 1) % size], held[rank][(i - step) % size])
            for group in resolved
            for i, rank in enumerate(group)
        )
        for group in resolved:
            for i, rank in enumerate(group):
                held[rank][(i - step - 1) % size] = received[rank]
    return [np.concatenate([mine[i] for i in range(size)]) for mine in held]


def ring_all_reduce(fabric: Fabric, buffers: Sequence[Array], groups: Groups | None = None) -> list[Array]:
    """Every rank returns the sum of the buffers of its group: a reduce-scatter, then an all-gather."""
    return ring_all_gather(fabric, ring_reduce_scatter(fabric, buffers, groups), groups)


def doubling_all_reduce(fabric: Fabric, buffers: Sequence[Array]) -> list[Array]:
    """Every rank returns the sum of all buffers. In round j rank r swaps its whole running sum with r XOR 2^j.

    Raises ValueError unless p is a power of two.
    """
    resolve_groups(fabric, buffers, None)
    sums = [buffer.copy() for buffer in buffers]
    for j in range(_log2(fabric.p)):
        received = fabric.exchange(Message(rank, rank ^ (1 << j), sums[rank]) for rank in range(fabric.p))
        sums = [sums[rank] + received[rank] for rank in range(fabric.p)]
    return sums


def hierarchical_all_reduce(fabric: Fabric, buffers: Sequence[Array]) -> list[Array]:
    """All-reduce that sends only shards between nodes.

    Reduce-scatter inside each node, all-reduce between the ranks with the same position in their node, all-gather
    inside each node.
    """
    per_node = fabric.ranks_per_node
    nodes = [list(range(start, start + per_node)) for start in range(0, fabric.p, per_node)]
    across = [list(range(local, fabric.p, per_node)) for local in range(per_node)]
    shards = ring_reduce_scatter(fabric, buffers, nodes)
    return ring_all_gather(fabric, ring_all_reduce(fabric, shards, across), nodes)


def all_to_all(fabric: Fabric, outbox: Sequence[Sequence[Array]]) -> list[list[Array]]:
    """`outbox[r][q]` goes from rank r to rank q; return `inbox[q][r]`.

    In round s = 1..p-1 rank r sends to (r + s) % p. The part a rank keeps for itself is copied, not sent.
    """
    p = fabric.p
    if len(outbox) != p or any(len(row) != p for row in outbox):
        raise ValueError(f"outbox must be {p} x {p}")
    inbox: list[list[Array]] = [[outbox[src][dst].copy() for src in range(p)] for dst in range(p)]
    for shift in range(1, p):
        received = fabric.exchange(
            Message(rank, (rank + shift) % p, outbox[rank][(rank + shift) % p]) for rank in range(p)
        )
        for dst, payload in received.items():
            inbox[dst][(dst - shift) % p] = payload
    return inbox


def ring_time(message_bytes: float, p: int, alpha_s: float, link_bytes_per_s: float) -> float:
    """Seconds of a ring all-reduce of m bytes: 2 (p - 1) (alpha + m / (p W_link))."""
    return 2 * (p - 1) * (alpha_s + message_bytes / (p * link_bytes_per_s))


def doubling_time(message_bytes: float, p: int, alpha_s: float, link_bytes_per_s: float) -> float:
    """Seconds of a recursive-doubling all-reduce: log2(p) (alpha + m / W_link). ValueError unless p = 2^j."""
    return _log2(p) * (alpha_s + message_bytes / link_bytes_per_s)


def crossover_bytes(p: int, alpha_s: float, link_bytes_per_s: float) -> float | None:
    """The message size at which both algorithms take the same time, or None if doubling is never slower.

    Raises ValueError unless p is a power of two.
    """
    doublings = _log2(p)
    extra_bytes = doublings - 2 * (p - 1) / p
    if extra_bytes <= 0:
        return None
    return alpha_s * link_bytes_per_s * (2 * (p - 1) - doublings) / extra_bytes


def _log2(p: int) -> int:
    if p < 1 or p & (p - 1):
        raise ValueError(f"p must be a power of two, got {p}")
    return int(math.log2(p))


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
