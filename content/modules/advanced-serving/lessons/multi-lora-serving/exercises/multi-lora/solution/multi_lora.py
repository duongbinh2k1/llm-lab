"""One batch, many LoRA adapters: stacked adapter slots, a batched forward, and the cache that decides who has a slot.

Shapes: x is (batch, d_in), a frozen weight (d_out, d_in), A (rank, d_in), B (d_out, rank); one row of x belongs to one
request. Row i gets x_i W^T + s (x_i A^T) B^T with the A, B and scale s of its own adapter."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import torch

NO_ADAPTER = -1


@dataclass(frozen=True)
class Adapter:
    name: str
    a: torch.Tensor  # (rank, d_in)
    b: torch.Tensor  # (d_out, rank)
    scale: float


@dataclass(frozen=True)
class Lease:
    """What `AdapterCache.acquire` returns: the slot, whether the adapter has to be loaded into it first, and the name
    of the adapter that lost the slot (None when the slot was empty or already held this adapter)."""

    slot: int
    must_load: bool
    evicted: str | None


def adapter_bytes(layer_shapes: Sequence[tuple[int, int]], rank: int, bytes_per_value: int = 2) -> int:
    """Bytes of an adapter of the given rank on linear layers of shape (d_out, d_in). ValueError when rank < 1."""
    if rank < 1:
        raise ValueError("rank must be at least 1")
    return sum(rank * (d_out + d_in) for d_out, d_in in layer_shapes) * bytes_per_value


class AdapterSlots:
    """Room on the GPU for `slots` adapters of one linear layer, all with the shape of the largest rank allowed.

    `a` is (slots, max_rank, d_in) and `b` is (slots, d_out, max_rank); an adapter of rank r fills the first r places of
    the rank dimension and the rest is zero. The scale is multiplied into `b` when the adapter is loaded. Empty slots
    are all zero. The two tensors are allocated once and written in place, as a CUDA graph needs."""

    def __init__(self, slots: int, max_rank: int, d_in: int, d_out: int, dtype: torch.dtype = torch.float64) -> None:
        self.a = torch.zeros(slots, max_rank, d_in, dtype=dtype)
        self.b = torch.zeros(slots, d_out, max_rank, dtype=dtype)

    def load(self, slot: int, adapter: Adapter) -> None:
        """Put the adapter into the slot, replacing what was there. ValueError, with the slot left as it was, when the
        slot does not exist, the shapes of A and B do not fit this layer or each other, or the rank exceeds max_rank."""
        slots, max_rank, d_in = self.a.shape
        d_out = self.b.shape[1]
        rank = adapter.a.shape[0]
        if not 0 <= slot < slots:
            raise ValueError(f"no slot {slot}")
        if adapter.a.shape != (rank, d_in) or adapter.b.shape != (d_out, rank):
            raise ValueError(f"adapter {adapter.name} does not fit a layer of shape ({d_out}, {d_in})")
        if rank > max_rank:
            raise ValueError(f"adapter {adapter.name} has rank {rank}, the slots hold at most {max_rank}")
        self.a[slot].zero_()
        self.b[slot].zero_()
        self.a[slot, :rank] = adapter.a
        self.b[slot, :, :rank] = adapter.scale * adapter.b


def loop_forward(x: torch.Tensor, weight: torch.Tensor, slots: AdapterSlots, slot_ids: torch.Tensor) -> torch.Tensor:
    """The batch computed with one small product per distinct adapter. `slot_ids` (batch,) holds the slot of each row,
    or NO_ADAPTER for a row that uses the base model alone. x is not changed."""
    y = x @ weight.T
    for slot in sorted(set(slot_ids.tolist())):
        if slot == NO_ADAPTER:
            continue
        rows = (slot_ids == slot).nonzero().squeeze(1)
        y[rows] += (x[rows] @ slots.a[slot].T) @ slots.b[slot].T
    return y


def batched_forward(x: torch.Tensor, weight: torch.Tensor, slots: AdapterSlots, slot_ids: torch.Tensor) -> torch.Tensor:
    """The same result with a fixed number of tensor operations, however many rows and adapters there are: gather A and
    B of every row, then two batched products. No Python loop. Rows with NO_ADAPTER get exactly x_i W^T."""
    index = slot_ids.clamp(min=0)
    hidden = torch.einsum("bi,bri->br", x, slots.a[index])
    delta = torch.einsum("br,bor->bo", hidden, slots.b[index])
    return x @ weight.T + torch.where((slot_ids == NO_ADAPTER).unsqueeze(1), 0.0, delta)


class AdapterCache:
    """Which adapter sits in which slot. An adapter used by at least one running request is pinned: it keeps its slot.
    Among the others the least recently used one is evicted: the one whose last request ended first."""

    def __init__(self, slots: int) -> None:
        if slots < 1:
            raise ValueError("needs at least one slot")
        self._free = list(range(slots))
        self._slot: OrderedDict[str, int] = OrderedDict()  # unpinned ones: least recently used first
        self._users: dict[str, int] = {}

    def slot_of(self, name: str) -> int | None:
        """The slot of a resident adapter, else None. Does not count as a use."""
        return self._slot.get(name)

    def acquire(self, name: str) -> Lease | None:
        """One more running request uses this adapter. A resident adapter keeps its slot; otherwise the lowest empty
        slot is taken, else the slot of the least recently used adapter without users. None, with nothing changed,
        when every slot is pinned by another adapter."""
        slot = self._slot.get(name)
        must_load = slot is None
        evicted: str | None = None
        if slot is None and self._free:
            slot = self._free.pop(0)
        if slot is None:
            evicted = next((other for other in self._slot if self._users[other] == 0), None)
            if evicted is None:
                return None
            slot = self._slot.pop(evicted)
            del self._users[evicted]
        self._slot[name] = slot
        self._users[name] = self._users.get(name, 0) + 1
        return Lease(slot, must_load, evicted)

    def release(self, name: str) -> None:
        """A request with this adapter has ended. The adapter stays resident. ValueError when it has no user."""
        if self._users.get(name, 0) == 0:
            raise ValueError(f"adapter {name} is not in use")
        self._users[name] -= 1
        self._slot.move_to_end(name)


def admit(
    waiting: Sequence[str | None], running: Collection[str | None], max_adapters: int, free_places: int
) -> list[int]:
    """Which waiting requests join the batch now: their indices, in order of arrival, at most `free_places` of them.

    Each entry is the adapter a request needs, None for the base model. The batch may never use more than `max_adapters`
    distinct adapters, those of `running` included. A request that would need one adapter too many is skipped, and the
    ones behind it are still considered."""
    active = {name for name in running if name is not None}
    admitted: list[int] = []
    for index, name in enumerate(waiting):
        if len(admitted) >= free_places:
            break
        if name is not None and name not in active and len(active) >= max_adapters:
            continue
        if name is not None:
            active.add(name)
        admitted.append(index)
    return admitted


def main() -> None:
    """Provided. The size of an adapter for Llama 3 8B, and one mixed batch."""
    block = [(4096, 4096), (1024, 4096), (1024, 4096), (4096, 4096), (14336, 4096), (14336, 4096), (4096, 14336)]
    print(f"rank 16 on every linear layer of 32 blocks: {adapter_bytes(block * 32, 16) / 1e6:.1f} MB")
    torch.manual_seed(0)
    slots = AdapterSlots(slots=2, max_rank=4, d_in=6, d_out=5)
    for slot, rank in enumerate((2, 4)):
        a, b = torch.randn(rank, 6, dtype=torch.float64), torch.randn(5, rank, dtype=torch.float64)
        slots.load(slot, Adapter(f"adapter-{slot}", a, b, 2.0))
    x, weight = torch.randn(4, 6, dtype=torch.float64), torch.randn(5, 6, dtype=torch.float64)
    ids = torch.tensor([0, NO_ADAPTER, 1, 0])
    gap = (batched_forward(x, weight, slots, ids) - loop_forward(x, weight, slots, ids)).abs().max()
    print(f"largest difference between the loop and the batched forward: {gap:.1e}")


if __name__ == "__main__":
    main()
