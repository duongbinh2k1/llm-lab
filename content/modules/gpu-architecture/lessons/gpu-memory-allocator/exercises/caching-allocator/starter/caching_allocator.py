"""The rules of PyTorch's CUDA caching allocator, on a simulated GPU: rounding, pools, best fit, split, merge, OOM.

One stream and the default options of PyTorch 2.16.0 (no expandable segments, no max_split_size_mb).
"""

from __future__ import annotations

from dataclasses import dataclass

MIB = 1 << 20
MIN_BLOCK = 512
SMALL_LIMIT = MIB  # rounded sizes up to here are served by the small pool
SMALL_SEGMENT = 2 * MIB
LARGE_SEGMENT = 20 * MIB
LARGE_SEGMENT_LIMIT = 10 * MIB  # from here on a segment is as large as the request
SEGMENT_STEP = 2 * MIB


class OutOfMemory(RuntimeError):
    """No cached span fits and the device cannot give one more segment, even after releasing idle segments."""

    def __init__(self, segment_bytes: int, allocated: int, reserved: int) -> None:
        super().__init__(
            f"tried to reserve {segment_bytes} bytes; {allocated} allocated, "
            f"{reserved - allocated} reserved but unallocated"
        )
        self.segment_bytes = segment_bytes
        self.allocated = allocated
        self.reserved = reserved


@dataclass(frozen=True)
class Allocation:
    """What `malloc` returns: a handle with a unique id, and the place it stands for."""

    id: int
    segment: int
    offset: int
    size: int


@dataclass(frozen=True)
class Span:
    """`size` bytes from `offset` in a segment, owned by the allocation with id `owner`, or free when it is None."""

    offset: int
    size: int
    owner: int | None = None


@dataclass(frozen=True)
class Segment:
    """One piece of device memory: its spans are in offset order and cover it without gaps."""

    id: int
    is_small: bool
    spans: tuple[Span, ...]

    @property
    def size(self) -> int:
        return sum(span.size for span in self.spans)

    @property
    def is_idle(self) -> bool:
        """True when nothing in the segment is in use (freed neighbours merge, so one free span is left)."""
        return len(self.spans) == 1 and self.spans[0].owner is None


@dataclass(frozen=True)
class MemoryStats:
    """Counters under the names PyTorch uses, in bytes where not a count."""

    allocated: int
    reserved: int
    inactive_split: int
    num_segments: int
    num_retries: int


def round_size(size: int) -> int:
    """Bytes a request of `size` bytes occupies: the next multiple of 512. ValueError when `size` < 1."""
    raise NotImplementedError


def segment_size(rounded: int) -> int:
    """Bytes asked from the device when no cached span fits a request of `rounded` bytes."""
    raise NotImplementedError


class CachingAllocator:
    """Hands out spans of segments, keeps freed spans for later, and returns only idle segments to the device."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._segments: dict[int, Segment] = {}  # by id; ids grow, so a smaller id is an older segment
        self._live: dict[int, Allocation] = {}
        self._next_segment = 0
        self._next_allocation = 0
        self._num_retries = 0

    def segments(self) -> tuple[Segment, ...]:
        """The segments held now, oldest first."""
        return tuple(self._segments.values())

    def malloc(self, size: int) -> Allocation:
        """Place a request of `size` bytes; OutOfMemory leaves every live allocation in place."""
        rounded = round_size(size)
        place = self._best_fit(rounded)
        if place is None:
            place = self._reserve(rounded), 0
        return self._occupy(*place, rounded)

    def free(self, allocation: Allocation) -> None:
        """Give the span back to the cache and merge it with free neighbours. ValueError unless it is live."""
        raise NotImplementedError

    def empty_cache(self) -> int:
        """Return every idle segment to the device; the number of bytes returned."""
        raise NotImplementedError

    def stats(self) -> MemoryStats:
        """The counters after the last call."""
        segments = self._segments.values()
        return MemoryStats(
            allocated=sum(allocation.size for allocation in self._live.values()),
            reserved=sum(segment.size for segment in segments),
            inactive_split=sum(s.size for g in segments if len(g.spans) > 1 for s in g.spans if s.owner is None),
            num_segments=len(self._segments),
            num_retries=self._num_retries,
        )

    def _best_fit(self, rounded: int) -> tuple[int, int] | None:
        """(segment id, span index) of the smallest free span that fits; ties: older segment, then lower offset."""
        raise NotImplementedError

    def _reserve(self, rounded: int) -> int:
        """Id of a new segment for `rounded` bytes; when it does not fit, release idle segments and try once more."""
        raise NotImplementedError

    def _occupy(self, segment_id: int, index: int, rounded: int) -> Allocation:
        """Take the free span at `index` for `rounded` bytes, splitting off the rest when it is large enough."""
        raise NotImplementedError


def _merge_free(spans: tuple[Span, ...]) -> tuple[Span, ...]:
    """The same coverage with neighbouring free spans joined."""
    raise NotImplementedError


def main() -> None:
    """A 950 MiB request that fails while 1 050 MiB of the cache is free."""
    gpu = CachingAllocator(4096 * MIB)
    for block in [gpu.malloc(1000 * MIB) for _ in range(4)]:
        gpu.free(block)
    for mib in (100, 950, 950, 950):
        gpu.malloc(mib * MIB)
    print(gpu.stats())
    try:
        gpu.malloc(950 * MIB)
    except OutOfMemory as error:
        print("OutOfMemory:", error)


if __name__ == "__main__":
    main()
