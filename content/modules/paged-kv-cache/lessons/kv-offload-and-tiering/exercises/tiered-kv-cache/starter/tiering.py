"""KV blocks outside the GPU: when loading a prefix beats computing it again, and a store with several tiers.

Times come from a cost model and copies are done by functions the caller passes in, so nothing here sleeps or touches a
device."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

GPU = "gpu"  # location of a block that needs no copy


@dataclass(frozen=True)
class Tier:
    """One place that keeps blocks, for example host memory or an SSD."""

    name: str
    capacity_blocks: int
    bytes_per_s: float  # rate of reading back to the GPU
    latency_s: float  # paid once per plan that reads from this tier


@dataclass(frozen=True)
class PrefillCost:
    """Constants of a prefill step. The rates are the ones really reached, not the peaks."""

    fixed_s: float
    flops_per_token: float  # multiplications and additions through the weights
    attention_flops: float  # per pair of a token and a position it attends to
    weight_bytes: float  # read once per step
    kv_bytes_per_token: float
    flops_per_s: float
    bytes_per_s: float


@dataclass(frozen=True)
class RestorePlan:
    """Reuse the first cached_tokens tokens and compute the rest."""

    cached_tokens: int
    load_s: float
    compute_s: float

    @property
    def total_s(self) -> float:
        """Provided."""
        return self.load_s + self.compute_s


@dataclass(frozen=True)
class Move:
    """One copy of a block. source is GPU for a block that is being saved."""

    key: str
    source: str
    target: str


# ---------------------------------------------------------------- load or compute
def prefill_seconds(cost: PrefillCost, cached_tokens: int, new_tokens: int) -> float:
    """Time of one step that computes new_tokens after cached_tokens that already have KV: fixed_s, plus the larger of
    the weight FLOP over flops_per_s and the weight bytes over bytes_per_s, plus reading the cached KV, plus the
    attention FLOP over flops_per_s. The token at position i (from 1) attends to i positions. ValueError when
    cached_tokens < 0 or new_tokens < 1."""
    raise NotImplementedError


def break_even_bandwidth(recompute_s: float, num_tokens: int, kv_bytes_per_token: float, latency_s: float) -> float:
    """The bandwidth, in byte/s, at which loading the KV of num_tokens takes exactly recompute_s, latency included. A
    faster link makes loading cheaper. math.inf when the latency alone takes recompute_s or longer."""
    raise NotImplementedError


def load_seconds(locations: Sequence[str], tiers: Sequence[Tier], block_bytes: float) -> float:
    """Time to bring blocks to the GPU, one after another. Blocks at GPU cost nothing. Every other location is the name
    of a tier: each block costs block_bytes over its rate, and each tier that is used adds its latency once."""
    raise NotImplementedError


def plan_restore(
    locations: Sequence[str | None],
    tiers: Sequence[Tier],
    block_bytes: float,
    block_size: int,
    prompt_tokens: int,
    prefill_s: Callable[[int, int], float],
) -> RestorePlan:
    """The fastest way to get the KV of a prompt: reuse the first k blocks, then compute the other tokens in one step.

    locations[i] says where block i of the prompt is: GPU, the name of a tier, or None when nobody has it. A block after
    a None cannot be used. prefill_s(cached_tokens, new_tokens) is the time of the step; it always computes at least the
    last token. Compares every allowed k, 0 included; on a tie the smaller k wins. ValueError when prompt_tokens < 1."""
    raise NotImplementedError


# ---------------------------------------------------------------- the store
class TieredStore:
    """Where each saved block is. A block is in one tier at most. A full tier evicts its least recently used block that
    is not pinned, down to the next tier; the last tier drops it."""

    def __init__(self, tiers: Sequence[Tier]) -> None:
        """Provided. Fastest tier first. ValueError without tiers, with a repeated name or the name of the GPU, or with
        a capacity below 1."""
        names = [tier.name for tier in tiers]
        if not tiers or len({GPU, *names}) != len(names) + 1 or any(tier.capacity_blocks < 1 for tier in tiers):
            raise ValueError("tiers need distinct names and a capacity of at least 1")
        self._tiers = tuple(tiers)
        self._blocks: list[OrderedDict[str, None]] = [OrderedDict() for _ in tiers]  # least recently used first
        self._pins: dict[str, int] = {}

    def locate(self, keys: Sequence[str]) -> list[str | None]:
        """The name of the tier that holds each key, None when no tier does. Changes nothing."""
        raise NotImplementedError

    def put(self, keys: Sequence[str], copy: Callable[[Move], bool]) -> int:
        """Save the blocks of a prefix, given first block first, and return how many were newly saved.

        Works from the last key to the first, so that the head of the prefix ends up the most recently used. A key that
        some tier already holds only becomes the most recently used of that tier. Any other key goes to the fastest
        tier: make room there, then call copy(Move(key, GPU, tier)). A key for which there is no room, or whose copy
        returns False, is not saved; the others still are.

        Making room in a full tier: take its least recently used block without a pin; if there is none, there is no
        room. Make room in the next tier, call copy(Move(block, tier, next tier)) while the block is still listed in
        its old tier, and only then list it in the next one, as the most recently used block there. When there is no
        next tier, no room in it, or the copy returns False, the block is dropped. An exception from copy passes
        through: the block of that Move stays where it was listed, or unlisted when it came from the GPU."""
        raise NotImplementedError

    def load(self, keys: Sequence[str], read: Callable[[str, str], bool]) -> int:
        """Read the blocks of a prefix in order with read(key, tier name) and return how many leading ones arrived.
        Stops at the first key no tier holds, or whose read returns False; a block that could not be read is removed,
        pinned or not, so that nobody plans with it again. The blocks that arrived become the most recently used of
        their tiers, the head last. They stay where they are."""
        raise NotImplementedError

    def pin(self, keys: Sequence[str]) -> None:
        """Keep blocks where they are until unpin. Pins are counted: two requests may pin the same block. KeyError, with
        nothing pinned, when some key is in no tier."""
        raise NotImplementedError

    def unpin(self, keys: Sequence[str]) -> None:
        """Provided. Undo one pin of each key. KeyError for a key that is not pinned."""
        for key in keys:
            self._pins[key] -= 1
            if self._pins[key] == 0:
                del self._pins[key]

    def _level(self, key: str) -> int | None:
        """Provided. Index of the tier that holds the key."""
        return next((level for level, blocks in enumerate(self._blocks) if key in blocks), None)

    def _make_room(self, level: int, copy: Callable[[Move], bool]) -> bool:
        """Whether the tier has room for one more block, after demoting one if needed."""
        raise NotImplementedError


def main() -> None:
    """Llama 3 8B on an H100, rates as assumed in the lesson: load from host memory, from an SSD, or compute."""
    cost = PrefillCost(2e-3, 16e9, 4 * 32 * 4096, 16e9, 131_072, 0.7 * 989.5e12, 0.8 * 3.35e12)
    tiers = [Tier("ram", 1000, 54e9, 40e-6), Tier("ssd", 10_000, 7e9, 100e-6), Tier("slow", 10_000, 2e9, 100e-6)]
    for tier in tiers:
        for prompt in (512, 4096, 32768):
            plan = plan_restore(
                [tier.name] * (prompt // 64), tiers, 64 * 131_072, 64, prompt, lambda c, x: prefill_seconds(cost, c, x)
            )
            compute_ms = prefill_seconds(cost, 0, prompt) * 1e3
            result = f"reuse {plan.cached_tokens:6}, {plan.total_s * 1e3:6.1f} ms"
            print(f"{tier.name:5} {prompt:6} tokens: {result}  (compute all: {compute_ms:6.1f} ms)")


if __name__ == "__main__":
    main()
