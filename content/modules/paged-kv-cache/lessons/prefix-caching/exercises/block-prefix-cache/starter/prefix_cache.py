"""A prefix cache on top of a pool of KV blocks. Blocks are found by a chained hash, counted by reference, and evicted
only when no request uses them. Only ids and hashes are handled here; the KV itself lives elsewhere."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

TOKEN_BYTES = 4


@dataclass(frozen=True)
class Admission:
    """What a request received when it entered."""

    cached_tokens: int  # tokens at the front whose KV already exists; prefill starts after them
    block_table: tuple[int, ...]  # one block per block_size tokens of the prompt, reused blocks first


@dataclass
class _Running:
    """Private state of a request that holds blocks."""

    tokens: list[int]
    table: list[int]
    computed: int  # leading tokens whose KV exists
    parent: bytes  # hash of the last full block among them, the root when there is none


# ---------------------------------------------------------------- names of blocks
def namespace_root(model_digest: str, adapter: str, salt: str) -> bytes:
    """The parent of every first block: SHA-256 (32 bytes) of the UTF-8 bytes of json.dumps([model_digest, adapter,
    salt]). Requests that may share KV must agree on all three."""
    raise NotImplementedError


def block_hashes(tokens: Sequence[int], block_size: int, root: bytes) -> list[bytes]:
    """The hash of every full block: SHA-256 of the 32 bytes of the parent followed by the tokens of the block, each as
    4 bytes, little-endian, unsigned. The parent is root for the first block, else the hash of the block before. A last
    block that is not full has no hash. ValueError when block_size < 1 or a token does not fit in 4 bytes."""
    raise NotImplementedError


# ---------------------------------------------------------------- the cache
class PrefixCache:
    """Blocks are in one of three states: in use (reference count > 0), free and still holding a registered prefix, or
    free and empty. The last two both count as free: a registered block is given up only when its space is needed."""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        """Provided. ValueError unless both are at least 1."""
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be at least 1")
        self.block_size = block_size
        self._ref_counts = [0] * num_blocks
        # Eviction order: the front goes first.
        self._free: OrderedDict[int, None] = OrderedDict((block, None) for block in range(num_blocks))
        self._block_of: dict[bytes, int] = {}  # registered hash -> block
        self._hash_of: dict[int, bytes] = {}  # the inverse
        self._running: dict[str, _Running] = {}

    @property
    def num_free_blocks(self) -> int:
        """Provided. Blocks no request uses, whether or not they hold a registered prefix."""
        return len(self._free)

    def block_table(self, request: str) -> tuple[int, ...]:
        """Provided. KeyError for a request that is not running."""
        return tuple(self._running[request].table)

    def cached_prefix(self, tokens: Sequence[int], root: bytes) -> int:
        """How many leading tokens of a prompt could be reused now. A multiple of block_size, and always below
        len(tokens), because the last token must run to produce logits. Changes nothing, not even the eviction order.
        """
        raise NotImplementedError

    def admit(self, request: str, tokens: Sequence[int], root: bytes) -> Admission | None:
        """Give a new request the blocks for its whole prompt: the longest cached prefix, then new blocks. Returns None,
        with nothing changed or evicted, when the free blocks other than its own hits are too few. New blocks evict
        registered ones only when no empty block is left. ValueError when the request is running or tokens is empty."""
        raise NotImplementedError

    def append(self, request: str, tokens: Sequence[int]) -> bool:
        """Make room for more tokens of a running request. False, with nothing changed, when the free blocks are too
        few. KeyError for a request that is not running."""
        raise NotImplementedError

    def commit(self, request: str, num_computed: int) -> None:
        """The KV of the first num_computed tokens now exists: register every full block among them, so that others can
        reuse it. When its hash is already registered, the older block stays registered and this one stays anonymous
        for good: a block is considered once, by the first commit that covers it.
        ValueError when num_computed is below an earlier value (cached_tokens at first) or above the number of tokens.
        KeyError for a request that is not running."""
        raise NotImplementedError

    def free(self, request: str) -> None:
        """The request is over. Each block loses one reference; those at zero become free, last block of the table
        first. An anonymous block goes to the front of the eviction order, a registered one to the back. KeyError for a
        request that is not running."""
        raise NotImplementedError

    def clear(self) -> bool:
        """Forget every registered prefix, for example after new weights were loaded. False, with nothing changed, while
        a request is running: its KV comes from the old weights and could still be registered."""
        raise NotImplementedError

    def _find_hits(self, tokens: Sequence[int], root: bytes) -> list[int]:
        """The registered blocks of the longest cached prefix, in order."""
        raise NotImplementedError

    def _take(self) -> int:
        """Take the block at the front of the eviction order, forget what it held, and give it one reference."""
        raise NotImplementedError


def main() -> None:
    """Two turns of one conversation, then a prompt that needs the space."""
    cache = PrefixCache(num_blocks=6, block_size=4)
    root = namespace_root("model-1", "", "tenant-a")
    first = list(range(10))
    print("turn 1", cache.admit("t1", first, root))
    cache.commit("t1", 10)
    cache.free("t1")
    second = first + list(range(100, 106))
    print("turn 2", cache.admit("t2", second, root))
    cache.commit("t2", 16)
    cache.free("t2")
    print("other ", cache.admit("x", list(range(200, 212)), root))
    print("turn 2 again could reuse", cache.cached_prefix(second, root), "tokens")


if __name__ == "__main__":
    main()
