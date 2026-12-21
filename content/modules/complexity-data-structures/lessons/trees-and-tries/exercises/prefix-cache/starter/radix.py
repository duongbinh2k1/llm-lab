"""A radix tree over token sequences with LRU eviction of leaves, the structure behind prefix caching."""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence

Token = int


class Node:
    """One edge of the tree and the node it leads to. The root has an empty label and no parent."""

    def __init__(self, label: tuple[Token, ...], parent: Node | None) -> None:
        self.label = label
        self.parent = parent
        self.children: dict[Token, Node] = {}  # keyed by the first token of the child's label
        self.last_access = 0


def _common_length(a: Sequence[Token], b: Sequence[Token]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class RadixCache:
    def __init__(self) -> None:
        self.root = Node((), None)
        self._clock = itertools.count(1)

    def match(self, tokens: Sequence[Token]) -> int:
        """Length of the longest cached prefix of tokens; refreshes every node on that path."""
        raise NotImplementedError

    def insert(self, tokens: Sequence[Token]) -> int:
        """Cache tokens; return how many of them were already cached (the prefix hit)."""
        raise NotImplementedError

    def evict(self, n_tokens: int) -> int:
        """Remove least recently used leaves until at least n_tokens are freed or the tree is empty."""
        raise NotImplementedError

    def _nodes(self) -> Iterator[Node]:
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            yield node
            stack.extend(node.children.values())

    @property
    def total_tokens(self) -> int:
        """Tokens held in the cache: the sum of all label lengths."""
        return sum(len(node.label) for node in self._nodes())

    def node_count(self) -> int:
        return sum(1 for _ in self._nodes())

    def sequences(self) -> set[tuple[Token, ...]]:
        """Every root-to-leaf token sequence."""
        out: set[tuple[Token, ...]] = set()
        stack: list[tuple[Node, tuple[Token, ...]]] = [(self.root, ())]
        while stack:
            node, prefix = stack.pop()
            path = prefix + node.label
            if not node.children and node is not self.root:
                out.add(path)
            stack.extend((child, path) for child in node.children.values())
        return out
