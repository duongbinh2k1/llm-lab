"""A radix tree over token sequences with LRU eviction of leaves, the structure behind prefix caching."""

from __future__ import annotations

import heapq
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

    def _walk(self, tokens: Sequence[Token]) -> tuple[Node, int, int]:
        """Follow tokens as far as the tree goes: (last node entered, tokens matched, tokens matched in its label)."""
        node, matched, in_label = self.root, 0, 0
        while matched < len(tokens):
            child = node.children.get(tokens[matched])
            if child is None:
                break
            common = _common_length(child.label, tokens[matched:])
            node, matched, in_label = child, matched + common, common
            if common < len(child.label):
                break
        return node, matched, in_label

    @staticmethod
    def _touch(node: Node, now: int) -> None:
        while node.parent is not None:
            node.last_access = now
            node = node.parent

    def match(self, tokens: Sequence[Token]) -> int:
        """Length of the longest cached prefix of tokens; refreshes every node on that path."""
        node, matched, _ = self._walk(tokens)
        self._touch(node, next(self._clock))
        return matched

    def insert(self, tokens: Sequence[Token]) -> int:
        """Cache tokens; return how many of them were already cached (the prefix hit)."""
        tokens = tuple(tokens)
        node, matched, in_label = self._walk(tokens)
        if node.parent is not None and in_label < len(node.label):
            node = self._split(node, in_label)
        if matched < len(tokens):
            leaf = Node(tokens[matched:], node)
            node.children[leaf.label[0]] = leaf
            node = leaf
        self._touch(node, next(self._clock))
        return matched

    @staticmethod
    def _split(node: Node, at: int) -> Node:
        """Cut node's label after `at` tokens; return the new upper node."""
        assert node.parent is not None
        upper = Node(node.label[:at], node.parent)
        upper.last_access = node.last_access
        node.parent.children[upper.label[0]] = upper
        node.label = node.label[at:]
        node.parent = upper
        upper.children[node.label[0]] = node
        return upper

    def evict(self, n_tokens: int) -> int:
        """Remove least recently used leaves until at least n_tokens are freed or the tree is empty."""
        leaves = [(node.last_access, id(node), node) for node in self._nodes() if not node.children]
        heapq.heapify(leaves)
        freed = 0
        while freed < n_tokens and leaves:
            _, _, leaf = heapq.heappop(leaves)
            parent = leaf.parent
            assert parent is not None
            del parent.children[leaf.label[0]]
            freed += len(leaf.label)
            if parent is not self.root and not parent.children:
                heapq.heappush(leaves, (parent.last_access, id(parent), parent))
        return freed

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
