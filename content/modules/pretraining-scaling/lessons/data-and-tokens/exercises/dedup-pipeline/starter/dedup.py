"""Near-duplicate removal and packing for a pre-training corpus: word shingles, a stable 64-bit hash, MinHash
signatures with a universal hash family, LSH banding, exact verification, union-find clusters with a keep-first rule,
packing documents into training windows with separators, and a deterministic, resumable global sample order that is
split across data-parallel ranks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

PRIME = (1 << 31) - 1  # Mersenne prime of the hash family h(x) = (a * x + b) mod PRIME


@dataclass(frozen=True)
class DedupResult:
    keep: list[int]  # indices of the documents kept, ascending
    labels: list[int]  # cluster label of every document = smallest index in its cluster
    n_candidates: int  # candidate pairs proposed by LSH
    verified: list[tuple[int, int]]  # candidate pairs with exact Jaccard >= threshold, sorted


@dataclass(frozen=True)
class Packed:
    inputs: np.ndarray  # (rows, context) int64
    targets: np.ndarray  # (rows, context) int64, inputs shifted by one token
    segment_ids: np.ndarray  # (rows, context) int64, document number within the row, from 0
    position_ids: np.ndarray  # (rows, context) int64, restart at 0 at each document start and at each row start
    n_dropped: int  # tokens of the stream left over after the last full window


def stable_hash64(text: str) -> int:
    """First 8 bytes of BLAKE2b(text as UTF-8), little-endian: the same value in every process and on every machine."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def _check_positive(**values: int) -> None:
    for name, value in values.items():
        if value < 1:
            raise ValueError(f"{name} must be >= 1")


# ------------------------------------------------------------------ shingles and exact similarity
def normalize_words(text: str) -> list[str]:
    """NFC-normalize, then str.lower(), turn every character that is not alphanumeric (str.isalnum) into a space, split."""
    raise NotImplementedError


def word_shingles(text: str, n: int) -> set[str]:
    """Set of word n-grams of normalize_words(text), each joined by single spaces. A text with 1..n-1 words gives one
    shingle of all its words; an empty text gives the empty set. ValueError when n < 1."""
    raise NotImplementedError


def jaccard(a: set[str], b: set[str]) -> float:
    """|a & b| / |a | b|; 1.0 when both sets are empty."""
    raise NotImplementedError


# ------------------------------------------------------------------ MinHash
def make_hash_params(k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """rng = np.random.default_rng(seed); a = rng.integers(1, PRIME, size=k), then b = rng.integers(0, PRIME, size=k),
    both as uint64 arrays. ValueError when k < 1."""
    raise NotImplementedError


def minhash_signature(shingles: set[str], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """sig[i] = min over shingles s of (a[i] * x_s + b[i]) mod PRIME, with x_s = stable_hash64(s) mod PRIME; uint64 of
    length k. ValueError on an empty set or when a and b differ in shape."""
    raise NotImplementedError


def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Fraction of positions where the two signatures agree. ValueError when the shapes differ."""
    raise NotImplementedError


# ------------------------------------------------------------------ LSH and clusters
def lsh_candidates(signatures: np.ndarray, bands: int, rows: int) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, whose signatures agree on all `rows` values of at least one band; band t covers columns
    t*rows .. (t+1)*rows - 1. Sorted, without repeats. ValueError when bands < 1, rows < 1 or signatures is not 2-D
    with bands*rows columns."""
    raise NotImplementedError


def cluster_labels(n: int, pairs: list[tuple[int, int]]) -> list[int]:
    """Connected components of the graph on 0..n-1 with the given edges; each document's label is the smallest index in
    its component. ValueError on an index outside [0, n)."""
    raise NotImplementedError


def deduplicate(docs: list[str], n: int, bands: int, rows: int, threshold: float, seed: int) -> DedupResult:
    """Shingle every document (word_shingles(doc, n)), sign it with make_hash_params(bands * rows, seed), take
    lsh_candidates, keep the candidates whose exact jaccard >= threshold, cluster them with cluster_labels and keep the
    first (smallest-index) document of every cluster. ValueError when a document has no shingles or threshold is not
    in [0, 1]."""
    raise NotImplementedError


# ------------------------------------------------------------------ packing
def pack_documents(token_docs: list[list[int]], eos_id: int, context: int) -> Packed:
    """Concatenate every document followed by eos_id into one stream, cut it into windows of context + 1 tokens
    starting at 0, context, 2 * context, ... (consecutive windows share one token), inputs = window[:-1],
    targets = window[1:]; the tokens after the last full window are dropped (n_dropped = their count, the stream's
    final token counted). Within a row, segment_ids start at 0 and increase by one after each input token equal to
    eos_id; position_ids count from 0 within each segment. ValueError on context < 1, an empty document, or a document
    containing eos_id."""
    raise NotImplementedError


def document_mask(segment_ids: np.ndarray) -> np.ndarray:
    """Boolean (context, context) mask for one row: query i may attend to key j iff j <= i and both are in the same
    segment. ValueError when segment_ids is not 1-D."""
    raise NotImplementedError


# ------------------------------------------------------------------ sample order across ranks
def global_batch_indices(n_windows: int, global_batch: int, step: int, seed: int) -> np.ndarray:
    """Window indices of global batch `step`: steps_per_epoch = n_windows // global_batch (the remainder of every
    epoch is skipped), epoch = step // steps_per_epoch, perm = np.random.default_rng([seed, epoch]).permutation(n_windows),
    i = step % steps_per_epoch, return perm[i * global_batch : (i + 1) * global_batch]. Depends only on its arguments,
    so resuming at any step needs no saved state. ValueError when global_batch < 1, step < 0 or n_windows <
    global_batch."""
    raise NotImplementedError


def rank_batch_indices(
    n_windows: int, global_batch: int, step: int, seed: int, rank: int, world_size: int
) -> np.ndarray:
    """global_batch_indices(...)[rank::world_size]: the ranks together see the global batch exactly once, whatever
    world_size is. ValueError when world_size < 1, rank outside [0, world_size) or global_batch % world_size != 0."""
    raise NotImplementedError


if __name__ == "__main__":
    docs = [
        "The quick brown fox jumps over the lazy dog near the river bank today.",
        "The quick brown fox jumps over the lazy dog near the river bank today!",
        "The quick brown fox leaps over the lazy dog near the river bank today.",
        "An entirely different sentence about tokenizers, shards and training windows.",
    ]
    result = deduplicate(docs, n=3, bands=16, rows=8, threshold=0.7, seed=0)
    print("labels", result.labels, "keep", result.keep, "candidates", result.n_candidates)
    packed = pack_documents([[1, 2, 3], [4, 5], [6, 7, 8, 9]], eos_id=0, context=4)
    print(packed.inputs, packed.segment_ids, packed.position_ids, sep="\n")
