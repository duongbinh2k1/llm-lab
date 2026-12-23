"""Near-duplicate removal and packing for a pre-training corpus: word shingles, a stable 64-bit hash, MinHash
signatures with a universal hash family, LSH banding, exact verification, union-find clusters with a keep-first rule,
packing documents into training windows with separators, and a deterministic, resumable global sample order that is
split across data-parallel ranks."""

from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass
from itertools import combinations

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
    text = unicodedata.normalize("NFC", text).lower()
    return "".join(ch if ch.isalnum() else " " for ch in text).split()


def word_shingles(text: str, n: int) -> set[str]:
    """Set of word n-grams of normalize_words(text), each joined by single spaces. A text with 1..n-1 words gives one
    shingle of all its words; an empty text gives the empty set. ValueError when n < 1."""
    _check_positive(n=n)
    words = normalize_words(text)
    if not words:
        return set()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    """|a & b| / |a | b|; 1.0 when both sets are empty."""
    union = len(a | b)
    return 1.0 if union == 0 else len(a & b) / union


# ------------------------------------------------------------------ MinHash
def make_hash_params(k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """rng = np.random.default_rng(seed); a = rng.integers(1, PRIME, size=k), then b = rng.integers(0, PRIME, size=k),
    both as uint64 arrays. ValueError when k < 1."""
    _check_positive(k=k)
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=k).astype(np.uint64)
    b = rng.integers(0, PRIME, size=k).astype(np.uint64)
    return a, b


def minhash_signature(shingles: set[str], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """sig[i] = min over shingles s of (a[i] * x_s + b[i]) mod PRIME, with x_s = stable_hash64(s) mod PRIME; uint64 of
    length k. ValueError on an empty set or when a and b differ in shape."""
    if not shingles:
        raise ValueError("a document needs at least one shingle")
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of the same length")
    x = np.array([stable_hash64(s) % PRIME for s in shingles], dtype=np.uint64)
    values = (a[:, None] * x[None, :] + b[:, None]) % np.uint64(PRIME)
    result: np.ndarray = values.min(axis=1)
    return result


def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Fraction of positions where the two signatures agree. ValueError when the shapes differ."""
    if sig_a.shape != sig_b.shape:
        raise ValueError("signatures must have the same shape")
    return float(np.mean(sig_a == sig_b))


# ------------------------------------------------------------------ LSH and clusters
def lsh_candidates(signatures: np.ndarray, bands: int, rows: int) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, whose signatures agree on all `rows` values of at least one band; band t covers columns
    t*rows .. (t+1)*rows - 1. Sorted, without repeats. ValueError when bands < 1, rows < 1 or signatures is not 2-D
    with bands*rows columns."""
    _check_positive(bands=bands, rows=rows)
    sig = np.asarray(signatures)
    if sig.ndim != 2 or sig.shape[1] != bands * rows:
        raise ValueError("signatures must have shape (n_docs, bands * rows)")
    pairs: set[tuple[int, int]] = set()
    for t in range(bands):
        buckets: dict[bytes, list[int]] = {}
        for i, key in enumerate(sig[:, t * rows : (t + 1) * rows]):
            buckets.setdefault(key.tobytes(), []).append(i)
        for members in buckets.values():
            pairs.update(combinations(members, 2))
    return sorted(pairs)


def cluster_labels(n: int, pairs: list[tuple[int, int]]) -> list[int]:
    """Connected components of the graph on 0..n-1 with the given edges; each document's label is the smallest index in
    its component. ValueError on an index outside [0, n)."""
    parent = list(range(n))

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for i, j in pairs:
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError("pair index out of range")
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)  # the smaller index stays the root
    return [find(i) for i in range(n)]


def deduplicate(docs: list[str], n: int, bands: int, rows: int, threshold: float, seed: int) -> DedupResult:
    """Shingle every document (word_shingles(doc, n)), sign it with make_hash_params(bands * rows, seed), take
    lsh_candidates, keep the candidates whose exact jaccard >= threshold, cluster them with cluster_labels and keep the
    first (smallest-index) document of every cluster. ValueError when a document has no shingles or threshold is not
    in [0, 1]."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    shingle_sets = [word_shingles(doc, n) for doc in docs]
    a, b = make_hash_params(bands * rows, seed)
    if not docs:
        return DedupResult(keep=[], labels=[], n_candidates=0, verified=[])
    signatures = np.stack([minhash_signature(s, a, b) for s in shingle_sets])
    candidates = lsh_candidates(signatures, bands, rows)
    verified = [(i, j) for i, j in candidates if jaccard(shingle_sets[i], shingle_sets[j]) >= threshold]
    labels = cluster_labels(len(docs), verified)
    keep = [i for i, label in enumerate(labels) if label == i]
    return DedupResult(keep=keep, labels=labels, n_candidates=len(candidates), verified=verified)


# ------------------------------------------------------------------ packing
def pack_documents(token_docs: list[list[int]], eos_id: int, context: int) -> Packed:
    """Concatenate every document followed by eos_id into one stream, cut it into windows of context + 1 tokens
    starting at 0, context, 2 * context, ... (consecutive windows share one token), inputs = window[:-1],
    targets = window[1:]; the tokens after the last full window are dropped (n_dropped = their count, the stream's
    final token counted). Within a row, segment_ids start at 0 and increase by one after each input token equal to
    eos_id; position_ids count from 0 within each segment. ValueError on context < 1, an empty document, or a document
    containing eos_id."""
    _check_positive(context=context)
    for doc in token_docs:
        if len(doc) == 0 or eos_id in doc:
            raise ValueError("documents must be non-empty and must not contain eos_id")
    stream = np.array([tok for doc in token_docs for tok in [*doc, eos_id]], dtype=np.int64)
    n_rows = max(0, (len(stream) - 1) // context)
    starts = np.arange(n_rows) * context
    windows = stream[starts[:, None] + np.arange(context + 1)] if n_rows else np.zeros((0, context + 1), np.int64)
    inputs, targets = windows[:, :-1].copy(), windows[:, 1:].copy()
    is_eos = inputs == eos_id
    segment_ids = np.cumsum(is_eos, axis=1) - is_eos
    position_ids = np.zeros_like(inputs)
    for col in range(1, context):
        same = segment_ids[:, col] == segment_ids[:, col - 1]
        position_ids[:, col] = np.where(same, position_ids[:, col - 1] + 1, 0)
    n_dropped = len(stream) - (n_rows * context + 1) if n_rows else len(stream)
    return Packed(inputs, targets, segment_ids.astype(np.int64), position_ids, int(n_dropped))


def document_mask(segment_ids: np.ndarray) -> np.ndarray:
    """Boolean (context, context) mask for one row: query i may attend to key j iff j <= i and both are in the same
    segment. ValueError when segment_ids is not 1-D."""
    seg = np.asarray(segment_ids)
    if seg.ndim != 1:
        raise ValueError("segment_ids must be 1-D (one row)")
    causal = np.tril(np.ones((seg.size, seg.size), dtype=bool))
    mask: np.ndarray = causal & (seg[:, None] == seg[None, :])
    return mask


# ------------------------------------------------------------------ sample order across ranks
def global_batch_indices(n_windows: int, global_batch: int, step: int, seed: int) -> np.ndarray:
    """Window indices of global batch `step`: steps_per_epoch = n_windows // global_batch (the remainder of every
    epoch is skipped), epoch = step // steps_per_epoch, perm = np.random.default_rng([seed, epoch]).permutation(n_windows),
    i = step % steps_per_epoch, return perm[i * global_batch : (i + 1) * global_batch]. Depends only on its arguments,
    so resuming at any step needs no saved state. ValueError when global_batch < 1, step < 0 or n_windows <
    global_batch."""
    _check_positive(global_batch=global_batch)
    if step < 0 or n_windows < global_batch:
        raise ValueError("need step >= 0 and n_windows >= global_batch")
    steps_per_epoch = n_windows // global_batch
    epoch, i = divmod(step, steps_per_epoch)
    perm = np.random.default_rng([seed, epoch]).permutation(n_windows)
    return perm[i * global_batch : (i + 1) * global_batch]


def rank_batch_indices(
    n_windows: int, global_batch: int, step: int, seed: int, rank: int, world_size: int
) -> np.ndarray:
    """global_batch_indices(...)[rank::world_size]: the ranks together see the global batch exactly once, whatever
    world_size is. ValueError when world_size < 1, rank outside [0, world_size) or global_batch % world_size != 0."""
    _check_positive(world_size=world_size)
    if not 0 <= rank < world_size or global_batch % world_size != 0:
        raise ValueError("need 0 <= rank < world_size and global_batch divisible by world_size")
    return global_batch_indices(n_windows, global_batch, step, seed)[rank::world_size]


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
