import hashlib
from itertools import combinations

import numpy as np
import pytest
from dedup import (
    PRIME,
    DedupResult,
    Packed,
    cluster_labels,
    deduplicate,
    document_mask,
    estimate_jaccard,
    global_batch_indices,
    jaccard,
    lsh_candidates,
    make_hash_params,
    minhash_signature,
    normalize_words,
    pack_documents,
    rank_batch_indices,
    stable_hash64,
    word_shingles,
)

TEXT = (
    "Pre-training data is filtered, deduplicated and packed. Near duplicates waste compute and make the model "
    "memorise; exact hashing misses them, MinHash finds them in linear time."
)


def ref_hash(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def ref_signature(shingles, a, b):
    xs = [ref_hash(s) % PRIME for s in shingles]
    return [min((int(ai) * x + int(bi)) % PRIME for x in xs) for ai, bi in zip(a, b)]


def mutate_words(text, n_changes, seed):
    words = text.split()
    rng = np.random.default_rng(seed)
    for i in rng.choice(len(words), size=n_changes, replace=False):
        words[i] = f"zz{seed}x{i}"
    return " ".join(words)


# ------------------------------------------------------------------ shingles
def test_normalize_words_lowercases_and_splits_on_non_alphanumerics():
    assert normalize_words("Tiền-huấn luyện, (BF16)!  x_y") == ["tiền", "huấn", "luyện", "bf16", "x", "y"]


def test_normalize_words_applies_nfc():
    decomposed = "Cafe\u0301 ca\u0300"
    assert normalize_words(decomposed) == ["café", "cà"]


def test_word_shingles_exact():
    assert word_shingles("A b, c d", 2) == {"a b", "b c", "c d"}
    assert word_shingles("one two three", 3) == {"one two three"}


def test_short_and_empty_texts():
    assert word_shingles("only two", 5) == {"only two"}
    assert word_shingles(" ... ", 3) == set()
    with pytest.raises(ValueError):
        word_shingles("x", 0)


def test_jaccard_values():
    assert jaccard({"a", "b", "c"}, {"b", "c", "d"}) == 0.5
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"a"}, set()) == 0.0


# ------------------------------------------------------------------ hashing and MinHash
def test_stable_hash_matches_blake2b():
    for s in ("", "tiền huấn luyện", "abc"):
        assert stable_hash64(s) == ref_hash(s)


def test_hash_params_procedure():
    a, b = make_hash_params(7, 3)
    rng = np.random.default_rng(3)
    np.testing.assert_array_equal(a, rng.integers(1, PRIME, size=7))
    np.testing.assert_array_equal(b, rng.integers(0, PRIME, size=7))
    assert a.dtype == np.uint64 and b.dtype == np.uint64
    with pytest.raises(ValueError):
        make_hash_params(0, 0)


def test_signature_matches_python_integers():
    a, b = make_hash_params(32, 11)
    shingles = word_shingles(TEXT, 3)
    sig = minhash_signature(shingles, a, b)
    assert sig.dtype == np.uint64 and sig.shape == (32,)
    assert sig.tolist() == ref_signature(shingles, a, b)


def test_signature_errors():
    a, b = make_hash_params(4, 0)
    with pytest.raises(ValueError):
        minhash_signature(set(), a, b)
    with pytest.raises(ValueError):
        minhash_signature({"x"}, a, b[:3])


def test_signature_depends_only_on_the_set():
    a, b = make_hash_params(16, 1)
    s = word_shingles(TEXT, 2)
    np.testing.assert_array_equal(minhash_signature(s, a, b), minhash_signature(set(sorted(s) + sorted(s)), a, b))


def test_estimate_is_unbiased_for_jaccard():
    s1 = word_shingles(TEXT, 2)
    s2 = word_shingles(mutate_words(TEXT, 4, 1), 2)
    j = jaccard(s1, s2)
    a, b = make_hash_params(4000, 5)
    est = estimate_jaccard(minhash_signature(s1, a, b), minhash_signature(s2, a, b))
    assert abs(est - j) < 4 * np.sqrt(j * (1 - j) / 4000)
    with pytest.raises(ValueError):
        estimate_jaccard(np.zeros(3), np.zeros(4))


# ------------------------------------------------------------------ LSH
def test_lsh_hand_example():
    sig = np.array([[1, 2, 3, 4], [1, 2, 9, 9], [7, 7, 3, 4], [5, 6, 7, 8]], dtype=np.uint64)
    assert lsh_candidates(sig, bands=2, rows=2) == [(0, 1), (0, 2)]
    assert lsh_candidates(sig, bands=1, rows=4) == []
    assert lsh_candidates(sig, bands=4, rows=1) == [(0, 1), (0, 2)]


def test_lsh_bands_are_separate_tables():
    sig = np.array([[1, 1, 2, 2], [2, 2, 1, 1]], dtype=np.uint64)
    assert lsh_candidates(sig, bands=2, rows=2) == []


def test_lsh_matches_brute_force():
    rng = np.random.default_rng(0)
    sig = rng.integers(0, 3, size=(30, 12)).astype(np.uint64)
    for bands, rows in ((3, 4), (4, 3), (6, 2)):
        expected = [
            (i, j)
            for i, j in combinations(range(30), 2)
            if any(
                np.array_equal(sig[i, t * rows : (t + 1) * rows], sig[j, t * rows : (t + 1) * rows])
                for t in range(bands)
            )
        ]
        assert lsh_candidates(sig, bands, rows) == expected


def test_lsh_shape_errors():
    with pytest.raises(ValueError):
        lsh_candidates(np.zeros((3, 10), dtype=np.uint64), bands=3, rows=3)
    with pytest.raises(ValueError):
        lsh_candidates(np.zeros(9, dtype=np.uint64), bands=3, rows=3)


def test_lsh_candidate_rate_follows_s_curve():
    # pairs whose signatures agree independently with probability s at each position
    rng = np.random.default_rng(1)
    bands, rows, s, n_pairs = 10, 4, 0.7, 3000
    base = rng.integers(0, 1 << 30, size=(n_pairs, bands * rows))
    other = np.where(rng.random(base.shape) < s, base, base + 1)
    hits = sum(
        bool(lsh_candidates(np.stack([base[p], other[p]]).astype(np.uint64), bands, rows)) for p in range(n_pairs)
    )
    expected = 1 - (1 - s**rows) ** bands
    assert abs(hits / n_pairs - expected) < 4 * np.sqrt(expected * (1 - expected) / n_pairs)


# ------------------------------------------------------------------ clusters and the pipeline
def test_cluster_labels_chain_and_smallest_index():
    assert cluster_labels(6, [(4, 2), (2, 5), (1, 3)]) == [0, 1, 2, 1, 2, 2]
    assert cluster_labels(3, []) == [0, 1, 2]
    assert cluster_labels(0, []) == []
    with pytest.raises(ValueError):
        cluster_labels(3, [(0, 3)])


def test_cluster_labels_match_bfs():
    rng = np.random.default_rng(4)
    n = 40
    pairs = [tuple(sorted(map(int, rng.choice(n, 2, replace=False)))) for _ in range(30)]
    adj = {i: set() for i in range(n)}
    for i, j in pairs:
        adj[i].add(j)
        adj[j].add(i)
    expected = [-1] * n
    for start in range(n):
        if expected[start] >= 0:
            continue
        stack, seen = [start], {start}
        while stack:
            for nxt in adj[stack.pop()] - seen:
                seen.add(nxt)
                stack.append(nxt)
        for v in seen:
            expected[v] = min(seen)
    assert cluster_labels(n, pairs) == expected


def corpus():
    base = [
        TEXT,
        (
            "Tokenizers turn bytes into ids; shards store the ids as uint16 or uint32 and a memmap reads windows from them "
            "without loading the whole file into memory at once."
        ),
        (
            "A training run budgets compute as six times parameters times tokens, then converts that into GPU hours "
            "through the peak throughput of the accelerator and the measured utilisation."
        ),
        (
            "Scaling laws fit the final loss of many small runs and predict how large a model should be for a given "
            "compute budget, with intervals that widen as the extrapolation grows."
        ),
    ]
    return [base[0], base[1], mutate_words(base[0], 1, 7), base[2], base[1], base[3], mutate_words(base[2], 1, 8)]


def test_deduplicate_keeps_first_of_each_cluster():
    docs = corpus()
    result = deduplicate(docs, n=3, bands=20, rows=4, threshold=0.7, seed=0)
    assert isinstance(result, DedupResult)
    assert result.labels == [0, 1, 0, 3, 1, 5, 3]
    assert result.keep == [0, 1, 3, 5]
    assert result.verified == [(0, 2), (1, 4), (3, 6)]


def test_deduplicate_matches_brute_force_on_mutated_corpus():
    base = corpus()[:2] + corpus()[3:4] + corpus()[5:6]
    docs, rng = [], np.random.default_rng(2)
    for _ in range(24):
        src = base[int(rng.integers(len(base)))]
        docs.append(mutate_words(src, int(rng.integers(0, 2)), int(rng.integers(1000))))
    sets = [word_shingles(d, 3) for d in docs]
    truth = [(i, j) for i, j in combinations(range(len(docs)), 2) if jaccard(sets[i], sets[j]) >= 0.8]
    result = deduplicate(docs, n=3, bands=32, rows=4, threshold=0.8, seed=1)
    assert result.verified == truth
    assert result.labels == cluster_labels(len(docs), truth)


def test_verification_drops_false_candidates():
    docs = corpus()
    loose = deduplicate(docs, n=3, bands=128, rows=1, threshold=0.99, seed=0)
    assert loose.n_candidates > len(loose.verified)
    sets = [word_shingles(d, 3) for d in docs]
    assert all(jaccard(sets[i], sets[j]) >= 0.99 for i, j in loose.verified)
    assert loose.verified == [(1, 4)]


def test_deduplicate_is_deterministic_and_does_not_mutate():
    docs = corpus()
    copy = list(docs)
    first = deduplicate(docs, n=3, bands=10, rows=5, threshold=0.6, seed=3)
    assert docs == copy
    assert deduplicate(docs, n=3, bands=10, rows=5, threshold=0.6, seed=3) == first


def test_deduplicate_errors():
    with pytest.raises(ValueError):
        deduplicate([TEXT, "  ;; "], n=3, bands=2, rows=2, threshold=0.5, seed=0)
    with pytest.raises(ValueError):
        deduplicate([TEXT], n=3, bands=2, rows=2, threshold=1.5, seed=0)
    assert deduplicate([], n=3, bands=2, rows=2, threshold=0.5, seed=0).keep == []


# ------------------------------------------------------------------ packing
def test_pack_hand_example():
    packed = pack_documents([[1, 2, 3], [4, 5], [6, 7, 8, 9]], eos_id=0, context=4)
    assert isinstance(packed, Packed)
    np.testing.assert_array_equal(packed.inputs, [[1, 2, 3, 0], [4, 5, 0, 6]])
    np.testing.assert_array_equal(packed.targets, [[2, 3, 0, 4], [5, 0, 6, 7]])
    np.testing.assert_array_equal(packed.segment_ids, [[0, 0, 0, 0], [0, 0, 0, 1]])
    np.testing.assert_array_equal(packed.position_ids, [[0, 1, 2, 3], [0, 1, 2, 0]])
    assert packed.n_dropped == 3
    assert packed.inputs.dtype == np.int64


def test_pack_matches_reference_stream():
    rng = np.random.default_rng(5)
    docs = [list(rng.integers(1, 50, size=int(rng.integers(1, 9)))) for _ in range(20)]
    context = 6
    stream = [t for d in docs for t in [*d, 0]]
    packed = pack_documents(docs, eos_id=0, context=context)
    rows = (len(stream) - 1) // context
    for r in range(rows):
        window = stream[r * context : r * context + context + 1]
        np.testing.assert_array_equal(packed.inputs[r], window[:-1])
        np.testing.assert_array_equal(packed.targets[r], window[1:])
        seg = pos = 0
        for c, tok in enumerate(window[:-1]):
            assert packed.segment_ids[r, c] == seg and packed.position_ids[r, c] == pos
            seg, pos = (seg + 1, 0) if tok == 0 else (seg, pos + 1)
    assert packed.n_dropped == len(stream) - rows * context - 1
    # every stream token after the first is a target exactly once, up to the dropped tail
    assert packed.targets.size == len(stream) - 1 - packed.n_dropped


def test_pack_too_short_and_errors():
    packed = pack_documents([[1, 2]], eos_id=0, context=8)
    assert packed.inputs.shape == (0, 8) and packed.n_dropped == 3
    with pytest.raises(ValueError):
        pack_documents([[1, 2], []], eos_id=0, context=4)
    with pytest.raises(ValueError):
        pack_documents([[1, 0, 2]], eos_id=0, context=4)
    with pytest.raises(ValueError):
        pack_documents([[1, 2]], eos_id=0, context=0)


def test_pack_does_not_mutate():
    docs = [[3, 4, 5], [6]]
    pack_documents(docs, eos_id=0, context=2)
    assert docs == [[3, 4, 5], [6]]


def test_document_mask():
    mask = document_mask(np.array([0, 0, 1, 1, 1, 2]))
    expected = np.zeros((6, 6), dtype=bool)
    for i in range(6):
        for j in range(i + 1):
            expected[i, j] = [0, 0, 1, 1, 1, 2][i] == [0, 0, 1, 1, 1, 2][j]
    np.testing.assert_array_equal(mask, expected)
    assert mask.dtype == bool
    with pytest.raises(ValueError):
        document_mask(np.zeros((2, 3), dtype=np.int64))


def test_mask_from_packed_rows_blocks_previous_documents():
    packed = pack_documents([[1, 2, 3], [4, 5], [6, 7, 8, 9]], eos_id=0, context=4)
    mask = document_mask(packed.segment_ids[1])
    assert mask[3, 3] and not mask[3, :3].any()  # token 6 starts a new document
    assert mask[2, :3].all()


# ------------------------------------------------------------------ sample order
def test_global_batch_procedure():
    perm0 = np.random.default_rng([9, 0]).permutation(10)
    perm1 = np.random.default_rng([9, 1]).permutation(10)
    np.testing.assert_array_equal(global_batch_indices(10, 4, 0, 9), perm0[:4])
    np.testing.assert_array_equal(global_batch_indices(10, 4, 1, 9), perm0[4:8])
    np.testing.assert_array_equal(global_batch_indices(10, 4, 2, 9), perm1[:4])
    np.testing.assert_array_equal(global_batch_indices(10, 4, 5, 9), np.random.default_rng([9, 2]).permutation(10)[4:8])


def test_global_batches_cover_an_epoch_without_repeats():
    seen = np.concatenate([global_batch_indices(103, 10, s, 0) for s in range(10)])
    assert len(set(seen.tolist())) == 100
    nxt = np.concatenate([global_batch_indices(103, 10, s, 0) for s in range(10, 20)])
    assert not np.array_equal(seen, nxt)


def test_resume_needs_only_the_step():
    full = [global_batch_indices(50, 8, s, 1) for s in range(12)]
    resumed = [global_batch_indices(50, 8, s, 1) for s in range(7, 12)]
    for a, b in zip(full[7:], resumed):
        np.testing.assert_array_equal(a, b)


def test_ranks_partition_the_global_batch_for_any_world_size():
    for world in (1, 2, 4, 8):
        parts = [rank_batch_indices(64, 16, 3, 2, r, world) for r in range(world)]
        merged = np.concatenate(parts)
        assert sorted(merged.tolist()) == sorted(global_batch_indices(64, 16, 3, 2).tolist())
        batch = global_batch_indices(64, 16, 3, 2)
        for r, part in enumerate(parts):
            np.testing.assert_array_equal(part, batch[r::world])


def test_sampling_errors():
    with pytest.raises(ValueError):
        global_batch_indices(5, 8, 0, 0)
    with pytest.raises(ValueError):
        global_batch_indices(10, 2, -1, 0)
    with pytest.raises(ValueError):
        rank_batch_indices(10, 4, 0, 0, 2, 3)
    with pytest.raises(ValueError):
        rank_batch_indices(10, 4, 0, 0, 2, 2)


def test_normalisation_makes_case_and_punctuation_variants_identical():
    variant = TEXT.upper().replace(",", " ;").replace(".", "!!")
    assert word_shingles(variant, 4) == word_shingles(TEXT, 4)
    assert deduplicate([TEXT, variant], n=4, bands=8, rows=4, threshold=1.0, seed=0).keep == [0]


def test_deduplicate_candidate_count_matches_reference_signatures():
    docs = corpus()
    a, b = make_hash_params(6 * 3, 4)
    sig = np.array([ref_signature(word_shingles(d, 2), a, b) for d in docs], dtype=np.uint64)
    result = deduplicate(docs, n=2, bands=6, rows=3, threshold=0.5, seed=4)
    assert result.n_candidates == len(lsh_candidates(sig, 6, 3))


def test_signature_values_are_below_prime_and_vary_across_hashes():
    a, b = make_hash_params(64, 2)
    sig = minhash_signature(word_shingles(TEXT, 3), a, b)
    assert (sig < PRIME).all()
    assert len(set(sig.tolist())) > 60


def test_candidates_depend_on_the_seed():
    docs, counts = corpus(), []
    for seed in range(8):
        a, b = make_hash_params(2 * 4, seed)
        sig = np.array([ref_signature(word_shingles(d, 3), a, b) for d in docs], dtype=np.uint64)
        counts.append(deduplicate(docs, n=3, bands=2, rows=4, threshold=0.5, seed=seed).n_candidates)
        assert counts[-1] == len(lsh_candidates(sig, 2, 4))
    assert len(set(counts)) > 1  # so an ignored seed cannot pass


def test_pack_no_documents():
    packed = pack_documents([], eos_id=0, context=4)
    assert packed.inputs.shape == packed.targets.shape == (0, 4)
    assert packed.n_dropped == 0


def test_pack_exact_fit_and_dtypes():
    packed = pack_documents([[1, 2], [3]], eos_id=0, context=2)  # stream of 5 = 2 * 2 + 1 tokens
    assert packed.inputs.shape == (2, 2) and packed.n_dropped == 0
    for arr in (packed.inputs, packed.targets, packed.segment_ids, packed.position_ids):
        assert arr.dtype == np.int64


def test_inputs_are_not_mutated():
    sig = np.array([[3, 1], [2, 1], [3, 0]], dtype=np.uint64)
    pairs = [(1, 2), (0, 1)]
    seg = np.array([0, 0, 1])
    a, b = make_hash_params(4, 0)
    before = sig.copy(), list(pairs), seg.copy(), a.copy(), b.copy()
    lsh_candidates(sig, 2, 1)
    cluster_labels(3, pairs)
    document_mask(seg)
    minhash_signature({"x", "y"}, a, b)
    assert pairs == before[1]
    for now, old in ((sig, before[0]), (seg, before[2]), (a, before[3]), (b, before[4])):
        np.testing.assert_array_equal(now, old)


def test_index_shape_and_range_errors():
    with pytest.raises(ValueError):
        cluster_labels(3, [(-1, 0)])
    with pytest.raises(ValueError):
        estimate_jaccard(np.zeros(1), np.zeros(4))  # broadcasts silently without the check
    with pytest.raises(ValueError):
        deduplicate([TEXT], n=3, bands=2, rows=2, threshold=-0.1, seed=0)
    with pytest.raises(ValueError):
        global_batch_indices(10, 0, 0, 0)
    with pytest.raises(ValueError):
        rank_batch_indices(10, 4, 0, 0, -1, 2)


def test_normalisation_is_nfc_and_lower():
    assert normalize_words("x² Straße") == ["x²", "straße"]
