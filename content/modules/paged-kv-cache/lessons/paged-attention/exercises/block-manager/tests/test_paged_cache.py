import math

import numpy as np
import pytest
from paged_cache import (
    BlockCopy,
    BlockManager,
    OutOfBlocks,
    PartialAttention,
    apply_copies,
    attend_block,
    merge_partials,
    paged_attention,
    write_kv,
)

HEADS, HEAD_DIM = 2, 3
GARBAGE = 1e6  # what a slot without a token holds: finite, but it dominates any softmax that reads it


def snapshot(manager, sequences, num_blocks):
    """Everything a caller can see, to check that a refused call changed nothing."""

    def look(read, sequence):
        try:
            return read(sequence)
        except KeyError:
            return None

    known = [(look(manager.num_tokens, name), look(manager.block_table, name)) for name in sequences]
    return known, manager.num_free_blocks, [manager.ref_count(block) for block in range(num_blocks)]


def contiguous_attention(query, keys, values):
    """Reference: causal attention of the last positions, keys and values of shape (n, heads, head_dim)."""
    n, queries = len(keys), query.shape[1]
    scores = np.einsum("hqd,phd->hqp", query, keys) / math.sqrt(query.shape[-1])
    scores = np.where(np.tril(np.ones((queries, n), dtype=bool), k=n - queries), scores, -np.inf)
    scores = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.einsum("hqp,phd->hqd", weights, values)


def random_kv(rng, n):
    return rng.normal(size=(n, HEADS, HEAD_DIM)), rng.normal(size=(n, HEADS, HEAD_DIM))


def garbage_pool(num_blocks, block_size):
    return np.full((num_blocks, block_size, HEADS, HEAD_DIM), GARBAGE)


# ---------------------------------------------------------------- append and blocks_needed
@pytest.mark.parametrize(("tokens", "blocks"), [(0, 0), (1, 1), (4, 1), (5, 2), (8, 2), (9, 3)])
def test_a_new_sequence_takes_just_enough_blocks(tokens, blocks):
    manager = BlockManager(num_blocks=5, block_size=4)
    assert manager.blocks_needed("a", tokens) == blocks
    assert manager.append("a", tokens) == []
    assert (manager.num_tokens("a"), len(manager.block_table("a")), manager.num_free_blocks) == (
        tokens,
        blocks,
        5 - blocks,
    )


def test_append_fills_the_last_block_before_taking_another():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 3)
    first = manager.block_table("a")
    assert manager.blocks_needed("a", 1) == 0
    manager.append("a", 1)
    assert manager.block_table("a") == first
    assert manager.blocks_needed("a", 1) == 1
    manager.append("a", 1)
    assert manager.block_table("a")[:1] == first
    assert len(manager.block_table("a")) == 2


def test_two_sequences_never_get_the_same_block():
    manager = BlockManager(num_blocks=6, block_size=2)
    manager.append("a", 5)
    manager.append("b", 6)
    assert not set(manager.block_table("a")) & set(manager.block_table("b"))
    assert manager.num_free_blocks == 0


def test_a_pool_can_be_filled_to_the_last_block():
    manager = BlockManager(num_blocks=3, block_size=4)
    manager.append("a", 12)
    assert manager.num_free_blocks == 0


def test_append_that_does_not_fit_changes_nothing():
    manager = BlockManager(num_blocks=3, block_size=4)
    manager.append("a", 6)
    before = snapshot(manager, ["a", "b"], 3)
    with pytest.raises(OutOfBlocks):
        manager.append("a", 7)
    with pytest.raises(OutOfBlocks):
        manager.append("b", 5)
    assert snapshot(manager, ["a", "b"], 3) == before


def test_append_that_cannot_copy_the_shared_block_changes_nothing():
    manager = BlockManager(num_blocks=1, block_size=4)
    manager.append("a", 2)
    manager.fork("a", "b")
    before = snapshot(manager, ["a", "b"], 1)
    assert manager.blocks_needed("b", 1) == 1
    with pytest.raises(OutOfBlocks):
        manager.append("b", 1)
    assert snapshot(manager, ["a", "b"], 1) == before


def test_blocks_needed_changes_nothing():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 5)
    manager.fork("a", "b")
    before = snapshot(manager, ["a", "b", "new"], 4)
    manager.blocks_needed("a", 9)
    manager.blocks_needed("new", 9)
    assert snapshot(manager, ["a", "b", "new"], 4) == before


def test_negative_tokens_are_an_error():
    manager = BlockManager(num_blocks=4, block_size=4)
    with pytest.raises(ValueError):
        manager.blocks_needed("a", -1)
    with pytest.raises(ValueError):
        manager.append("a", -1)
    with pytest.raises(KeyError):
        manager.num_tokens("a")


# ---------------------------------------------------------------- fork and copy-on-write
def test_fork_shares_every_block_and_takes_none():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 6)
    manager.fork("a", "b")
    assert manager.block_table("b") == manager.block_table("a")
    assert manager.num_tokens("b") == 6
    assert manager.num_free_blocks == 2
    assert [manager.ref_count(block) for block in manager.block_table("a")] == [2, 2]


def test_writing_into_a_shared_partial_block_copies_only_that_block():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 6)
    manager.fork("a", "b")
    shared = manager.block_table("a")
    copies = manager.append("b", 1)
    table = manager.block_table("b")
    assert copies == [BlockCopy(source=shared[1], target=table[1])]
    assert table[0] == shared[0]
    assert table[1] != shared[1]
    assert manager.block_table("a") == shared
    assert [manager.ref_count(block) for block in (shared[0], shared[1], table[1])] == [2, 1, 1]


def test_the_last_owner_writes_in_place():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 6)
    manager.fork("a", "b")
    manager.append("b", 1)
    table = manager.block_table("a")
    assert manager.blocks_needed("a", 1) == 0
    assert manager.append("a", 1) == []
    assert manager.block_table("a") == table


def test_a_full_shared_block_is_never_copied():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 4)
    manager.fork("a", "b")
    assert manager.blocks_needed("b", 1) == 1
    assert manager.append("b", 1) == []
    assert manager.block_table("b")[0] == manager.block_table("a")[0]
    assert manager.ref_count(manager.block_table("a")[0]) == 2


def test_appending_no_tokens_copies_nothing():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 6)
    manager.fork("a", "b")
    assert manager.blocks_needed("b", 0) == 0
    assert manager.append("b", 0) == []
    assert manager.block_table("b") == manager.block_table("a")


def test_blocks_needed_counts_the_copy_and_the_growth():
    manager = BlockManager(num_blocks=8, block_size=4)
    manager.append("a", 6)
    manager.fork("a", "b")
    assert manager.blocks_needed("b", 2) == 1
    assert manager.blocks_needed("b", 3) == 2
    free = manager.num_free_blocks
    manager.append("b", 3)
    assert free - manager.num_free_blocks == 2


def test_eight_answers_share_the_prompt():
    manager = BlockManager(num_blocks=100, block_size=16)
    manager.append("0", 100)  # 7 blocks, the last one holds 4 tokens
    for answer in range(1, 8):
        manager.fork("0", str(answer))
    copies = [manager.append(str(answer), 28) for answer in range(8)]
    assert [len(copy) for copy in copies] == [1] * 7 + [0]
    assert 100 - manager.num_free_blocks == 6 + 8 * 2


def test_fork_errors():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 3)
    manager.append("b", 3)
    before = snapshot(manager, ["a", "b", "c"], 4)
    with pytest.raises(ValueError):
        manager.fork("a", "b")
    with pytest.raises(ValueError):
        manager.fork("a", "a")
    with pytest.raises(KeyError):
        manager.fork("missing", "c")
    assert snapshot(manager, ["a", "b", "c"], 4) == before


# ---------------------------------------------------------------- truncate and free
@pytest.mark.parametrize(("keep", "blocks"), [(10, 3), (9, 3), (8, 2), (5, 2), (4, 1), (1, 1), (0, 0)])
def test_truncate_gives_back_blocks_without_tokens(keep, blocks):
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 10)
    table = manager.block_table("a")
    manager.truncate("a", keep)
    assert manager.num_tokens("a") == keep
    assert manager.block_table("a") == table[:blocks]
    assert manager.num_free_blocks == 4 - blocks


def test_a_sequence_truncated_to_nothing_can_grow_again():
    manager = BlockManager(num_blocks=2, block_size=4)
    manager.append("a", 8)
    manager.truncate("a", 0)
    manager.append("a", 5)
    assert (manager.num_tokens("a"), len(manager.block_table("a"))) == (5, 2)


def test_truncate_keeps_blocks_another_sequence_uses():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 8)
    manager.fork("a", "b")
    manager.truncate("b", 4)
    assert manager.num_free_blocks == 2
    assert [manager.ref_count(block) for block in manager.block_table("a")] == [2, 1]


def test_truncating_into_a_shared_full_block_makes_the_next_append_copy_it():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 8)
    manager.fork("a", "b")
    manager.truncate("b", 6)
    source = manager.block_table("a")[1]
    copies = manager.append("b", 1)
    assert copies == [BlockCopy(source, manager.block_table("b")[1])]
    assert manager.block_table("a")[1] == source != manager.block_table("b")[1]


def test_truncate_errors_change_nothing():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 6)
    before = snapshot(manager, ["a"], 4)
    for tokens in (-1, 7):
        with pytest.raises(ValueError):
            manager.truncate("a", tokens)
    with pytest.raises(KeyError):
        manager.truncate("missing", 0)
    assert snapshot(manager, ["a"], 4) == before


def test_a_block_is_free_only_after_its_last_owner_leaves():
    manager = BlockManager(num_blocks=4, block_size=4)
    manager.append("a", 8)
    manager.fork("a", "b")
    manager.fork("b", "c")
    manager.free("a")
    manager.free("c")
    assert manager.num_free_blocks == 2
    manager.free("b")
    assert manager.num_free_blocks == 4


def test_a_freed_sequence_is_unknown_and_its_name_can_be_used_again():
    manager = BlockManager(num_blocks=2, block_size=4)
    manager.append("a", 8)
    manager.free("a")
    for call in (manager.free, manager.block_table, manager.num_tokens):
        with pytest.raises(KeyError):
            call("a")
    manager.append("a", 3)
    assert manager.num_tokens("a") == 3


@pytest.mark.parametrize("seed", range(5))
def test_no_block_is_lost_or_owned_twice_after_random_operations(seed):
    rng = np.random.default_rng(seed)
    num_blocks, block_size = 24, 4
    manager = BlockManager(num_blocks, block_size)
    lengths = {}
    for step in range(600):
        name = str(rng.choice(sorted(lengths))) if lengths else ""
        operation = rng.choice(["append", "append", "new", "fork", "truncate", "free"])
        if operation == "append" and name or operation == "new":
            name, tokens = (f"s{step}" if operation == "new" else name), int(rng.integers(0, 11))
            needed, free = manager.blocks_needed(name, tokens), manager.num_free_blocks
            if needed > free:
                with pytest.raises(OutOfBlocks):
                    manager.append(name, tokens)
            else:
                manager.append(name, tokens)
                lengths[name] = lengths.get(name, 0) + tokens
                assert free - manager.num_free_blocks == needed
        elif operation == "fork" and name:
            manager.fork(name, f"s{step}")
            lengths[f"s{step}"] = lengths[name]
        elif operation == "truncate" and name:
            lengths[name] = int(rng.integers(0, lengths[name] + 1))
            manager.truncate(name, lengths[name])
        elif operation == "free" and name:
            manager.free(name)
            del lengths[name]
        tables = [manager.block_table(sequence) for sequence in lengths]
        owners = [sum(block in table for table in tables) for block in range(num_blocks)]
        assert [manager.ref_count(block) for block in range(num_blocks)] == owners
        assert manager.num_free_blocks == owners.count(0)
        assert all(len(t) == math.ceil(n / block_size) for t, n in zip(tables, lengths.values(), strict=True))


# ---------------------------------------------------------------- write_kv
def test_write_kv_follows_the_block_table():
    pool = garbage_pool(4, 2)
    values = np.arange(3 * HEADS * HEAD_DIM, dtype=float).reshape(3, HEADS, HEAD_DIM)
    write_kv(pool, (3, 0, 2), 1, values)
    np.testing.assert_array_equal(pool[3, 1], values[0])
    np.testing.assert_array_equal(pool[0], values[1:])
    untouched = np.ones((4, 2), dtype=bool)
    untouched[[3, 0, 0], [1, 0, 1]] = False
    assert (pool[untouched] == GARBAGE).all()


@pytest.mark.parametrize("start", [-1, 3])
def test_write_kv_outside_the_table_writes_nothing(start):
    pool = garbage_pool(4, 2)
    with pytest.raises(ValueError):
        write_kv(pool, (3, 0), start, np.zeros((2, HEADS, HEAD_DIM)))
    assert (pool == GARBAGE).all()


# ---------------------------------------------------------------- partial attention
def test_attend_block_by_hand():
    query = np.array([[[2.0]]])  # one head, one query, head_dim 1: the score is 2 * key
    keys = np.array([[[math.log(2) / 2]], [[0.0]]])
    values = np.array([[[10.0]], [[4.0]]])
    part = attend_block(query, keys, values, np.array([[True, True]]))
    assert part.top[0, 0] == pytest.approx(math.log(2))
    assert part.weight[0, 0] == pytest.approx(1.5)
    assert part.value[0, 0, 0] == pytest.approx(12.0)


def test_attend_block_ignores_hidden_positions():
    rng = np.random.default_rng(0)
    query = rng.normal(size=(HEADS, 1, HEAD_DIM))
    keys, values = random_kv(rng, 4)
    hidden = attend_block(query, keys, values, np.array([[True, True, False, False]]))
    short = attend_block(query, keys[:2], values[:2], np.array([[True, True]]))
    np.testing.assert_allclose(hidden.top, short.top)
    np.testing.assert_allclose(hidden.weight, short.weight)
    np.testing.assert_allclose(hidden.value, short.value)


def test_a_query_that_sees_nothing_has_an_empty_part():
    rng = np.random.default_rng(0)
    keys, values = random_kv(rng, 3)
    part = attend_block(rng.normal(size=(HEADS, 1, HEAD_DIM)), keys, values, np.zeros((1, 3), dtype=bool))
    assert np.isneginf(part.top).all()
    assert (part.weight == 0).all()
    assert (part.value == 0).all()


def test_merging_an_empty_part_changes_nothing():
    rng = np.random.default_rng(1)
    keys, values = random_kv(rng, 3)
    query = rng.normal(size=(HEADS, 1, HEAD_DIM))
    part = attend_block(query, keys, values, np.ones((1, 3), dtype=bool))
    empty = attend_block(query, keys, values, np.zeros((1, 3), dtype=bool))
    for merged in (merge_partials(part, empty), merge_partials(empty, part)):
        np.testing.assert_allclose(merged.top, part.top)
        np.testing.assert_allclose(merged.weight, part.weight)
        np.testing.assert_allclose(merged.value, part.value)
    both = merge_partials(empty, empty)
    assert np.isneginf(both.top).all()
    assert (both.weight == 0).all()
    assert (both.value == 0).all()


def test_empty_parts_cause_no_warning():
    query, block = np.ones((HEADS, 1, HEAD_DIM)), np.ones((3, HEADS, HEAD_DIM))
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        empty = attend_block(query, block, block, np.zeros((1, 3), dtype=bool))
        merged = merge_partials(empty, empty)
    assert not np.isnan(merged.value).any()


def test_merged_parts_equal_the_part_over_all_positions():
    rng = np.random.default_rng(2)
    query = 4 * rng.normal(size=(HEADS, 2, HEAD_DIM))
    keys, values = random_kv(rng, 9)
    whole = attend_block(query, keys, values, np.ones((2, 9), dtype=bool))
    parts = [
        attend_block(query, keys[i : i + 3], values[i : i + 3], np.ones((2, 3), dtype=bool)) for i in range(0, 9, 3)
    ]
    for merged in (
        merge_partials(merge_partials(parts[0], parts[1]), parts[2]),
        merge_partials(parts[2], merge_partials(parts[1], parts[0])),
    ):
        np.testing.assert_allclose(merged.top, whole.top)
        np.testing.assert_allclose(merged.weight, whole.weight)
        np.testing.assert_allclose(merged.value, whole.value)


def test_merge_returns_new_arrays():
    ones = PartialAttention(np.zeros((1, 1)), np.ones((1, 1)), np.ones((1, 1, 1)))
    twos = PartialAttention(np.ones((1, 1)), np.full((1, 1), 2.0), np.ones((1, 1, 1)))
    merge_partials(ones, twos)
    assert (ones.top, ones.weight, ones.value) == (0, 1, 1)
    assert (twos.top, twos.weight, twos.value) == (1, 2, 1)


# ---------------------------------------------------------------- paged attention
@pytest.mark.parametrize("block_size", [1, 3, 4, 16])
@pytest.mark.parametrize(("num_tokens", "queries"), [(1, 1), (4, 1), (9, 1), (9, 5), (9, 9), (12, 7)])
def test_paged_attention_equals_contiguous_attention(block_size, num_tokens, queries):
    rng = np.random.default_rng(num_tokens * 100 + queries)
    keys, values = random_kv(rng, num_tokens)
    table = rng.permutation(20)[: math.ceil(num_tokens / block_size)].tolist()
    key_pool, value_pool = garbage_pool(20, block_size), garbage_pool(20, block_size)
    write_kv(key_pool, table, 0, keys)
    write_kv(value_pool, table, 0, values)
    query = rng.normal(size=(HEADS, queries, HEAD_DIM))
    output = paged_attention(query, key_pool, value_pool, table, num_tokens)
    np.testing.assert_allclose(output, contiguous_attention(query, keys, values), rtol=0, atol=1e-12)


def test_blocks_past_the_last_token_are_ignored():
    rng = np.random.default_rng(3)
    keys, values = random_kv(rng, 4)
    key_pool, value_pool = garbage_pool(4, 4), garbage_pool(4, 4)
    write_kv(key_pool, (1,), 0, keys)
    write_kv(value_pool, (1,), 0, values)
    query = rng.normal(size=(HEADS, 1, HEAD_DIM))
    output = paged_attention(query, key_pool, value_pool, (1, 2, 3), 4)
    np.testing.assert_allclose(output, contiguous_attention(query, keys, values), rtol=0, atol=1e-12)


def test_scores_in_the_thousands_do_not_overflow():
    rng = np.random.default_rng(4)
    keys, values = random_kv(rng, 8)
    key_pool, value_pool = garbage_pool(2, 4), garbage_pool(2, 4)
    write_kv(key_pool, (1, 0), 0, keys)
    write_kv(value_pool, (1, 0), 0, values)
    query = 3000 * rng.normal(size=(HEADS, 2, HEAD_DIM))
    output = paged_attention(query, key_pool, value_pool, (1, 0), 8)
    np.testing.assert_allclose(output, contiguous_attention(query, keys, values), rtol=0, atol=1e-9)


def test_paged_attention_does_not_change_its_inputs():
    rng = np.random.default_rng(5)
    query, pool = rng.normal(size=(HEADS, 2, HEAD_DIM)), rng.normal(size=(3, 4, HEADS, HEAD_DIM))
    before = query.copy(), pool.copy()
    paged_attention(query, pool, pool, [2, 0], 7)
    np.testing.assert_array_equal(query, before[0])
    np.testing.assert_array_equal(pool, before[1])


@pytest.mark.parametrize(("queries", "num_tokens"), [(0, 4), (3, 2), (1, 9), (1, 0)])
def test_paged_attention_rejects_impossible_lengths(queries, num_tokens):
    pool = np.zeros((3, 4, HEADS, HEAD_DIM))
    with pytest.raises(ValueError):
        paged_attention(np.zeros((HEADS, queries, HEAD_DIM)), pool, pool, (0, 1), num_tokens)


# ---------------------------------------------------------------- manager and arrays together
def test_forked_answers_never_see_each_other():
    """Three answers grow from one prompt, one token at a time; each must read exactly its own tokens."""
    rng = np.random.default_rng(6)
    manager = BlockManager(num_blocks=12, block_size=4)
    key_pool, value_pool = garbage_pool(12, 4), garbage_pool(12, 4)
    prompt = random_kv(rng, 6)
    manager.append("a", 6)
    write_kv(key_pool, manager.block_table("a"), 0, prompt[0])
    write_kv(value_pool, manager.block_table("a"), 0, prompt[1])
    manager.fork("a", "b")
    manager.fork("a", "c")
    own = {name: prompt for name in "abc"}
    for step in range(12):
        name = "cab"[step % 3]
        copies = manager.append(name, 1)
        new = random_kv(rng, 1)
        for pool, values in zip((key_pool, value_pool), new, strict=True):
            apply_copies(pool, copies)
            write_kv(pool, manager.block_table(name), manager.num_tokens(name) - 1, values)
        own[name] = tuple(np.concatenate(pair) for pair in zip(own[name], new, strict=True))
        for reader, (keys, values) in own.items():
            query = rng.normal(size=(HEADS, 1, HEAD_DIM))
            table = manager.block_table(reader)
            output = paged_attention(query, key_pool, value_pool, table, manager.num_tokens(reader))
            np.testing.assert_allclose(output, contiguous_attention(query, keys, values), rtol=0, atol=1e-12)
