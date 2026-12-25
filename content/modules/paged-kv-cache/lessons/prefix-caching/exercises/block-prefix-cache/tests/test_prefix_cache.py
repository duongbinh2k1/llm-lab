import hashlib
import json
import math

import numpy as np
import pytest
from prefix_cache import Admission, PrefixCache, block_hashes, namespace_root

ROOT, OTHER_ROOT = bytes(32), bytes([1]) * 32


def tokens_from(start, count):
    return list(range(start, start + count))


def run(cache, name, tokens, root=ROOT):
    """A request that enters, computes its whole prompt and leaves."""
    admission = cache.admit(name, tokens, root)
    assert admission is not None
    cache.commit(name, len(tokens))
    cache.free(name)
    return admission


# ---------------------------------------------------------------- hashes
def test_namespace_root_follows_the_stated_recipe():
    expected = hashlib.sha256(json.dumps(["m", "lora-1", "tổ chức"]).encode()).digest()
    assert namespace_root("m", "lora-1", "tổ chức") == expected


def test_namespace_fields_cannot_be_confused():
    roots = {
        namespace_root(*fields)
        for fields in [("a", "b", ""), ("ab", "", ""), ("a", "", "b"), ("", "a", "b"), ("", "", "ab")]
    }
    assert len(roots) == 5


def test_block_hashes_follow_the_stated_recipe():
    first = hashlib.sha256(ROOT + b"\x01\x00\x00\x00\x00\x01\x00\x00").digest()
    second = hashlib.sha256(first + b"\x02\x00\x00\x00\xff\xff\xff\xff").digest()
    assert block_hashes([1, 256, 2, 2**32 - 1], 2, ROOT) == [first, second]


@pytest.mark.parametrize(("count", "full"), [(0, 0), (3, 0), (4, 1), (7, 1), (8, 2)])
def test_only_full_blocks_have_a_hash(count, full):
    assert len(block_hashes(tokens_from(0, count), 4, ROOT)) == full


def test_a_hash_names_the_whole_prefix():
    same_block = [5, 6, 7, 8]
    after_a = block_hashes([1, 1, 1, 1, *same_block], 4, ROOT)
    after_b = block_hashes([2, 1, 1, 1, *same_block], 4, ROOT)
    assert after_a[1] != after_b[1]
    assert block_hashes(same_block, 4, ROOT) != block_hashes(same_block, 4, OTHER_ROOT)


def test_hashes_of_a_prefix_are_a_prefix_of_the_hashes():
    tokens = tokens_from(0, 40)
    assert block_hashes(tokens[:21], 4, ROOT) == block_hashes(tokens, 4, ROOT)[:5]


@pytest.mark.parametrize("token", [-1, 2**32])
def test_a_token_that_does_not_fit_is_an_error(token):
    with pytest.raises(ValueError):
        block_hashes([0, token], 2, ROOT)


def test_block_size_zero_is_an_error():
    with pytest.raises(ValueError):
        block_hashes([0, 1], 0, ROOT)


# ---------------------------------------------------------------- hits
@pytest.mark.parametrize(("length", "cached"), [(1, 0), (4, 0), (5, 4), (8, 4), (9, 8), (12, 8), (13, 12), (20, 12)])
def test_a_hit_is_whole_blocks_and_leaves_a_token_to_compute(length, cached):
    cache = PrefixCache(num_blocks=20, block_size=4)
    run(cache, "a", tokens_from(0, 12))
    assert cache.cached_prefix(tokens_from(0, length), ROOT) == cached
    admission = cache.admit("b", tokens_from(0, length), ROOT)
    assert admission == Admission(cached, cache.block_table("b"))
    assert len(admission.block_table) == math.ceil(length / 4)


def test_the_first_different_token_ends_the_hit():
    cache = PrefixCache(num_blocks=20, block_size=4)
    run(cache, "a", tokens_from(0, 16))
    changed = tokens_from(0, 16)
    changed[5] = 999
    assert cache.cached_prefix([*changed, 1], ROOT) == 4
    changed[0] = 999
    assert cache.cached_prefix([*changed, 1], ROOT) == 0


def test_another_namespace_never_hits():
    cache = PrefixCache(num_blocks=20, block_size=4)
    run(cache, "a", tokens_from(0, 16))
    assert cache.cached_prefix(tokens_from(0, 16), OTHER_ROOT) == 0
    assert run(cache, "b", tokens_from(0, 16), OTHER_ROOT).cached_tokens == 0
    assert cache.cached_prefix(tokens_from(0, 16), ROOT) == 12


def test_the_prefix_of_nothing_is_nothing():
    assert PrefixCache(num_blocks=2, block_size=4).cached_prefix([], ROOT) == 0


def test_running_requests_share_the_blocks_of_a_hit():
    cache = PrefixCache(num_blocks=8, block_size=4)
    cache.admit("a", tokens_from(0, 10), ROOT)
    cache.commit("a", 10)
    cache.admit("b", tokens_from(0, 10), ROOT)
    assert cache.block_table("b")[:2] == cache.block_table("a")[:2]
    assert cache.block_table("b")[2] != cache.block_table("a")[2]
    assert cache.num_free_blocks == 8 - 4


def test_looking_changes_nothing():
    """The prefix of request a is the oldest. Looking it up must not save it from eviction."""
    cache = PrefixCache(num_blocks=4, block_size=4)
    run(cache, "a", tokens_from(0, 8))
    run(cache, "b", tokens_from(100, 8))
    assert cache.cached_prefix([*tokens_from(0, 8), 1], ROOT) == 8
    assert cache.num_free_blocks == 4
    cache.admit("c", tokens_from(200, 8), ROOT)
    assert cache.cached_prefix([*tokens_from(0, 8), 1], ROOT) == 0
    assert cache.cached_prefix([*tokens_from(100, 8), 1], ROOT) == 8


# ---------------------------------------------------------------- commit
def test_blocks_are_shared_only_after_they_are_computed():
    cache = PrefixCache(num_blocks=20, block_size=4)
    prompt = tokens_from(0, 13)
    cache.admit("a", prompt, ROOT)
    assert cache.cached_prefix(prompt, ROOT) == 0
    for computed, cached in [(3, 0), (4, 4), (7, 4), (12, 12), (12, 12), (13, 12)]:
        cache.commit("a", computed)
        assert cache.cached_prefix(prompt, ROOT) == cached


def test_a_request_that_stops_early_leaves_only_what_it_computed():
    cache = PrefixCache(num_blocks=20, block_size=4)
    cache.admit("a", tokens_from(0, 13), ROOT)
    cache.commit("a", 6)
    cache.free("a")
    assert cache.cached_prefix(tokens_from(0, 13), ROOT) == 4


def test_generated_tokens_can_be_reused_by_the_next_turn():
    cache = PrefixCache(num_blocks=20, block_size=4)
    first = tokens_from(0, 6)
    cache.admit("turn 1", first, ROOT)
    cache.commit("turn 1", 6)
    answer = tokens_from(50, 7)
    for token in answer:
        assert cache.append("turn 1", [token])
        cache.commit("turn 1", len(first) + 1 + answer.index(token))
    cache.free("turn 1")
    assert cache.cached_prefix([*first, *answer, 1, 2, 3], ROOT) == 12


@pytest.mark.parametrize("computed", [3, 9])
def test_commit_neither_goes_back_nor_past_the_tokens(computed):
    cache = PrefixCache(num_blocks=20, block_size=4)
    cache.admit("a", tokens_from(0, 8), ROOT)
    cache.commit("a", 4)
    with pytest.raises(ValueError):
        cache.commit("a", computed)
    assert cache.cached_prefix(tokens_from(0, 9), ROOT) == 4


def test_the_tokens_of_a_hit_already_count_as_computed():
    cache = PrefixCache(num_blocks=20, block_size=4)
    run(cache, "a", tokens_from(0, 8))
    cache.admit("b", tokens_from(0, 9), ROOT)
    with pytest.raises(ValueError):
        cache.commit("b", 7)
    cache.commit("b", 8)


def test_two_requests_that_computed_the_same_prefix_both_keep_valid_blocks():
    cache = PrefixCache(num_blocks=4, block_size=4)
    prompt = tokens_from(0, 8)
    cache.admit("a", prompt, ROOT)
    cache.admit("b", prompt, ROOT)
    first, second = cache.block_table("a"), cache.block_table("b")
    cache.commit("a", 8)
    cache.commit("b", 8)
    assert (cache.block_table("a"), cache.block_table("b")) == (first, second)
    cache.free("b")
    # b leaves two anonymous blocks: they are used first, and what a registered survives.
    cache.admit("c", tokens_from(100, 8), ROOT)
    assert set(cache.block_table("c")) == set(second)
    assert cache.cached_prefix([*prompt, 1], ROOT) == 8


def test_a_block_that_stayed_anonymous_is_not_registered_later():
    cache = PrefixCache(num_blocks=4, block_size=4)
    prompt = tokens_from(0, 6)
    cache.admit("a", prompt, ROOT)
    cache.admit("b", prompt, ROOT)
    cache.commit("a", 4)
    cache.commit("b", 4)
    cache.free("a")
    cache.admit("c", tokens_from(100, 8), ROOT)  # evicts the registered block of a
    cache.commit("b", 6)
    assert cache.cached_prefix(prompt, ROOT) == 0


# ---------------------------------------------------------------- room, refusal and eviction
def test_admission_needs_blocks_for_the_whole_prompt():
    cache = PrefixCache(num_blocks=3, block_size=4)
    assert cache.admit("long", tokens_from(0, 13), ROOT) is None
    assert cache.num_free_blocks == 3
    with pytest.raises(KeyError):
        cache.block_table("long")
    assert cache.admit("fits", tokens_from(0, 12), ROOT) is not None
    assert cache.num_free_blocks == 0


def test_the_free_blocks_of_its_own_hit_are_not_available_twice():
    """Four blocks, two hold the hit and are free; the prompt needs three more, but only two others exist."""
    cache = PrefixCache(num_blocks=4, block_size=4)
    run(cache, "a", tokens_from(0, 8))
    prompt = tokens_from(0, 20)
    assert cache.num_free_blocks == 4
    assert cache.admit("b", prompt, ROOT) is None
    assert cache.num_free_blocks == 4
    assert cache.cached_prefix(prompt, ROOT) == 8
    assert cache.admit("b", prompt[:16], ROOT) is not None


def test_a_hit_in_use_does_not_count_against_the_free_blocks():
    cache = PrefixCache(num_blocks=4, block_size=4)
    cache.admit("a", tokens_from(0, 8), ROOT)
    cache.commit("a", 8)
    assert cache.admit("b", tokens_from(0, 16), ROOT) is not None
    assert cache.num_free_blocks == 0


def test_a_refused_request_evicts_nothing():
    cache = PrefixCache(num_blocks=6, block_size=4)
    run(cache, "a", tokens_from(0, 8))
    cache.admit("b", tokens_from(100, 12), ROOT)
    assert cache.admit("c", tokens_from(200, 16), ROOT) is None
    assert cache.append("b", tokens_from(300, 16)) is False
    assert cache.cached_prefix(tokens_from(0, 9), ROOT) == 8
    assert (cache.num_free_blocks, len(cache.block_table("b"))) == (3, 3)
    cache.append("b", tokens_from(300, 12))
    assert len(cache.block_table("b")) == 6


def test_a_request_never_evicts_its_own_hit():
    """The hit is the oldest free prefix, so taking new blocks first would destroy it."""
    cache = PrefixCache(num_blocks=4, block_size=4)
    run(cache, "a", tokens_from(0, 8))
    run(cache, "b", tokens_from(100, 8))
    hit = cache.cached_prefix(tokens_from(0, 16), ROOT)
    admission = cache.admit("c", tokens_from(0, 16), ROOT)
    assert hit == admission.cached_tokens == 8
    assert len(set(admission.block_table)) == 4


def test_empty_blocks_are_used_before_registered_ones():
    cache = PrefixCache(num_blocks=4, block_size=4)
    run(cache, "a", tokens_from(0, 8))
    cache.admit("b", tokens_from(100, 7), ROOT)
    assert cache.cached_prefix(tokens_from(0, 9), ROOT) == 8
    cache.free("b")  # never computed: its blocks are empty again and must go first
    cache.admit("c", tokens_from(200, 7), ROOT)
    assert cache.cached_prefix(tokens_from(0, 9), ROOT) == 8


def test_the_tail_of_a_prefix_is_evicted_before_its_head():
    cache = PrefixCache(num_blocks=4, block_size=4)
    prompt = tokens_from(0, 16)
    run(cache, "a", prompt)
    for taken, left in [(1, 12), (2, 8), (3, 4), (4, 0)]:
        cache.admit(f"x{taken}", [1000 + taken], ROOT)
        assert cache.cached_prefix([*prompt, 1], ROOT) == left


def test_the_prefix_released_longest_ago_goes_first():
    cache = PrefixCache(num_blocks=6, block_size=4)
    for index, name in enumerate("abc"):
        run(cache, name, tokens_from(100 * index, 8))
    run(cache, "a again", tokens_from(0, 9)[:8] + [7])  # reuses both blocks of a, takes and leaves one of b
    cache.admit("x", tokens_from(900, 8), ROOT)
    reusable = [cache.cached_prefix([*tokens_from(100 * index, 8), 1], ROOT) for index in range(3)]
    assert reusable == [8, 0, 8]


def test_a_block_in_use_is_never_evicted():
    cache = PrefixCache(num_blocks=4, block_size=4)
    cache.admit("a", tokens_from(0, 8), ROOT)
    cache.commit("a", 8)
    cache.admit("b", tokens_from(0, 9), ROOT)
    cache.free("a")
    held = set(cache.block_table("b"))
    cache.admit("c", tokens_from(100, 4), ROOT)
    assert not held & set(cache.block_table("c"))
    assert cache.admit("d", tokens_from(200, 4), ROOT) is None
    assert cache.cached_prefix(tokens_from(0, 9), ROOT) == 8


# ---------------------------------------------------------------- append, clear and errors
def test_append_takes_a_block_only_when_the_last_one_is_full():
    cache = PrefixCache(num_blocks=2, block_size=4)
    cache.admit("a", tokens_from(0, 3), ROOT)
    assert cache.append("a", [7])
    assert cache.num_free_blocks == 1
    assert cache.append("a", [8])
    assert cache.num_free_blocks == 0
    assert cache.append("a", [9, 10, 11])
    assert not cache.append("a", [12])
    cache.commit("a", 8)
    with pytest.raises(ValueError):
        cache.commit("a", 9)


def test_clear_forgets_every_prefix_but_waits_for_running_requests():
    cache = PrefixCache(num_blocks=4, block_size=4)
    run(cache, "a", tokens_from(0, 8))
    cache.admit("b", tokens_from(100, 4), ROOT)
    assert cache.clear() is False
    assert cache.cached_prefix(tokens_from(0, 9), ROOT) == 8
    cache.free("b")
    assert cache.clear() is True
    assert cache.cached_prefix(tokens_from(0, 9), ROOT) == 0
    assert cache.num_free_blocks == 4
    assert run(cache, "c", tokens_from(0, 16)).cached_tokens == 0
    assert cache.cached_prefix(tokens_from(0, 17), ROOT) == 16


def test_admit_errors():
    cache = PrefixCache(num_blocks=4, block_size=4)
    cache.admit("a", [1], ROOT)
    with pytest.raises(ValueError):
        cache.admit("a", [1], ROOT)
    with pytest.raises(ValueError):
        cache.admit("b", [], ROOT)
    assert cache.num_free_blocks == 3


def test_a_request_that_is_not_running_is_an_error():
    cache = PrefixCache(num_blocks=4, block_size=4)
    run(cache, "a", [1])
    for call in (lambda: cache.append("a", [1]), lambda: cache.commit("a", 1), lambda: cache.free("a")):
        with pytest.raises(KeyError):
            call()


def test_the_callers_list_is_neither_changed_nor_kept():
    cache = PrefixCache(num_blocks=4, block_size=4)
    prompt = tokens_from(0, 8)
    cache.admit("a", prompt, ROOT)
    assert prompt == tokens_from(0, 8)
    prompt[:] = [0] * 8
    cache.commit("a", 8)
    assert cache.cached_prefix(tokens_from(0, 9), ROOT) == 8


# ---------------------------------------------------------------- against a direct model
class DirectModel:
    """The same rules with prefixes as tuples and one list in eviction order: slow, but easy to check by eye."""

    def __init__(self, num_blocks, block_size):
        self.size, self.empty = block_size, num_blocks
        self.idle = []  # registered prefixes no request uses, next victim first
        self.users = {}  # registered prefix in use -> number of requests
        self.running = {}  # name -> [tokens, computed, registered prefixes it holds, number of blocks]

    def hits(self, tokens):
        found = []
        for end in range(self.size, len(tokens), self.size):
            prefix = tuple(tokens[:end])
            if prefix not in self.users and prefix not in self.idle:
                break
            found.append(prefix)
        return found

    def take(self, count):
        for _ in range(count):
            if self.empty:
                self.empty -= 1
            else:
                self.idle.pop(0)

    def admit(self, name, tokens):
        hits = self.hits(tokens)
        total = -(-len(tokens) // self.size)
        idle_hits = [prefix for prefix in hits if prefix in self.idle]
        if total - len(hits) > self.empty + len(self.idle) - len(idle_hits):
            return None
        for prefix in hits:
            if prefix in self.idle:
                self.idle.remove(prefix)
            self.users[prefix] = self.users.get(prefix, 0) + 1
        self.take(total - len(hits))
        self.running[name] = [list(tokens), len(hits) * self.size, list(hits), total]
        return len(hits) * self.size

    def commit(self, name, computed):
        tokens, before, held, _ = self.running[name]
        for end in range(before // self.size * self.size + self.size, computed + 1, self.size):
            prefix = tuple(tokens[:end])
            if prefix not in self.users and prefix not in self.idle:
                self.users[prefix] = 1
                held.append(prefix)
        self.running[name][1] = computed

    def free(self, name):
        _, _, held, total = self.running.pop(name)
        self.empty += total - len(held)
        for prefix in sorted(held, key=len, reverse=True):
            self.users[prefix] -= 1
            if self.users[prefix] == 0:
                del self.users[prefix]
                self.idle.append(prefix)


@pytest.mark.parametrize("seed", range(6))
def test_random_histories_match_the_direct_model(seed):
    rng = np.random.default_rng(seed)
    cache, model = PrefixCache(num_blocks=16, block_size=3), DirectModel(16, 3)
    for step in range(700):
        prompt = rng.integers(0, 2, size=rng.integers(1, 19)).tolist()  # two token ids: many shared prefixes
        if len(model.running) < 4 and rng.random() < 0.6:
            admission = cache.admit(f"r{step}", prompt, ROOT)
            assert (None if admission is None else admission.cached_tokens) == model.admit(f"r{step}", prompt)
        elif model.running:
            name = str(rng.choice(sorted(model.running)))
            tokens, computed, *_ = model.running[name]
            if rng.random() < 0.6:
                target = int(rng.integers(computed, len(tokens) + 1))
                cache.commit(name, target)
                model.commit(name, target)
            else:
                cache.free(name)
                model.free(name)
        assert cache.num_free_blocks == model.empty + len(model.idle)
        assert cache.cached_prefix(prompt, ROOT) == len(model.hits(prompt)) * 3
