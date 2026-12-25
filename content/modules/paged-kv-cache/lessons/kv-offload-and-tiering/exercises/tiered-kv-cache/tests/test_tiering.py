import math

import numpy as np
import pytest
from tiering import (
    GPU,
    Move,
    PrefillCost,
    RestorePlan,
    Tier,
    TieredStore,
    break_even_bandwidth,
    load_seconds,
    plan_restore,
    prefill_seconds,
)

RAM = Tier("ram", capacity_blocks=100, bytes_per_s=1000.0, latency_s=0.5)
SSD = Tier("ssd", capacity_blocks=100, bytes_per_s=100.0, latency_s=2.0)
COST = PrefillCost(
    fixed_s=1.0,
    flops_per_token=6.0,
    attention_flops=0.5,
    weight_bytes=40.0,
    kv_bytes_per_token=2.0,
    flops_per_s=3.0,
    bytes_per_s=10.0,
)


def always(*_):
    return True


def store_of(*capacities):
    names = ["ram", "ssd", "disk"]
    return TieredStore([Tier(name, capacity, 1.0, 0.0) for name, capacity in zip(names, capacities, strict=False)])


# ---------------------------------------------------------------- cost of a prefill
def test_prefill_seconds_by_hand():
    # 3 tokens after 4 cached ones: weights max(3 * 6 / 3, 40 / 10) = 6, cache 4 * 2 / 10, pairs 5 + 6 + 7 = 18
    assert prefill_seconds(COST, 4, 3) == pytest.approx(1 + 6 + 0.8 + 18 * 0.5 / 3)


def test_a_few_tokens_cost_as_much_as_reading_the_weights():
    # 1 token: the FLOP take 2 s, reading the weights takes 4 s
    assert prefill_seconds(COST, 0, 1) == pytest.approx(1 + 4 + 0.5 / 3)
    without_attention = PrefillCost(1.0, 6.0, 0.0, 40.0, 0.0, 3.0, 10.0)
    assert prefill_seconds(without_attention, 0, 1) == prefill_seconds(without_attention, 0, 2)
    assert prefill_seconds(without_attention, 0, 3) == pytest.approx(7)


def test_splitting_a_prompt_never_loses_attention_pairs():
    only_attention = PrefillCost(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0)
    whole = prefill_seconds(only_attention, 0, 50)
    assert whole == pytest.approx(50 * 51 / 2)
    assert prefill_seconds(only_attention, 0, 20) + prefill_seconds(only_attention, 20, 30) == pytest.approx(whole)


@pytest.mark.parametrize(("cached", "new"), [(-1, 1), (0, 0), (5, -1)])
def test_prefill_seconds_errors(cached, new):
    with pytest.raises(ValueError):
        prefill_seconds(COST, cached, new)


# ---------------------------------------------------------------- break-even bandwidth
def test_break_even_is_where_loading_takes_as_long_as_computing():
    bandwidth = break_even_bandwidth(recompute_s=0.25, num_tokens=1000, kv_bytes_per_token=128.0, latency_s=0.05)
    assert bandwidth == pytest.approx(1000 * 128 / 0.2)
    assert 0.05 + 1000 * 128 / bandwidth == pytest.approx(0.25)


@pytest.mark.parametrize("latency", [0.25, 0.3])
def test_no_link_is_fast_enough_when_the_latency_is_too_long(latency):
    assert break_even_bandwidth(0.25, 1000, 128.0, latency) == math.inf


# ---------------------------------------------------------------- time of a load
def test_each_tier_pays_its_latency_once():
    locations = ["ram", "ssd", "ram", GPU, "ram"]
    assert load_seconds(locations, [RAM, SSD], 200.0) == pytest.approx(0.5 + 3 * 0.2 + 2.0 + 2.0)


def test_blocks_on_the_gpu_and_unused_tiers_cost_nothing():
    assert load_seconds([], [RAM, SSD], 200.0) == 0
    assert load_seconds([GPU, GPU], [RAM, SSD], 200.0) == 0
    assert load_seconds(["ram"], [RAM, SSD], 200.0) == pytest.approx(0.7)


# ---------------------------------------------------------------- plans
def linear(cached, new):
    """One second per token, whatever is cached."""
    return float(new)


def test_a_fast_tier_is_used_up_to_the_last_whole_block():
    plan = plan_restore(["ram"] * 4, [RAM], 100.0, 4, 17, linear)
    assert plan == RestorePlan(cached_tokens=16, load_s=pytest.approx(0.9), compute_s=pytest.approx(1.0))
    assert plan.total_s == pytest.approx(1.9)


def test_the_last_token_is_always_computed():
    plan = plan_restore(["ram"] * 4, [RAM], 100.0, 4, 16, linear)
    assert (plan.cached_tokens, plan.compute_s) == (12, 4)
    assert plan_restore([GPU], [RAM], 100.0, 4, 1, linear).cached_tokens == 0


def test_nothing_after_a_gap_is_loaded():
    plan = plan_restore(["ram", None, "ram", GPU], [RAM], 100.0, 4, 17, linear)
    assert (plan.cached_tokens, plan.load_s, plan.compute_s) == (4, pytest.approx(0.6), 13)
    assert plan_restore([None, "ram"], [RAM], 100.0, 4, 17, linear) == RestorePlan(0, 0, 17)


def test_a_slow_tier_is_left_alone():
    assert plan_restore(["ssd"] * 4, [RAM, SSD], 1000.0, 4, 17, linear) == RestorePlan(0, 0, 17)


def test_the_cut_can_fall_between_two_tiers():
    plan = plan_restore(["ram", "ram", "ssd", "ssd"], [RAM, SSD], 1000.0, 4, 17, linear)
    assert (plan.cached_tokens, plan.load_s, plan.compute_s) == (8, pytest.approx(2.5), 9)


def test_a_slow_block_is_worth_loading_when_it_opens_fast_ones():
    locations = ["ssd", GPU, GPU, GPU]
    plan = plan_restore(locations, [SSD], 1000.0, 4, 17, linear)  # 12 s for the first block, 16 s saved
    assert (plan.cached_tokens, plan.load_s, plan.compute_s) == (16, pytest.approx(12), 1)


def test_a_tie_loads_less():
    free_tier = Tier("ram", 10, bytes_per_s=1.0, latency_s=0.0)
    plan = plan_restore(["ram"] * 3, [free_tier], 4.0, 4, 13, linear)  # 4 s to load a block, 4 s to compute it
    assert (plan.cached_tokens, plan.load_s) == (0, 0)


def test_missing_locations_mean_nobody_has_the_blocks():
    assert plan_restore([], [RAM], 1.0, 4, 100, linear) == RestorePlan(0, 0, 100)


def test_a_plan_needs_a_prompt():
    with pytest.raises(ValueError):
        plan_restore([], [RAM], 1.0, 4, 0, linear)


@pytest.mark.parametrize("seed", range(5))
def test_the_plan_is_the_best_of_all_cuts(seed):
    rng = np.random.default_rng(seed)
    places = [GPU, "ram", "ssd", None]
    for _ in range(60):
        locations = [places[i] for i in rng.choice(4, size=int(rng.integers(0, 12)), p=[0.2, 0.4, 0.35, 0.05])]
        prompt, block_bytes = int(rng.integers(1, 60)), float(rng.integers(1, 2000))
        totals = {}
        for k in range(len(locations) + 1):
            if k * 5 >= prompt or None in locations[:k]:
                break
            used = [tier for tier in (RAM, SSD) if tier.name in locations[:k]]
            load = sum(t.latency_s + locations[:k].count(t.name) * block_bytes / t.bytes_per_s for t in used)
            totals[k * 5] = load + prefill_seconds(COST, k * 5, prompt - k * 5)
        plan = plan_restore(locations, [RAM, SSD], block_bytes, 5, prompt, lambda c, n: prefill_seconds(COST, c, n))
        assert plan.total_s == pytest.approx(min(totals.values()))
        assert totals[plan.cached_tokens] == pytest.approx(plan.total_s)


# ---------------------------------------------------------------- saving blocks
def test_put_saves_to_the_fastest_tier_from_tail_to_head():
    store, moves = store_of(4, 4), []

    def copy(move):
        moves.append(move)
        return True

    assert store.locate(["h1", "h2"]) == [None, None]
    assert store.put(["h1", "h2"], copy) == 2
    assert moves == [Move("h2", GPU, "ram"), Move("h1", GPU, "ram")]
    assert store.locate(["h1", "other", "h2"]) == ["ram", None, "ram"]


def test_put_does_not_copy_a_block_that_is_already_saved():
    store = store_of(1, 4)
    store.put(["a"], always)
    store.put(["b"], always)
    copied = []
    assert store.put(["a", "b"], lambda move: copied.append(move) or True) == 0
    assert copied == []
    assert store.locate(["a", "b"]) == ["ssd", "ram"]


def test_a_prefix_too_long_for_the_store_keeps_its_head():
    store = store_of(2)
    store.put(["h1", "h2", "h3", "h4"], always)
    assert store.locate(["h1", "h2", "h3", "h4"]) == ["ram", "ram", None, None]


def test_the_least_recently_used_block_moves_down_and_then_out():
    store, moves = store_of(1, 1), []

    def copy(move):
        moves.append(move)
        return True

    for key in "abc":
        store.put([key], copy)
    assert store.locate(["a", "b", "c"]) == [None, "ssd", "ram"]
    assert moves == [Move("a", GPU, "ram"), Move("a", "ram", "ssd"), Move("b", GPU, "ram"), *moves[3:]]
    assert moves[3:] == [Move("b", "ram", "ssd"), Move("c", GPU, "ram")]


def test_saving_again_protects_a_block():
    store = store_of(2)
    store.put(["a"], always)
    store.put(["b"], always)
    store.put(["a"], always)
    store.put(["c"], always)
    assert store.locate(["a", "b", "c"]) == ["ram", None, "ram"]


def test_a_failed_save_leaves_no_trace():
    store = store_of(2)
    assert store.put(["h1", "h2", "h3"], lambda move: move.key != "h2") == 2
    assert store.locate(["h1", "h2", "h3"]) == ["ram", None, "ram"]


def test_a_failed_move_down_drops_the_block():
    store = store_of(1, 4)
    store.put(["a"], always)
    assert store.put(["b"], lambda move: move.target != "ssd") == 1
    assert store.locate(["a", "b"]) == [None, "ram"]


def test_a_block_is_listed_below_only_after_its_copy():
    store = store_of(1, 1)
    store.put(["a"], always)
    seen = []

    def copy(move):
        seen.append((move.key, store.locate([move.key])[0]))
        return True

    store.put(["b"], copy)
    assert seen == [("a", "ram"), ("b", None)]


def test_a_copy_that_raises_loses_nothing():
    store = store_of(1, 1)
    store.put(["a"], always)

    def broken(move):
        raise OSError("disk gone")

    with pytest.raises(OSError):
        store.put(["b"], broken)
    assert store.locate(["a", "b"]) == ["ram", None]


def test_a_move_down_that_raises_does_not_list_the_block_below():
    store = store_of(1, 1)
    store.put(["a"], always)

    def broken(move):
        raise OSError("disk gone")

    with pytest.raises(OSError):
        store.put(["b"], broken)
    assert store.load(["a"], lambda key, tier: False) == 0  # the only copy, in ram, turns out to be bad
    assert store.locate(["a"]) == [None]


def test_a_block_moved_down_is_the_most_recent_of_its_new_tier():
    store = store_of(1, 2)
    for key in "abc":
        store.put([key], always)
    store.load(["a"], always)  # ram: c; ssd: b, then a
    store.put(["d"], always)  # c moves down and b goes
    store.put(["e"], always)  # d moves down; a was used after c, but c arrived later
    assert store.locate(list("abcde")) == [None, None, "ssd", "ssd", "ram"]


# ---------------------------------------------------------------- loading blocks
def test_load_reads_in_order_and_stops_at_a_gap():
    store, read = store_of(1, 4), []
    store.put(["h1", "h2"], always)
    assert store.locate(["h1", "h2"]) == ["ram", "ssd"]
    arrived = store.load(["h1", "h2", "h3", "h1"], lambda key, tier: read.append((key, tier)) or True)
    assert arrived == 2
    assert read == [("h1", "ram"), ("h2", "ssd")]
    assert store.locate(["h1", "h2"]) == ["ram", "ssd"]


def test_a_block_that_cannot_be_read_is_removed_and_ends_the_load():
    store = store_of(4)
    store.put(["h1", "h2", "h3"], always)
    store.pin(["h2"])
    assert store.load(["h1", "h2", "h3"], lambda key, tier: key != "h2") == 1
    assert store.locate(["h1", "h2", "h3"]) == ["ram", None, "ram"]
    store.unpin(["h2"])


def test_loading_makes_the_head_the_most_recent():
    store = store_of(3)
    store.put(["h1", "h2"], always)
    store.put(["x"], always)
    store.load(["h1", "h2"], always)
    for new, left in [("n1", ["ram", "ram", None]), ("n2", ["ram", None, None]), ("n3", [None, None, None])]:
        store.put([new], always)
        assert store.locate(["h1", "h2", "x"]) == left


def test_looking_does_not_protect_a_block():
    store = store_of(2)
    store.put(["a"], always)
    store.put(["b"], always)
    store.locate(["a"])
    store.put(["c"], always)
    assert store.locate(["a", "b"]) == [None, "ram"]


# ---------------------------------------------------------------- pins
def test_a_pinned_block_stays_and_the_next_oldest_goes():
    store = store_of(2)
    store.put(["a"], always)
    store.put(["b"], always)
    store.pin(["a"])
    store.put(["c"], always)
    assert store.locate(["a", "b", "c"]) == ["ram", None, "ram"]


def test_nothing_is_saved_when_every_block_is_pinned():
    store, moves = store_of(1, 4), []
    store.put(["a"], always)
    store.pin(["a"])
    assert store.put(["b"], lambda move: moves.append(move) or True) == 0
    assert moves == []
    assert store.locate(["a", "b"]) == ["ram", None]


def test_a_block_with_no_room_below_is_dropped():
    store = store_of(1, 1)
    store.put(["a"], always)
    store.put(["b"], always)  # a is now in the ssd
    store.pin(["a"])
    store.put(["c"], always)
    assert store.locate(["a", "b", "c"]) == ["ssd", None, "ram"]


def test_pins_are_counted():
    store = store_of(1)
    store.put(["a"], always)
    store.pin(["a"])
    store.pin(["a"])
    store.unpin(["a"])
    assert store.put(["b"], always) == 0
    store.unpin(["a"])
    assert store.put(["b"], always) == 1


def test_pinning_an_unknown_block_pins_nothing():
    store = store_of(1)
    store.put(["a"], always)
    with pytest.raises(KeyError):
        store.pin(["a", "missing"])
    assert store.put(["b"], always) == 1


@pytest.mark.parametrize("seed", range(5))
def test_random_histories_match_plain_lists(seed):
    """The same rules with one list per tier, next victim first."""
    rng = np.random.default_rng(seed)
    capacities = [3, 5, 4]
    names = ["ram", "ssd", "disk"]
    store, lists = store_of(*capacities), [[], [], []]

    def insert(level, key):
        if len(lists[level]) == capacities[level]:
            victim = lists[level].pop(0)
            if level < 2:
                insert(level + 1, victim)
        lists[level].append(key)

    for _ in range(400):
        length = int(rng.integers(1, 5))
        keys = [f"{rng.integers(0, 6)}/{index}" for index in range(length)]
        level_of = {key: level for level, blocks in enumerate(lists) for key in blocks}
        if rng.random() < 0.5:
            store.put(keys, always)
            for key in reversed(keys):
                holder = next((blocks for blocks in lists if key in blocks), None)
                if holder is None:
                    insert(0, key)
                else:
                    holder.append(holder.pop(holder.index(key)))
        else:
            arrived = next((i for i, key in enumerate(keys) if key not in level_of), length)
            assert store.load(keys, always) == arrived
            for key in reversed(keys[:arrived]):
                blocks = lists[level_of[key]]
                blocks.append(blocks.pop(blocks.index(key)))
        expected = {key: names[level] for level, blocks in enumerate(lists) for key in blocks}
        universe = [f"{chain}/{index}" for chain in range(6) for index in range(4)]
        assert store.locate(universe) == [expected.get(key) for key in universe]
