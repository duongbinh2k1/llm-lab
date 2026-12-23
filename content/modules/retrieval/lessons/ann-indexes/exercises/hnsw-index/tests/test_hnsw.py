import math

import numpy as np
import pytest
from hnsw import (
    HNSWIndex,
    VectorStore,
    bytes_per_vector,
    estimate_cosine,
    exact_search,
    hamming_distances,
    hyperplane_signatures,
    jl_dimension,
    lsh_search,
    random_projection,
    recall_at_k,
    sample_level,
    search_layer,
    select_diverse,
    select_nearest,
)


def gaussian(n, d, seed=0):
    return np.random.default_rng(seed).standard_normal((n, d))


def clustered(n_clusters, per_cluster, d, seed=0, spread=0.02):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-1, 1, (n_clusters, d))
    return np.repeat(centers, per_cluster, axis=0) + spread * rng.standard_normal((n_clusters * per_cluster, d))


def fill(store, points):
    for p in points:
        store.append(np.asarray(p, dtype=float))
    return store


def build(points, m=6, ef_construction=30, seed=0, **kwargs):
    index = HNSWIndex(points.shape[1], m, ef_construction, np.random.default_rng(seed), **kwargs)
    ids = [index.add(p) for p in points]
    assert ids == list(range(len(points)))
    return index


def recall(index, points, queries, k, ef):
    truth = np.array([exact_search(points, q, k).ids for q in queries])
    found = np.array([index.search(q, k, ef).ids for q in queries])
    return recall_at_k(found, truth)


# ---------------------------------------------------------------- independent reference: plain sets and full sorts
class Reference:
    """Algorithms 1, 2, 4 and 5 written from the paper with sets, recomputing every distance it needs."""

    def __init__(self, m, ef_construction, rng):
        self.m, self.efc, self.rng = m, ef_construction, rng
        self.x, self.layers, self.entry = [], [], None

    def d(self, a, b):
        return float(((a - b) ** 2).sum())

    def layer_search(self, q, entries, ef, links):
        seen, open_, best = set(entries), set(entries), set(entries)

        def key(i):
            return self.d(q, self.x[i]), i

        while open_:
            c = min(open_, key=key)
            open_.remove(c)
            if key(c)[0] > max(key(i)[0] for i in best):
                break
            for e in sorted(links[c] - seen):
                seen.add(e)
                if len(best) < ef or key(e)[0] < max(key(i)[0] for i in best):
                    open_.add(e)
                    best.add(e)
                    if len(best) > ef:
                        best.remove(max(best, key=key))
        return sorted(best, key=key), seen

    def select(self, base, ids, m):
        kept = []
        for e in sorted(ids, key=lambda i: (self.d(base, self.x[i]), i)):
            if len(kept) == m:
                break
            if all(self.d(self.x[e], self.x[r]) >= self.d(base, self.x[e]) for r in kept):
                kept.append(e)
        return set(kept)

    def add(self, q):
        level = math.floor(-math.log(1 - self.rng.random()) / math.log(self.m))
        node = len(self.x)
        self.x.append(np.array(q))
        top = len(self.layers) - 1
        entries = [self.entry]
        for lc in range(top, -1, -1):
            found, _ = self.layer_search(q, entries, 1 if lc > level else self.efc, self.layers[lc])
            if lc <= level:
                chosen = self.select(q, found, self.m)
                self.layers[lc][node] = chosen
                for e in chosen:
                    links = self.layers[lc][e]
                    links.add(node)
                    limit = self.m if lc else 2 * self.m
                    if len(links) > limit:
                        self.layers[lc][e] = self.select(self.x[e], links, limit)
            entries = found
        while len(self.layers) <= level:
            self.layers.append({node: set()})
            self.entry = node


# ---------------------------------------------------------------- recall
def test_recall_counts_shared_ids_whatever_their_order():
    found = np.array([[3, 1, 9], [7, 8, 5]])
    truth = np.array([[1, 2, 3], [4, 5, 6]])
    assert recall_at_k(found, truth) == pytest.approx(3 / 6)


def test_recall_divides_by_the_truth_and_counts_a_repeated_id_once():
    assert recall_at_k(np.array([[4, 4]]), np.array([[4, 5, 6, 7]])) == pytest.approx(0.25)


def test_recall_errors():
    with pytest.raises(ValueError):
        recall_at_k(np.array([1, 2]), np.array([1, 2]))
    with pytest.raises(ValueError):
        recall_at_k(np.zeros((2, 3), dtype=int), np.zeros((3, 3), dtype=int))
    with pytest.raises(ValueError):
        recall_at_k(np.zeros((2, 3), dtype=int), np.zeros((2, 0), dtype=int))
    with pytest.raises(ValueError):
        recall_at_k(np.zeros((0, 3), dtype=int), np.zeros((0, 3), dtype=int))


# ---------------------------------------------------------------- random projection
@pytest.mark.parametrize(("n", "eps", "delta"), [(2, 0.5, 0.5), (1000, 0.2, 0.01), (10**6, 0.1, 0.05)])
def test_jl_dimension_is_the_smallest_that_meets_the_bound(n, eps, delta):
    def failure(k):
        return n * (n - 1) * math.exp(-k / 2 * (eps**2 / 2 - eps**3 / 3))

    k = jl_dimension(n, eps, delta)
    assert isinstance(k, int)
    assert failure(k) <= delta < failure(k - 1)


@pytest.mark.parametrize("args", [(1, 0.1, 0.1), (10, 0.0, 0.1), (10, 1.0, 0.1), (10, 0.1, 0.0), (10, 0.1, 1.0)])
def test_jl_dimension_errors(args):
    with pytest.raises(ValueError):
        jl_dimension(*args)


def test_random_projection_follows_the_stated_draw():
    x = gaussian(5, 12)
    before = x.copy()
    out = random_projection(x, 7, np.random.default_rng(3))
    r = np.random.default_rng(3).standard_normal((12, 7))
    np.testing.assert_allclose(out, x @ r / math.sqrt(7), rtol=1e-12)
    np.testing.assert_array_equal(x, before)


def test_random_projection_keeps_all_pairs_within_epsilon_at_the_jl_dimension():
    x = gaussian(40, 900, seed=1)
    k = jl_dimension(40, 0.5, 0.01)
    y = random_projection(x, k, np.random.default_rng(2))
    i, j = np.triu_indices(40, 1)
    ratio = ((y[i] - y[j]) ** 2).sum(1) / ((x[i] - x[j]) ** 2).sum(1)
    assert ratio.min() > 0.5 and ratio.max() < 1.5
    assert abs(ratio.mean() - 1) < 0.1


def test_random_projection_errors():
    with pytest.raises(ValueError):
        random_projection(gaussian(3, 4), 0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        random_projection(np.zeros(4), 2, np.random.default_rng(0))


# ---------------------------------------------------------------- hyperplane LSH
def test_signatures_match_a_bit_by_bit_loop():
    x, planes = gaussian(6, 5), gaussian(13, 5, seed=1)
    sig = hyperplane_signatures(x, planes)
    assert sig.dtype == np.uint8 and sig.shape == (6, 2)
    for i in range(6):
        for j in range(13):
            bit = (sig[i, j // 8] >> (7 - j % 8)) & 1
            assert bit == int(sum(x[i] * planes[j]) >= 0)


def test_a_vector_on_the_plane_gets_bit_one():
    sig = hyperplane_signatures(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    assert sig.tolist() == [[0b10000000]]


def test_signature_errors():
    with pytest.raises(ValueError):
        hyperplane_signatures(gaussian(3, 4), gaussian(8, 5))
    with pytest.raises(ValueError):
        hyperplane_signatures(np.zeros(4), gaussian(8, 4))


def test_hamming_matches_python_integers():
    rng = np.random.default_rng(0)
    sigs = rng.integers(0, 256, (20, 40), dtype=np.uint8)
    got = hamming_distances(sigs[3], sigs)
    assert np.issubdtype(got.dtype, np.integer) and got[3] == 0
    want = [sum((int(a) ^ int(b)).bit_count() for a, b in zip(sigs[3], row, strict=True)) for row in sigs]
    assert got.tolist() == want


def test_hamming_error_on_different_widths():
    with pytest.raises(ValueError):
        hamming_distances(np.zeros(2, dtype=np.uint8), np.zeros((3, 1), dtype=np.uint8))


def test_estimate_cosine_end_points_and_errors():
    np.testing.assert_allclose(estimate_cosine(np.array([0, 32, 64]), 64), [1, 0, -1], atol=1e-12)
    with pytest.raises(ValueError):
        estimate_cosine(np.array([65]), 64)
    with pytest.raises(ValueError):
        estimate_cosine(np.array([-1]), 64)
    with pytest.raises(ValueError):
        estimate_cosine(np.array([0]), 0)


@pytest.mark.parametrize("cosine", [-0.5, 0.3, 0.9])
def test_signatures_estimate_the_cosine(cosine):
    a = np.array([1.0, 0, 0, 0])
    b = np.array([cosine, math.sqrt(1 - cosine**2), 0, 0]) * 7  # the length must not matter
    bits = 40_000
    sig = hyperplane_signatures(np.stack([a, b]), gaussian(bits, 4, seed=5))
    assert estimate_cosine(hamming_distances(sig[0], sig), bits)[1] == pytest.approx(cosine, abs=0.04)


def test_lsh_search_reranks_only_the_hamming_candidates():
    x, planes, q = gaussian(60, 8), gaussian(16, 8, seed=1), gaussian(1, 8, seed=2)[0]
    sigs = hyperplane_signatures(x, planes)
    h = hamming_distances(hyperplane_signatures(q[None], planes)[0], sigs)
    pool = sorted(range(60), key=lambda i: (h[i], i))[:15]
    want = sorted(pool, key=lambda i: (((x[i] - q) ** 2).sum(), i))[:4]
    got = lsh_search(x, sigs, planes, q, k=4, n_candidates=15)
    assert got.ids.tolist() == want
    np.testing.assert_allclose(got.distances, ((x[want] - q) ** 2).sum(1))
    everything = lsh_search(x, sigs, planes, q, k=4, n_candidates=60)
    assert everything.ids.tolist() == exact_search(x, q, 4).ids.tolist()


def test_lsh_search_never_looks_outside_the_hamming_candidates():
    x, planes = gaussian(60, 8), gaussian(16, 8, seed=1)
    sigs = hyperplane_signatures(x, planes)
    missed = 0
    for q in gaussian(20, 8, seed=3):
        h = hamming_distances(hyperplane_signatures(q[None], planes)[0], sigs)
        pool = sorted(range(60), key=lambda i: (h[i], i))[:8]
        want = sorted(pool, key=lambda i: (((x[i] - q) ** 2).sum(), i))[:8]
        assert lsh_search(x, sigs, planes, q, k=8, n_candidates=8).ids.tolist() == want
        missed += len(set(exact_search(x, q, 8).ids.tolist()) - set(want))
    assert missed > 0  # an exact scan would not pass


def test_lsh_search_orders_equal_distances_by_id():
    # both rows are at squared distance 2 from the query; row 1 has the smaller Hamming distance
    x, planes, q = np.array([[0.0, 1.0], [0.0, -1.0]]), np.array([[1.0, -2.0], [1.0, -3.0]]), np.array([1.0, 0.0])
    assert lsh_search(x, hyperplane_signatures(x, planes), planes, q, 2, 2).ids.tolist() == [0, 1]


def test_lsh_search_errors():
    x, planes = gaussian(10, 4), gaussian(8, 4, seed=1)
    sigs = hyperplane_signatures(x, planes)
    for k, n in [(0, 5), (6, 5), (2, 11)]:
        with pytest.raises(ValueError):
            lsh_search(x, sigs, planes, x[0], k, n)


# ---------------------------------------------------------------- levels and neighbour selection
def test_sample_level_uses_one_draw_and_the_stated_formula():
    ours, twin = np.random.default_rng(4), np.random.default_rng(4)
    for scale in (0.36, 0.72, 5.0) * 20:
        level = sample_level(ours, scale)
        assert isinstance(level, int) and level == math.floor(-math.log(1 - twin.random()) * scale)


def test_levels_thin_out_by_a_factor_m():
    rng = np.random.default_rng(0)
    levels = np.array([sample_level(rng, 1 / math.log(4)) for _ in range(20_000)])
    assert (levels >= 1).mean() == pytest.approx(1 / 4, abs=0.02)
    assert (levels >= 2).mean() == pytest.approx(1 / 16, abs=0.01)


def test_select_diverse_skips_a_candidate_shadowed_by_a_kept_one():
    # base at the origin; 1 sits right behind 0, while 2 is farther but in another direction
    store = fill(VectorStore(2), [[1.0, 0], [1.2, 0], [0, 2.0]])
    candidates = [(4.0, 2), (1.0, 0), (1.44, 1)]
    assert select_diverse(store, candidates, 2) == [0, 2]
    assert select_nearest(store, candidates, 2) == [0, 1]
    assert candidates == [(4.0, 2), (1.0, 0), (1.44, 1)]


def test_select_diverse_may_return_fewer_than_m():
    store = fill(VectorStore(1), [[1.0], [2.0], [3.0]])
    assert select_diverse(store, [(1.0, 0), (4.0, 1), (9.0, 2)], 3) == [0]
    assert select_diverse(store, [], 3) == []


def test_select_diverse_keeps_a_candidate_at_equal_distance():
    store = fill(VectorStore(1), [[1.0], [2.0]])
    # node 1 is at squared distance 1 from node 0 and, from this base (3.0), also at squared distance 1
    assert select_diverse(store, [(1.0, 1), (1.0, 0)], 2) == [0, 1]


def test_select_diverse_compares_with_every_kept_neighbour():
    points = gaussian(40, 3, seed=8)
    store = fill(VectorStore(3), points)
    base = np.zeros(3)
    ref = Reference(2, 2, None)
    ref.x = list(points)
    candidates = [(ref.d(base, p), i) for i, p in enumerate(points)]
    for m in (1, 4, 40):
        got = select_diverse(store, candidates, m)
        assert len(got) == len(set(got)) and set(got) == ref.select(base, range(40), m)


# ---------------------------------------------------------------- search in one layer
def line_with_a_trap():
    """Query at 0. From node 0 the walk reaches the local minimum 1, whose only way on leads through the farther 2."""
    store = fill(VectorStore(1), [[5.0], [3.0], [4.0], [1.0]])
    return store, {0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}


def test_ef_one_is_greedy_and_ef_two_escapes_the_local_minimum():
    store, links = line_with_a_trap()
    assert search_layer(store, links, np.zeros(1), [0], 1) == [(9.0, 1)]
    assert search_layer(store, links, np.zeros(1), [0], 2) == [(1.0, 3), (9.0, 1)]


def test_every_visited_node_costs_one_distance():
    store, links = line_with_a_trap()
    before = {k: list(v) for k, v in links.items()}
    store.n_distances = 0
    search_layer(store, links, np.zeros(1), [0], 1)
    assert store.n_distances == 3  # nodes 0, 1 and 2; node 3 is never reached
    assert links == before


def test_a_neighbour_as_far_as_the_worst_result_is_not_queued():
    store = fill(VectorStore(1), [[1.0], [-1.0], [0.0]])
    links, entries = {0: [1], 1: [0, 2], 2: [1]}, [0]
    assert search_layer(store, links, np.zeros(1), entries, 1) == [(1.0, 0)]
    assert store.n_distances == 2 and entries == [0]


def test_search_layer_leaves_the_entries_in_order():
    store, links = line_with_a_trap()
    entries = [2, 0]
    search_layer(store, links, np.zeros(1), entries, 2)
    assert entries == [2, 0]


def test_search_layer_matches_the_reference_and_its_visit_count():
    points = gaussian(200, 4, seed=3)
    rng = np.random.default_rng(1)
    links = {i: [int(j) for j in rng.choice(200, 6, replace=False) if j != i] for i in range(200)}
    store = fill(VectorStore(4), points)
    ref = Reference(2, 2, None)
    ref.x = list(points)
    for ef in (1, 3, 20):
        for q in gaussian(5, 4, seed=ef):
            store.n_distances = 0
            entries = [7, 11][:ef]
            got = search_layer(store, links, q, entries, ef)
            want, seen = ref.layer_search(q, entries, ef, {k: set(v) for k, v in links.items()})
            assert [n for _, n in got] == want and got == sorted(got)
            assert store.n_distances == len(seen)


def test_allowed_filters_results_but_not_the_walk():
    store, links = line_with_a_trap()
    allowed = np.array([False, False, False, True])
    assert search_layer(store, links, np.zeros(1), [0], 1, allowed) == [(1.0, 3)]
    assert search_layer(store, links, np.zeros(1), [0], 4, np.zeros(4, dtype=bool)) == []


def test_a_filtered_search_does_not_stop_before_it_holds_ef_results():
    store, links = line_with_a_trap()
    allowed = np.array([False, True, False, True])
    # node 1 is the only result when node 2, farther and not allowed, comes up: with ef = 2 the walk must go on
    assert search_layer(store, links, np.zeros(1), [0], 2, allowed) == [(1.0, 3), (9.0, 1)]


# ---------------------------------------------------------------- the index
@pytest.mark.parametrize(("n", "m", "ef_construction"), [(150, 4, 12), (200, 3, 4)])
def test_graph_equals_the_reference(n, m, ef_construction):
    points = gaussian(n, 5, seed=2)
    index = build(points, m, ef_construction, seed=9)
    ref = Reference(m, ef_construction, np.random.default_rng(9))
    for p in points:
        ref.add(p)
    assert len(index.layers) == len(ref.layers) >= 3
    for ours, theirs in zip(index.layers, ref.layers, strict=True):
        assert {n: set(v) for n, v in ours.items()} == theirs
    assert index.entry == ref.entry


def test_graph_invariants():
    index = build(gaussian(400, 6, seed=4), m=5, ef_construction=25)
    assert set(index.layers[0]) == set(range(400))
    for layer, links in enumerate(index.layers):
        if layer:
            assert set(links) < set(index.layers[layer - 1])
        for node, others in links.items():
            assert len(others) == len(set(others)) <= index.max_degree(layer)
            assert node not in others and set(others) <= set(links)
    assert index.entry in index.layers[-1]
    assert max(len(v) for v in index.layers[0].values()) > index.m  # layer 0 really uses 2m


def test_search_descends_through_every_layer():
    points = gaussian(300, 5, seed=5)
    index = build(points, m=4, ef_construction=20)
    ref = Reference(4, 20, None)
    ref.x = list(points)
    for q in gaussian(10, 5, seed=6):
        entries, visits = [index.entry], 0
        for layer in range(len(index.layers) - 1, -1, -1):
            links = {n: set(v) for n, v in index.layers[layer].items()}
            entries, seen = ref.layer_search(q, entries, 15 if layer == 0 else 1, links)
            visits += len(seen)
        index.store.n_distances = 0
        got = index.search(q, 5, 15)
        assert got.ids.tolist() == entries[:5]
        np.testing.assert_allclose(got.distances, ((points[got.ids] - q) ** 2).sum(1))
        assert index.store.n_distances == visits


def test_recall_grows_with_ef_while_most_vectors_stay_untouched():
    points, queries = gaussian(1500, 8), gaussian(40, 8, seed=1)
    index = build(points, m=8, ef_construction=40)
    low = recall(index, points, queries, 10, 10)
    index.store.n_distances = 0
    high = recall(index, points, queries, 10, 80)
    assert index.store.n_distances / 40 < 0.6 * 1500
    assert high > 0.95 and high > low


def test_ef_below_k_is_raised_to_k():
    points = gaussian(100, 4)
    index = build(points)
    a, b = index.search(points[0], 12, 1), index.search(points[0], 12, 12)
    assert len(a.ids) == 12 and a.ids.tolist() == b.ids.tolist()


def test_small_and_empty_indexes():
    index = HNSWIndex(3, 4, 8, np.random.default_rng(0))
    assert len(index.search(np.zeros(3), 5, 10).ids) == 0
    index.add(np.ones(3))
    got = index.search(np.zeros(3), 5, 10)
    assert got.ids.tolist() == [0] and got.distances.tolist() == [3.0]


def test_filtered_search_returns_only_allowed_nodes():
    points = gaussian(400, 5, seed=7)
    index = build(points, m=8, ef_construction=40)
    allowed = np.arange(400) % 3 == 0
    kept = np.flatnonzero(allowed)
    hits = 0
    for q in gaussian(20, 5, seed=8):
        got = index.search(q, 10, 60, allowed)
        assert len(got.ids) == 10 and allowed[got.ids].all()
        hits += len(set(got.ids.tolist()) & set(kept[exact_search(points[kept], q, 10).ids].tolist()))
    assert hits / 200 > 0.9
    assert allowed.tolist() == (np.arange(400) % 3 == 0).tolist()


def test_diverse_links_beat_nearest_links_on_clusters():
    points = clustered(40, 25, 4)
    order = np.random.default_rng(1).permutation(len(points))
    points, queries = points[order], clustered(40, 1, 4, spread=0.03)
    scores = {}
    for select in (select_diverse, select_nearest):
        index = build(points, m=4, ef_construction=16, select=select)
        scores[select] = recall(index, points, queries, 5, 16)
    assert scores[select_diverse] > scores[select_nearest] + 0.1


def test_the_index_keeps_its_own_copy_of_a_vector():
    index = HNSWIndex(2, 2, 4, np.random.default_rng(0))
    v = np.array([1.0, 2.0])
    index.add(v)
    v[:] = 100.0
    assert index.search(np.array([1.0, 2.0]), 1, 1).distances.tolist() == [0.0]


def test_only_the_given_generator_is_used_one_draw_per_insert():
    rng, twin = np.random.default_rng(11), np.random.default_rng(11)
    index = HNSWIndex(3, 4, 8, rng)
    for p in gaussian(30, 3):
        index.add(p)
    index.search(np.zeros(3), 3, 8)
    twin.random(30)
    assert rng.random() == twin.random()


def test_index_errors():
    rng = np.random.default_rng(0)
    for m, efc in [(1, 8), (8, 7)]:
        with pytest.raises(ValueError):
            HNSWIndex(3, m, efc, rng)
    index = HNSWIndex(3, 4, 8, rng)
    for bad in (np.zeros(2), np.array([0.0, np.nan, 1.0])):
        with pytest.raises(ValueError):
            index.add(bad)
        with pytest.raises(ValueError):
            index.search(bad, 1, 1)
    assert len(index) == 0
    index.add(np.zeros(3))
    for k, ef in [(0, 5), (5, 0)]:
        with pytest.raises(ValueError):
            index.search(np.zeros(3), k, ef)
    with pytest.raises(ValueError):
        index.search(np.zeros(3), 1, 1, np.ones(2, dtype=bool))


def test_a_rejected_vector_changes_neither_the_graph_nor_the_generator():
    rng, twin = np.random.default_rng(3), np.random.default_rng(3)
    index = HNSWIndex(3, 4, 8, rng)
    index.add(np.zeros(3))
    with pytest.raises(ValueError):
        index.add(np.array([0.0, np.inf, 1.0]))
    assert len(index) == 1 and [set(layer) for layer in index.layers] == [{0}] * len(index.layers)
    twin.random()
    assert rng.random() == twin.random()


def test_overfull_neighbours_are_pruned_with_the_selector_of_the_index():
    limits = []

    def spy(store, candidates, m):
        limits.append(m)
        return select_nearest(store, candidates, m)

    build(gaussian(80, 3), m=4, ef_construction=8, select=spy)
    assert set(limits) == {4, 8}  # 4 for a new node, 8 = 2m for an overfull node of layer 0


# ---------------------------------------------------------------- memory
def test_bytes_per_vector_by_hand():
    # 384 * 4 + (32 + 1) * 4 + 8 = 1676 on layer 0, then 17 * 4 bytes on 1/15 higher layers
    assert bytes_per_vector(384, 16) == pytest.approx(1676 + 68 / 15)
    assert bytes_per_vector(8, 2) == pytest.approx(32 + 20 + 8 + 12)


def test_bytes_per_vector_errors():
    for dim, m in [(0, 4), (4, 1)]:
        with pytest.raises(ValueError):
            bytes_per_vector(dim, m)
