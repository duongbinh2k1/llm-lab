import hashlib
import json
import math

import numpy as np
import pytest
from release_gate import (
    REQUIRED_PARTS,
    CanaryTest,
    ConflictError,
    Registry,
    bucket,
    bundle_digest,
    drift_test,
    in_canary,
    noninferiority_test,
    part_digests,
    psi,
    slice_gate,
    stale_instances,
)
from scipy import optimize, stats


def bundle(**changes):
    return {**{name: name.encode() for name in REQUIRED_PARTS}, **changes}


def registry_with(*names):
    """A registry with one version per name, and their digests."""
    registry = Registry()
    return registry, [registry.register(bundle(weights=name.encode()), {"run": name}) for name in names]


# ---------------------------------------------------------------- versions
def test_part_digests_are_sha256_in_order_of_name():
    digests = part_digests(bundle(adapter=b"lora"))
    assert list(digests) == sorted([*REQUIRED_PARTS, "adapter"])
    assert digests["adapter"] == hashlib.sha256(b"lora").hexdigest()


def test_bundle_digest_follows_the_stated_recipe():
    pairs = [[name, hashlib.sha256(name.encode()).hexdigest()] for name in sorted(REQUIRED_PARTS)]
    assert bundle_digest(bundle()) == hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


def test_bundle_digest_ignores_the_order_of_the_parts():
    assert bundle_digest(dict(reversed(bundle().items()))) == bundle_digest(bundle())


@pytest.mark.parametrize("name", [*REQUIRED_PARTS, "extra"])
def test_changing_any_part_changes_the_digest(name):
    assert bundle_digest(bundle(**{name: b"changed"})) != bundle_digest(bundle())


def test_swapping_two_parts_changes_the_digest():
    assert bundle_digest(bundle(config=b"a", tokenizer=b"b")) != bundle_digest(bundle(config=b"b", tokenizer=b"a"))


@pytest.mark.parametrize("name", REQUIRED_PARTS)
def test_a_missing_part_is_an_error(name):
    parts = bundle()
    del parts[name]
    with pytest.raises(ValueError):
        bundle_digest(parts)
    with pytest.raises(ValueError):
        Registry().register(parts, {})


def test_registering_twice_keeps_the_first_version():
    registry = Registry()
    first = registry.register(bundle(), {"run": "r1"})
    assert registry.register(bundle(), {"run": "r2"}) == first == bundle_digest(bundle())
    version = registry.version(first)
    assert version.lineage == {"run": "r1"} and version.parts == part_digests(bundle()) and version.digest == first
    with pytest.raises(KeyError):
        registry.version("unknown")


def test_registering_a_withdrawn_version_again_does_not_bring_it_back():
    registry, (a, b) = registry_with("a", "b")
    registry.move("production", a, expected=None)
    registry.move("production", b, expected=a)
    registry.rollback("production", expected=b)
    assert registry.register(bundle(weights=b"b"), {"run": "b"}) == b
    with pytest.raises(ValueError):
        registry.move("production", b, expected=a)


def test_a_registered_version_does_not_follow_the_callers_mapping():
    registry, lineage = Registry(), {"run": "r1"}
    digest = registry.register(bundle(), lineage)
    lineage["run"] = "r2"
    assert registry.version(digest).lineage == {"run": "r1"}


def test_a_version_cannot_be_changed_from_outside():
    registry, (a,) = registry_with("a")
    for mapping in (registry.version(a).parts, registry.version(a).lineage):
        with pytest.raises(TypeError):
            mapping["weights"] = "x"


# ---------------------------------------------------------------- aliases
def test_an_alias_moves_and_remembers():
    registry, (a, b) = registry_with("a", "b")
    assert registry.history("production") == ()
    registry.move("production", a, expected=None)
    registry.move("production", b, expected=a)
    registry.move("staging", a, expected=None)
    assert registry.resolve("production") == b and registry.history("production") == (a, b)
    assert registry.resolve("staging") == a
    with pytest.raises(KeyError):
        registry.resolve("canary")


def test_a_move_from_an_outdated_view_is_a_conflict():
    registry, (a, b, c) = registry_with("a", "b", "c")
    with pytest.raises(ConflictError):
        registry.move("production", b, expected=a)
    registry.move("production", a, expected=None)
    registry.move("production", b, expected=a)
    for expected in (a, None):
        with pytest.raises(ConflictError):
            registry.move("production", c, expected=expected)
    assert registry.history("production") == (a, b)


def test_an_outdated_move_to_the_current_version_is_still_a_conflict():
    registry, (a, b) = registry_with("a", "b")
    registry.move("production", a, expected=None)
    registry.move("production", b, expected=a)
    with pytest.raises(ConflictError):
        registry.move("production", b, expected=a)


def test_moving_to_the_same_version_adds_no_history():
    registry, (a,) = registry_with("a")
    registry.move("production", a, expected=None)
    registry.move("production", a, expected=a)
    assert registry.history("production") == (a,)


def test_an_alias_can_be_moved_to_a_version_it_had_before():
    registry, (a, b) = registry_with("a", "b")
    for new, old in ((a, None), (b, a), (a, b)):
        registry.move("production", new, expected=old)
    assert registry.resolve("production") == a and registry.history("production") == (a, b, a)


def test_an_alias_cannot_point_to_an_unknown_version():
    registry, (a,) = registry_with("a")
    with pytest.raises(KeyError):
        registry.move("production", "unknown", expected=a)
    assert registry.history("production") == ()


def test_a_refused_first_move_does_not_create_the_alias():
    registry, (a,) = registry_with("a")
    for digest, expected, error in (("unknown", None, KeyError), (a, "other", ConflictError)):
        with pytest.raises(error):
            registry.move("production", digest, expected=expected)
    with pytest.raises(KeyError):
        registry.resolve("production")


def test_rollback_goes_back_and_blocks_the_bad_version():
    registry, (a, b) = registry_with("a", "b")
    registry.move("production", a, expected=None)
    registry.move("production", b, expected=a)
    assert registry.rollback("production", expected=b) == a
    assert registry.resolve("production") == a and registry.history("production") == (a, b, a)
    with pytest.raises(ValueError):
        registry.move("production", b, expected=a)
    with pytest.raises(ValueError):
        registry.move("staging", b, expected=None)


def test_a_withdrawn_version_is_reported_before_a_conflict():
    registry, (a, b) = registry_with("a", "b")
    registry.move("production", a, expected=None)
    registry.move("production", b, expected=a)
    registry.rollback("production", expected=b)
    with pytest.raises(ValueError):
        registry.move("production", b, expected=b)


def test_a_withdrawal_leaves_the_other_aliases_where_they_are():
    registry, (a, b) = registry_with("a", "b")
    for alias in ("canary", "production"):
        registry.move(alias, a, expected=None)
        registry.move(alias, b, expected=a)
    registry.rollback("canary", expected=b)
    assert registry.resolve("production") == b
    with pytest.raises(ValueError):
        registry.move("production", b, expected=b)
    assert registry.rollback("production", expected=b) == a


def test_a_second_rollback_never_returns_to_the_bad_version():
    registry, (a, b, c) = registry_with("a", "b", "c")
    for new, old in ((a, None), (b, a), (c, b)):
        registry.move("production", new, expected=old)
    assert registry.rollback("production", expected=c) == b
    assert registry.rollback("production", expected=b) == a


def test_a_version_withdrawn_through_one_alias_is_skipped_by_the_others():
    registry, (a, b, c, d) = registry_with("a", "b", "c", "d")
    for new, old in ((b, None), (c, b)):
        registry.move("canary", new, expected=old)
    for new, old in ((a, None), (c, a), (d, c)):
        registry.move("production", new, expected=old)
    registry.rollback("canary", expected=c)
    assert registry.resolve("production") == d
    assert registry.rollback("production", expected=d) == a


def test_two_people_rolling_back_go_back_only_once():
    registry, (a, b, c) = registry_with("a", "b", "c")
    for new, old in ((a, None), (b, a), (c, b)):
        registry.move("production", new, expected=old)
    registry.rollback("production", expected=c)
    with pytest.raises(ConflictError):
        registry.rollback("production", expected=c)
    assert registry.resolve("production") == b


def test_rolling_back_an_alias_never_set_is_a_conflict():
    registry, (a,) = registry_with("a")
    with pytest.raises(ConflictError):
        registry.rollback("production", expected=a)


def test_a_rollback_without_an_earlier_version_changes_nothing():
    registry, (a,) = registry_with("a")
    registry.move("production", a, expected=None)
    with pytest.raises(LookupError):
        registry.rollback("production", expected=a)
    assert registry.history("production") == (a,)
    registry.move("staging", a, expected=None)  # not withdrawn


def test_a_rollback_with_only_withdrawn_versions_behind_it_changes_nothing():
    registry, (a, b, c) = registry_with("a", "b", "c")
    for alias, new, old in (("production", a, None), ("production", b, a), ("canary", c, None), ("canary", a, c)):
        registry.move(alias, new, expected=old)
    registry.rollback("canary", expected=a)
    with pytest.raises(LookupError):
        registry.rollback("production", expected=b)
    assert registry.history("production") == (a, b)
    registry.move("staging", b, expected=None)  # not withdrawn


def test_a_rollback_does_not_go_to_a_version_the_alias_never_had():
    registry, (_, b) = registry_with("a", "b")
    registry.move("production", b, expected=None)
    with pytest.raises(LookupError):
        registry.rollback("production", expected=b)


def test_stale_instances_lists_whoever_serves_something_else():
    loaded = {"gpu-2": "old", "gpu-0": "new", "gpu-1": None}
    assert stale_instances("new", loaded) == ("gpu-1", "gpu-2")
    assert stale_instances("new", {"gpu-0": "new"}) == () and stale_instances("new", {}) == ()


# ---------------------------------------------------------------- traffic
def test_bucket_follows_the_stated_recipe():
    raw = hashlib.sha256(b'["exp", "u1"]').digest()[:8]
    assert bucket("u1", "exp") == (int.from_bytes(raw, "big") >> 11) / 2**53


def test_digests_and_buckets_use_the_default_escapes_of_json_dumps():
    assert (
        bucket("Bình", "exp")
        == (int.from_bytes(hashlib.sha256(b'["exp", "B\\u00ecnh"]').digest()[:8], "big") >> 11) / 2**53
    )
    parts = bundle(thử=b"x")
    pairs = [[name, digest] for name, digest in part_digests(parts).items()]
    assert bundle_digest(parts) == hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


def test_buckets_are_uniform_and_do_not_mix_up_salt_and_user():
    values = [bucket(f"user-{i}", "exp") for i in range(20_000)]
    assert min(values) >= 0 and max(values) < 1 and stats.kstest(values, "uniform").pvalue > 0.001
    assert bucket("b:c", "a") != bucket("c", "a:b")


def test_a_larger_share_keeps_the_users_of_a_smaller_one():
    users = [f"user-{i}" for i in range(5000)]
    small = {u for u in users if in_canary(u, "exp", 0.05)}
    large = {u for u in users if in_canary(u, "exp", 0.2)}
    assert small < large and 0.03 < len(small) / 5000 < 0.07


def test_another_salt_picks_other_users():
    users = [f"user-{i}" for i in range(20_000)]
    first = {u for u in users if in_canary(u, "exp-1", 0.1)}
    second = {u for u in users if in_canary(u, "exp-2", 0.1)}
    assert 0.07 < len(first & second) / len(first) < 0.13


def test_the_ends_of_the_share():
    assert not in_canary("u", "s", 0.0) and in_canary("u", "s", 1.0)
    for bad in (-0.1, 1.1, math.nan):
        with pytest.raises(ValueError):
            in_canary("u", "s", bad)


def test_the_share_is_an_open_upper_bound():
    u = bucket("u", "s")
    assert not in_canary("u", "s", u) and in_canary("u", "s", u + 1e-9)


# ---------------------------------------------------------------- gate
def reference_z(wins, losses, n, margin):
    """Score statistic with the restricted maximum found numerically instead of by the quadratic."""

    def negative_log_likelihood(q):
        return -(
            wins * math.log(q) + losses * math.log(q + margin) + (n - wins - losses) * math.log(1 - 2 * q - margin)
        )

    q = optimize.minimize_scalar(
        negative_log_likelihood, bounds=(1e-12, (1 - margin) / 2 - 1e-12), method="bounded", options={"xatol": 1e-12}
    ).x
    return (wins - losses + n * margin) / math.sqrt(n * (2 * q + margin - margin**2))


@pytest.mark.parametrize("counts", [(30, 34, 1000, 0.02), (5, 20, 200, 0.05), (60, 40, 500, 0.01), (3, 3, 60, 0.1)])
def test_the_gate_matches_an_independent_score_test(counts):
    result = noninferiority_test(*counts)
    z = reference_z(*counts)
    assert result.z == pytest.approx(z, abs=1e-5) and result.p_value == pytest.approx(stats.norm.sf(z), abs=1e-5)
    assert result.difference == pytest.approx((counts[0] - counts[1]) / counts[2])


def test_no_disagreement_is_not_enough_on_a_small_set():
    # q = 0, so z = sqrt(n margin / (1 - margin))
    small, large = noninferiority_test(0, 0, 50, 0.02), noninferiority_test(0, 0, 400, 0.02)
    assert small.z == pytest.approx(math.sqrt(50 * 0.02 / 0.98)) and not small.passed and large.passed


def test_alpha_decides_who_passes():
    p = noninferiority_test(30, 34, 1000, 0.02).p_value
    assert noninferiority_test(30, 34, 1000, 0.02, alpha=p + 1e-6).passed
    assert not noninferiority_test(30, 34, 1000, 0.02, alpha=p - 1e-6).passed


def test_a_p_value_equal_to_alpha_passes():
    p = noninferiority_test(30, 34, 1000, 0.02).p_value
    assert noninferiority_test(30, 34, 1000, 0.02, alpha=p).passed


def test_a_version_worse_by_the_margin_passes_five_percent_of_the_time():
    counts = np.random.default_rng(0).multinomial(500, [0.04, 0.06, 0.90], 4000)
    passed = np.mean([noninferiority_test(int(wins), int(losses), 500, 0.02).passed for wins, losses, _ in counts])
    assert 0.035 < passed < 0.065


def test_the_gate_rejects_impossible_counts():
    for bad in [(-1, 0, 10, 0.1), (0, -1, 10, 0.1), (6, 5, 10, 0.1), (0, 0, 0, 0.1), (1, 1, 10, 0.0), (1, 1, 10, 1.0)]:
        with pytest.raises(ValueError):
            noninferiority_test(*bad)
    for alpha in (0.0, 1.0):
        with pytest.raises(ValueError):
            noninferiority_test(1, 1, 10, 0.1, alpha=alpha)


def test_every_question_may_be_a_disagreement():
    assert noninferiority_test(10, 0, 10, 0.1).passed and not noninferiority_test(0, 10, 10, 0.1).passed


def test_every_slice_must_pass():
    good, bad = (30, 30, 1000), (10, 60, 1000)
    passed, results = slice_gate({"code": good, "chat": good}, ["code", "chat"], 0.03)
    assert passed and results["code"] == noninferiority_test(30, 30, 1000, 0.03)
    passed, results = slice_gate({"code": good, "chat": bad}, ["code"], 0.03)
    assert not passed and results["code"].passed and not results["chat"].passed


def test_slices_use_the_given_alpha():
    counts = {"code": (30, 34, 1000)}  # p-value 0.026
    assert slice_gate(counts, ["code"], 0.02)[0] and not slice_gate(counts, ["code"], 0.02, 0.01)[0]


def test_slices_are_not_corrected_for_their_number():
    counts = {name: (30, 34, 1000) for name in ("code", "chat", "tools")}  # p-value 0.026 each
    assert slice_gate(counts, ["code"], 0.02)[0]


def test_a_slice_nobody_measured_blocks_the_release():
    for required in (["code", "chat"], []):
        with pytest.raises(ValueError):
            slice_gate({"code": (30, 30, 1000)}, required, 0.03)
    with pytest.raises(ValueError):
        slice_gate({"code": (0, 0, 0)}, ["code"], 0.03)


# ---------------------------------------------------------------- canary
def feed(test, labels):
    """Report one failure of a new user per label; return the decisions."""
    return [test.observe(f"u{i}", bool(label)) for i, label in enumerate(labels)]


def test_the_evidence_is_a_log_likelihood_ratio():
    test = CanaryTest(fraction=0.2, ratio=2.0)
    feed(test, [1, 0, 0])  # g = 0.4 / 1.2 = 1/3
    assert test.log_evidence == pytest.approx(math.log((1 / 3) / 0.2) + 2 * math.log((2 / 3) / 0.8))
    assert test.decision == "continue"


def test_failures_in_the_canary_roll_it_back_at_the_right_moment():
    # each canary failure multiplies the evidence by 5/3: 1.67^5 = 12.9 < 20 <= 1.67^6 = 21.4
    assert feed(CanaryTest(0.2, 2.0), [1] * 7) == ["continue"] * 5 + ["rollback"] * 2


def test_failures_elsewhere_promote_the_canary_at_the_right_moment():
    # each other failure multiplies it by 5/6: 0.833^16 = 0.054 > 0.05 >= 0.833^17 = 0.045
    assert feed(CanaryTest(0.2, 2.0), [0] * 18) == ["continue"] * 16 + ["promote"] * 2


def test_the_two_error_bounds_are_not_interchangeable():
    assert feed(CanaryTest(0.2, 2.0, alpha=0.2, beta=0.01), [1] * 4)[-1] == "rollback"  # 1.67^4 = 7.7 >= 5
    assert feed(CanaryTest(0.2, 2.0, alpha=0.01, beta=0.2), [0] * 9)[-1] == "promote"  # 0.833^9 = 0.19 <= 0.2
    assert feed(CanaryTest(0.2, 2.0, alpha=0.01, beta=0.2), [1] * 6)[-1] == "continue"


def test_evidence_equal_to_a_threshold_decides():
    # g = 1/2, so one canary failure doubles the evidence: 2 = 1 / alpha
    assert CanaryTest(0.25, 3.0, alpha=0.5).observe("u", True) == "rollback"
    # g = 3/4, so one other failure halves it: 1/2 = beta
    assert CanaryTest(0.5, 3.0, beta=0.5).observe("u", False) == "promote"


def test_the_thresholds_are_one_over_alpha_and_beta_alone():
    assert feed(CanaryTest(0.2, 2.0, alpha=0.1, beta=0.5), [1] * 4)[-1] == "continue"  # 1.67^4 = 7.7 < 10
    assert feed(CanaryTest(0.2, 2.0, alpha=0.5, beta=0.1), [0] * 9)[-1] == "continue"  # 0.833^9 = 0.19 > 0.1


def test_a_ratio_must_be_finite_and_above_one():
    for ratio in (1.0, 0.5, math.inf, math.nan):
        with pytest.raises(ValueError):
            CanaryTest(0.2, ratio)


def test_only_the_first_failure_of_a_user_counts():
    test = CanaryTest(0.2, 2.0)
    for _ in range(50):
        assert test.observe("loud", True) == "continue"
    assert test.log_evidence == pytest.approx(math.log(5 / 3))


def test_repeated_failures_outside_the_canary_count_once_too():
    test = CanaryTest(0.2, 2.0)
    for _ in range(50):
        assert test.observe("loud", False) == "continue"
    assert test.log_evidence == pytest.approx(math.log(5 / 6))


def test_a_decision_is_final():
    test = CanaryTest(0.2, 2.0)
    feed(test, [1] * 6)
    evidence = test.log_evidence
    assert test.observe("late", False) == "rollback" and test.log_evidence == evidence


def test_a_user_seen_before_gets_the_final_decision():
    test = CanaryTest(0.2, 2.0)
    feed(test, [1] * 6)
    assert test.observe("u0", True) == "rollback"


def test_nobody_is_added_after_the_decision():
    test = CanaryTest(0.2, 2.0)
    feed(test, [1] * 8)
    assert test.decision == "rollback" and test.seen == {f"u{i}" for i in range(6)}


def test_two_canaries_share_nothing():
    first, second = CanaryTest(0.2, 2.0), CanaryTest(0.2, 2.0)
    first.observe("u", True)
    assert second.log_evidence == 0 and second.seen == set()


@pytest.mark.parametrize(("share", "wrong"), [(0.1, "rollback"), (0.2 / 1.1, "promote")])
def test_wrong_decisions_stay_under_five_percent(share, wrong):
    # a harmless canary fails like the rest (share 0.1); one that fails twice as often has g = 0.2 / 1.1
    rng, decisions = np.random.default_rng(0), []
    for _ in range(1000):
        test = CanaryTest(0.1, 2.0)
        for user, label in enumerate(rng.random(1500) < share):
            if test.observe(f"u{user}", bool(label)) != "continue":
                break
        decisions.append(test.decision)
    assert 0.01 < decisions.count(wrong) / 1000 < 0.065 and decisions.count("continue") < 10


# ---------------------------------------------------------------- drift
def test_psi_on_two_bins_by_hand():
    # shares after smoothing: 9.5/20 and 10.5/20 against 4.5/10 and 5.5/10
    expected = (0.475 - 0.45) * math.log(0.475 / 0.45) + (0.525 - 0.55) * math.log(0.525 / 0.55)
    assert float(psi(np.array([9, 10]), np.array([4, 5]))) == pytest.approx(expected)


def test_psi_is_symmetric_and_finite_with_empty_bins():
    a, b = np.array([0, 50, 50]), np.array([40, 60, 0])
    assert float(psi(a, b)) == pytest.approx(float(psi(b, a))) and math.isfinite(float(psi(a, b)))
    assert float(psi(a, a)) == 0


def test_a_bin_that_is_empty_on_both_sides_stays_a_bin():
    reference, current = np.array([50, 0, 50]), np.array([9, 0, 1])
    result = drift_test(reference, current, 0.0, 0.05, 10, np.random.default_rng(0))
    assert result.psi == pytest.approx(float(psi(reference, current)))


def test_psi_works_row_by_row():
    rows = np.array([[10, 20, 30], [30, 20, 10]])
    one_by_one = [float(psi(np.array([5, 5, 5]), row)) for row in rows]
    assert psi(np.array([5, 5, 5]), rows).tolist() == pytest.approx(one_by_one)


def test_the_drift_p_value_agrees_with_the_chi_square_limit():
    rng = np.random.default_rng(0)
    reference, current = rng.multinomial(50_000, [0.1] * 10), rng.multinomial(2000, [0.1] * 10)
    result = drift_test(reference, current, 0.0, 0.05, 20_000, rng)
    limit = stats.chi2.sf(result.psi / (1 / 50_000 + 1 / 2000), 9)
    assert result.psi == pytest.approx(float(psi(reference, current)))
    assert result.p_value == pytest.approx(limit, abs=0.03)


def test_the_drift_p_value_follows_the_stated_draws():
    reference, current = np.array([500, 300, 200]), np.array([60, 25, 15])
    result = drift_test(reference, current, 0.0, 0.05, 300, np.random.default_rng(3))
    rng, shares = np.random.default_rng(3), (reference + current) / 1100
    a, b = rng.multinomial(1000, shares, 300), rng.multinomial(100, shares, 300)
    null = [float(psi(x, y)) for x, y in zip(a, b)]
    assert result.p_value == pytest.approx((1 + sum(value >= result.psi for value in null)) / 301)


def test_a_simulated_psi_equal_to_the_observed_one_counts():
    only = np.array([5, 0])  # every draw gives the same two histograms
    assert drift_test(only, only, 0.0, 0.05, 20, np.random.default_rng(0)).p_value == 1


def test_an_alarm_needs_both_size_and_evidence():
    def alarm(current, **changes):
        settings = {"min_psi": 0.02, "alpha": 0.05, "draws": 500, "rng": np.random.default_rng(0), **changes}
        return drift_test(np.array([50_000, 50_000]), np.array(current), **settings)

    noise, tiny, real = alarm([14, 6]), alarm([51_000, 49_000]), alarm([600, 400])
    assert noise.psi > 0.02 and noise.p_value > 0.05 and not noise.alarm
    assert tiny.psi < 0.02 and tiny.p_value < 0.05 and not tiny.alarm
    assert real.psi > 0.02 and real.alarm
    assert real.p_value == pytest.approx(1 / 501)
    assert not alarm([600, 400], alpha=0.001).alarm


def test_the_alarm_includes_both_limits():
    def run(min_psi, alpha):
        return drift_test(np.array([500, 500]), np.array([60, 40]), min_psi, alpha, 200, np.random.default_rng(0))

    found = run(0.0, 0.5)
    assert run(found.psi, found.p_value).alarm


def test_drift_rejects_histograms_it_cannot_compare():
    good, rng = np.array([5, 5]), np.random.default_rng(0)
    for bad in (np.array([5, 5, 5]), np.array([0, 0]), np.array([-1, 6]), np.array([[5, 5]])):
        with pytest.raises(ValueError):
            drift_test(good, bad, 0.0, 0.05, 10, rng)
    with pytest.raises(ValueError):
        drift_test(np.array([5]), np.array([5]), 0.0, 0.05, 10, rng)
    with pytest.raises(ValueError):
        drift_test(good, good, 0.0, 0.05, 0, rng)
    for alpha in (0.0, 1.0, 5.0):
        with pytest.raises(ValueError):
            drift_test(good, good, 0.0, alpha, 10, rng)
    for min_psi in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            drift_test(good, good, min_psi, 0.05, 10, rng)


def test_drift_checks_the_reference_too():
    good, rng = np.array([5, 5]), np.random.default_rng(0)
    for bad in (np.array([0, 0]), np.array([-1, 6])):
        with pytest.raises(ValueError):
            drift_test(bad, good, 0.0, 0.05, 10, rng)
    with pytest.raises(ValueError):
        drift_test(np.array([[5, 5]]), np.array([[5, 5]]), 0.0, 0.05, 10, rng)


def test_inputs_are_not_changed():
    parts, a, b = bundle(), np.array([5, 9]), np.array([7, 2])
    before = dict(parts)
    Registry().register(parts, {})
    drift_test(a, b, 0.0, 0.05, 10, np.random.default_rng(0))
    assert parts == before and a.tolist() == [5, 9] and b.tolist() == [7, 2]
