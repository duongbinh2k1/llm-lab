import hashlib
import json
import math
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest
from run_tracker import (
    Record,
    RunLog,
    RunResult,
    RunSpec,
    TrainingFailed,
    active_seconds,
    canonical_json,
    comparison_table,
    config_hash,
    confirm,
    effective_curve,
    encode_record,
    estimate_noise,
    expected_best,
    group_id,
    missing_steps,
    read_log,
    successive_halving,
)


class FakeClock:
    def __init__(self, start=100.0):
        self.time = start

    def __call__(self):
        return self.time


def result(group, seed, loss, protocol="val-1", steps=100):
    return RunResult(group, seed, protocol, steps, loss)


def start(attempt, step, time_s=0.0):
    return Record(attempt, step, time_s, None)


def logged(attempt, step, loss, time_s=0.0):
    return Record(attempt, step, time_s, {"loss": loss})


SPEC = RunSpec("abc123", None, {"lr": 0.01, "model": {"d": 64}}, "data-1", "image-1", 0)


# ---------------------------------------------------------------- identity
def test_canonical_json_is_one_exact_text():
    value = {"b": [1, 2.5, None, True], "a": {"z": "tiếng Việt", "y": 1e-05}}
    assert canonical_json(value) == '{"a":{"y":1e-05,"z":"tiếng Việt"},"b":[1,2.5,null,true]}'


def test_canonical_json_ignores_key_order_at_every_level():
    a = {"x": 1, "deep": [{"p": 1, "q": 2}]}
    b = {"deep": [{"q": 2, "p": 1}], "x": 1}
    assert canonical_json(a) == canonical_json(b)


def test_canonical_json_keeps_types_apart():
    texts = {canonical_json({"v": v}) for v in (1, 1.0, "1", True, None, [1])}
    assert len(texts) == 6


@pytest.mark.parametrize("bad", [math.nan, math.inf, {1: "a"}, {"a": [{"b": -math.inf}]}, {"a": {1, 2}}])
def test_canonical_json_rejects_what_json_cannot_hold(bad):
    with pytest.raises(ValueError):
        canonical_json(bad)


def test_a_nested_mapping_that_json_cannot_write_is_a_value_error():
    with pytest.raises(ValueError):
        canonical_json({"model": MappingProxyType({"d": 64})})


def test_config_hash_is_the_sha256_of_the_canonical_text():
    expected = hashlib.sha256('{"lr":0.01,"tên":"thử"}'.encode()).hexdigest()
    assert config_hash({"tên": "thử", "lr": 0.01}) == expected


def test_config_hash_leaves_out_volatile_settings():
    base = {"lr": 0.01}
    noisy = {"run_name": "try-7", "lr": 0.01, "output_dir": "/tmp/x", "log_every": 5}
    assert config_hash(noisy) == config_hash(base)


def test_config_hash_ignores_only_listed_top_level_keys():
    assert config_hash({"lr": 1, "note": "a"}) != config_hash({"lr": 1})
    assert config_hash({"lr": 1, "note": "a"}, ignore={"note"}) == config_hash({"lr": 1})
    assert config_hash({"m": {"output_dir": "a"}}) != config_hash({"m": {"output_dir": "b"}})
    assert config_hash({"output_dir": "a"}, ignore=()) != config_hash({"output_dir": "b"}, ignore=())


def test_an_ignored_setting_may_hold_anything():
    assert config_hash({"lr": 1, "output_dir": {1, 2}}) == config_hash({"lr": 1})


def test_group_id_follows_the_stated_recipe():
    inner = hashlib.sha256(b'{"lr":0.01,"model":{"d":64}}').hexdigest()
    text = json.dumps(["abc123", None, inner, "data-1", "image-1"], separators=(",", ":"))
    assert group_id(SPEC) == hashlib.sha256(text.encode()).hexdigest()


def test_group_id_joins_seeds_and_separates_everything_else():
    assert group_id(replace(SPEC, seed=9)) == group_id(SPEC)
    assert group_id(replace(SPEC, config={**SPEC.config, "run_name": "x"})) == group_id(SPEC)
    others = [
        replace(SPEC, commit="abc124"),
        replace(SPEC, patch="p1"),
        replace(SPEC, config={"lr": 0.02, "model": {"d": 64}}),
        replace(SPEC, data="data-2"),
        replace(SPEC, environment="image-2"),
    ]
    assert len({group_id(spec) for spec in [SPEC, *others]}) == 6


# ---------------------------------------------------------------- the log file
def test_a_new_log_starts_with_a_start_record(tmp_path):
    path, clock = tmp_path / "log.jsonl", FakeClock()
    log = RunLog(path, 0, clock)
    clock.time = 101.5
    log.log(10, {"loss": 2.0, "lr": 0.1})
    assert read_log(path) == [Record(1, 0, 100.0, None), Record(1, 10, 101.5, {"loss": 2.0, "lr": 0.1})]


def test_read_log_of_a_missing_file_is_empty(tmp_path):
    assert read_log(tmp_path / "none.jsonl") == []


def test_values_that_are_not_finite_survive_the_file(tmp_path):
    log = RunLog(tmp_path / "log", 0, FakeClock())
    log.log(1, {"loss": math.nan, "grad": math.inf, "x": -math.inf})
    metrics = read_log(tmp_path / "log")[-1].metrics
    assert math.isnan(metrics["loss"]) and metrics["grad"] == math.inf and metrics["x"] == -math.inf


def test_a_float32_metric_is_an_ordinary_number(tmp_path):
    RunLog(tmp_path / "l", 0, FakeClock()).log(1, {"loss": np.float32(2)})
    assert read_log(tmp_path / "l")[-1].metrics == {"loss": 2.0}


def test_only_a_newline_ends_a_line(tmp_path):
    path = tmp_path / "log"
    RunLog(path, 0, FakeClock()).log(1, {"a\u2028b\x85c": 3.0})
    assert read_log(path)[-1].metrics == {"a\u2028b\x85c": 3.0}


@pytest.mark.parametrize("lost", [1, 5, 30])
def test_a_torn_last_line_is_left_out_whatever_was_cut(tmp_path, lost):
    path = tmp_path / "log"
    log = RunLog(path, 0, FakeClock())
    log.log(1, {"loss": 3.0})
    log.log(2, {"loss": 2.0})
    data = path.read_bytes()[:-lost]  # lost = 1 removes only the newline: the line still parses
    path.write_bytes(data)
    assert [record.step for record in read_log(path)] == [0, 1]
    assert path.read_bytes() == data


def test_a_line_cut_inside_a_character_is_left_out(tmp_path):
    path = tmp_path / "log"
    RunLog(path, 0, FakeClock()).log(1, {"loss": 3.0})
    path.write_bytes(path.read_bytes() + '{"tê'.encode()[:-1])
    assert len(read_log(path)) == 2


def test_a_damaged_line_before_the_end_is_an_error(tmp_path):
    path = tmp_path / "log"
    RunLog(path, 0, FakeClock()).log(1, {"loss": 3.0})
    path.write_bytes(b'{"attempt": 1, "st\n' + path.read_bytes())
    with pytest.raises(ValueError):
        read_log(path)


def test_a_damaged_last_line_with_its_newline_is_an_error(tmp_path):
    path = tmp_path / "log"
    RunLog(path, 0, FakeClock())
    path.write_bytes(path.read_bytes() + b"garbage\n")
    with pytest.raises(ValueError):
        read_log(path)


def test_an_empty_line_before_the_end_is_an_error(tmp_path):
    path = tmp_path / "log"
    RunLog(path, 0, FakeClock())
    path.write_bytes(path.read_bytes() + b"\n" + path.read_bytes())
    with pytest.raises(ValueError):
        read_log(path)


def test_a_number_out_of_range_is_a_damaged_line(tmp_path):
    path = tmp_path / "log"
    path.write_bytes(b'{"attempt":1e999,"step":1,"time_s":1,"metrics":null}\n')
    with pytest.raises(ValueError):
        read_log(path)


def test_resuming_cuts_the_torn_line_and_keeps_every_complete_byte(tmp_path):
    path = tmp_path / "log"
    log = RunLog(path, 0, FakeClock())
    log.log(10, {"loss": 3.0})
    complete = path.read_bytes()
    path.write_bytes(complete + b'{"attempt":1,"step":20,"ti')
    again = RunLog(path, 10, FakeClock(500.0))
    again.log(20, {"loss": 2.0})
    assert path.read_bytes().startswith(complete)
    assert [(r.attempt, r.step, r.time_s) for r in read_log(path)] == [
        (1, 0, 100.0),
        (1, 10, 100.0),
        (2, 10, 500.0),
        (2, 20, 500.0),
    ]


def test_complete_lines_keep_their_bytes_whatever_wrote_them(tmp_path):
    path = tmp_path / "log"
    line = b'{"attempt": 1, "step": 0, "time_s": 5, "metrics": null}\n'
    path.write_bytes(line + b'{"att')
    RunLog(path, 0, FakeClock())
    assert path.read_bytes().startswith(line) and len(read_log(path)) == 2


def test_a_first_line_that_was_torn_leaves_an_empty_log(tmp_path):
    path = tmp_path / "log"
    path.write_bytes(b'{"attempt":1')
    RunLog(path, 0, FakeClock())
    assert read_log(path) == [Record(1, 0, 100.0, None)]


def test_attempts_are_numbered_from_the_highest(tmp_path):
    path = tmp_path / "log"
    for _ in range(3):
        RunLog(path, 0, FakeClock())
    assert [record.attempt for record in read_log(path)] == [1, 2, 3]


def test_the_attempt_number_follows_the_highest_not_the_last(tmp_path):
    path = tmp_path / "log"
    path.write_bytes(encode_record(start(3, 0)) + encode_record(start(2, 0)))
    assert RunLog(path, 0, FakeClock()).attempt == 4


def test_steps_must_increase_within_an_attempt(tmp_path):
    path = tmp_path / "log"
    RunLog(path, 0, FakeClock()).log(10, {"loss": 1.0})
    log = RunLog(path, 5, FakeClock())
    log.log(8, {"loss": 1.0})
    before = path.read_bytes()
    for step in (8, 5, 3):
        with pytest.raises(ValueError):
            log.log(step, {"loss": 1.0})
    assert path.read_bytes() == before
    log.log(9, {"loss": 1.0})


def test_a_refused_step_does_not_move_the_last_step(tmp_path):
    log = RunLog(tmp_path / "log", 0, FakeClock())
    log.log(8, {"loss": 1.0})
    for step in (3, 5, 8):
        with pytest.raises(ValueError):
            log.log(step, {"loss": 1.0})
    assert log.last_step == 8


def test_the_first_step_must_pass_the_checkpoint(tmp_path):
    path = tmp_path / "log"
    RunLog(path, 0, FakeClock()).log(10, {"loss": 1.0})
    with pytest.raises(ValueError):
        RunLog(path, 10, FakeClock()).log(10, {"loss": 1.0})


def test_resuming_without_the_log_or_from_a_negative_step_writes_nothing(tmp_path):
    path = tmp_path / "log"
    for step in (5, -1):
        with pytest.raises(ValueError):
            RunLog(path, step, FakeClock())
    assert not path.exists()


def test_a_refused_resume_leaves_a_torn_file_as_it_was(tmp_path):
    path = tmp_path / "log"
    path.write_bytes(b'{"attempt":1')
    for step in (5, -1):
        with pytest.raises(ValueError):
            RunLog(path, step, FakeClock())
    assert path.read_bytes() == b'{"attempt":1'


def test_a_damaged_log_is_refused_and_left_as_it_was(tmp_path):
    path = tmp_path / "log"
    path.write_bytes(b'garbage\n{"attempt":1')
    with pytest.raises(ValueError):
        RunLog(path, 0, FakeClock())
    assert path.read_bytes() == b'garbage\n{"attempt":1'


# ---------------------------------------------------------------- reading a curve
def test_a_resumed_run_has_one_value_per_step():
    records = [start(1, 0), logged(1, 10, 3.0), logged(1, 20, 2.0), logged(1, 30, 1.5)]
    records += [start(2, 20), logged(2, 30, 1.4), logged(2, 40, 1.2)]
    assert effective_curve(records, "loss") == {10: 3.0, 20: 2.0, 30: 1.4, 40: 1.2}


def test_work_lost_in_a_crash_does_not_stay_in_the_curve():
    records = [start(1, 0), logged(1, 10, 3.0), logged(1, 20, 2.0), logged(1, 30, 1.5), start(2, 10)]
    assert effective_curve(records, "loss") == {10: 3.0}
    records += [logged(2, 15, 2.5), start(3, 0), logged(3, 5, 4.0)]
    assert effective_curve(records, "loss") == {5: 4.0}


def test_a_curve_skips_records_without_the_metric():
    records = [start(1, 0), logged(1, 10, 3.0), Record(1, 20, 0.0, {"accuracy": 0.5})]
    assert effective_curve(records, "accuracy") == {20: 0.5} and effective_curve([], "loss") == {}


def test_a_curve_keeps_zero_and_values_that_are_not_finite():
    curve = effective_curve([start(1, 0), logged(1, 1, 0.0), logged(1, 2, math.inf)], "loss")
    assert curve == {1: 0.0, 2: math.inf}


def test_a_curve_is_in_order_of_step():
    records = [start(1, 0), logged(1, 10, 3.0), logged(1, 20, 2.0), start(2, 10), logged(2, 15, 1.0)]
    assert list(effective_curve(records, "loss")) == [10, 15]


def test_missing_steps_lists_the_gaps():
    curve = {10: 1.0, 15: 1.0, 40: 1.0}
    assert missing_steps(curve, 10, 45) == [20, 30]
    assert missing_steps(curve, 10, 50) == [20, 30, 50] and missing_steps({}, 10, 9) == []


def test_missing_steps_needs_a_positive_interval():
    for every in (0, -5):
        with pytest.raises(ValueError):
            missing_steps({}, every, 10)


def test_active_seconds_leaves_out_the_wait_between_attempts():
    records = [start(1, 0, 100.0), logged(1, 10, 1.0, 130.0), logged(1, 20, 1.0, 160.0)]
    records += [start(2, 10, 1000.0), logged(2, 20, 1.0, 1031.0), start(3, 20, 5000.0)]
    assert active_seconds(records) == pytest.approx(91.0) and active_seconds([]) == 0


# ---------------------------------------------------------------- comparing
def test_the_table_ranks_groups_by_mean_loss():
    rows = comparison_table([result("a", 0, 2.0), result("b", 0, 1.0), result("a", 1, 2.4), result("b", 1, 1.6)])
    assert [(row.group, row.finished, row.failed) for row in rows] == [("b", 2, 0), ("a", 2, 0)]
    assert [row.mean for row in rows] == pytest.approx([1.3, 2.2])
    assert [row.sd for row in rows] == pytest.approx([0.6 / math.sqrt(2), 0.4 / math.sqrt(2)])


def test_a_mean_loss_of_zero_ranks_first():
    assert [row.group for row in comparison_table([result("a", 0, 1.0), result("b", 0, 0.0)])] == ["b", "a"]


def test_a_single_seed_has_no_standard_deviation():
    (row,) = comparison_table([result("a", 3, 2.0)])
    assert (row.mean, row.sd, row.finished) == (2.0, None, 1)


def test_ties_are_broken_by_group_name():
    rows = comparison_table([result("b", 0, 1.0), result("c", 0, 1.0), result("a", 0, 1.0)])
    assert [row.group for row in rows] == ["a", "b", "c"]


@pytest.mark.parametrize("failure", [None, math.nan, math.inf])
def test_a_group_with_a_failed_seed_is_not_ranked_by_its_survivors(failure):
    rows = comparison_table([result("z", 0, 0.1), result("z", 1, failure), result("a", 0, None), result("m", 0, 5.0)])
    assert [(row.group, row.finished, row.failed, row.mean, row.sd) for row in rows] == [
        ("m", 1, 0, 5.0, None),
        ("a", 0, 1, None, None),
        ("z", 1, 1, None, None),
    ]


def test_groups_with_failures_are_ordered_by_name_only():
    rows = comparison_table([result("b", 0, None), result("a", 0, None), result("a", 1, None), result("m", 0, 1.0)])
    assert [row.group for row in rows] == ["m", "a", "b"]


def test_runs_that_cannot_be_compared_are_an_error():
    a = result("a", 0, 1.0)
    for other in (result("b", 0, 1.0, protocol="val-2"), result("b", 0, 1.0, steps=200), result("a", 0, 2.0)):
        with pytest.raises(ValueError):
            comparison_table([a, other])
    with pytest.raises(ValueError):
        comparison_table([])


def test_expected_best_has_its_known_values():
    known = [0.0, 1 / math.sqrt(math.pi), 1.5 / math.sqrt(math.pi)]
    assert [expected_best(k) for k in (1, 2, 3)] == pytest.approx(known, abs=1e-6)
    sample = np.random.default_rng(0).standard_normal((40_000, 50)).max(axis=1)
    assert expected_best(50) == pytest.approx(sample.mean(), abs=0.015)
    with pytest.raises(ValueError):
        expected_best(0)


def test_estimate_noise_on_a_table_small_enough_for_hand():
    noise = estimate_noise(np.array([[1.0, 3.0], [5.0, 7.0]]), 2)
    # row variances 2 and 2; row means 2 and 6, variance 8, minus 2 / 2
    assert noise.seed_sd**2 == pytest.approx(2) and noise.config_sd**2 == pytest.approx(7)
    assert noise.optimism == pytest.approx(2 / 3 / math.sqrt(math.pi))


def test_a_negative_spread_between_configurations_counts_as_zero():
    noise = estimate_noise(np.array([[0.0, 2.0], [2.0, 0.0]]), 3)
    assert noise.config_sd == 0 and noise.optimism == pytest.approx(1.5 / math.sqrt(math.pi) * math.sqrt(2))


def test_equal_losses_have_no_optimism():
    noise = estimate_noise(np.ones((3, 4)), 5)
    assert (noise.seed_sd, noise.config_sd, noise.optimism) == (0, 0, 0)


def test_predicted_optimism_agrees_with_simulated_searches():
    rng = np.random.default_rng(1)
    truth = 0.5 * rng.standard_normal((20_000, 16))
    seen = truth + 1.0 * rng.standard_normal(truth.shape)
    best = seen.argmin(axis=1)[:, None]
    simulated = (np.take_along_axis(truth, best, 1) - np.take_along_axis(seen, best, 1)).mean()
    table = 0.5 * rng.standard_normal((3000, 1)) + rng.standard_normal((3000, 6))
    assert estimate_noise(table, 16).optimism == pytest.approx(simulated, rel=0.05)


def test_estimate_noise_rejects_tables_it_cannot_split():
    for bad in (np.ones(4), np.ones((1, 4)), np.ones((4, 1)), np.array([[1.0, np.nan], [1.0, 2.0]])):
        with pytest.raises(ValueError):
            estimate_noise(bad, 2)


def test_estimate_noise_rejects_an_infinite_loss():
    with pytest.raises(ValueError):
        estimate_noise(np.array([[1.0, np.inf], [1.0, 2.0]]), 2)


def test_confirm_reports_the_winner_on_fresh_seeds_only():
    search = [result("a", 0, 1.0), result("b", 0, 0.5), result("b", 1, 2.0), result("c", 0, math.nan)]
    fresh = [result("b", 7, 1.0), result("a", 7, 0.1), result("b", 8, 1.4), result("b", 9, 1.2)]
    found = confirm(search, fresh)
    assert (found.group, found.search_loss) == ("b", 0.5)
    assert found.fresh_mean == pytest.approx(1.2) and found.fresh_se == pytest.approx(0.2 / math.sqrt(3))


def test_confirm_breaks_ties_by_group_name():
    search = [result("b", 0, 0.5), result("a", 1, 0.5)]
    assert confirm(search, [result(g, s, 1.0) for g in "ab" for s in (5, 6)]).group == "a"


def test_confirm_refuses_a_search_whose_runs_cannot_be_compared():
    fresh = [result(group, seed, 1.0) for group in "ab" for seed in (7, 8)]
    for other in (result("b", 0, 0.5, protocol="val-2"), result("b", 0, 0.5, steps=20)):
        with pytest.raises(ValueError):
            confirm([result("a", 0, 1.0), other], fresh)
    with pytest.raises(ValueError):
        confirm([result("a", 0, 1.0)], [result("a", seed, 1.0, steps=20) for seed in (7, 8)])


def test_a_search_seed_listed_twice_is_refused():
    with pytest.raises(ValueError):
        confirm([result("a", 0, 1.0), result("a", 0, 2.0)], [result("a", seed, 1.0) for seed in (7, 8)])


def test_a_run_that_is_not_finite_cannot_win_the_search():
    fresh = [result(group, seed, 1.0) for group in "ab" for seed in (7, 8)]
    assert confirm([result("a", 0, -math.inf), result("b", 0, 2.0)], fresh).group == "b"


def test_only_the_winners_own_search_seeds_are_used_up():
    search = [result("a", 0, 1.0), result("b", 1, 2.0), result("a", 5, None)]
    assert confirm(search, [result("a", 1, 1.0), result("a", 2, 1.0)]).fresh_mean == 1.0
    with pytest.raises(ValueError):
        confirm(search, [result("a", 5, 1.0), result("a", 2, 1.0)])


def test_confirm_refuses_evidence_that_is_not_fresh_or_not_complete():
    search = [result("a", 0, 1.0), result("a", 1, 3.0)]
    for fresh in (
        [result("a", 1, 1.0), result("a", 2, 1.0)],
        [result("a", 2, 1.0)],
        [result("b", 2, 1.0), result("b", 3, 1.0)],
        [],
        [result("a", 2, 1.0), result("a", 3, 1.0), result("a", 4, None)],
    ):
        with pytest.raises(ValueError):
            confirm(search, fresh)
    with pytest.raises(ValueError):
        confirm([result("a", 0, None)], [result("a", 2, 1.0), result("a", 3, 1.0)])


def test_confirm_refuses_fresh_runs_that_cannot_be_averaged():
    search = [result("a", 0, 1.0)]
    good = result("a", 1, 2.0)
    for other in (good, result("a", 2, 2.0, protocol="val-2"), result("a", 2, 2.0, steps=50)):
        with pytest.raises(ValueError):
            confirm(search, [good, result("a", 3, 2.0), other])


def test_fresh_runs_may_use_another_protocol_than_the_search():
    fresh = [result("a", seed, 3.0, protocol="test-1") for seed in (1, 2)]
    assert confirm([result("a", 0, 1.0)], fresh).fresh_mean == 3.0


def test_fresh_runs_of_other_groups_are_not_looked_at():
    others = [result("b", 0, None), result("b", 1, 0.1, protocol="val-2"), result("b", 1, 0.1, steps=7)]
    found = confirm([result("a", 0, 1.0), result("b", 0, 2.0)], [*others, result("a", 1, 3.0), result("a", 2, 3.0)])
    assert (found.group, found.fresh_mean) == ("a", 3.0)


# ---------------------------------------------------------------- successive halving
class Curves:
    """A training function that plays back losses[run][steps] and records its calls."""

    def __init__(self, losses):
        self.losses, self.calls = losses, []

    def __call__(self, run, steps):
        self.calls.append((run, steps))
        loss = self.losses[run][steps]
        if isinstance(loss, Exception):
            raise loss
        return loss


def flat(**losses):
    return Curves({run: dict.fromkeys((10, 20, 30, 90), loss) for run, loss in losses.items()})


def test_halving_keeps_a_third_and_counts_each_step_once():
    train = flat(**{name: float(i) for i, name in enumerate("ihgfedcba")})
    found = successive_halving(list("abcdefghi"), train, 10, 3, 3)
    assert (found.winner, found.loss) == ("i", 0.0)
    assert [(rung.steps, list(rung.losses)) for rung in found.rungs] == [
        (10, list("abcdefghi")),
        (30, list("ghi")),
        (90, ["i"]),
    ]
    assert found.total_steps == 9 * 10 + 3 * 20 + 1 * 60
    assert train.calls == [(run, 10) for run in "abcdefghi"] + [(run, 30) for run in "ghi"] + [("i", 90)]


def test_the_number_kept_is_rounded_down():
    found = successive_halving(list("abcde"), flat(a=1.0, b=2.0, c=3.0, d=4.0, e=5.0), 10, 3, 2)
    assert list(found.rungs[1].losses) == ["a"]


def test_the_reported_loss_is_the_one_at_the_last_rung():
    found = successive_halving(["a"], Curves({"a": {10: 1.0, 20: 1.5}}), 10, 2, 2)
    assert found.loss == 1.5


def test_halving_drops_a_slow_starter_that_would_have_won():
    train = Curves({"fast": {10: 1.0, 20: 0.9}, "slow": {10: 2.0, 20: 0.1}})
    found = successive_halving(["slow", "fast"], train, 10, 2, 2)
    assert found.winner == "fast" and found.rungs[0].losses == {"slow": 2.0, "fast": 1.0}


def test_halving_breaks_ties_by_the_given_order():
    found = successive_halving(["c", "a", "b", "d"], flat(a=1.0, b=1.0, c=1.0, d=1.0), 10, 3, 2)
    assert found.winner == "c" and list(found.rungs[1].losses) == ["c"]


def test_halving_always_keeps_one_run():
    found = successive_halving(["a", "b"], flat(a=2.0, b=1.0), 10, 3, 3)
    assert [len(rung.losses) for rung in found.rungs] == [2, 1, 1] and found.total_steps == 2 * 10 + 20 + 60


def test_failed_runs_never_go_on_even_when_places_are_free():
    curves = {
        "a": {10: math.nan},
        "b": {10: TrainingFailed("out of memory")},
        "c": {10: 5.0, 20: 4.0},
        "d": {10: -math.inf},
    }
    found = successive_halving(list("abcd"), Curves(curves), 10, 2, 2)
    assert found.rungs[0].losses == {"a": None, "b": None, "c": 5.0, "d": None}
    assert found.rungs[1].losses == {"c": 4.0} and found.total_steps == 4 * 10 + 10


def test_the_quota_counts_failed_runs_as_scored():
    curves = {name: {10: loss, 20: loss} for name, loss in zip("abcdef", [1.0, 2.0, 3.0, math.nan, 4.0, math.inf])}
    found = successive_halving(list("abcdef"), Curves(curves), 10, 2, 2)
    assert list(found.rungs[1].losses) == ["a", "b", "c"]


def test_the_quota_follows_the_runs_scored_at_the_rung_not_the_runs_at_the_start():
    curves = {name: {10: math.nan} for name in "cdefgh"}
    curves |= {"a": {10: 1.0, 20: 1.0, 40: 1.0}, "b": {10: 2.0, 20: 2.0, 40: 2.0}}
    found = successive_halving(list("abcdefgh"), Curves(curves), 10, 2, 3)
    assert [list(rung.losses) for rung in found.rungs[1:]] == [["a", "b"], ["a"]]


def test_a_failed_run_is_charged_up_to_the_rung():
    curves = {name: {10: loss} for name, loss in zip("abcd", [1.0, 2.0, 3.0, 4.0])}
    curves["a"][20], curves["b"][20] = 1.0, TrainingFailed("at step 11")
    assert successive_halving(list("abcd"), Curves(curves), 10, 2, 2).total_steps == 4 * 10 + 2 * 10


def test_a_rung_where_everything_failed_is_an_error():
    train = flat(a=math.nan, b=math.nan)
    with pytest.raises(RuntimeError):
        successive_halving(["a", "b"], train, 10, 2, 2)
    assert len(train.calls) == 2


def test_unexpected_errors_of_the_training_function_are_not_hidden():
    with pytest.raises(KeyError):
        successive_halving(["a"], Curves({}), 10, 2, 1)


def test_halving_rejects_a_search_that_cannot_work():
    train = flat(a=1.0, b=1.0)
    for args in (([], 10, 2, 1), (["a", "a"], 10, 2, 1), (["a"], 0, 2, 1), (["a"], 10, 1, 1), (["a"], 10, 2, 0)):
        runs, first_steps, eta, rungs = args
        with pytest.raises(ValueError):
            successive_halving(runs, train, first_steps, eta, rungs)
    assert train.calls == []


def test_inputs_are_not_changed():
    config = {"b": [1, {"z": 1, "a": 2}], "run_name": "x"}
    runs, table = ["b", "a"], np.array([[2.0, 1.0], [4.0, 3.0]])
    config_hash(config)
    successive_halving(runs, flat(a=1.0, b=2.0), 10, 2, 2)
    estimate_noise(table, 2)
    assert list(config) == ["b", "run_name"] and list(config["b"][1]) == ["z", "a"] and runs == ["b", "a"]
    assert table.tolist() == [[2.0, 1.0], [4.0, 3.0]]
