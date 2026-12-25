from __future__ import annotations

import copy
import random
from fractions import Fraction

import pytest
from claim_checker import (
    Arm,
    Effect,
    Interval,
    SpeedupRow,
    common_part,
    contradicted_speedups,
    exact,
    isolated_effects,
    mcnemar_p,
    paired_p_range,
    possible_counts,
    printed_interval,
    quotient,
    suspects,
)
from scipy import stats

F = Fraction


def span(low: str, high: str) -> Interval:
    return Interval(F(low), F(high))


# --- printed_interval ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "low", "high"),
    [
        ("14.1", "14.05", "14.15"),
        ("7.52", "7.515", "7.525"),
        ("2", "1.5", "2.5"),
        ("0.112", "0.1115", "0.1125"),
        ("-0.5", "-0.55", "-0.45"),
        ("+3.0", "2.95", "3.05"),
        ("16400", "16399.5", "16400.5"),
    ],
)
def test_a_printed_number_is_half_a_unit_wide_on_each_side(text: str, low: str, high: str) -> None:
    assert printed_interval(text) == span(low, high)


def test_trailing_zeros_carry_precision() -> None:
    assert printed_interval("7") == span("6.5", "7.5")
    assert printed_interval("7.0") == span("6.95", "7.05")
    assert printed_interval("7.00") == span("6.995", "7.005")


def test_the_interval_is_exact_not_a_rounded_float() -> None:
    interval = printed_interval("0.1")
    assert interval.low == F(1, 20) and interval.high == F(3, 20), "0.1 must be read as 1/10, not as a float"


@pytest.mark.parametrize(
    "text", ["", " 7.5", "7.5 ", "7,5", "7.", ".5", "1e3", "45.1%", "nan", "1/3", "1_000", "7.5\n"]
)
def test_other_texts_are_refused(text: str) -> None:
    with pytest.raises(ValueError):
        printed_interval(text)


# --- quotient -----------------------------------------------------------------------------------------------------


def test_quotient_of_the_speculative_sampling_row() -> None:
    result = quotient(printed_interval("14.1"), printed_interval("7.52"))
    assert result == Interval(F("14.05") / F("7.525"), F("14.15") / F("7.515"))


def test_quotient_of_exact_numbers_is_exact() -> None:
    assert quotient(exact(1), exact(3)) == Interval(F(1, 3), F(1, 3))


def test_quotient_with_a_negative_or_mixed_numerator() -> None:
    assert quotient(span("-2", "-1"), span("1", "4")) == span("-2", "-1/4")
    assert quotient(span("-2", "6"), span("2", "4")) == span("-1", "3")


def test_quotient_contains_every_sampled_ratio_and_reaches_both_ends() -> None:
    rng = random.Random(0)
    for _ in range(200):
        a, b = sorted(F(rng.randint(-50, 50), 7) for _ in range(2))
        c, d = sorted(F(rng.randint(1, 50), 7) for _ in range(2))
        result = quotient(Interval(a, b), Interval(c, d))
        ratios = [x / y for x in (a, (a + b) / 2, b) for y in (c, (c + d) / 2, d)]
        assert min(ratios) == result.low and max(ratios) == result.high


@pytest.mark.parametrize("denominator", [span("0", "1"), span("-1", "2"), span("-2", "-1")])
def test_quotient_needs_a_positive_denominator(denominator: Interval) -> None:
    with pytest.raises(ValueError):
        quotient(exact(1), denominator)


# --- common_part --------------------------------------------------------------------------------------------------


def test_common_part_of_overlapping_intervals() -> None:
    assert common_part([span("0", "3"), span("1", "5"), span("2", "4")]) == span("2", "3")
    assert common_part([span("1", "2")]) == span("1", "2")


def test_touching_intervals_share_one_value() -> None:
    assert common_part([span("0", "1"), span("1", "2")]) == exact(1)


def test_no_common_part() -> None:
    assert common_part([span("0", "1"), span("1.01", "2")]) is None


def test_a_chain_of_overlaps_need_not_have_a_common_part() -> None:
    assert common_part([span("0", "2"), span("1", "4"), span("3", "5")]) is None


def test_common_part_of_nothing() -> None:
    with pytest.raises(ValueError):
        common_part([])


# --- contradicted_speedups ----------------------------------------------------------------------------------------

PAPER_ROWS = [
    SpeedupRow("XSum, nucleus", "7.52", "1.92"),
    SpeedupRow("XSum, greedy", "7.00", "2.01"),
    SpeedupRow("HumanEval, nucleus", "5.73", "2.46"),
]


def test_only_one_row_of_the_paper_contradicts_itself() -> None:
    assert contradicted_speedups("14.1", PAPER_ROWS) == ["XSum, nucleus"]


def test_a_coarse_speedup_cannot_be_contradicted_by_the_same_row() -> None:
    assert contradicted_speedups("14.1", [SpeedupRow("coarse", "7.52", "2")]) == []


def test_rounding_of_the_baseline_counts_too() -> None:
    # 10 / 5.0 = 2.0, and 2.09 is reachable only because "10" may stand for 10.5
    row = [SpeedupRow("a", "5.0", "2.09")]
    assert contradicted_speedups("10", row) == []
    assert contradicted_speedups("10.0", row) == ["a"]


def test_a_row_that_only_touches_the_printed_speedup_is_possible() -> None:
    # 16.275 / 4.65 = 3.5 is the lower end of "4", and 16.975 / 4.85 = 3.5 is the upper end of "3"
    assert contradicted_speedups("16.27", [SpeedupRow("touches 4", "4.7", "4")]) == []
    assert contradicted_speedups("16.98", [SpeedupRow("touches 3", "4.8", "3")]) == []
    assert contradicted_speedups("16.26", [SpeedupRow("below 4", "4.7", "4")]) == ["below 4"]
    assert contradicted_speedups("16.99", [SpeedupRow("above 3", "4.8", "3")]) == ["above 3"]


def test_the_ratio_is_baseline_over_method() -> None:
    assert contradicted_speedups("5.0", [SpeedupRow("slower", "10.0", "0.50")]) == []
    assert contradicted_speedups("5.0", [SpeedupRow("inverted", "10.0", "2.00")]) == ["inverted"]


def test_contradicted_rows_keep_their_order() -> None:
    rows = [SpeedupRow(name, "1.0", "9.0") for name in ("z", "a", "m")]
    assert contradicted_speedups("2.0", rows) == ["z", "a", "m"]
    assert contradicted_speedups("2.0", []) == []


# --- suspects -----------------------------------------------------------------------------------------------------


def test_the_time_cell_is_the_odd_one_among_four_estimates() -> None:
    estimates = {
        "time cell": printed_interval("7.52"),
        "speedup cell": quotient(printed_interval("14.1"), printed_interval("1.92")),
        "figure 1, left": span("7.32", "7.41"),
        "figure 1, middle and right": span("7.29", "7.46"),
    }
    assert suspects(estimates) == ["time cell"]


def test_two_estimates_in_conflict_do_not_say_which_is_wrong() -> None:
    assert suspects({"b": span("0", "1"), "a": span("2", "3")}) == ["b", "a"]


def test_agreeing_estimates_have_no_suspect() -> None:
    assert suspects({"a": span("0", "2"), "b": span("1", "3"), "c": span("2", "4")}) == []


def test_only_a_name_whose_removal_repairs_everything_is_suspect() -> None:
    # b overlaps both others; a and c exclude each other
    assert suspects({"a": span("0", "2"), "b": span("1", "4"), "c": span("3", "5")}) == ["a", "c"]


def test_every_name_is_suspect_when_one_removal_is_not_enough() -> None:
    estimates = {"d": exact(4), "a": exact(1), "b": exact(2), "c": exact(3)}
    assert suspects(estimates) == ["d", "a", "b", "c"]


@pytest.mark.parametrize("estimates", [{}, {"a": exact(1)}])
def test_suspects_needs_two_estimates(estimates: dict[str, Interval]) -> None:
    with pytest.raises(ValueError):
        suspects(estimates)


# --- possible_counts ----------------------------------------------------------------------------------------------


def test_counts_behind_the_human_eval_percentages() -> None:
    assert possible_counts("45.1", 164) == [74]
    assert possible_counts("47.0", 164) == [77]


def test_an_impossible_percentage_has_no_count() -> None:
    assert possible_counts("45.1", 100) == []
    assert possible_counts("33", 4) == []


def test_a_large_total_allows_many_counts() -> None:
    assert possible_counts("45.1", 16400) == list(range(7389, 7405))


def test_counts_include_zero_all_and_both_rounding_ends() -> None:
    assert possible_counts("0", 200) == [0, 1]  # 1/200 is 0.5 %, printed as 0 or as 1
    assert possible_counts("100", 200) == [199, 200]
    assert possible_counts("50", 200) == [99, 100, 101]
    assert possible_counts("100", 1) == [1]


def test_counts_at_a_rounding_end_need_exact_fractions() -> None:
    assert possible_counts("45.1", 2000) == [901, 902, 903]  # 901/2000 is exactly 45.05 %
    assert possible_counts("47.0", 2000) == [939, 940, 941]
    assert possible_counts("62.3", 2000) == [1245, 1246, 1247]


def test_counts_agree_with_python_formatting() -> None:
    for total in (7, 48, 164, 500):
        for count in range(total + 1):
            assert count in possible_counts(f"{100 * count / total:.1f}", total)


@pytest.mark.parametrize("total", [0, -5])
def test_counts_need_a_positive_total(total: int) -> None:
    with pytest.raises(ValueError):
        possible_counts("50", total)


# --- McNemar ------------------------------------------------------------------------------------------------------


def test_mcnemar_by_hand() -> None:
    assert mcnemar_p(0, 3) == F(1, 4)
    assert mcnemar_p(1, 4) == F(3, 8)


def test_mcnemar_agrees_with_scipy_and_is_symmetric() -> None:
    for a in range(25):
        for b in range(25):
            if a + b == 0:
                continue
            expected = stats.binomtest(a, a + b, 0.5).pvalue
            assert float(mcnemar_p(a, b)) == pytest.approx(expected, rel=1e-9), (a, b)
            assert mcnemar_p(a, b) == mcnemar_p(b, a)


def test_mcnemar_never_exceeds_one() -> None:
    assert mcnemar_p(0, 0) == 1
    assert mcnemar_p(6, 6) == 1


@pytest.mark.parametrize("counts", [(-1, 3), (3, -1)])
def test_mcnemar_refuses_negative_counts(counts: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        mcnemar_p(*counts)


def test_paired_range_for_the_paper() -> None:
    low, high = paired_p_range(74, 77, 164)
    assert low == F(1, 4), "the most favourable overlap is 0 against 3 problems"
    assert float(high) == pytest.approx(0.8714, abs=1e-3)


def test_paired_range_against_brute_force_over_every_overlap() -> None:
    for total in range(1, 9):
        for a in range(total + 1):
            for b in range(total + 1):
                values = [mcnemar_p(a - both, b - both) for both in range(min(a, b) + 1) if a + b - both <= total]
                assert paired_p_range(a, b, total) == (min(values), max(values)), (a, b, total)


def test_paired_range_is_one_value_when_the_overlap_is_forced() -> None:
    assert paired_p_range(0, 6, 10) == (F(1, 32), F(1, 32))
    assert paired_p_range(10, 4, 10) == (F(1, 32), F(1, 32))


@pytest.mark.parametrize("counts", [(-1, 2, 5), (2, 6, 5), (6, 2, 5), (0, 0, 0)])
def test_paired_range_refuses_impossible_counts(counts: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        paired_p_range(*counts)


# --- isolated_effects ---------------------------------------------------------------------------------------------

GLU_TABLE = [
    Arm({"gate": "no", "activation": "relu"}, "1.997"),
    Arm({"gate": "no", "activation": "gelu"}, "1.983"),
    Arm({"gate": "no", "activation": "swish"}, "1.994"),
    Arm({"gate": "yes", "activation": "sigmoid"}, "1.982"),
    Arm({"gate": "yes", "activation": "none"}, "1.960"),
    Arm({"gate": "yes", "activation": "gelu"}, "1.942"),
    Arm({"gate": "yes", "activation": "swish"}, "1.944"),
    Arm({"gate": "yes", "activation": "relu"}, "1.953"),
]


def test_effect_of_the_gate_in_every_context_that_isolates_it() -> None:
    assert isolated_effects(GLU_TABLE, "gate", "no", "yes") == [
        Effect({"activation": "relu"}, span("-0.045", "-0.043")),
        Effect({"activation": "gelu"}, span("-0.042", "-0.040")),
        Effect({"activation": "swish"}, span("-0.051", "-0.049")),
    ]


def test_effect_of_the_activation_with_and_without_a_gate() -> None:
    assert isolated_effects(GLU_TABLE, "activation", "relu", "swish") == [
        Effect({"gate": "no"}, span("-0.004", "-0.002")),
        Effect({"gate": "yes"}, span("-0.010", "-0.008")),
    ]


def test_the_change_is_after_minus_before() -> None:
    forward = isolated_effects(GLU_TABLE, "gate", "no", "yes")[0].change
    backward = isolated_effects(GLU_TABLE, "gate", "yes", "no")[-1].change
    assert (forward.low, forward.high) == (-backward.high, -backward.low)


def test_two_changes_at_once_isolate_nothing() -> None:
    arms = [Arm({"draft": "no", "kernel": "old"}, "14.1"), Arm({"draft": "yes", "kernel": "new"}, "7.52")]
    assert isolated_effects(arms, "draft", "no", "yes") == []


def test_a_third_factor_must_match_as_well() -> None:
    arms = [
        Arm({"lr": "1e-3", "gate": "no", "norm": "pre"}, "2.0"),
        Arm({"lr": "1e-3", "gate": "yes", "norm": "post"}, "1.0"),
        Arm({"norm": "pre", "gate": "yes", "lr": "1e-3"}, "1.9"),
    ]
    expected = [Effect({"lr": "1e-3", "norm": "pre"}, span("-0.2", "0"))]
    assert isolated_effects(arms, "gate", "no", "yes") == expected


def test_an_unknown_level_isolates_nothing() -> None:
    assert isolated_effects(GLU_TABLE, "activation", "relu", "tanh") == []


@pytest.mark.parametrize(
    ("arms", "factor", "before", "after"),
    [
        (GLU_TABLE, "width", "1", "2"),
        (GLU_TABLE, "gate", "no", "no"),
        ([*GLU_TABLE, Arm({"activation": "relu", "gate": "no"}, "1.9")], "gate", "no", "yes"),
        ([*GLU_TABLE, Arm({"activation": "none", "gate": "yes"}, "1.9")], "gate", "no", "yes"),
        ([Arm({"gate": "no"}, "1.0"), Arm({"gate": "yes", "lr": "1"}, "2.0")], "gate", "no", "yes"),
        ([Arm({"gate": "no", "norm": "pre"}, "1.0"), Arm({"gate": "yes", "lr": "1"}, "2.0")], "gate", "no", "yes"),
    ],
)
def test_malformed_tables_are_refused(arms: list[Arm], factor: str, before: str, after: str) -> None:
    with pytest.raises(ValueError):
        isolated_effects(arms, factor, before, after)


def test_the_inputs_are_not_changed() -> None:
    arms, estimates = copy.deepcopy(GLU_TABLE), {"a": exact(1), "b": exact(2)}
    effects = isolated_effects(arms, "gate", "no", "yes")
    effects[0].context["activation"] = "changed by the caller"
    suspects(estimates)
    assert arms == GLU_TABLE
    assert estimates == {"a": exact(1), "b": exact(2)}
