from __future__ import annotations

import math
import random

import pytest
from roofline import (
    GpuSpec,
    Op,
    OpTime,
    StepBudget,
    attainable_flops,
    elementwise_op,
    intensity,
    machine_balance,
    matmul_op,
    mfu,
    op_bound,
    pooled_bound,
    step_bound,
    step_budget,
)

TOY = GpuSpec("toy", peak_flops=100.0, bandwidth=10.0)  # R = 10 FLOP/byte
H100 = GpuSpec("H100", 989.5e12, 3.35e12)
RTX = GpuSpec("RTX 5060 Ti", 47.4e12, 448e9)


def random_ops(rng: random.Random, count: int) -> list[Op]:
    return [Op(f"op{i}", rng.uniform(0, 1000), rng.uniform(1, 100)) for i in range(count)]


# ---- matmul_op


def test_matmul_op_counts_two_flop_per_product_and_every_matrix_once():
    op = matmul_op("m", 2, 3, 5, 4)
    assert op == Op("m", 60, (6 + 15 + 10) * 4), "2mkn FLOP; (mk + kn + mn) elements"


def test_matmul_op_keeps_the_roles_of_m_k_n_apart():
    assert matmul_op("m", 1, 7, 11, 1).bytes_moved == 7 + 77 + 11
    assert matmul_op("m", 7, 1, 11, 1).bytes_moved == 7 + 11 + 77


def test_square_matmul_has_intensity_n_over_three_in_two_bytes():
    assert intensity(matmul_op("m", 4096, 4096, 4096, 2)) == pytest.approx(4096 / 3)


def test_one_row_times_a_matrix_has_intensity_close_to_one_in_two_bytes():
    assert intensity(matmul_op("m", 1, 4096, 4096, 2)) == pytest.approx(1.0, rel=1e-3)


def test_intensity_grows_like_the_batch_while_the_matrix_dominates():
    one, sixteen = (intensity(matmul_op("m", rows, 16384, 16384, 2)) for rows in (1, 16))
    assert sixteen / one == pytest.approx(16, rel=5e-3)


@pytest.mark.parametrize("sizes", [(0, 3, 5, 2), (2, 0, 5, 2), (2, 3, -1, 2), (2, 3, 5, 0)])
def test_matmul_op_rejects_sizes_that_are_not_positive(sizes):
    with pytest.raises(ValueError):
        matmul_op("m", *sizes)


# ---- elementwise_op


def test_elementwise_op_reads_every_input_and_writes_one_output():
    assert elementwise_op("add", 10, 2, 1, 2) == Op("add", 10, 60)


def test_elementwise_op_multiplies_flops_by_elements():
    assert elementwise_op("norm", 10, 1, 4, 2) == Op("norm", 40, 40)


def test_a_copy_has_no_flops():
    copy = elementwise_op("copy", 10, 1, 0, 2)
    assert copy == Op("copy", 0, 40) and intensity(copy) == 0


@pytest.mark.parametrize("arguments", [(0, 1, 1, 2), (10, 0, 1, 2), (10, 1, -1, 2), (10, 1, 1, 0)])
def test_elementwise_op_rejects_bad_arguments(arguments):
    with pytest.raises(ValueError):
        elementwise_op("x", *arguments)


# ---- intensity, machine_balance, attainable_flops


def test_intensity_is_flops_over_bytes():
    assert intensity(Op("x", 30, 12)) == pytest.approx(2.5)


def test_intensity_is_undefined_without_bytes():
    with pytest.raises(ValueError):
        intensity(Op("x", 30, 0))


def test_machine_balance_of_two_gpus():
    assert machine_balance(H100) == pytest.approx(295.37, rel=1e-4)
    assert machine_balance(RTX) == pytest.approx(105.80, rel=1e-4)


@pytest.mark.parametrize(("value", "expected"), [(0, 0), (1, 10), (9, 90), (10, 100), (11, 100), (1e6, 100)])
def test_the_roof_rises_with_intensity_and_then_stays_flat(value, expected):
    assert attainable_flops(TOY, value) == pytest.approx(expected)


def test_attainable_flops_rejects_a_negative_intensity():
    with pytest.raises(ValueError):
        attainable_flops(TOY, -0.1)


# ---- op_bound


def test_op_bound_below_the_balance_is_the_transfer_time():
    assert op_bound(TOY, Op("x", 50, 20)) == OpTime("x", 2.0, "memory")


def test_op_bound_above_the_balance_is_the_compute_time():
    assert op_bound(TOY, Op("x", 500, 20)) == OpTime("x", 5.0, "compute")


def test_a_tie_counts_as_compute():
    assert op_bound(TOY, Op("x", 200, 20)) == OpTime("x", 2.0, "compute")


def test_an_op_that_only_moves_bytes_is_memory_bound():
    assert op_bound(TOY, Op("copy", 0, 20)) == OpTime("copy", 2.0, "memory")


def test_op_bound_agrees_with_the_roof():
    for op in random_ops(random.Random(1), 200):
        assert op.flops / op_bound(TOY, op).seconds == pytest.approx(attainable_flops(TOY, intensity(op)))


def test_the_same_op_can_change_sides_between_gpus():
    op = matmul_op("m", 200, 16384, 16384, 2)
    assert (op_bound(RTX, op).limit, op_bound(H100, op).limit) == ("compute", "memory")


# ---- step_bound, pooled_bound


def test_step_bound_adds_the_bound_of_each_op():
    ops = [Op("a", 500, 10), Op("b", 0, 30)]
    assert step_bound(TOY, ops) == pytest.approx(5 + 3)


def test_pooled_bound_lets_the_ops_overlap():
    ops = [Op("a", 500, 10), Op("b", 0, 30)]
    assert pooled_bound(TOY, ops) == pytest.approx(5)


def test_pooled_bound_is_never_above_the_step_bound():
    rng = random.Random(2)
    for _ in range(300):
        ops = random_ops(rng, rng.randint(1, 8))
        assert pooled_bound(TOY, ops) <= step_bound(TOY, ops) * (1 + 1e-12)


def test_the_two_bounds_agree_when_every_op_has_the_same_limit():
    ops = [Op("a", 10, 10), Op("b", 20, 30), Op("c", 0, 5)]
    assert step_bound(TOY, ops) == pytest.approx(pooled_bound(TOY, ops))


def test_a_step_without_ops_takes_no_time():
    assert step_bound(TOY, []) == 0 and pooled_bound(TOY, []) == 0


# ---- mfu


def test_mfu_by_hand():
    assert mfu(300, 2, TOY, 3) == pytest.approx(0.5)


def test_mfu_of_no_flops_is_zero():
    assert mfu(0, 2, TOY, 3) == 0


def test_mfu_of_palm():
    chip = GpuSpec("TPU v4", 275e12, 1.2e12)
    assert mfu(238_300 * 6 * 540e9, 1.0, chip, 6144) == pytest.approx(0.457, abs=5e-4)


@pytest.mark.parametrize("arguments", [(1, 0, 1), (1, -1, 1), (1, 1, 0), (-1, 1, 1)])
def test_mfu_rejects_bad_arguments(arguments):
    flops, seconds, n_gpus = arguments
    with pytest.raises(ValueError):
        mfu(flops, seconds, TOY, n_gpus)


# ---- step_budget


BUDGET_OPS = [Op("matmul", 500, 10), Op("norm", 40, 20)]


def test_step_budget_by_hand():
    budget = step_budget(TOY, BUDGET_OPS, {"matmul": 6.0, "norm": 2.5}, 10.0)
    assert budget.compute_s == pytest.approx(5.4), "540 FLOP at 100 FLOP/s"
    assert budget.memory_s == pytest.approx(1.6), "norm needs 2 s for its bytes, 0.4 s for its FLOP"
    assert budget.below_roof_s == pytest.approx(1.5), "matmul loses 1 s, norm 0.5 s"
    assert budget.idle_s == pytest.approx(1.5)


def test_the_parts_add_up_to_the_step():
    rng = random.Random(3)
    for _ in range(100):
        ops = random_ops(rng, 5)
        measured = {op.name: op_bound(TOY, op).seconds * rng.uniform(1, 2) for op in ops}
        step_s = sum(measured.values()) + rng.uniform(0, 3)
        assert step_budget(TOY, ops, measured, step_s).total_s == pytest.approx(step_s)


def test_the_compute_part_over_the_step_is_the_mfu():
    budget = step_budget(TOY, BUDGET_OPS, {"matmul": 6.0, "norm": 2.5}, 10.0)
    assert budget.compute_s / budget.total_s == pytest.approx(mfu(540, 10.0, TOY, 1))


def test_step_budget_matches_times_by_name_not_by_order():
    measured = {"norm": 2.5, "matmul": 6.0}
    assert step_budget(TOY, BUDGET_OPS, measured, 10.0) == step_budget(
        TOY, BUDGET_OPS, dict(reversed(measured.items())), 10.0
    )


def test_an_op_faster_than_its_bound_gives_a_negative_part_instead_of_an_error():
    budget = step_budget(TOY, [Op("matmul", 500, 10)], {"matmul": 4.9}, 5.0)
    assert budget.below_roof_s == pytest.approx(-0.1), "a card can run above its rated clock"


def test_a_step_filled_by_its_ops_has_no_idle_time():
    assert step_budget(TOY, [Op("a", 100, 1)], {"a": 2.0}, 2.0) == StepBudget(1.0, 0.0, 1.0, 0.0)


@pytest.mark.parametrize("measured", [{"matmul": 6.0}, {"matmul": 6.0, "norm": 2.5, "other": 1.0}, {}])
def test_step_budget_needs_exactly_the_measured_ops(measured):
    with pytest.raises(ValueError):
        step_budget(TOY, BUDGET_OPS, measured, 20.0)


def test_step_budget_rejects_two_ops_with_one_name():
    with pytest.raises(ValueError):
        step_budget(TOY, [Op("a", 1, 1), Op("a", 2, 2)], {"a": 1.0}, 20.0)


def test_step_budget_rejects_ops_longer_than_the_step():
    with pytest.raises(ValueError):
        step_budget(TOY, BUDGET_OPS, {"matmul": 6.0, "norm": 2.5}, 8.4)


def test_step_budget_does_not_change_its_inputs():
    ops, measured = list(BUDGET_OPS), {"matmul": 6.0, "norm": 2.5}
    step_budget(TOY, ops, measured, 10.0)
    assert ops == BUDGET_OPS and measured == {"matmul": 6.0, "norm": 2.5}


def test_results_are_finite_for_real_gpus():
    ops = [matmul_op("m", 512, 4096, 14336, 2), elementwise_op("silu", 512 * 14336, 1, 1, 2)]
    assert all(math.isfinite(op_bound(gpu, op).seconds) for gpu in (H100, RTX) for op in ops)
