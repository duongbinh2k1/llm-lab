import itertools

import pytest
import torch
from calibrated import (
    RowGrid,
    awq_search,
    fit_row_grid,
    gptq,
    gram_matrix,
    obs_step,
    output_error,
    round_groups,
    round_to_grid,
)

torch.set_num_threads(1)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def normal(*shape, seed=0):
    return torch.randn(*shape, generator=gen(seed), dtype=torch.float64)


def correlated(tokens, d_in, rho, seed=0):
    """Unit-variance inputs whose pairwise correlation is rho."""
    shared = normal(tokens, 1, seed=seed + 100)
    return rho**0.5 * shared + (1 - rho) ** 0.5 * normal(tokens, d_in, seed=seed)


def close(actual, expected, **kwargs):
    torch.testing.assert_close(actual, expected, check_dtype=False, **kwargs)


# ---------------------------------------------------------------- gram_matrix, output_error
def test_gram_by_hand():
    close(gram_matrix([torch.tensor([[1.0, 2.0], [3.0, 0.0]])]), torch.tensor([[5.0, 1.0], [1.0, 2.0]]))


def test_streamed_batches_of_different_length_match_one_batch():
    x = normal(100, 6)
    close(gram_matrix(iter([x[:7], x[7:60], x[60:]])), x.T @ x / 100)


def test_gram_is_float64_even_for_float32_inputs():
    assert gram_matrix([torch.ones(3, 2)]).dtype == torch.float64


def test_gram_products_are_computed_in_float64():
    value = 1 + 2**-12  # its square needs 25 bits, one more than float32 has
    assert float(gram_matrix([torch.tensor([[value]], dtype=torch.float32)])) == value**2


@pytest.mark.parametrize("batches", [[], [torch.zeros(0, 4)]])
def test_gram_without_tokens_raises(batches):
    with pytest.raises(ValueError):
        gram_matrix(batches)


def test_output_error_is_the_mean_squared_change_of_the_output():
    x, weight = correlated(200, 8, 0.6), normal(5, 8, seed=1)
    changed = weight + 0.1 * normal(5, 8, seed=2)
    direct = ((x @ (changed - weight).T) ** 2).sum(dim=1).mean()
    assert output_error(weight, changed, gram_matrix([x])) == pytest.approx(float(direct))


def test_equal_weight_errors_can_cancel_in_the_output():
    gram = torch.tensor([[1.0, 0.9], [0.9, 1.0]], dtype=torch.float64)
    weight = torch.zeros(1, 2, dtype=torch.float64)
    assert output_error(weight, torch.tensor([[0.4, 0.4]]), gram) == pytest.approx(0.608)
    assert output_error(weight, torch.tensor([[0.4, -0.4]]), gram) == pytest.approx(0.032)


# ---------------------------------------------------------------- grids
def test_row_grid_by_hand():
    grid = fit_row_grid(torch.tensor([[-0.32, 1.18, 0.42], [2.0, 5.0, 3.0], [-3.0, -1.5, -2.0]]), 4)
    assert grid.qmax == 15
    close(grid.scale, torch.tensor([[0.1], [5 / 15], [3 / 15]]))
    close(grid.zero_point, torch.tensor([[3.0], [0.0], [15.0]]))


def test_zero_point_is_rounded_not_truncated():
    grid = fit_row_grid(torch.tensor([[-0.38, 1.12]], dtype=torch.float64), 4)
    close(grid.zero_point, torch.tensor([[4.0]]))


def test_all_zero_row_has_scale_one():
    grid = fit_row_grid(torch.zeros(2, 4), 3)
    close(grid.scale, torch.ones(2, 1))
    close(round_to_grid(torch.zeros(2, 4), grid), torch.zeros(2, 4))


def test_rounding_clips_values_outside_the_grid():
    grid = RowGrid(torch.tensor([[0.5]], dtype=torch.float64), torch.tensor([[1.0]], dtype=torch.float64), 3)
    values = torch.tensor([[-9.0, -0.6, 0.0, 0.3, 0.9, 9.0]], dtype=torch.float64)
    close(round_to_grid(values, grid), torch.tensor([[-0.5, -0.5, 0.0, 0.5, 1.0, 1.0]]))


def test_groups_are_rounded_independently():
    weight = normal(3, 12)
    expected = torch.cat(
        [round_to_grid(weight[:, a : a + 4], fit_row_grid(weight[:, a : a + 4], 3)) for a in (0, 4, 8)], dim=1
    )
    close(round_groups(weight, 3, 4), expected)


@pytest.mark.parametrize("bits, group_size", [(1, 4), (9, 4), (4, 0), (4, 5), (4, 16)])
def test_bad_bits_or_group_raise_everywhere(bits, group_size):
    weight, x = normal(2, 8), normal(10, 8)
    for call in (
        lambda: round_groups(weight, bits, group_size),
        lambda: gptq(weight, gram_matrix([x]), bits, group_size),
        lambda: awq_search(weight, x, bits, group_size),
    ):
        with pytest.raises(ValueError):
            call()


# ---------------------------------------------------------------- obs_step
def constrained_minimum(weights, hessian, index, target):
    """Solve for the free weights directly: H_FF d_F = -H_Fq d_q."""
    free = [k for k in range(len(weights)) if k != index]
    delta = torch.zeros_like(weights)
    delta[index] = target - weights[index]
    delta[free] = torch.linalg.solve(hessian[free][:, free], -hessian[free, index] * delta[index])
    return weights + delta, float(delta @ hessian @ delta)


def test_obs_step_by_hand():
    hessian = torch.tensor([[1.0, 0.5], [0.5, 1.0]], dtype=torch.float64)
    updated, cost = obs_step(torch.tensor([0.4, 1.0]), torch.linalg.inv(hessian), 0, 0.0)
    close(updated, torch.tensor([0.0, 1.2]))
    assert cost == pytest.approx(0.12), "0.16 * (1 - 0.25); leaving weight 1 alone would cost 0.16"


@pytest.mark.parametrize("index", [0, 3, 5])
def test_obs_step_is_the_constrained_minimum(index):
    hessian = gram_matrix([correlated(50, 6, 0.7)])
    weights = normal(6, seed=3)
    updated, cost = obs_step(weights, torch.linalg.inv(hessian), index, 0.25)
    expected, expected_cost = constrained_minimum(weights, hessian, index, 0.25)
    close(updated, expected)
    assert cost == pytest.approx(expected_cost)


def test_the_fixed_weight_equals_the_target_exactly():
    inverse = torch.linalg.inv(gram_matrix([correlated(50, 6, 0.7)]))
    for seed in range(50):
        weights, target = normal(6, seed=seed), float(normal(1, seed=seed + 500))
        assert float(obs_step(weights, inverse, seed % 6, target)[0][seed % 6]) == target


# ---------------------------------------------------------------- gptq
def reference_gptq(weight, hessian, bits, group_size):
    """The definition: before every column, invert the Hessian of the columns still free and take one OBS step."""
    current, d_in = weight.clone(), weight.shape[1]
    for j in range(d_in):
        if j % group_size == 0:
            grid = fit_row_grid(current[:, j : j + group_size], bits)
        inverse = torch.linalg.inv(hessian[j:, j:])
        targets = round_to_grid(current[:, j : j + 1], grid)[:, 0]
        for row in range(weight.shape[0]):
            current[row, j:] = obs_step(current[row, j:], inverse, 0, float(targets[row]))[0]
    return current


@pytest.mark.parametrize("bits, group_size", [(2, 12), (3, 4), (4, 6)])
def test_gptq_equals_repeated_obs_steps(bits, group_size):
    weight, hessian = normal(4, 12, seed=5), gram_matrix([correlated(80, 12, 0.6, seed=6)])
    close(gptq(weight, hessian, bits, group_size, 0.0).quantized, reference_gptq(weight, hessian, bits, group_size))


@pytest.mark.parametrize("damping", [0.0, 0.01, 1.0])
def test_predicted_error_is_the_error_under_the_damped_hessian(damping):
    weight, gram = normal(5, 16, seed=7), gram_matrix([correlated(90, 16, 0.5, seed=8)])
    result = gptq(weight, gram, 3, 8, damping)
    damped = gram + damping * gram.diagonal().mean() * torch.eye(16, dtype=torch.float64)
    assert result.predicted_error == pytest.approx(output_error(weight, result.quantized, damped))


def test_uncorrelated_inputs_give_plain_rounding():
    weight = normal(6, 16, seed=9)
    diagonal = torch.diag(torch.linspace(0.1, 5, 16, dtype=torch.float64))
    close(gptq(weight, diagonal, 3, 8).quantized, round_groups(weight, 3, 8))


def test_correlated_inputs_give_a_much_smaller_error():
    weight, gram = normal(16, 64, seed=10), gram_matrix([correlated(2000, 64, 0.9, seed=11)])
    plain = output_error(weight, round_groups(weight, 4, 64), gram)
    assert output_error(weight, gptq(weight, gram, 4, 64).quantized, gram) < 0.3 * plain


def test_a_group_grid_is_fitted_when_the_group_starts():
    weight, gram = normal(3, 8, seed=12), gram_matrix([correlated(60, 8, 0.8, seed=13)])
    quantized = gptq(weight, gram, 2, 4, 0.0).quantized
    first = fit_row_grid(weight[:, :4], 2)
    close(round_to_grid(quantized[:, :4], first), quantized[:, :4])
    second_from_original = fit_row_grid(weight[:, 4:], 2)
    assert not torch.allclose(round_to_grid(quantized[:, 4:], second_from_original), quantized[:, 4:])


@pytest.mark.parametrize("bits, group_size", [(2, 8), (4, 4)])
def test_each_group_uses_at_most_two_to_the_bits_values(bits, group_size):
    quantized = gptq(normal(5, 16, seed=14), gram_matrix([correlated(60, 16, 0.5)]), bits, group_size).quantized
    for row, start in itertools.product(range(5), range(0, 16, group_size)):
        assert len(quantized[row, start : start + group_size].round(decimals=9).unique()) <= 2**bits


def test_never_better_than_brute_force_on_the_same_grid():
    better_than_rounding = 0
    for seed in range(20):
        weight, gram = normal(1, 5, seed=seed), gram_matrix([correlated(40, 5, 0.7, seed=seed + 50)])
        grid = fit_row_grid(weight, 2)
        levels = ((torch.arange(4, dtype=torch.float64) - grid.zero_point) * grid.scale)[0]
        best = min(output_error(weight, torch.stack(c)[None], gram) for c in itertools.product(levels, repeat=5))
        error = output_error(weight, gptq(weight, gram, 2, 5, 0.0).quantized, gram)
        assert error >= best - 1e-12
        better_than_rounding += error < output_error(weight, round_groups(weight, 2, 5), gram) - 1e-12
    assert better_than_rounding >= 8, "GPTQ should beat plain rounding on many of these 20 layers"


@pytest.mark.parametrize("damping", [0.0, 0.01])
def test_dead_inputs_get_zero_weights(damping):
    x = correlated(50, 8, 0.5, seed=15)
    x[:, [2, 5]] = 0.0
    weight, gram = normal(3, 8, seed=16), gram_matrix([x])
    result = gptq(weight, gram, 4, 8, damping)
    assert torch.isfinite(result.quantized).all()
    close(result.quantized[:, [2, 5]], torch.zeros(3, 2))
    assert output_error(weight, result.quantized, gram) < 0.1 * float((weight**2).sum())


def test_damping_uses_the_mean_of_the_whole_diagonal_of_gram():
    x = correlated(50, 8, 0.5, seed=33)
    x[:, [2, 5]] = 0.0
    weight, gram = normal(3, 8, seed=34), gram_matrix([x])
    alive = weight.clone()
    alive[:, [2, 5]] = 0.0
    result = gptq(weight, gram, 3, 8, damping=1.0)
    damped = gram + gram.diagonal().mean() * torch.eye(8, dtype=torch.float64)
    assert result.predicted_error == pytest.approx(output_error(alive, result.quantized, damped))


def test_dead_weights_do_not_widen_the_grid():
    x = correlated(50, 8, 0.5, seed=17)
    x[:, 3] = 0.0
    weight = normal(3, 8, seed=18)
    loud = weight.clone()
    loud[:, 3] = 1000.0
    gram = gram_matrix([x])
    close(gptq(loud, gram, 4, 8).quantized, gptq(weight, gram, 4, 8).quantized)


def test_damping_makes_a_singular_gram_usable():
    gram = gram_matrix([normal(3, 10, seed=19)])
    result = gptq(normal(2, 10, seed=20), gram, 4, 10, damping=0.01)
    assert torch.isfinite(result.quantized).all()


def test_rows_do_not_influence_each_other():
    weight, gram = normal(6, 8, seed=21), gram_matrix([correlated(60, 8, 0.6)])
    alone = torch.cat([gptq(weight[row : row + 1], gram, 3, 4).quantized for row in range(6)])
    close(gptq(weight, gram, 3, 4).quantized, alone)


def test_bad_gram_or_damping_raises():
    weight = normal(2, 8)
    with pytest.raises(ValueError):
        gptq(weight, torch.eye(6), 4, 8)
    with pytest.raises(ValueError):
        gptq(weight, torch.eye(8), 4, 8, damping=-0.1)


# ---------------------------------------------------------------- awq_search
def uneven_inputs(seed=0, factor=30.0):
    x = normal(300, 16, seed=seed)
    x[:, [3, 9]] *= factor
    return x


def test_awq_matches_a_direct_search():
    x, weight = uneven_inputs(22), normal(4, 16, seed=23)
    result = awq_search(weight, x, 3, 8, n_grid=10)
    magnitude, gram, errors = x.abs().mean(dim=0), gram_matrix([x]), []
    for step in range(10):
        scale = magnitude ** (step / 10)
        errors.append(output_error(weight, round_groups(weight * scale, 3, 8) / scale, gram))
    best = errors.index(min(errors))
    assert result.exponent == pytest.approx(best / 10)
    assert result.error == pytest.approx(errors[best])
    close(result.channel_scale, magnitude ** (best / 10))
    close(result.quantized, round_groups(weight * result.channel_scale, 3, 8) / result.channel_scale)


def test_awq_reported_error_belongs_to_the_returned_weight():
    x, weight = uneven_inputs(24), normal(4, 16, seed=25)
    result = awq_search(weight, x, 4, 16)
    assert result.error == pytest.approx(output_error(weight, result.quantized, gram_matrix([x])))


def test_awq_is_never_worse_than_rounding_on_its_calibration_inputs():
    for seed in range(5):
        x, weight = normal(100, 8, seed=seed), normal(3, 8, seed=seed + 30)
        plain = output_error(weight, round_groups(weight, 4, 8), gram_matrix([x]))
        assert awq_search(weight, x, 4, 8).error <= plain + 1e-12


def test_awq_protects_the_loud_channels():
    x, weight = uneven_inputs(26), normal(8, 16, seed=27)
    result = awq_search(weight, x, 4, 16)
    plain = output_error(weight, round_groups(weight, 4, 16), gram_matrix([x]))
    assert result.exponent > 0
    assert result.error < 0.4 * plain


def test_awq_prefers_the_smallest_exponent_on_a_tie():
    x = torch.ones(10, 4, dtype=torch.float64)
    result = awq_search(normal(2, 4, seed=28), x, 4, 4)
    assert result.exponent == 0.0


def test_awq_gives_silent_channels_scale_one():
    x = uneven_inputs(29)
    x[:, 5] = 0.0
    result = awq_search(normal(4, 16, seed=30), x, 4, 16)
    assert float(result.channel_scale[5]) == 1.0
    assert result.exponent > 0, "a silent channel must not stop the search at r = 0"
    assert torch.isfinite(result.quantized).all()


def test_awq_tries_exponents_below_one_only():
    x, weight = uneven_inputs(26), normal(8, 16, seed=27)
    assert awq_search(weight, x, 4, 16, n_grid=1).exponent == 0.0


@pytest.mark.parametrize("x, n_grid", [(torch.ones(4, 6), 20), (torch.ones(8), 20), (torch.ones(4, 8), 0)])
def test_awq_bad_arguments_raise(x, n_grid):
    with pytest.raises(ValueError):
        awq_search(normal(2, 8), x, 4, 8, n_grid)


# ---------------------------------------------------------------- contracts
def test_inputs_are_not_modified():
    x, weight = uneven_inputs(31), normal(4, 16, seed=32)
    x[:, 0] = 0.0
    gram = gram_matrix([x])
    before = [t.clone() for t in (x, weight, gram)]
    gptq(weight, gram, 4, 8)
    awq_search(weight, x, 4, 8)
    row = weight[0]
    obs_step(row, torch.eye(16, dtype=torch.float64), 1, 0.0)
    for tensor, copy in zip((x, weight, gram), before, strict=True):
        close(tensor, copy, rtol=0, atol=0)
