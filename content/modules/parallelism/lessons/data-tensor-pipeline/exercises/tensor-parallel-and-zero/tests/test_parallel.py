from __future__ import annotations

import itertools

import numpy as np
import parallel as par
import pytest
import torch
from comm import Fabric

D_MODEL, D_FF, N_TOKENS = 6, 24, 5


def make_weights(seed: int = 0) -> par.SwigluWeights:
    rng = np.random.default_rng(seed)
    return par.SwigluWeights(
        gate=rng.standard_normal((D_MODEL, D_FF)),
        up=rng.standard_normal((D_MODEL, D_FF)),
        down=rng.standard_normal((D_FF, D_MODEL)),
    )


def single_gpu(weights: par.SwigluWeights, x: np.ndarray, grad_y: np.ndarray) -> dict[str, np.ndarray]:
    """Output and gradients of the whole layer from PyTorch autograd."""
    tensors = {name: torch.tensor(getattr(weights, name), requires_grad=True) for name in ("gate", "up", "down")}
    tx = torch.tensor(x, requires_grad=True)
    y = (torch.nn.functional.silu(tx @ tensors["gate"]) * (tx @ tensors["up"])) @ tensors["down"]
    y.backward(torch.tensor(grad_y))
    grads = {f"grad_{name}": tensor.grad.numpy() for name, tensor in tensors.items()}
    return {"y": y.detach().numpy(), "grad_x": tx.grad.numpy(), **grads}


def run_tensor_parallel(p: int):
    """Forward and backward over p ranks, and the reference values."""
    rng = np.random.default_rng(7)
    weights = make_weights()
    x, grad_y = rng.standard_normal((N_TOKENS, D_MODEL)), rng.standard_normal((N_TOKENS, D_MODEL))
    forward, backward = Fabric(p), Fabric(p)
    shards = par.shard_swiglu(weights, p)
    ys, caches = par.tp_swiglu_forward(forward, shards, [x.copy() for _ in range(p)])
    grad_xs, grad_shards = par.tp_swiglu_backward(backward, shards, caches, [grad_y.copy() for _ in range(p)])
    return ys, grad_xs, grad_shards, single_gpu(weights, x, grad_y), forward, backward


class LossyFabric(Fabric):
    """Counts like a Fabric but delivers zeros, so that data read behind the back of the network shows up."""

    def exchange(self, messages):
        return {dst: np.zeros_like(payload) for dst, payload in super().exchange(messages).items()}


# --- token_mean_gradient ----------------------------------------------------------------------------------------------


def test_token_mean_weights_ranks_by_their_tokens() -> None:
    # 10 tokens with mean gradient 4 and 990 tokens with mean gradient 2: 2.02, not 3.
    result = par.token_mean_gradient(Fabric(2), [np.array([40.0]), np.array([1980.0])], [10, 990])
    assert [grad.tolist() for grad in result] == [[pytest.approx(2.02)]] * 2


def test_token_mean_accepts_a_rank_without_tokens() -> None:
    result = par.token_mean_gradient(Fabric(3), [np.ones(2), np.zeros(2), np.full(2, 5.0)], [1, 0, 2])
    for grad in result:
        np.testing.assert_allclose(grad, [2.0, 2.0], rtol=1e-14)


def test_token_mean_counts_travel_over_the_network() -> None:
    fabric = Fabric(4)
    par.token_mean_gradient(fabric, [np.ones(16)] * 4, [1, 2, 3, 4])
    # An all-reduce of 16 gradient elements and one count needs at least 2 (p - 1) messages per element.
    assert sum(fabric.bytes_sent) >= 2 * 3 * (16 + 1) * 8


def test_token_mean_uses_only_what_arrived() -> None:
    own_sums, own_counts = [np.array([1.0, 2.0]), np.array([30.0, 40.0])], [1, 2]
    with np.errstate(divide="ignore", invalid="ignore"):  # a rank may see a count of zero
        try:
            result = par.token_mean_gradient(LossyFabric(2), own_sums, own_counts)
        except ValueError:
            return  # a rank that checks the total it received finds no token: it used only what arrived
    for rank, grad in enumerate(result):
        for value, own_mean in zip(grad, own_sums[rank] / own_counts[rank], strict=True):
            possible = not np.isfinite(value) or value == 0.0 or value == pytest.approx(own_mean)
            assert possible, f"rank {rank} used a gradient or a count that never reached it"


@pytest.mark.parametrize("counts", [[0, 0], [3, -1]])
def test_token_mean_rejects_bad_counts(counts: list[int]) -> None:
    with pytest.raises(ValueError):
        par.token_mean_gradient(Fabric(2), [np.zeros(3), np.zeros(3)], counts)


# --- tensor parallel --------------------------------------------------------------------------------------------------


def test_shards_hold_the_same_units_of_gate_up_and_down() -> None:
    weights = make_weights()
    shards = par.shard_swiglu(weights, 4)
    assert len(shards) == 4
    for rank, shard in enumerate(shards):
        units = slice(6 * rank, 6 * (rank + 1))
        assert shard.gate.tolist() == weights.gate[:, units].tolist()
        assert shard.up.tolist() == weights.up[:, units].tolist()
        assert shard.down.tolist() == weights.down[units].tolist()


def test_shards_are_copies() -> None:
    weights = make_weights()
    shard = par.shard_swiglu(weights, 2)[0]
    for name in ("gate", "up", "down"):
        before = getattr(weights, name).copy()
        getattr(shard, name)[:] = 0.0
        assert getattr(weights, name).tolist() == before.tolist(), name


@pytest.mark.parametrize("p", [0, 5, 48])
def test_shards_need_a_divisor_of_d_ff(p: int) -> None:
    with pytest.raises(ValueError):
        par.shard_swiglu(make_weights(), p)


@pytest.mark.parametrize("p", [1, 2, 3, 8])
def test_forward_equals_the_whole_layer_on_every_rank(p: int) -> None:
    ys, _, _, reference, _, _ = run_tensor_parallel(p)
    assert len(ys) == p
    for y in ys:
        np.testing.assert_allclose(y, reference["y"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("p", [1, 2, 3, 8])
def test_input_gradient_equals_the_whole_layer_on_every_rank(p: int) -> None:
    _, grad_xs, _, reference, _, _ = run_tensor_parallel(p)
    assert len(grad_xs) == p
    for grad_x in grad_xs:
        np.testing.assert_allclose(grad_x, reference["grad_x"], rtol=0, atol=1e-11)


@pytest.mark.parametrize("p", [1, 2, 3, 8])
def test_shard_gradients_join_to_the_whole_gradient(p: int) -> None:
    _, _, grad_shards, reference, _, _ = run_tensor_parallel(p)
    for name, axis in (("gate", 1), ("up", 1), ("down", 0)):
        joined = np.concatenate([getattr(shard, name) for shard in grad_shards], axis=axis)
        np.testing.assert_allclose(joined, reference[f"grad_{name}"], rtol=0, atol=1e-11, err_msg=name)


@pytest.mark.parametrize("p", [2, 3])
def test_one_all_reduce_of_the_activation_size_in_each_direction(p: int) -> None:
    *_, forward, backward = run_tensor_parallel(p)
    activation_bytes = N_TOKENS * D_MODEL * 8
    for fabric in (forward, backward):
        assert fabric.rounds == 2 * (p - 1)
        assert fabric.bytes_sent == [2 * (p - 1) * activation_bytes // p] * p


def test_tensor_parallel_uses_only_what_arrived() -> None:
    rng = np.random.default_rng(2)
    shards = par.shard_swiglu(make_weights(), 2)
    ys, caches = par.tp_swiglu_forward(LossyFabric(2), shards, [np.ones((2, D_MODEL))] * 2)
    grad_xs, _ = par.tp_swiglu_backward(LossyFabric(2), shards, caches, [rng.standard_normal((2, D_MODEL))] * 2)
    assert ys[0].tolist() != ys[1].tolist()
    assert grad_xs[0].tolist() != grad_xs[1].tolist()


def test_tensor_parallel_does_not_change_its_inputs() -> None:
    shards = par.shard_swiglu(make_weights(), 2)
    xs, grad_ys = [np.ones((2, D_MODEL)) for _ in range(2)], [np.ones((2, D_MODEL)) for _ in range(2)]
    _, caches = par.tp_swiglu_forward(Fabric(2), shards, xs)
    inputs = [*xs, *grad_ys, *(array for item in (*shards, *caches) for array in vars(item).values())]
    before = [array.copy() for array in inputs]
    par.tp_swiglu_forward(Fabric(2), shards, xs)
    par.tp_swiglu_backward(Fabric(2), shards, caches, grad_ys)
    for old, new in zip(before, inputs, strict=True):
        assert old.tolist() == new.tolist()


# --- ZeRO -------------------------------------------------------------------------------------------------------------


def torch_adamw(params: np.ndarray, grads: list[np.ndarray], config: par.AdamWConfig) -> tuple[np.ndarray, list[float]]:
    """Reference: one GPU, whole gradient, clip_grad_norm_ and torch.optim.AdamW. Returns parameters and norms."""
    weight = torch.nn.Parameter(torch.tensor(params))
    optimizer = torch.optim.AdamW(
        [weight],
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        weight_decay=config.weight_decay,
    )
    norms = []
    for grad in grads:
        weight.grad = torch.tensor(grad)
        norms.append(float(torch.nn.utils.clip_grad_norm_([weight], config.max_norm)))
        optimizer.step()
    return weight.detach().numpy(), norms


@pytest.mark.parametrize(("p", "n"), [(1, 7), (2, 8), (3, 10), (4, 3)])
@pytest.mark.parametrize("max_norm", [0.5, 1e6])
def test_zero_step_equals_adamw_on_one_gpu(p: int, n: int, max_norm: float) -> None:
    rng = np.random.default_rng(n)
    config = par.AdamWConfig(lr=0.05, beta1=0.8, beta2=0.95, eps=1e-3, weight_decay=0.2, max_norm=max_norm)
    start = rng.standard_normal(n)
    # Gradient sizes change between steps, so that a wrong moment or step count shows up.
    local = [[scale * rng.standard_normal(n) for _ in range(p)] for scale in (3.0, 0.1, 1.0, 5.0)]
    expected, norms = torch_adamw(start, [np.sum(grads, axis=0) for grads in local], config)
    params, states = [start.copy() for _ in range(p)], par.init_zero_states(n, p)
    for step, grads in enumerate(local):
        result = par.zero_adamw_step(Fabric(p), params, grads, states, config)
        assert result.grad_norm == pytest.approx(norms[step], rel=1e-12)
        params, states = result.params, result.states
    assert len(params) == p
    for param in params:
        np.testing.assert_allclose(param, expected, rtol=0, atol=1e-11)
    assert [state.step for state in states] == [4] * p


def test_zero_keeps_only_one_chunk_of_the_moments_per_rank() -> None:
    result = _one_zero_step(Fabric(3), n=10)
    assert [state.m.size for state in result.states] == [4, 3, 3]
    assert [state.v.size for state in result.states] == [4, 3, 3]


def test_zero_sends_as_much_as_one_all_reduce_plus_the_norm() -> None:
    fabric = Fabric(4)
    _one_zero_step(fabric, n=400)
    gradient_bytes, norm_bytes = 400 * 8, 8
    assert sum(fabric.bytes_sent) >= 2 * 3 * (gradient_bytes + norm_bytes), "the norm needs the network too"
    assert max(fabric.bytes_sent) <= 2 * 3 * gradient_bytes // 4 + 2 * 3 * norm_bytes


def test_zero_uses_only_what_arrived() -> None:
    n, config = 6, par.AdamWConfig(max_norm=1e6)
    grads = [np.full(n, rank + 1.0) for rank in range(3)]
    result = par.zero_adamw_step(LossyFabric(3), [np.ones(n)] * 3, grads, par.init_zero_states(n, 3), config)
    for rank, state in enumerate(result.states):
        np.testing.assert_allclose(state.m, (1 - config.beta1) * grads[rank][:2], rtol=1e-12)
    assert result.params[0].tolist() != result.params[1].tolist()
    # The best informed rank knows its own chunk: two elements of 3.0.
    assert result.grad_norm <= 3.0 * np.sqrt(2) + 1e-9, "the norm used chunks that never arrived"


def test_zero_does_not_change_its_inputs() -> None:
    rng = np.random.default_rng(0)
    params = [np.ones(5)] * 2
    grads = [rng.standard_normal(5) for _ in range(2)]
    states = par.init_zero_states(5, 2)
    before = [grad.copy() for grad in grads]
    par.zero_adamw_step(Fabric(2), params, grads, states, par.AdamWConfig())
    assert params[0].tolist() == [1.0] * 5
    assert [grad.tolist() for grad in grads] == [grad.tolist() for grad in before]
    assert all(state.step == 0 and not state.m.any() and not state.v.any() for state in states)


def _one_zero_step(fabric: Fabric, n: int) -> par.ZeroStep:
    rng = np.random.default_rng(1)
    params = [np.zeros(n) for _ in range(fabric.p)]
    grads = [rng.standard_normal(n) for _ in range(fabric.p)]
    return par.zero_adamw_step(fabric, params, grads, par.init_zero_states(n, fabric.p), par.AdamWConfig())


# --- memory -----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("stage", "bytes_per_param"), [(0, 16.0), (1, 5.5), (2, 3.75), (3, 2.0)])
def test_state_bytes_per_parameter_on_eight_ranks(stage: int, bytes_per_param: float) -> None:
    assert par.state_bytes_per_rank(1_000_000, 8, stage) == pytest.approx(bytes_per_param * 1e6)


def test_state_bytes_are_an_average_without_rounding() -> None:
    assert par.state_bytes_per_rank(10, 4, 2) == pytest.approx(55.0)
    assert par.state_bytes_per_rank(10, 3, 3) == pytest.approx(160 / 3)
    assert par.state_bytes_per_rank(0, 2, 1) == 0.0


def test_every_stage_costs_sixteen_bytes_on_one_rank() -> None:
    assert [par.state_bytes_per_rank(10, 1, stage) for stage in range(4)] == [160.0] * 4


@pytest.mark.parametrize(("n", "p", "stage"), [(10, 2, 4), (10, 2, -1), (10, 0, 1), (-1, 2, 1)])
def test_state_bytes_reject_bad_arguments(n: int, p: int, stage: int) -> None:
    with pytest.raises(ValueError):
        par.state_bytes_per_rank(n, p, stage)


# --- pipeline ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("stages", "microbatches"), [(1, 5), (4, 1), (4, 8), (8, 32)])
def test_equal_stages_take_m_plus_p_minus_one(stages: int, microbatches: int) -> None:
    assert par.pipeline_makespan([0.5] * stages, microbatches) == pytest.approx(0.5 * (microbatches + stages - 1))


def test_the_slowest_stage_sets_the_rate() -> None:
    # The first microbatch leaves at 1 + 3 + 1 = 5; each of the other nine follows 3 later.
    assert par.pipeline_makespan([1.0, 3.0, 1.0], 10) == pytest.approx(5 + 9 * 3)


def test_makespan_equals_the_longest_monotone_path() -> None:
    # Reference: work (stage, microbatch) form a grid; the makespan is its heaviest path right and down.
    stages, microbatches = [0.7, 0.2, 1.1, 0.4], 3
    heaviest = max(
        sum(stages[s] * (hi - lo + 1) for s, (lo, hi) in enumerate(itertools.pairwise((0, *cuts, microbatches - 1))))
        for cuts in itertools.combinations_with_replacement(range(microbatches), len(stages) - 1)
    )
    assert par.pipeline_makespan(stages, microbatches) == pytest.approx(heaviest)


@pytest.mark.parametrize(("stages", "microbatches"), [([], 1), ([1.0], 0)])
def test_makespan_rejects_empty_work(stages: list[float], microbatches: int) -> None:
    with pytest.raises(ValueError):
        par.pipeline_makespan(stages, microbatches)
