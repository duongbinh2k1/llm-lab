"""Three ways to split training over ranks: data (DDP, ZeRO), one layer (tensor parallel), many layers (pipeline)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from collectives import chunk_slices, ring_all_gather, ring_all_reduce, ring_reduce_scatter
from comm import Array, Fabric

NORM_EPS = 1e-6  # added to the gradient norm before dividing, as torch.nn.utils.clip_grad_norm_ does


@dataclass(frozen=True)
class SwigluWeights:
    """Row-vector convention: y = (silu(x @ gate) * (x @ up)) @ down, shapes (d, d_ff), (d, d_ff), (d_ff, d).

    A shard, and a gradient, have the same three fields.
    """

    gate: Array
    up: Array
    down: Array


@dataclass(frozen=True)
class SwigluCache:
    """What the backward pass of one rank needs: its input, x @ gate, x @ up and silu(x @ gate) * (x @ up)."""

    x: Array
    gate_out: Array
    up_out: Array
    hidden: Array


@dataclass(frozen=True)
class AdamWConfig:
    """AdamW as in torch.optim.AdamW, after clipping the global gradient norm to `max_norm`."""

    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01
    max_norm: float = 1.0


@dataclass(frozen=True)
class ZeroState:
    """Optimizer state of one rank: the two moments of its own chunk of the parameters, after `step` updates."""

    step: int
    m: Array
    v: Array


@dataclass(frozen=True)
class ZeroStep:
    """Result of one update: per rank the full parameters and its state, and the global norm before clipping."""

    params: list[Array]
    states: list[ZeroState]
    grad_norm: float


def silu(z: Array) -> Array:
    """z * sigmoid(z)."""
    return np.asarray(z / (1.0 + np.exp(-z)))


def silu_grad(z: Array) -> Array:
    """Derivative of silu."""
    sigmoid = 1.0 / (1.0 + np.exp(-z))
    return np.asarray(sigmoid * (1.0 + z * (1.0 - sigmoid)))


def all_reduce(fabric: Fabric, arrays: Sequence[Array]) -> list[Array]:
    """Ring all-reduce of one array of any shape per rank."""
    summed = ring_all_reduce(fabric, [array.ravel() for array in arrays])
    return [total.reshape(array.shape) for total, array in zip(summed, arrays, strict=True)]


def init_zero_states(n_params: int, p: int) -> list[ZeroState]:
    """Zero moments: rank r holds only the elements of chunk r of `chunk_slices(n_params, p)`."""
    sizes = [cut.stop - cut.start for cut in chunk_slices(n_params, p)]
    return [ZeroState(0, np.zeros(size), np.zeros(size)) for size in sizes]


def token_mean_gradient(fabric: Fabric, grad_sums: Sequence[Array], token_counts: Sequence[int]) -> list[Array]:
    """Every rank returns the gradient of the mean loss over all tokens of all ranks.

    `grad_sums[r]` (1-D) is the gradient of the loss summed over the `token_counts[r]` tokens of rank r. Raises
    ValueError if a count is negative or there is no token at all.
    """
    if any(count < 0 for count in token_counts) or sum(token_counts) == 0:
        raise ValueError(f"need non-negative counts with a positive sum, got {list(token_counts)}")
    buffers = [np.append(grad, float(count)) for grad, count in zip(grad_sums, token_counts, strict=True)]
    return [total[:-1] / total[-1] for total in ring_all_reduce(fabric, buffers)]


def shard_swiglu(weights: SwigluWeights, p: int) -> list[SwigluWeights]:
    """Give rank r the units [r * d_ff / p, (r + 1) * d_ff / p): columns of gate and up, rows of down, as copies.

    Raises ValueError if p does not divide d_ff.
    """
    d_ff = weights.down.shape[0]
    if p < 1 or d_ff % p != 0:
        raise ValueError(f"d_ff = {d_ff} cannot be split over {p} ranks")
    return [
        SwigluWeights(weights.gate[:, cut].copy(), weights.up[:, cut].copy(), weights.down[cut].copy())
        for cut in chunk_slices(d_ff, p)
    ]


def tp_swiglu_forward(
    fabric: Fabric, shards: Sequence[SwigluWeights], xs: Sequence[Array]
) -> tuple[list[Array], list[SwigluCache]]:
    """Forward pass on every rank with one all-reduce, of the partial outputs. All `xs` (n, d) hold the same values."""
    caches = []
    for shard, x in zip(shards, xs, strict=True):
        gate_out, up_out = x @ shard.gate, x @ shard.up
        caches.append(SwigluCache(x, gate_out, up_out, silu(gate_out) * up_out))
    partial = [cache.hidden @ shard.down for cache, shard in zip(caches, shards, strict=True)]
    return all_reduce(fabric, partial), caches


def tp_swiglu_backward(
    fabric: Fabric, shards: Sequence[SwigluWeights], caches: Sequence[SwigluCache], grad_ys: Sequence[Array]
) -> tuple[list[Array], list[SwigluWeights]]:
    """Return the gradient by x on every rank, and by each rank's own shard, with one all-reduce.

    `grad_ys[r]` is the gradient by the full output y, the same on every rank.
    """
    grad_shards, partial = [], []
    for shard, cache, grad_y in zip(shards, caches, grad_ys, strict=True):
        grad_hidden = grad_y @ shard.down.T
        grad_gate_out = grad_hidden * cache.up_out * silu_grad(cache.gate_out)
        grad_up_out = grad_hidden * silu(cache.gate_out)
        grad_shards.append(SwigluWeights(cache.x.T @ grad_gate_out, cache.x.T @ grad_up_out, cache.hidden.T @ grad_y))
        partial.append(grad_gate_out @ shard.gate.T + grad_up_out @ shard.up.T)
    return all_reduce(fabric, partial), grad_shards


def zero_adamw_step(
    fabric: Fabric,
    params: Sequence[Array],
    local_grads: Sequence[Array],
    states: Sequence[ZeroState],
    config: AdamWConfig,
) -> ZeroStep:
    """One ZeRO-2 update. The global gradient is the sum of `local_grads`; all `params` (1-D) hold the same values.

    Reduce-scatter the gradients, clip by the norm of the whole gradient, update each rank's own chunk of the
    parameters with its own moments, and all-gather the updated chunks.
    """
    cuts = chunk_slices(params[0].size, fabric.p)
    grads = ring_reduce_scatter(fabric, local_grads)
    squares = ring_all_reduce(fabric, [np.array([grad @ grad]) for grad in grads])
    grad_norm = math.sqrt(squares[0][0])
    clip = min(1.0, config.max_norm / (grad_norm + NORM_EPS))
    updated = [
        _adamw(param[cut], clip * grad, state, config)
        for param, cut, grad, state in zip(params, cuts, grads, states, strict=True)
    ]
    full = ring_all_gather(fabric, [chunk for chunk, _ in updated])
    return ZeroStep(full, [state for _, state in updated], grad_norm)


def _adamw(param: Array, grad: Array, state: ZeroState, config: AdamWConfig) -> tuple[Array, ZeroState]:
    step = state.step + 1
    m = config.beta1 * state.m + (1.0 - config.beta1) * grad
    v = config.beta2 * state.v + (1.0 - config.beta2) * grad**2
    m_hat = m / (1.0 - config.beta1**step)
    v_hat = v / (1.0 - config.beta2**step)
    decayed = param * (1.0 - config.lr * config.weight_decay)
    return decayed - config.lr * m_hat / (np.sqrt(v_hat) + config.eps), ZeroState(step, m, v)


def state_bytes_per_rank(n_params: int, p: int, stage: int) -> float:
    """Bytes of weights, gradients and AdamW state on one of p ranks; stage 0 is plain data parallel.

    BF16 weights and gradients (2 + 2 bytes), FP32 master weights and two moments (4 + 8). Stage 1 splits the master
    weights and the moments, stage 2 also the gradients, stage 3 also the BF16 weights. ValueError for other stages.
    """
    kept_whole = {0: 16, 1: 4, 2: 2, 3: 0}
    if stage not in kept_whole or n_params < 0 or p < 1:
        raise ValueError(f"need stage 0..3, n_params >= 0 and p >= 1, got {stage}, {n_params}, {p}")
    whole = kept_whole[stage]
    return n_params * (whole + (16 - whole) / p)


def pipeline_makespan(stage_times_s: Sequence[float], microbatches: int) -> float:
    """Seconds until the last stage finishes the last microbatch.

    Microbatches go through the stages in order; a stage handles one at a time, and starts as soon as it is free and
    the microbatch has left the stage before. Raises ValueError without stages or microbatches.
    """
    if not stage_times_s or microbatches < 1:
        raise ValueError("need at least one stage and one microbatch")
    free_at = [0.0] * len(stage_times_s)
    for _ in range(microbatches):
        ready = 0.0
        for stage, duration in enumerate(stage_times_s):
            ready = max(ready, free_at[stage]) + duration
            free_at[stage] = ready
    return free_at[-1]


def main() -> None:
    """A tensor-parallel MLP against the whole layer, the bytes of each ZeRO stage, and a pipeline of four stages."""
    p, rng = 4, np.random.default_rng(0)
    weights = SwigluWeights(rng.normal(size=(8, 16)), rng.normal(size=(8, 16)), rng.normal(size=(16, 8)))
    x = rng.normal(size=(3, 8))
    whole = (silu(x @ weights.gate) * (x @ weights.up)) @ weights.down
    outputs, _ = tp_swiglu_forward(Fabric(p), shard_swiglu(weights, p), [x] * p)
    print(f"largest difference between {p} ranks and one: {max(np.abs(y - whole).max() for y in outputs):.1e}")
    for stage in range(4):
        print(f"8e9 parameters on 8 ranks, stage {stage}: {state_bytes_per_rank(8 * 10**9, 8, stage) / 1e9:.0f} GB")
    for microbatches in (1, 4, 16):
        print(f"4 stages of 1 s, {microbatches} microbatches: {pipeline_makespan([1.0] * 4, microbatches):.0f} s")


if __name__ == "__main__":
    main()
