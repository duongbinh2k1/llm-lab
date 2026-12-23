"""Budget of a pre-training run from a Llama-style config: parameter count, training FLOPs (6N per token plus the
causal attention term, optionally the recompute of activation checkpointing), GPU-hours from peak FLOP/s and MFU,
training memory per parameter, checkpoint size, Young's checkpoint interval, and an exact event simulation of a run
with checkpoints and failures at given times."""

from __future__ import annotations

import math
from dataclasses import dataclass

SECONDS_PER_HOUR = 3600.0


@dataclass(frozen=True)
class ModelConfig:
    """Llama-style decoder: GQA attention without bias, SwiGLU MLP, two RMSNorm weights per layer plus a final one,
    an input embedding and an lm_head (one shared matrix when tie_embeddings)."""

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    tie_embeddings: bool = False

    def __post_init__(self) -> None:
        sizes = (self.vocab_size, self.d_model, self.n_layers, self.n_heads, self.n_kv_heads, self.head_dim, self.d_ff)
        if min(sizes) < 1:
            raise ValueError("all sizes must be >= 1")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be a multiple of n_kv_heads")


@dataclass(frozen=True)
class MemoryBreakdown:
    weights: float  # bytes
    grads: float
    master: float
    optimizer: float
    total: float


@dataclass(frozen=True)
class RunResult:
    wall_time: float  # seconds from start to the end of the last unit of work
    n_failures: int  # failures that hit the run (during work, a checkpoint or a restart)
    n_checkpoints: int  # checkpoints completed
    lost_work: float  # seconds of computed work thrown away by failures
    goodput: float  # work / wall_time


# ------------------------------------------------------------------ parameters and FLOPs
def param_count(cfg: ModelConfig) -> int:
    """embedding V*d (twice when not tied) + n_layers * (2*d*H*hd + 2*d*Hkv*hd + 3*d*d_ff + 2*d) + d."""
    d = cfg.d_model
    attention = 2 * d * cfg.n_heads * cfg.head_dim + 2 * d * cfg.n_kv_heads * cfg.head_dim
    per_layer = attention + 3 * d * cfg.d_ff + 2 * d
    embedding = cfg.vocab_size * d * (1 if cfg.tie_embeddings else 2)
    return embedding + cfg.n_layers * per_layer + d


def attention_flops_per_token(cfg: ModelConfig, seq_len: int) -> float:
    """Training FLOPs per token of the attention core (q k^T and probabilities times v) under a causal mask, forward
    plus backward: 6 * n_layers * n_heads * head_dim * (seq_len + 1). The forward of a token that sees j keys costs
    4 * H * hd * j per layer, and j averages (seq_len + 1) / 2. ValueError when seq_len < 1."""
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    return 6.0 * cfg.n_layers * cfg.n_heads * cfg.head_dim * (seq_len + 1)


def training_flops(cfg: ModelConfig, tokens: float, seq_len: int, recompute: bool = False) -> float:
    """tokens * (6 * param_count(cfg) + attention_flops_per_token(cfg, seq_len)); with recompute (activation
    checkpointing, every forward done twice) the result is multiplied by 4/3. ValueError when tokens <= 0."""
    if tokens <= 0:
        raise ValueError("tokens must be > 0")
    per_token = 6.0 * param_count(cfg) + attention_flops_per_token(cfg, seq_len)
    return tokens * per_token * (4.0 / 3.0 if recompute else 1.0)


def gpu_hours(flops: float, peak_flops_per_gpu: float, mfu: float) -> float:
    """flops / (peak_flops_per_gpu * mfu) / 3600. ValueError when flops < 0, peak <= 0 or mfu not in (0, 1]."""
    if flops < 0 or peak_flops_per_gpu <= 0 or not 0.0 < mfu <= 1.0:
        raise ValueError("need flops >= 0, peak > 0 and 0 < mfu <= 1")
    return flops / (peak_flops_per_gpu * mfu) / SECONDS_PER_HOUR


def model_flops_utilization(
    tokens_per_second: float, flops_per_token: float, n_gpus: int, peak_flops_per_gpu: float
) -> float:
    """tokens_per_second * flops_per_token / (n_gpus * peak_flops_per_gpu). ValueError on a non-positive argument."""
    if min(tokens_per_second, flops_per_token, n_gpus, peak_flops_per_gpu) <= 0:
        raise ValueError("all arguments must be > 0")
    return tokens_per_second * flops_per_token / (n_gpus * peak_flops_per_gpu)


# ------------------------------------------------------------------ memory and checkpoints
def training_memory(
    n_params: int,
    weight_bytes: float = 2.0,
    grad_bytes: float = 2.0,
    master_bytes: float = 4.0,
    optimizer_bytes: float = 8.0,
) -> MemoryBreakdown:
    """Bytes of model state for mixed-precision AdamW (activations not included): each component is n_params times its
    bytes per parameter; the defaults are BF16 weights and gradients, an FP32 master copy and two FP32 Adam moments,
    16 bytes per parameter. ValueError when n_params < 0 or a byte count is negative."""
    if n_params < 0 or min(weight_bytes, grad_bytes, master_bytes, optimizer_bytes) < 0:
        raise ValueError("n_params and byte counts must be >= 0")
    parts = [n_params * b for b in (weight_bytes, grad_bytes, master_bytes, optimizer_bytes)]
    weights, grads, master, optimizer = parts
    return MemoryBreakdown(weights, grads, master, optimizer, sum(parts))


def checkpoint_bytes(n_params: int, master_bytes: float = 4.0, optimizer_bytes: float = 8.0) -> float:
    """Bytes needed to resume exactly: n_params * (master_bytes + optimizer_bytes); the BF16 weights are a rounding of
    the master copy and need not be saved. ValueError on negative arguments."""
    if n_params < 0 or min(master_bytes, optimizer_bytes) < 0:
        raise ValueError("arguments must be >= 0")
    return n_params * (master_bytes + optimizer_bytes)


def young_interval(checkpoint_cost: float, mtbf: float) -> float:
    """sqrt(2 * checkpoint_cost * mtbf): the compute time between checkpoints that minimises the first-order waste
    checkpoint_cost / tau + tau / (2 * mtbf). ValueError unless both are > 0."""
    if checkpoint_cost <= 0 or mtbf <= 0:
        raise ValueError("checkpoint_cost and mtbf must be > 0")
    return math.sqrt(2.0 * checkpoint_cost * mtbf)


# ------------------------------------------------------------------ event simulation
def simulate_run(
    work: float, interval: float, checkpoint_cost: float, restart_cost: float, failure_times: list[float]
) -> RunResult:
    """Exact simulation of a run needing `work` seconds of compute, starting at time 0 with nothing saved.

    Repeat until all work is saved: the next segment computes seg = min(interval, work - saved) seconds and, unless
    saved + seg >= work, then writes a checkpoint for checkpoint_cost seconds; the segment's work counts as saved only
    when the whole segment (compute and checkpoint) ends at or before the next failure. A failure at time f with
    start <= f < end of the segment stops it at f: lost_work += min(f - start, seg), then a restart of restart_cost
    seconds begins at f (a failure during the restart, start <= f < end, starts a new restart at f). The run resumes
    from the last checkpoint. Failure times are used in increasing order, each at most once; times before the current
    clock are ignored. ValueError unless work > 0, interval > 0, both costs >= 0 and the times are finite.
    """
    if work <= 0 or interval <= 0 or checkpoint_cost < 0 or restart_cost < 0:
        raise ValueError("need work > 0, interval > 0 and costs >= 0")
    times = sorted(float(f) for f in failure_times)
    if any(not math.isfinite(f) for f in times):
        raise ValueError("failure times must be finite")
    clock, saved, lost, next_fail = 0.0, 0.0, 0.0, 0
    n_failures = n_checkpoints = 0

    def pop_failure_before(end: float) -> float | None:
        nonlocal next_fail
        while next_fail < len(times) and times[next_fail] < clock:
            next_fail += 1  # in the past: ignored
        if next_fail < len(times) and times[next_fail] < end:
            next_fail += 1
            return times[next_fail - 1]
        return None

    while saved < work:
        seg = min(interval, work - saved)
        final = saved + seg >= work
        end = clock + seg + (0.0 if final else checkpoint_cost)
        failure = pop_failure_before(end)
        if failure is None:
            clock, saved = end, saved + seg
            n_checkpoints += 0 if final else 1
            continue
        lost += min(failure - clock, seg)
        clock, n_failures = failure, n_failures + 1
        while (again := pop_failure_before(clock + restart_cost)) is not None:
            clock, n_failures = again, n_failures + 1
        clock += restart_cost
    return RunResult(clock, n_failures, n_checkpoints, lost, work / clock)


if __name__ == "__main__":
    llama3_8b = ModelConfig(128256, 4096, 32, 32, 8, 128, 14336)
    n = param_count(llama3_8b)
    c = training_flops(llama3_8b, 15e12, 8192)
    print(f"Llama 3 8B: N = {n:,}, C(15T tokens, n=8192) = {c:.3e} FLOP")
    print(f"  H100 SXM BF16 dense 989.5 TFLOP/s at 40% MFU: {gpu_hours(c, 989.5e12, 0.4) / 1e6:.2f} M GPU-hours")
    print(f"  model state {training_memory(n).total / 2**30:.1f} GiB, checkpoint {checkpoint_bytes(n) / 2**30:.1f} GiB")
    tau = young_interval(60.0, 3 * 3600.0)
    print(f"  Young interval for 60 s checkpoints and a 3 h MTBF: {tau:.0f} s")
