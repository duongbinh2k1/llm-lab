"""The time of one engine step: exact work counts, the cost model, fitting its constants, predicting a generation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

FloatArray = np.ndarray


@dataclass(frozen=True)
class ModelSpec:
    """`params` counts every parameter. The embedding table has vocab_size * d_model of them; when it is tied the
    output layer is the same table, otherwise the output layer is a second table of that size."""

    params: int
    vocab_size: int
    d_model: int
    layers: int
    kv_heads: int
    head_dim: int
    tied_embeddings: bool
    bytes_per_element: int = 2

    @property
    def table_params(self) -> int:
        return self.vocab_size * self.d_model

    @property
    def kv_bytes_per_token(self) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * self.bytes_per_element


@dataclass(frozen=True)
class StepWork:
    flops: int  # matrix products with the weights
    weight_bytes: int  # weights read, once per step
    cache_bytes: int  # KV cache read


@dataclass(frozen=True)
class StepConstants:
    """`flops_per_s` is eta_F * F and `bytes_per_s` is eta_W * W: rates that are reached, not peaks."""

    t0_s: float
    flops_per_s: float
    bytes_per_s: float


@dataclass(frozen=True)
class Fit:
    constants: StepConstants
    worst_error: float  # largest |predicted / measured - 1|
    compute_bound: tuple[bool, ...]  # one flag per measured step, in input order


@dataclass(frozen=True)
class GenerationTime:
    ttft_s: float
    itl_s: tuple[float, ...]

    @property
    def total_s(self) -> float:
        return self.ttft_s + sum(self.itl_s)


def step_work(model: ModelSpec, tokens: int, logit_rows: int, cached_tokens: int) -> StepWork:
    """Work of a step that sends `tokens` tokens through the layers, computes logits for `logit_rows` of them and
    reads `cached_tokens` tokens of KV cache.

    The input embedding is a lookup: no FLOP, and no bytes unless the table is also the output layer. Every other
    parameter costs 2 FLOP per token, the output layer 2 FLOP per logit row. Attention FLOP and the cache being
    written are left out. ValueError unless 1 <= logit_rows <= tokens and cached_tokens >= 0.
    """
    if not 1 <= logit_rows <= tokens or cached_tokens < 0:
        raise ValueError("need 1 <= logit_rows <= tokens and cached_tokens >= 0")
    tables = 1 if model.tied_embeddings else 2
    body = model.params - tables * model.table_params
    return StepWork(
        flops=2 * body * tokens + 2 * model.table_params * logit_rows,
        weight_bytes=model.bytes_per_element * (body + model.table_params),
        cache_bytes=model.kv_bytes_per_token * cached_tokens,
    )


def prefill_work(model: ModelSpec, prompt_tokens: int) -> StepWork:
    """A whole prompt in one step: logits only at its last position, nothing cached."""
    return step_work(model, prompt_tokens, 1, 0)


def decode_work(model: ModelSpec, cached: Sequence[int]) -> StepWork:
    """One new token for every sequence; cached[i] is the number of tokens sequence i has in the cache."""
    return step_work(model, len(cached), len(cached), sum(cached))


def mixed_work(model: ModelSpec, cached: Sequence[int], chunk: int, chunk_cached: int, is_last: bool) -> StepWork:
    """One new token for every sequence of `cached`, plus `chunk` prompt tokens of one more request, of which
    `chunk_cached` earlier tokens are in the cache. The chunk needs one row of logits when it ends its prompt.
    A step without any row of logits (no decode, and a chunk that does not end its prompt) is a ValueError, as in
    `step_work`.
    """
    return step_work(model, len(cached) + chunk, len(cached) + int(is_last), sum(cached) + chunk_cached)


def step_time(work: StepWork, constants: StepConstants) -> float:
    """t0 + max(time to compute the matrix products, time to read the weights) + time to read the cache."""
    linear = max(work.flops / constants.flops_per_s, work.weight_bytes / constants.bytes_per_s)
    return constants.t0_s + linear + work.cache_bytes / constants.bytes_per_s


def knee_batch(model: ModelSpec, constants: StepConstants) -> int:
    """The smallest number of decoding sequences whose matrix products take at least as long as reading the weights."""
    one = decode_work(model, [0])
    seconds_to_read = one.weight_bytes / constants.bytes_per_s
    batch = max(1, int(seconds_to_read * constants.flops_per_s / one.flops) - 1)
    while batch * one.flops / constants.flops_per_s < seconds_to_read:
        batch += 1
    return batch


def _solve(work: FloatArray, seconds: FloatArray, compute_bound: FloatArray) -> StepConstants | None:
    """Least squares on relative error when the limit of every step is given; None if it has no usable solution."""
    flops, weights, cache = work.T
    columns = np.column_stack([np.ones_like(seconds), compute_bound * flops, ~compute_bound * weights + cache])
    scale = np.maximum(np.abs(columns).max(axis=0), 1.0)
    scaled = columns / scale / seconds[:, None]
    ones = np.ones_like(seconds)
    solution, _, rank, _ = np.linalg.lstsq(scaled, ones, rcond=1e-9)
    if rank < 3:
        return None
    if solution[0] < 0:
        solution = np.array([0.0, *np.linalg.lstsq(scaled[:, 1:], ones, rcond=1e-9)[0]])
    t0_s, per_flop, per_byte = (float(v) for v in solution / scale)
    if per_flop <= 0 or per_byte <= 0:
        return None
    return StepConstants(t0_s, 1 / per_flop, 1 / per_byte)


def fit_constants(works: Sequence[StepWork], seconds: Sequence[float]) -> Fit:
    """Constants with a small sum of (predicted / measured - 1)^2 over the measured steps, by trying thresholds.

    Which steps are compute-bound is unknown, but it is decided by a threshold on flops / weight_bytes. For every
    distinct value v of that ratio, take the steps with ratio >= v as compute-bound and the others as
    memory-bound; the prediction is then linear in (t0, 1 / flops_per_s, 1 / bytes_per_s). Skip a threshold whose
    least-squares problem does not determine all three (rank below 3). If t0 comes out negative, solve again with
    t0 = 0. Then skip a threshold that gives a rate that is not positive. Among the rest return the constants with
    the smallest error, computed with `step_time`.

    A small error does not prove the constants: a step alone on its side of the threshold is always fitted exactly.

    `compute_bound` in the result says which side of the maximum is at least as large under those constants.
    ValueError unless there is one positive time per step; also when no threshold is left, because then the
    measurements do not determine the constants or contradict the model.
    """
    times = np.array(seconds, dtype=float)
    if len(works) != len(times) or len(times) == 0 or not (times > 0).all():
        raise ValueError("need one positive time per step")
    work = np.array([[w.flops, w.weight_bytes, w.cache_bytes] for w in works], dtype=float)
    ratio = work[:, 0] / work[:, 1]
    best: tuple[float, StepConstants, FloatArray] | None = None
    for threshold in np.unique(ratio):
        constants = _solve(work, times, ratio >= threshold)
        if constants is None:
            continue
        errors = np.array([step_time(w, constants) for w in works]) / times - 1
        loss = float(errors @ errors)
        if best is None or loss < best[0]:
            best = (loss, constants, errors)
    if best is None:
        raise ValueError("these steps do not determine t0, flops_per_s and bytes_per_s")
    _, constants, errors = best
    limits = tuple(w.flops / constants.flops_per_s >= w.weight_bytes / constants.bytes_per_s for w in works)
    return Fit(constants, float(np.abs(errors).max()), limits)


def predict_generation(
    model: ModelSpec, constants: StepConstants, prompt_tokens: int, output_tokens: int
) -> GenerationTime:
    """One request alone on the engine: a prefill gives the first token, then output_tokens - 1 decode steps.

    The first decode step reads prompt_tokens cached tokens, and each later one reads one more.
    ValueError unless prompt_tokens >= 1 and output_tokens >= 1.
    """
    if prompt_tokens < 1 or output_tokens < 1:
        raise ValueError("need prompt_tokens >= 1 and output_tokens >= 1")
    contexts = range(prompt_tokens, prompt_tokens + output_tokens - 1)
    gaps = tuple(step_time(decode_work(model, [n]), constants) for n in contexts)
    return GenerationTime(step_time(prefill_work(model, prompt_tokens), constants), gaps)


# Medians in milliseconds measured on an RTX 5060 Ti (torch 2.16.0, BF16, eager), Llama 3.2 3B shape, random weights.
MODEL_3B = ModelSpec(3_212_749_824, 128_256, 3_072, 28, 8, 128, tied_embeddings=True)
MEASURED_PREFILL = {16: 20.61, 64: 20.98, 128: 25.10, 256: 40.34, 512: 73.95, 1_024: 144.08, 2_048: 292.52}
MEASURED_DECODE = {
    (1, 512): 20.29,
    (1, 8_000): 22.16,
    (4, 4_096): 24.46,
    (8, 512): 21.74,
    (8, 4_096): 32.33,
    (16, 2_048): 32.63,
    (32, 512): 27.75,
    (64, 64): 24.12,
    (64, 512): 34.09,
    (128, 64): 30.55,
    (256, 64): 54.28,
    (512, 64): 104.18,
}


def main() -> None:
    works = [prefill_work(MODEL_3B, p) for p in MEASURED_PREFILL]
    works += [decode_work(MODEL_3B, [n] * batch) for batch, n in MEASURED_DECODE]
    fit = fit_constants(works, [ms / 1e3 for ms in (*MEASURED_PREFILL.values(), *MEASURED_DECODE.values())])
    c = fit.constants
    print(f"t0 {c.t0_s * 1e3:.1f} ms, {c.flops_per_s / 1e12:.1f} TFLOP/s, {c.bytes_per_s / 1e9:.0f} GB/s reached")
    print(f"worst error {fit.worst_error:.0%}, knee at a batch of {knee_batch(MODEL_3B, c)}")
    time = predict_generation(MODEL_3B, c, prompt_tokens=3_000, output_tokens=100)
    print(f"P = 3000, T = 100: TTFT {time.ttft_s:.2f} s, total {time.total_s:.2f} s (measured: 0.44 s and 2.52 s)")


if __name__ == "__main__":
    main()
