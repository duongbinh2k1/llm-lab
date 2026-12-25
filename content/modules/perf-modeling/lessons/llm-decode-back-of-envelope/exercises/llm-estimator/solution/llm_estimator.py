"""Lower bounds for the time of prefill and decode of a decoder-only LLM, from its config and the GPU's datasheet."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """A decoder-only transformer. `params` counts every parameter, a tied embedding once."""

    params: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    d_model: int
    vocab_size: int
    tied_embeddings: bool
    bytes_per_weight: float = 2
    bytes_per_kv: float = 2


@dataclass(frozen=True)
class GpuSpec:
    """Peak FLOP/s of the data type used, byte/s of device memory, and its size in bytes."""

    peak_flops: float
    bandwidth: float
    memory_bytes: int


@dataclass(frozen=True)
class StepWork:
    """What one step computes and reads. Bytes of a cache that is being written are left out."""

    weight_flops: float
    weight_bytes: float
    attention_flops: float
    cache_bytes: float


@dataclass(frozen=True)
class StepBound:
    """Lower bounds, in seconds, for the products with the weights and for attention, which run one after another."""

    weight_s: float
    attention_s: float

    @property
    def total_s(self) -> float:
        return self.weight_s + self.attention_s


@dataclass(frozen=True)
class GenerationBound:
    """ttft_s has no queueing in it. tpot_s is the mean gap between tokens, None when only one token is generated."""

    ttft_s: float
    tpot_s: float | None
    total_s: float


def _require_at_least(minimum: int, **values: int) -> None:
    for name, value in values.items():
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum}, got {value}")


def read_params(model: ModelSpec) -> int:
    """Parameters read in one step: all of them, except an untied input embedding, which is only looked up."""
    return model.params if model.tied_embeddings else model.params - model.vocab_size * model.d_model


def kv_bytes_per_token(model: ModelSpec) -> float:
    """Bytes the KV cache keeps for one token (kappa)."""
    return 2 * model.layers * model.kv_heads * model.head_dim * model.bytes_per_kv


def decode_work(model: ModelSpec, cached_tokens: Sequence[int]) -> StepWork:
    """One decode step: sequence i has cached_tokens[i] tokens in the cache and adds one token.

    Every token passes through all the parameters of read_params, 2 FLOP each. Attention costs 4 FLOP per head,
    per dimension of a head and per cached token, in every layer.
    Raises ValueError when there is no sequence or a count is negative.
    """
    _require_at_least(1, sequences=len(cached_tokens))
    _require_at_least(0, cached_tokens=min(cached_tokens))
    total = sum(cached_tokens)
    params = read_params(model)
    return StepWork(
        weight_flops=2 * params * len(cached_tokens),
        weight_bytes=params * model.bytes_per_weight,
        attention_flops=4 * model.layers * model.heads * model.head_dim * total,
        cache_bytes=kv_bytes_per_token(model) * total,
    )


def prefill_work(model: ModelSpec, batch: int, prompt_tokens: int) -> StepWork:
    """One prefill of `batch` prompts of prompt_tokens tokens each, starting from an empty cache.

    Logits are computed at the last position only, so vocab_size * d_model of the parameters see one token per
    prompt and the rest of read_params see all of them. Attention: token j of a prompt looks at j tokens (itself
    included), at 4 FLOP per head, per dimension of a head and per token looked at. Raises ValueError when an argument
    is below 1.
    """
    _require_at_least(1, batch=batch, prompt_tokens=prompt_tokens)
    head_params = model.vocab_size * model.d_model
    body_params = read_params(model) - head_params
    looks = prompt_tokens * (prompt_tokens + 1) // 2
    return StepWork(
        weight_flops=2 * batch * (body_params * prompt_tokens + head_params),
        weight_bytes=read_params(model) * model.bytes_per_weight,
        attention_flops=4 * model.layers * model.heads * model.head_dim * batch * looks,
        cache_bytes=0,
    )


def step_bound(work: StepWork, gpu: GpuSpec) -> StepBound:
    """Each of the two parts takes at least its compute time and at least its reading time."""
    return StepBound(
        weight_s=max(work.weight_flops / gpu.peak_flops, work.weight_bytes / gpu.bandwidth),
        attention_s=max(work.attention_flops / gpu.peak_flops, work.cache_bytes / gpu.bandwidth),
    )


def critical_batch(model: ModelSpec, gpu: GpuSpec) -> int:
    """Smallest decode batch whose products with the weights are not limited by bandwidth (a tie counts)."""
    return max(1, math.ceil(model.bytes_per_weight * gpu.peak_flops / (2 * gpu.bandwidth)))


def critical_context(model: ModelSpec, gpu: GpuSpec) -> float:
    """Cached tokens (n*) whose reading takes as long as the products of one token with the weights at peak rate."""
    token_s = 2 * read_params(model) / gpu.peak_flops
    return token_s * gpu.bandwidth / kv_bytes_per_token(model)


def decode_rate(model: ModelSpec, gpu: GpuSpec, batch: int, cached_tokens: int) -> float:
    """Upper bound for the output token/s of `batch` sequences with cached_tokens each. ValueError as decode_work."""
    _require_at_least(1, batch=batch)
    return batch / step_bound(decode_work(model, [cached_tokens] * batch), gpu).total_s


def max_sequences(model: ModelSpec, gpu: GpuSpec, tokens_per_sequence: int, reserved_bytes: int) -> int:
    """Sequences whose caches fit beside all the weights and reserved_bytes; 0 when not even one fits.

    Raises ValueError when tokens_per_sequence is below 1 or reserved_bytes is negative.
    """
    _require_at_least(1, tokens_per_sequence=tokens_per_sequence)
    _require_at_least(0, reserved_bytes=reserved_bytes)
    free = gpu.memory_bytes - reserved_bytes - model.params * model.bytes_per_weight
    return max(0, math.floor(free / (kv_bytes_per_token(model) * tokens_per_sequence)))


def generation_bound(
    model: ModelSpec, gpu: GpuSpec, batch: int, prompt_tokens: int, output_tokens: int
) -> GenerationBound:
    """`batch` equal requests that run together: one prefill gives the first token, then output_tokens - 1 decode steps.

    The first decode step finds prompt_tokens tokens in each cache, and every step adds one.
    Raises ValueError when an argument is below 1.
    """
    _require_at_least(1, batch=batch, prompt_tokens=prompt_tokens, output_tokens=output_tokens)
    ttft_s = step_bound(prefill_work(model, batch, prompt_tokens), gpu).total_s
    if output_tokens == 1:
        return GenerationBound(ttft_s, None, ttft_s)
    decode_s = sum(
        step_bound(decode_work(model, [cached] * batch), gpu).total_s
        for cached in range(prompt_tokens, prompt_tokens + output_tokens - 1)
    )
    return GenerationBound(ttft_s, decode_s / (output_tokens - 1), ttft_s + decode_s)


LLAMA_3_8B = ModelSpec(
    params=8_030_261_248,
    layers=32,
    heads=32,
    kv_heads=8,
    head_dim=128,
    d_model=4096,
    vocab_size=128_256,
    tied_embeddings=False,
)
H100 = GpuSpec(peak_flops=989.5e12, bandwidth=3.35e12, memory_bytes=85_520_809_984)
RTX_5060_TI = GpuSpec(peak_flops=47.4e12, bandwidth=448e9, memory_bytes=17_074_421_760)


def main() -> None:
    model, reserved = LLAMA_3_8B, 2 * 1024**3
    for name, gpu in {"H100": H100, "RTX 5060 Ti": RTX_5060_TI}.items():
        print(
            f"{name}: critical batch {critical_batch(model, gpu)}, critical context {critical_context(model, gpu):.0f}"
        )
        for batch, prompt, output in [(1, 512, 128), (8, 2048, 256), (64, 2048, 256)]:
            bound = generation_bound(model, gpu, batch, prompt, output)
            fits = batch <= max_sequences(model, gpu, prompt + output, reserved)
            tpot_ms = (bound.tpot_s or 0) * 1e3
            print(
                f"  batch {batch:3d}, prompt {prompt}, output {output}: TTFT >= {bound.ttft_s * 1e3:7.1f} ms, "
                f"TPOT >= {tpot_ms:6.2f} ms, {'fits' if fits else 'does not fit'}"
            )


if __name__ == "__main__":
    main()
