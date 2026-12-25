"""Lower bounds for the time of prefill and decode of a decoder-only LLM, from its config and the GPU's datasheet."""

from __future__ import annotations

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
    raise NotImplementedError


def kv_bytes_per_token(model: ModelSpec) -> float:
    """Bytes the KV cache keeps for one token (kappa)."""
    raise NotImplementedError


def decode_work(model: ModelSpec, cached_tokens: Sequence[int]) -> StepWork:
    """One decode step: sequence i has cached_tokens[i] tokens in the cache and adds one token.

    Every token passes through all the parameters of read_params, 2 FLOP each. Attention costs 4 FLOP per head,
    per dimension of a head and per cached token, in every layer.
    Raises ValueError when there is no sequence or a count is negative.
    """
    raise NotImplementedError


def prefill_work(model: ModelSpec, batch: int, prompt_tokens: int) -> StepWork:
    """One prefill of `batch` prompts of prompt_tokens tokens each, starting from an empty cache.

    Logits are computed at the last position only, so vocab_size * d_model of the parameters see one token per
    prompt and the rest of read_params see all of them. Attention: token j of a prompt looks at j tokens (itself
    included), at 4 FLOP per head, per dimension of a head and per token looked at. Raises ValueError when an argument
    is below 1.
    """
    raise NotImplementedError


def step_bound(work: StepWork, gpu: GpuSpec) -> StepBound:
    """Each of the two parts takes at least its compute time and at least its reading time."""
    raise NotImplementedError


def critical_batch(model: ModelSpec, gpu: GpuSpec) -> int:
    """Smallest decode batch whose products with the weights are not limited by bandwidth (a tie counts)."""
    raise NotImplementedError


def critical_context(model: ModelSpec, gpu: GpuSpec) -> float:
    """Cached tokens (n*) whose reading takes as long as the products of one token with the weights at peak rate."""
    raise NotImplementedError


def decode_rate(model: ModelSpec, gpu: GpuSpec, batch: int, cached_tokens: int) -> float:
    """Upper bound for the output token/s of `batch` sequences with cached_tokens each. ValueError as decode_work."""
    raise NotImplementedError


def max_sequences(model: ModelSpec, gpu: GpuSpec, tokens_per_sequence: int, reserved_bytes: int) -> int:
    """Sequences whose caches fit beside all the weights and reserved_bytes; 0 when not even one fits.

    Raises ValueError when tokens_per_sequence is below 1 or reserved_bytes is negative.
    """
    raise NotImplementedError


def generation_bound(
    model: ModelSpec, gpu: GpuSpec, batch: int, prompt_tokens: int, output_tokens: int
) -> GenerationBound:
    """`batch` equal requests that run together: one prefill gives the first token, then output_tokens - 1 decode steps.

    The first decode step finds prompt_tokens tokens in each cache, and every step adds one.
    Raises ValueError when an argument is below 1.
    """
    raise NotImplementedError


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
