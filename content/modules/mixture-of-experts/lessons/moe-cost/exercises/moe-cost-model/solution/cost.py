"""Cost model of a mixture-of-experts decoder from its config: total and active parameters, forward FLOPs per token,
expected number of distinct experts a decode batch touches, weight bytes read per decode step and arithmetic
intensity, plus a Monte Carlo check of the distinct-expert count under skewed routing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MoEConfig:
    """A Llama-style decoder whose MLP is a mixture of SwiGLU experts in every layer except the first n_dense_layers.

    Attention per layer is GQA (q, k, v, o without bias, plus q/k/v biases when qkv_bias) unless attn_params is given
    (e.g. MLA). Each layer has two RMSNorm weights of size d_model, plus one final norm. Each MoE layer has a router
    (n_experts x d_model), n_experts routed experts of width moe_d_ff, n_shared shared experts of width shared_d_ff
    (seen by every token) and, when shared_gate, a d_model -> 1 sigmoid gate on the shared output (Qwen2-MoE).
    """

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    n_experts: int
    top_k: int
    moe_d_ff: int
    n_dense_layers: int = 0
    dense_d_ff: int = 0
    n_shared: int = 0
    shared_d_ff: int = 0
    shared_gate: bool = False
    qkv_bias: bool = False
    tie_embeddings: bool = False
    attn_params: int | None = None

    def __post_init__(self) -> None:
        sizes = (self.vocab_size, self.d_model, self.n_layers, self.n_heads, self.n_kv_heads, self.head_dim)
        if min(sizes) < 1 or min(self.n_experts, self.moe_d_ff) < 1:
            raise ValueError("all sizes must be >= 1")
        if not 1 <= self.top_k <= self.n_experts:
            raise ValueError("top_k must be in [1, n_experts]")
        if not 0 <= self.n_dense_layers <= self.n_layers or (self.n_dense_layers > 0 and self.dense_d_ff < 1):
            raise ValueError("n_dense_layers must be in [0, n_layers] and dense layers need dense_d_ff >= 1")
        if self.n_shared < 0 or (self.n_shared > 0 and self.shared_d_ff < 1):
            raise ValueError("shared experts need shared_d_ff >= 1")
        if self.shared_gate and self.n_shared == 0:
            raise ValueError("shared_gate needs shared experts")
        if self.attn_params is not None and self.attn_params < 1:
            raise ValueError("attn_params must be >= 1")

    @property
    def n_moe_layers(self) -> int:
        return self.n_layers - self.n_dense_layers


@dataclass(frozen=True)
class ParamCounts:
    embedding: int  # input embedding plus a separate lm_head when untied
    attention: int  # all layers
    norms: int
    dense_mlp: int  # MLPs of the dense layers
    router: int
    shared: int  # shared experts and their gates, all MoE layers
    routed_total: int  # every routed expert of every MoE layer
    routed_active: int  # top_k routed experts per MoE layer
    total: int
    active: int  # total with routed_total replaced by routed_active


def swiglu_params(d_model: int, d_ff: int) -> int:
    """gate, up and down projections without bias."""
    return 3 * d_model * d_ff


# ------------------------------------------------------------------ parameters and FLOPs
def attention_params_per_layer(cfg: MoEConfig) -> int:
    """cfg.attn_params when given, else 2*d*H*hd + 2*d*Hkv*hd, plus H*hd + 2*Hkv*hd when qkv_bias."""
    if cfg.attn_params is not None:
        return cfg.attn_params
    q_width, kv_width = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim
    params = 2 * cfg.d_model * q_width + 2 * cfg.d_model * kv_width
    if cfg.qkv_bias:
        params += q_width + 2 * kv_width
    return params


def param_counts(cfg: MoEConfig) -> ParamCounts:
    """Exact parameter counts by component (see MoEConfig for the architecture)."""
    d, n_moe = cfg.d_model, cfg.n_moe_layers
    embedding = cfg.vocab_size * d * (1 if cfg.tie_embeddings else 2)
    attention = cfg.n_layers * attention_params_per_layer(cfg)
    norms = 2 * d * cfg.n_layers + d
    dense_mlp = cfg.n_dense_layers * swiglu_params(d, cfg.dense_d_ff)
    router = n_moe * cfg.n_experts * d
    shared_per_layer = cfg.n_shared * swiglu_params(d, cfg.shared_d_ff) + (d if cfg.shared_gate else 0)
    shared = n_moe * shared_per_layer
    expert = swiglu_params(d, cfg.moe_d_ff)
    routed_total = n_moe * cfg.n_experts * expert
    routed_active = n_moe * cfg.top_k * expert
    total = embedding + attention + norms + dense_mlp + router + shared + routed_total
    return ParamCounts(
        embedding=embedding,
        attention=attention,
        norms=norms,
        dense_mlp=dense_mlp,
        router=router,
        shared=shared,
        routed_total=routed_total,
        routed_active=routed_active,
        total=total,
        active=total - routed_total + routed_active,
    )


def flops_per_token(cfg: MoEConfig) -> int:
    """Forward FLOPs of one token, weight matmuls only: 2 * (attention + dense MLP + router + shared + routed_active +
    lm_head), lm_head = vocab_size * d_model (tied or not). No norms, no embedding lookup, no attention core."""
    p = param_counts(cfg)
    matmul = p.attention + p.dense_mlp + p.router + p.shared + p.routed_active + cfg.vocab_size * cfg.d_model
    return 2 * matmul


# ------------------------------------------------------------------ decode at batch B
def expected_distinct_experts(n_experts: int, top_k: int, batch: int) -> float:
    """E * (1 - (1 - k/E) ** B): expected experts of one layer chosen by at least one of B tokens, each token picking
    a uniformly random set of k distinct experts, independently. ValueError on E < 1, k outside [1, E], B < 1."""
    if n_experts < 1 or not 1 <= top_k <= n_experts or batch < 1:
        raise ValueError("need E >= 1, 1 <= k <= E and batch >= 1")
    return n_experts * (1.0 - (1.0 - top_k / n_experts) ** batch)


def decode_step_bytes(cfg: MoEConfig, batch: int, bytes_per_param: float = 2.0) -> float:
    """Weight bytes read by one decode step of `batch` tokens under uniform routing (KV cache not included).

    bytes_per_param * (attention + norms + dense MLP + router + shared + lm_head + n_moe_layers *
    expected_distinct_experts(E, k, batch) * one expert's parameters); lm_head = vocab_size * d_model, tied or not;
    the input embedding table is not counted (only `batch` rows are gathered). ValueError on batch < 1 or
    bytes_per_param <= 0.
    """
    if bytes_per_param <= 0:
        raise ValueError("bytes_per_param must be > 0")
    p = param_counts(cfg)
    always = p.attention + p.norms + p.dense_mlp + p.router + p.shared + cfg.vocab_size * cfg.d_model
    touched = cfg.n_moe_layers * expected_distinct_experts(cfg.n_experts, cfg.top_k, batch)
    return bytes_per_param * (always + touched * swiglu_params(cfg.d_model, cfg.moe_d_ff))


def arithmetic_intensity(cfg: MoEConfig, batch: int, bytes_per_param: float = 2.0) -> float:
    """batch * flops_per_token(cfg) / decode_step_bytes(cfg, batch, bytes_per_param), in FLOP per byte."""
    return batch * flops_per_token(cfg) / decode_step_bytes(cfg, batch, bytes_per_param)


# ------------------------------------------------------------------ skewed routing
def simulate_distinct_experts(
    probs: np.ndarray, top_k: int, batch: int, n_trials: int, rng: np.random.Generator
) -> float:
    """Mean number of distinct experts chosen by `batch` tokens, over n_trials Monte Carlo trials.

    Each trial draws g = rng.gumbel(size=(batch, E)) (one call per trial, in order); every token chooses the top_k
    largest log(probs) + g (sampling k experts without replacement with probabilities proportional to probs); the
    trial's value is the number of distinct experts chosen by the batch. ValueError when probs is not 1-D, has
    negative entries, does not sum to 1 (atol 1e-9), has fewer than top_k positive entries, or batch, n_trials,
    top_k < 1. probs is not modified.
    """
    p = np.array(probs, dtype=np.float64)
    if p.ndim != 1 or (p < 0).any() or abs(p.sum() - 1.0) > 1e-9:
        raise ValueError("probs must be a 1-D probability vector")
    if top_k < 1 or int((p > 0).sum()) < top_k or batch < 1 or n_trials < 1:
        raise ValueError("need top_k >= 1 positive probabilities, batch >= 1 and n_trials >= 1")
    with np.errstate(divide="ignore"):
        log_p = np.log(p)
    total = 0
    for _ in range(n_trials):
        scores = log_p + rng.gumbel(size=(batch, p.size))
        chosen = np.argpartition(-scores, top_k - 1, axis=1)[:, :top_k]
        total += np.unique(chosen).size
    return total / n_trials


if __name__ == "__main__":
    mixtral = MoEConfig(
        vocab_size=32000, d_model=4096, n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128,
        n_experts=8, top_k=2, moe_d_ff=14336,
    )  # fmt: skip
    counts = param_counts(mixtral)
    print(f"Mixtral 8x7B: total {counts.total:,}, active {counts.active:,}")
    for b in (1, 4, 16, 64):
        print(f"  B={b:3d}: experts/layer {expected_distinct_experts(8, 2, b):.2f}, "
              f"GiB/step {decode_step_bytes(mixtral, b) / 2**30:.1f}, "
              f"FLOP/byte {arithmetic_intensity(mixtral, b):.2f}")  # fmt: skip
