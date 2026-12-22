"""A mixture-of-experts layer that replaces the SwiGLU MLP of section 8.2: a linear router, three gating variants
(softmax then top-k as Mixtral and Qwen, top-k then softmax, sigmoid with a selection bias as DeepSeek-V3), dispatch
and combine with one call per expert, expert capacity with an exact drop order, optional shared experts, the Switch
load-balancing loss, the ST-MoE router z-loss and the auxiliary-loss-free bias update of DeepSeek-V3."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

GATINGS = ("softmax_topk", "topk_softmax", "sigmoid")
PRIORITIES = ("position", "score")


@dataclass(frozen=True)
class Routing:
    """Router decision for T tokens: expert ids (T, k) int64 and gate values (T, k), column j = j-th choice."""

    weights: torch.Tensor
    indices: torch.Tensor


@dataclass(frozen=True)
class MoEOutput:
    """Layer output with the same shape as the input, plus what the losses and the bias update need."""

    output: torch.Tensor
    logits: torch.Tensor  # (T, E) router logits, part of the graph
    routing: Routing
    kept: torch.Tensor  # (T, k) bool, False where the assignment was dropped for capacity


# ------------------------------------------------------------------ provided: checks and the expert MLP
def _check_logits(logits: torch.Tensor) -> None:
    if logits.dim() != 2 or logits.shape[1] < 1:
        raise ValueError("logits must have shape (tokens, experts)")
    if not torch.is_floating_point(logits):
        raise ValueError("logits must be a floating point tensor")


def _check_indices(indices: torch.Tensor, n_experts: int) -> None:
    if indices.dim() != 2 or indices.dtype != torch.int64:
        raise ValueError("indices must be an int64 tensor of shape (tokens, k)")
    if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= n_experts):
        raise ValueError("expert index out of range")


class Expert(nn.Module):
    """SwiGLU MLP of section 8.2 with Hugging Face names: down(silu(gate(x)) * up(x)), no bias."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return out


# ------------------------------------------------------------------ routing
def _top_k(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k largest scores per row, largest first, ties broken by the smaller expert index."""
    return torch.sort(scores, dim=-1, descending=True, stable=True).indices[:, :k]


def route(
    logits: torch.Tensor,
    k: int,
    gating: str = "softmax_topk",
    normalize: bool = True,
    bias: torch.Tensor | None = None,
    scaling: float = 1.0,
) -> Routing:
    """Choose k experts per token from router logits (T, E) and return their gate values.

    Computation in dtype promote_types(logits.dtype, float32). Choices are ordered by decreasing selection score, ties
    to the smaller expert index.
    - "softmax_topk": p = softmax(logits); choose the k largest p; weights = chosen p, divided by their sum when
      normalize (Mixtral: normalize; Qwen1.5-MoE: not).
    - "topk_softmax": choose the k largest logits; weights = softmax over the k chosen logits (normalize must be True).
    - "sigmoid": s = sigmoid(logits); choose the k largest s + bias (bias (E,), default zeros, only for selection);
      weights = chosen s (without bias), divided by their sum when normalize.
    Weights are then multiplied by scaling. ValueError on bad shapes, k outside [1, E], unknown gating, bias with a
    gating other than "sigmoid", normalize=False with "topk_softmax", or scaling <= 0.
    """
    _check_logits(logits)
    n_experts = logits.shape[1]
    if not 1 <= k <= n_experts:
        raise ValueError("k must be in [1, n_experts]")
    if gating not in GATINGS:
        raise ValueError(f"unknown gating {gating!r}")
    if bias is not None and (gating != "sigmoid" or bias.shape != (n_experts,)):
        raise ValueError("bias must have shape (n_experts,) and is only used with sigmoid gating")
    if gating == "topk_softmax" and not normalize:
        raise ValueError("topk_softmax always normalises over the chosen experts")
    if scaling <= 0:
        raise ValueError("scaling must be > 0")

    z = logits.to(torch.promote_types(logits.dtype, torch.float32))
    if gating == "softmax_topk":
        probs = torch.softmax(z, dim=-1)
        indices = _top_k(probs, k)
        weights = probs.gather(1, indices)
    elif gating == "topk_softmax":
        indices = _top_k(z, k)
        weights = torch.softmax(z.gather(1, indices), dim=-1)
    else:
        scores = torch.sigmoid(z)
        choice = scores if bias is None else scores + bias.to(scores.dtype)
        indices = _top_k(choice, k)
        weights = scores.gather(1, indices)
    if normalize and gating != "topk_softmax":
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return Routing(weights=weights * scaling, indices=indices)


# ------------------------------------------------------------------ capacity
def expert_capacity(n_tokens: int, n_experts: int, top_k: int, capacity_factor: float) -> int:
    """math.ceil(capacity_factor * n_tokens * top_k / n_experts), evaluated left to right.

    ValueError when n_tokens < 1, n_experts < 1, top_k outside [1, n_experts] or capacity_factor <= 0.
    """
    if n_tokens < 1 or n_experts < 1 or not 1 <= top_k <= n_experts:
        raise ValueError("need n_tokens >= 1 and 1 <= top_k <= n_experts")
    if capacity_factor <= 0:
        raise ValueError("capacity_factor must be > 0")
    return math.ceil(capacity_factor * n_tokens * top_k / n_experts)


def capacity_mask(
    indices: torch.Tensor, weights: torch.Tensor, n_experts: int, capacity: int, priority: str = "position"
) -> torch.Tensor:
    """Which assignments (T, k) an expert holding at most `capacity` tokens keeps.

    Assignments are offered rank by rank: every token's first choice, then every token's second choice, and so on.
    Within one rank, "position" offers tokens by increasing index, "score" by decreasing gate weight (ties to the
    smaller token index). An expert accepts while it holds fewer than `capacity` assignments; the rest are dropped.
    Returns a new bool tensor. ValueError on shape mismatch, bad indices, capacity < 0 or unknown priority.
    """
    _check_indices(indices, n_experts)
    if weights.shape != indices.shape:
        raise ValueError("weights and indices must have the same shape")
    if capacity < 0:
        raise ValueError("capacity must be >= 0")
    if priority not in PRIORITIES:
        raise ValueError(f"unknown priority {priority!r}")
    n_tokens, k = indices.shape
    kept = torch.zeros(indices.shape, dtype=torch.bool, device=indices.device)
    load = [0] * n_experts
    expert_of = indices.tolist()
    for slot in range(k):
        tokens = list(range(n_tokens))
        if priority == "score":
            column = weights[:, slot].tolist()
            tokens.sort(key=lambda t: (-column[t], t))
        for token in tokens:
            expert = expert_of[token][slot]
            if load[expert] < capacity:
                load[expert] += 1
                kept[token, slot] = True
    return kept


# ------------------------------------------------------------------ the layer
class MoELayer(nn.Module):
    """Router + n_experts SwiGLU experts (+ optional shared experts that see every token)."""

    expert_bias: torch.Tensor

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int,
        top_k: int,
        gating: str = "softmax_topk",
        normalize: bool = True,
        scaling: float = 1.0,
        n_shared: int = 0,
        capacity_factor: float | None = None,
        priority: str = "position",
    ) -> None:
        super().__init__()
        if min(d_model, d_ff, n_experts) < 1 or not 1 <= top_k <= n_experts or n_shared < 0:
            raise ValueError("bad sizes")
        if gating not in GATINGS or priority not in PRIORITIES:
            raise ValueError("unknown gating or priority")
        if capacity_factor is not None and capacity_factor <= 0:
            raise ValueError("capacity_factor must be > 0")
        self.n_experts, self.top_k = n_experts, top_k
        self.gating, self.normalize, self.scaling = gating, normalize, scaling
        self.capacity_factor, self.priority = capacity_factor, priority
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(Expert(d_model, d_ff) for _ in range(n_experts))
        self.shared = nn.ModuleList(Expert(d_model, d_ff) for _ in range(n_shared))
        self.register_buffer("expert_bias", torch.zeros(n_experts))  # used for selection with sigmoid gating only

    def forward(self, x: torch.Tensor) -> MoEOutput:
        """x (..., d_model) -> MoEOutput with output of the same shape.

        Flatten to (T, d). logits = router(x). routing = route(logits, top_k, gating, normalize, bias=expert_bias for
        sigmoid gating else None, scaling). kept = capacity_mask(..., expert_capacity(T, E, k, capacity_factor),
        priority) when capacity_factor is set, else all True. Output = sum over kept assignments of
        weight * expert(x_token), computed with one call per expert on the stacked tokens routed to it (increasing token
        index; no call for an expert without kept tokens), plus the unweighted sum of the shared experts on every
        token. Result in x's dtype.
        """
        shape = x.shape
        tokens = x.reshape(-1, shape[-1])
        logits = self.router(tokens)
        bias = self.expert_bias if self.gating == "sigmoid" else None
        routing = route(logits, self.top_k, self.gating, self.normalize, bias, self.scaling)
        if self.capacity_factor is None:
            kept = torch.ones(routing.indices.shape, dtype=torch.bool, device=routing.indices.device)
        else:
            capacity = expert_capacity(tokens.shape[0], self.n_experts, self.top_k, self.capacity_factor)
            kept = capacity_mask(routing.indices, routing.weights, self.n_experts, capacity, self.priority)
        out = torch.zeros_like(tokens)
        for expert_id, expert in enumerate(self.experts):
            token_ids, slots = torch.where((routing.indices == expert_id) & kept)
            if token_ids.numel() == 0:
                continue
            gate = routing.weights[token_ids, slots].to(tokens.dtype)
            out = out.index_add(0, token_ids, expert(tokens[token_ids]) * gate[:, None])
        for shared in self.shared:
            out = out + shared(tokens)
        return MoEOutput(output=out.reshape(shape), logits=logits, routing=routing, kept=kept)


# ------------------------------------------------------------------ losses and bias balancing
def load_balancing_loss(logits: torch.Tensor, indices: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Switch loss E * sum_i f_i * P_i.

    f_i = (number of (token, slot) assignments to expert i) / (T * k), so sum f = 1 (no gradient);
    P_i = mean over tokens of softmax(logits)_i computed in promote_types(dtype, float32) (gradient flows here).
    Equals 1 under perfectly uniform routing. 0-dim tensor. ValueError when shapes or n_experts disagree.
    """
    _check_logits(logits)
    _check_indices(indices, n_experts)
    if logits.shape[1] != n_experts or indices.shape[0] != logits.shape[0]:
        raise ValueError("logits must be (T, n_experts) and indices (T, k)")
    counts = torch.bincount(indices.reshape(-1), minlength=n_experts)
    z = logits.to(torch.promote_types(logits.dtype, torch.float32))
    f = counts.to(z.dtype) / indices.numel()
    p = torch.softmax(z, dim=-1).mean(dim=0)
    return n_experts * (f * p).sum()


def router_z_loss(logits: torch.Tensor) -> torch.Tensor:
    """ST-MoE z-loss: mean over tokens of logsumexp(logits)^2, in promote_types(dtype, float32). 0-dim tensor."""
    _check_logits(logits)
    z = logits.to(torch.promote_types(logits.dtype, torch.float32))
    return torch.logsumexp(z, dim=-1).pow(2).mean()


def update_expert_bias(bias: torch.Tensor, indices: torch.Tensor, n_experts: int, gamma: float) -> torch.Tensor:
    """DeepSeek-V3 auxiliary-loss-free balancing, one step: a new tensor bias + gamma * sign(mean_load - load_i).

    load_i = number of (token, slot) assignments to expert i, mean_load = T * k / E. Overloaded experts go down by
    gamma, underloaded go up, exactly balanced ones stay. Same dtype as bias, input untouched. ValueError on shape
    mismatch or gamma < 0.
    """
    _check_indices(indices, n_experts)
    if bias.shape != (n_experts,):
        raise ValueError("bias must have shape (n_experts,)")
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    load = torch.bincount(indices.reshape(-1), minlength=n_experts).to(torch.float64)
    mean_load = indices.numel() / n_experts
    step = gamma * torch.sign(mean_load - load)
    return bias + step.to(bias.dtype)


if __name__ == "__main__":
    torch.manual_seed(0)
    layer = MoELayer(d_model=16, d_ff=32, n_experts=8, top_k=2)
    with torch.no_grad():
        result = layer(torch.randn(4, 64, 16))
        loads = torch.bincount(result.routing.indices.reshape(-1), minlength=8).tolist()
        print("tokens per expert:", loads)
        aux = load_balancing_loss(result.logits, result.routing.indices, 8)
        print("aux loss:", round(float(aux), 4), "(1 = uniform)")
        print("z-loss:", round(float(router_z_loss(result.logits)), 4))
