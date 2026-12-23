"""LoRA and QLoRA from scratch: a low-rank adapter around a frozen linear layer, injection by module name, an
adapter-only state dict, merge and unmerge, and the NF4 storage of QLoRA (16-level codebook at normal quantiles, blocks
of 64 weights scaled by their absolute maximum, two codes per byte, optional double quantization of the scales)."""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

NF4_OFFSET = 0.9677083  # outermost quantile, the constant of bitsandbytes' create_normal_map
WEIGHT_BLOCK = 64  # weights that share one scale
SCALE_BLOCK = 256  # scales that share one second-level scale (double quantization)
TINY = 1.2e-38  # just above the smallest normal float32: a floor for divisors, so that a zero block divides safely


@dataclass(frozen=True)
class NF4Tensor:
    """A weight in NF4. Without double quantization scale_codes, scale_absmax and scale_mean are None; with it,
    scales is None."""

    packed: torch.Tensor  # uint8, ceil(numel / 2): two 4-bit codes per byte
    shape: torch.Size
    dtype: torch.dtype  # dtype of the original weight, returned by dequantize_nf4
    scales: torch.Tensor | None  # float32, one absolute maximum per block of WEIGHT_BLOCK weights
    scale_codes: torch.Tensor | None = None  # uint8, one per block
    scale_absmax: torch.Tensor | None = None  # float32, one per SCALE_BLOCK blocks
    scale_mean: torch.Tensor | None = None  # float32 scalar


@dataclass(frozen=True)
class MemoryReport:
    base_bytes: int  # every parameter and buffer that is not trained
    trainable_params: int
    training_bytes: int  # base_bytes + 16 bytes per trainable parameter (FP32 weight, gradient, two Adam moments)


def dynamic_codebook() -> torch.Tensor:
    """Provided. The sorted 256-entry FP8 codebook that bitsandbytes uses for the scales: for i = 0..6, the midpoints
    of 2**i equal intervals of [0.1, 1], times 10**(i - 6), with both signs; plus 0 and 1. float32."""
    values = [0.0, 1.0]
    for i in range(7):
        edges = torch.linspace(0.1, 1.0, 2**i + 1, dtype=torch.float64)
        mids = 10.0 ** (i - 6) * (edges[:-1] + edges[1:]) / 2
        values += mids.tolist() + (-mids).tolist()
    return torch.tensor(sorted(values), dtype=torch.float32)


def nf4_codebook() -> torch.Tensor:
    """The 16 sorted NF4 levels, float32. In float64: positives = Q(linspace(NF4_OFFSET, 0.5, 9)[:-1]) (8 values),
    negatives = -Q(linspace(NF4_OFFSET, 0.5, 8)[:-1]) (7 values), and 0; all divided by the largest one. Q is the
    quantile function of N(0, 1), torch.special.ndtri.
    """
    positive = torch.special.ndtri(torch.linspace(NF4_OFFSET, 0.5, 9, dtype=torch.float64)[:-1])
    negative = -torch.special.ndtri(torch.linspace(NF4_OFFSET, 0.5, 8, dtype=torch.float64)[:-1])
    levels = torch.cat([negative, torch.zeros(1, dtype=torch.float64), positive]).sort().values
    return (levels / levels.max()).float()


def blockwise_quantize(x: torch.Tensor, codebook: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes, absmax) of the flattened x: consecutive blocks of block_size values (the last one may be shorter),
    absmax = max |x| of each block (float32), codes = index (uint8, 1-D) of the level of the sorted codebook nearest to
    x / absmax, a value exactly halfway going to the lower level. An all-zero block divides by TINY instead. ValueError
    when block_size < 1 or x is empty or has a non-finite value.
    """
    flat = x.detach().reshape(-1).float()
    if block_size < 1 or flat.numel() == 0:
        raise ValueError("need block_size >= 1 and a non-empty tensor")
    if not torch.isfinite(flat).all():
        raise ValueError("cannot quantize non-finite values")
    absmax = torch.stack([block.abs().max() for block in flat.split(block_size)])
    scaled = flat / absmax.clamp_min(TINY).repeat_interleave(block_size)[: flat.numel()]
    midpoints = (codebook[:-1] + codebook[1:]) / 2
    return torch.bucketize(scaled, midpoints).to(torch.uint8), absmax


def blockwise_dequantize(
    codes: torch.Tensor, absmax: torch.Tensor, codebook: torch.Tensor, block_size: int
) -> torch.Tensor:
    """codebook[codes] times the absmax of each value's block: 1-D float32."""
    return codebook[codes.long()] * absmax.repeat_interleave(block_size)[: codes.numel()]


def pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """Two 4-bit codes per byte, the first of each pair in the high half: uint8 of length ceil(n / 2). An odd length is
    padded with a 0 code. ValueError when codes is not 1-D uint8 or a code exceeds 15.
    """
    if codes.ndim != 1 or codes.dtype != torch.uint8 or (codes > 15).any():
        raise ValueError("codes must be 1-D uint8 with values 0..15")
    padded = F.pad(codes, (0, codes.numel() % 2))
    return (padded[0::2] << 4) | padded[1::2]


def unpack_nibbles(packed: torch.Tensor, n: int) -> torch.Tensor:
    """The first n codes of pack_nibbles. ValueError unless packed has exactly ceil(n / 2) bytes."""
    if packed.numel() != (n + 1) // 2:
        raise ValueError("packed length does not match n")
    return torch.stack([packed >> 4, packed & 0xF], dim=1).reshape(-1)[:n]


def quantize_nf4(weight: torch.Tensor, double_quant: bool = True) -> NF4Tensor:
    """NF4 with blocks of WEIGHT_BLOCK over the row-major flattened weight. With double_quant the scales are stored as
    mean + FP8: blockwise_quantize(scales - mean, dynamic_codebook(), SCALE_BLOCK).
    """
    codes, scales = blockwise_quantize(weight, nf4_codebook(), WEIGHT_BLOCK)
    packed = pack_nibbles(codes)
    if not double_quant:
        return NF4Tensor(packed, weight.shape, weight.dtype, scales)
    mean = scales.mean()
    scale_codes, scale_absmax = blockwise_quantize(scales - mean, dynamic_codebook(), SCALE_BLOCK)
    return NF4Tensor(packed, weight.shape, weight.dtype, None, scale_codes, scale_absmax, mean)


def dequantize_nf4(q: NF4Tensor) -> torch.Tensor:
    """The weight as stored, in q.shape and q.dtype. Scales are first rebuilt in float32 when double quantized."""
    scales = q.scales
    if scales is None:
        assert q.scale_codes is not None and q.scale_absmax is not None and q.scale_mean is not None
        scales = blockwise_dequantize(q.scale_codes, q.scale_absmax, dynamic_codebook(), SCALE_BLOCK) + q.scale_mean
    codes = unpack_nibbles(q.packed, q.shape.numel())
    return blockwise_dequantize(codes, scales, nf4_codebook(), WEIGHT_BLOCK).reshape(q.shape).to(q.dtype)


def nf4_bytes(q: NF4Tensor) -> int:
    """Bytes of the tensors held by q (codes and scales of both levels)."""
    parts = (q.packed, q.scales, q.scale_codes, q.scale_absmax, q.scale_mean)
    return sum(t.numel() * t.element_size() for t in parts if t is not None)


class NF4Linear(nn.Module):
    """A frozen linear layer whose weight exists only in NF4. It has no parameters: gradients reach x through the
    dequantized weight, and nothing can train the weight itself. The NF4 tensors are a plain attribute: state_dict() does
    not save them and .to() does not move them."""

    bias: torch.Tensor | None

    def __init__(self, linear: nn.Linear, double_quant: bool = True) -> None:
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.double_quant = double_quant
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        self.set_weight(linear.weight)

    def set_weight(self, weight: torch.Tensor) -> None:
        """Quantize weight and store it."""
        self.quantized = quantize_nf4(weight, self.double_quant)

    @property
    def weight(self) -> torch.Tensor:
        """The dequantized weight, rebuilt at every access."""
        return dequantize_nf4(self.quantized)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """F.linear with the dequantized weight and the bias, both cast to the dtype of x."""
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, self.weight.to(x.dtype), bias)


class LoRALinear(nn.Module):
    """base(x) + scaling * (x A^T) B^T, with base frozen and only lora_A (rank, d_in) and lora_B (d_out, rank) trained.
    Attributes: base, lora_A, lora_B, scaling (float) and merged (bool, False at first)."""

    def __init__(
        self,
        base: nn.Linear | NF4Linear,
        rank: int,
        alpha: float,
        generator: torch.Generator | None = None,
        use_rslora: bool = False,
    ) -> None:
        """Freeze every parameter of base. lora_A ~ U(-1/sqrt(d_in), 1/sqrt(d_in)) by ONE torch.rand((rank, d_in),
        generator=generator) call: (2 u - 1) / sqrt(d_in), which is kaiming_uniform_(a=sqrt(5)); lora_B = 0. Both are
        float32 whatever the dtype of base. scaling = alpha / rank, or alpha / sqrt(rank) with use_rslora. ValueError
        when rank < 1, rank > min(d_in, d_out) or alpha <= 0.
        """
        super().__init__()
        d_in, d_out = base.in_features, base.out_features
        if not 1 <= rank <= min(d_in, d_out) or alpha <= 0:
            raise ValueError("need 1 <= rank <= min(d_in, d_out) and alpha > 0")
        self.base = base.requires_grad_(False)
        self.scaling = alpha / math.sqrt(rank) if use_rslora else alpha / rank
        self.merged = False
        self.lora_A = nn.Parameter((2 * torch.rand((rank, d_in), generator=generator) - 1) / math.sqrt(d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """base(x) alone when merged. Otherwise the adapter runs in the dtype of lora_A, never builds B A, and its
        output is cast to the dtype of base(x) before the sum."""
        out = self.base(x)
        if self.merged:
            return out
        update = (x.to(self.lora_A.dtype) @ self.lora_A.T) @ self.lora_B.T
        return out + (self.scaling * update).to(out.dtype)

    def delta_weight(self) -> torch.Tensor:
        """scaling * B A, (d_out, d_in), in the dtype of lora_A and without gradient."""
        with torch.no_grad():
            return self.scaling * (self.lora_B @ self.lora_A)

    def merge(self) -> None:
        """Add delta_weight() to the stored weight: the sum is computed in the wider of the two dtypes and rounded once
        to the dtype of the base, or quantized again to NF4. RuntimeError when already merged.
        """
        if self.merged:
            raise RuntimeError("adapter is already merged")
        self._add_to_base(self.delta_weight())
        self.merged = True

    def unmerge(self) -> None:
        """Subtract delta_weight() the same way. It does not restore the original bits in general: every rounding
        stays. RuntimeError when not merged.
        """
        if not self.merged:
            raise RuntimeError("adapter is not merged")
        self._add_to_base(-self.delta_weight())
        self.merged = False

    def _add_to_base(self, delta: torch.Tensor) -> None:
        """Shared by merge and unmerge: weight + delta, stored back in the base's own format."""
        weight = self.base.weight
        total = weight.detach() + delta
        if isinstance(self.base, NF4Linear):
            self.base.set_weight(total.to(weight.dtype))
        else:
            weight.data.copy_(total)


def replace_module(model: nn.Module, name: str, new: nn.Module) -> None:
    """Provided. Put `new` where the dotted `name` points in model."""
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent), leaf, new)


def quantize_linears(model: nn.Module, skip: Collection[str] = ("lm_head",), double_quant: bool = True) -> list[str]:
    """Replace every nn.Linear of model by NF4Linear, in named_modules() order, except those whose last name component
    is in skip. Returns the replaced names.
    """
    found = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.rpartition(".")[2] not in skip}
    for name, layer in found.items():
        replace_module(model, name, NF4Linear(layer, double_quant))
    return list(found)


def inject_lora(
    model: nn.Module, targets: Collection[str], rank: int, alpha: float, seed: int, use_rslora: bool = False
) -> list[str]:
    """Freeze every parameter of model, then wrap in LoRALinear each nn.Linear or NF4Linear whose last name component is
    in targets, in named_modules() order, all drawing lora_A from ONE torch.Generator seeded with seed. Returns the
    wrapped names. ValueError, with model unchanged (requires_grad included), when targets is empty, a target matches no
    such layer, rank or alpha is invalid for one of the layers, or model already has a LoRALinear.
    """
    modules = list(model.named_modules())
    if any(isinstance(m, LoRALinear) for _, m in modules):
        raise ValueError("model already has adapters")
    found = {n: m for n, m in modules if isinstance(m, (nn.Linear, NF4Linear)) and n.rpartition(".")[2] in targets}
    unmatched = set(targets) - {n.rpartition(".")[2] for n in found}
    if unmatched or not found:
        raise ValueError(f"targets without a linear layer: {sorted(unmatched)}")
    if any(rank > min(m.in_features, m.out_features) for m in found.values()):
        raise ValueError("rank exceeds the size of a target layer")
    generator = torch.Generator().manual_seed(seed)
    wrapped = {n: LoRALinear(m, rank, alpha, generator, use_rslora) for n, m in found.items()}
    model.requires_grad_(False)
    for name, layer in wrapped.items():
        layer.lora_A.requires_grad_(True)
        layer.lora_B.requires_grad_(True)
        replace_module(model, name, layer)
    return list(found)


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copies of the lora_A and lora_B tensors only, keyed '<layer name>.lora_A' and '<layer name>.lora_B'."""
    return {
        f"{name}.{part}": getattr(module, part).detach().clone()
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
        for part in ("lora_A", "lora_B")
    }


def load_adapter(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Copy an adapter_state_dict into the adapters of model. ValueError, with model unchanged, unless the keys and
    shapes are exactly those of the model; RuntimeError when an adapter of model is merged (its old update would stay
    in the base).
    """
    layers = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    own = {f"{n}.{part}": getattr(m, part) for n, m in layers.items() for part in ("lora_A", "lora_B")}
    if own.keys() != state.keys() or any(own[k].shape != state[k].shape for k in own):
        raise ValueError("adapter does not match the model")
    if any(m.merged for m in layers.values()):
        raise RuntimeError("unmerge before loading another adapter")
    with torch.no_grad():
        for key, param in own.items():
            param.copy_(state[key])


def memory_report(model: nn.Module) -> MemoryReport:
    """Count each parameter and buffer tensor once (tied weights once), and the NF4 tensors of every NF4Linear with
    nf4_bytes. A parameter with requires_grad costs 16 bytes in training_bytes and nothing in base_bytes.
    """
    params = list(model.parameters())
    frozen = [*(p for p in params if not p.requires_grad), *model.buffers()]
    base = sum(t.numel() * t.element_size() for t in frozen)
    base += sum(nf4_bytes(m.quantized) for m in model.modules() if isinstance(m, NF4Linear))
    trainable = sum(p.numel() for p in params if p.requires_grad)
    return MemoryReport(base_bytes=base, trainable_params=trainable, training_bytes=base + 16 * trainable)


if __name__ == "__main__":
    weight = 0.02 * torch.randn(256, 256, generator=torch.Generator().manual_seed(0))
    for double in (False, True):
        q = quantize_nf4(weight, double)
        error = (dequantize_nf4(q) - weight).norm() / weight.norm()
        bits = 8 * nf4_bytes(q) / weight.numel()
        print(f"double_quant={double}: {bits:.4f} bits per weight, relative error {error:.4f}")
