from collections.abc import Mapping
from typing import Any

BYTES_PER_ELEMENT = {"fp32": 4, "fp16": 2, "bf16": 2, "fp8": 1, "int8": 1, "int4": 0.5}


def kv_elements_per_token(config: Mapping[str, Any]) -> int:
    """KV cache elements per token, summed over every layer (K and V; or latent + RoPE key for MLA)."""
    layers = config["num_hidden_layers"]
    if "kv_lora_rank" in config:  # MLA: one latent plus one shared RoPE key per token and layer
        return layers * (config["kv_lora_rank"] + config["qk_rope_head_dim"])
    heads = config["num_attention_heads"]
    kv_heads = config.get("num_key_value_heads") or heads
    if heads % kv_heads != 0:
        raise ValueError(f"{heads} attention heads cannot share {kv_heads} KV heads evenly")
    head_dim = config.get("head_dim") or config["hidden_size"] // heads
    return 2 * layers * kv_heads * head_dim


def _cached_tokens(config: Mapping[str, Any], seq_len: int) -> int:
    window = config.get("sliding_window")
    if window is None or config.get("use_sliding_window", True) is False:
        return seq_len
    return min(seq_len, window)


def kv_cache_bytes(config: Mapping[str, Any], seq_len: int, batch: int = 1, dtype: str = "bf16") -> float:
    """Bytes of KV cache for `batch` sequences of `seq_len` tokens, honouring an active sliding window."""
    if dtype not in BYTES_PER_ELEMENT:
        raise ValueError(f"unknown dtype {dtype!r}; expected one of {sorted(BYTES_PER_ELEMENT)}")
    for name, value in (("seq_len", seq_len), ("batch", batch)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return kv_elements_per_token(config) * BYTES_PER_ELEMENT[dtype] * _cached_tokens(config, seq_len) * batch


def max_sequences(config: Mapping[str, Any], seq_len: int, budget_bytes: float, dtype: str = "bf16") -> int:
    """How many sequences of `seq_len` tokens fit in `budget_bytes` of KV cache."""
    return int(budget_bytes // kv_cache_bytes(config, seq_len, 1, dtype))


if __name__ == "__main__":
    llama_3_8b = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8}
    print(kv_elements_per_token(llama_3_8b) * 2, "bytes per token")  # expected: 131072
    print(kv_cache_bytes(llama_3_8b, 8192) / 2**30, "GiB at 8K")  # expected: 1.0
    print(max_sequences(llama_3_8b, 8192, 60 * 2**30), "sequences in 60 GiB")  # expected: 60
