from collections.abc import Mapping
from typing import Any

BYTES_PER_ELEMENT = {"fp32": 4, "fp16": 2, "bf16": 2, "fp8": 1, "int8": 1, "int4": 0.5}


def kv_elements_per_token(config: Mapping[str, Any]) -> int:
    """KV cache elements per token, summed over every layer (K and V; or latent + RoPE key for MLA)."""
    raise NotImplementedError  # TODO


def kv_cache_bytes(config: Mapping[str, Any], seq_len: int, batch: int = 1, dtype: str = "bf16") -> float:
    """Bytes of KV cache for `batch` sequences of `seq_len` tokens, honouring an active sliding window."""
    raise NotImplementedError  # TODO


def max_sequences(config: Mapping[str, Any], seq_len: int, budget_bytes: float, dtype: str = "bf16") -> int:
    """How many sequences of `seq_len` tokens fit in `budget_bytes` of KV cache."""
    raise NotImplementedError  # TODO


if __name__ == "__main__":
    llama_3_8b = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8}
    print(kv_elements_per_token(llama_3_8b) * 2, "bytes per token")  # expected: 131072
    print(kv_cache_bytes(llama_3_8b, 8192) / 2**30, "GiB at 8K")  # expected: 1.0
    print(max_sequences(llama_3_8b, 8192, 60 * 2**30), "sequences in 60 GiB")  # expected: 60
