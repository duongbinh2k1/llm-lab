import pytest
from kv_size import kv_cache_bytes, kv_elements_per_token, max_sequences

GIB = 2**30

# The relevant keys of each model's config.json on the Hugging Face Hub.
LLAMA_3_8B = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8}
LLAMA_3_70B = {"hidden_size": 8192, "num_hidden_layers": 80, "num_attention_heads": 64, "num_key_value_heads": 8}
LLAMA_2_7B = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 32}
GPT_STYLE_MHA = {"hidden_size": 2048, "num_hidden_layers": 24, "num_attention_heads": 16}  # no KV-head key at all
MISTRAL_7B_V01 = {**LLAMA_3_8B, "sliding_window": 4096}
MISTRAL_7B_V02 = {**LLAMA_3_8B, "sliding_window": None}
QWEN_2_5_7B = {
    "hidden_size": 3584,
    "num_hidden_layers": 28,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "sliding_window": 131072,
    "use_sliding_window": False,
}
MISTRAL_NEMO = {
    "hidden_size": 5120,
    "num_hidden_layers": 40,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
}
DEEPSEEK_V3 = {
    "hidden_size": 7168,
    "num_hidden_layers": 61,
    "num_attention_heads": 128,
    "num_key_value_heads": 128,
    "kv_lora_rank": 512,
    "qk_rope_head_dim": 64,
}


def test_gqa_models():
    assert kv_elements_per_token(LLAMA_3_8B) == 65536
    assert kv_cache_bytes(LLAMA_3_8B, 8192) == GIB
    assert kv_cache_bytes(LLAMA_3_70B, 131072) == 40 * GIB
    assert kv_elements_per_token(QWEN_2_5_7B) == 28672


def test_mha_with_and_without_the_kv_head_key():
    assert kv_cache_bytes(LLAMA_2_7B, 4096) == 2 * GIB
    assert kv_elements_per_token(GPT_STYLE_MHA) == 2 * 24 * 16 * 128
    assert kv_elements_per_token({**GPT_STYLE_MHA, "num_key_value_heads": None}) == 2 * 24 * 16 * 128


def test_explicit_head_dim_wins_over_hidden_size():
    # 5120 / 32 = 160, but Mistral NeMo's heads are 128 wide.
    assert kv_elements_per_token(MISTRAL_NEMO) == 2 * 40 * 8 * 128
    assert kv_elements_per_token({**LLAMA_3_8B, "head_dim": None}) == 65536


def test_mla_is_detected_before_the_kv_head_count():
    assert kv_elements_per_token(DEEPSEEK_V3) == 61 * 576
    assert kv_cache_bytes(DEEPSEEK_V3, 1) == 70272


def test_dtypes():
    assert kv_cache_bytes(LLAMA_3_8B, 1, dtype="fp32") == 262144
    assert kv_cache_bytes(LLAMA_3_8B, 1, dtype="fp8") == 65536
    assert kv_cache_bytes(LLAMA_3_8B, 1, dtype="int4") == 32768
    with pytest.raises(ValueError):
        kv_cache_bytes(LLAMA_3_8B, 1, dtype="fp12")


def test_batch_multiplies():
    assert kv_cache_bytes(LLAMA_3_8B, 8192, batch=32) == 32 * GIB


def test_sliding_window_only_when_it_is_active():
    assert kv_cache_bytes(MISTRAL_7B_V01, 32768) == kv_cache_bytes(LLAMA_3_8B, 4096)
    assert kv_cache_bytes(MISTRAL_7B_V01, 1000) == kv_cache_bytes(LLAMA_3_8B, 1000)
    assert kv_cache_bytes(MISTRAL_7B_V02, 32768) == 4 * GIB
    assert kv_cache_bytes(QWEN_2_5_7B, 262144) == 262144 * 28672 * 2, "use_sliding_window: false disables the window"
    disabled = {**MISTRAL_7B_V01, "use_sliding_window": False}
    assert kv_cache_bytes(disabled, 32768) == 4 * GIB, "use_sliding_window: false disables the window"


def test_how_many_sequences_fit():
    assert max_sequences(LLAMA_3_8B, 8192, 60 * GIB) == 60
    assert max_sequences(LLAMA_3_8B, 32768, 60 * GIB) == 15
    assert max_sequences(LLAMA_3_8B, 131072, 60 * GIB) == 3
    assert max_sequences(LLAMA_3_8B, 8192, 60 * GIB - 1) == 59
    assert max_sequences(LLAMA_3_8B, 8192, 60 * GIB, dtype="fp8") == 120


def test_invalid_inputs():
    with pytest.raises(ValueError):
        kv_elements_per_token({**LLAMA_3_8B, "num_key_value_heads": 5})
    for bad in (0, -1, 2.5):
        with pytest.raises(ValueError):
            kv_cache_bytes(LLAMA_3_8B, bad)
    with pytest.raises(ValueError):
        kv_cache_bytes(LLAMA_3_8B, 10, batch=0)
