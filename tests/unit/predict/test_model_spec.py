"""Model memory footprint derived from a Hugging Face config."""

import pytest

from predict.domain.model_spec import ModelSpec

# Qwen/Qwen3-4B-Instruct-2507 config.json (relevant fields) and parameter count from its safetensors
QWEN3_4B = {
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_attention_heads": 32,
    "hidden_size": 2560,
}
QWEN3_4B_PARAMS = 4_022_468_096


def test_kv_cache_bytes_per_token_is_two_tensors_per_layer_per_kv_head():
    bf16 = ModelSpec.from_hf_config(QWEN3_4B, params=QWEN3_4B_PARAMS)
    fp8_kv = ModelSpec.from_hf_config(QWEN3_4B, params=QWEN3_4B_PARAMS, kv_bytes=1)
    # K and V × 36 layers × 8 KV heads × 128 dims × 2 bytes = 147 456 B = 144 KiB
    assert bf16.kv_bytes_per_token == 147_456
    assert fp8_kv.kv_bytes_per_token == 73_728


def test_weight_bytes_scale_with_precision():
    assert ModelSpec.from_hf_config(QWEN3_4B, params=QWEN3_4B_PARAMS).weight_bytes_total == pytest.approx(
        8.04e9, rel=1e-3
    )
    assert ModelSpec.from_hf_config(
        QWEN3_4B, params=QWEN3_4B_PARAMS, weight_bytes=1
    ).weight_bytes_total == pytest.approx(4.02e9, rel=1e-3)
