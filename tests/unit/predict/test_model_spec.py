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


MOE_CFG = {  # Qwen3-30B-A3B-Instruct-2507 config.json (the fields the paper model reads)
    "hidden_size": 2048,
    "num_hidden_layers": 48,
    "num_attention_heads": 32,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 768,
}


def test_moe_splits_shared_and_expert_parameters():
    m = ModelSpec.from_hf_config(MOE_CFG, params=30_532_122_624, weight_bytes=1)
    assert m.expert_params == 48 * 128 * 3 * 2048 * 768  # 28.99 B in 128 experts per layer
    assert round(m.active_params / 1e9, 2) == 3.35  # shared 1.54 B + 8 of 128 experts
    assert m.kv_bytes_per_token == 2 * 48 * 4 * 128 * 2  # 96 KiB


def test_experts_touched_by_a_batch_grow_towards_all():
    m = ModelSpec.from_hf_config(MOE_CFG, params=30_532_122_624, weight_bytes=1)
    assert m.touched_fraction(1) == 8 / 128
    assert round(m.touched_fraction(16), 2) == 0.64 and m.touched_fraction(4096) > 0.999
    # weights read in one decode step: shared + touched experts (FP8: 1 byte each)
    assert m.weight_bytes_read(1) == m.shared_params + m.expert_params * 8 / 128


def test_dense_models_are_unchanged():
    m = ModelSpec(params=4_022_468_096, layers=36, kv_heads=8, head_dim=128)
    assert m.active_params == m.params and m.touched_fraction(1) == 1.0
    assert m.weight_bytes_read(1) == m.weight_bytes_total
