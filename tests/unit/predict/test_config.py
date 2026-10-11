"""Loading the YAML configs into the objects the code uses."""

import pytest

from predict.adapters import load_gpu, load_model_spec


def test_gpu_numbers_are_converted_from_datasheet_units(tmp_path):
    (tmp_path / "hardware.yaml").write_text(
        "L4: {mem_gb: 24, bw_gb_s: 300, tflops_bf16: 121, tflops_fp8: 242}\n"
    )
    gpu = load_gpu("L4", tmp_path / "hardware.yaml")
    assert (gpu.mem_bytes, gpu.bw_bytes_s, gpu.flops_bf16, gpu.flops_fp8) == (24e9, 300e9, 121e12, 242e12)


QWEN3_4B_CONFIG = {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 128}


@pytest.mark.parametrize(
    ("weight_dtype", "kv_dtype", "weight_bytes", "kv_bytes_per_token"),
    [("bf16", "bf16", 8_044_936_192, 147_456), ("fp8", "fp8", 4_022_468_096, 73_728)],
)
def test_model_spec_combines_the_model_entry_its_hf_config_and_the_kv_dtype(
    tmp_path, weight_dtype, kv_dtype, weight_bytes, kv_bytes_per_token
):
    (tmp_path / "models.yaml").write_text(
        f"qwen3-4b: {{hf_id: Qwen/Qwen3-4B, params: 4022468096, weight_dtype: {weight_dtype}}}\n"
    )
    spec = load_model_spec(
        "qwen3-4b", tmp_path / "models.yaml", kv_dtype=kv_dtype, fetch_config=lambda hf_id: QWEN3_4B_CONFIG
    )
    assert (spec.weight_bytes_total, spec.kv_bytes_per_token) == (weight_bytes, kv_bytes_per_token)


def test_int4_model_reads_about_a_quarter_of_the_bf16_bytes():
    from predict.adapters import load_model_spec

    bf16, int4 = load_model_spec("qwen3-4b"), load_model_spec("qwen3-4b-w4a16")
    assert int4.weight_bytes == 0.53 and 0.25 < int4.weight_bytes / bf16.weight_bytes < 0.3


def test_the_shipped_l40s_entry_is_the_datasheet():
    gpu = load_gpu("L40S")
    assert (gpu.mem_bytes, gpu.bw_bytes_s, gpu.flops_bf16, gpu.flops_fp8) == (48e9, 864e9, 362e12, 733e12)
