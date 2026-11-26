"""Build paper-model inputs (GPU, ModelSpec) from configs/hardware.yaml and configs/models.yaml."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from predict.domain.hardware import GPU
from predict.domain.model_spec import ModelSpec
from shared.config import CONFIG_DIR, read_yaml

DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp8": 1, "int4": 0.53}  # int4: 4 bit + a bf16 scale per 128 weights


def load_gpu(name: str, path: Path = CONFIG_DIR / "hardware.yaml") -> GPU:
    g = read_yaml(path)[name]
    fp8 = g.get("tflops_fp8")
    return GPU(
        name=name,
        mem_bytes=g["mem_gb"] * 1e9,
        bw_bytes_s=g["bw_gb_s"] * 1e9,
        flops_bf16=g["tflops_bf16"] * 1e12,
        flops_fp8=(fp8 if fp8 is not None else g["tflops_bf16"]) * 1e12,  # no FP8 cores → BF16 speed
        interconnect_bytes_s=g.get("interconnect_gb_s", 25) * 1e9,
    )


def load_model_spec(
    name: str,
    path: Path = CONFIG_DIR / "models.yaml",
    kv_dtype: str = "bf16",
    fetch_config: Callable[[str], dict] | None = None,
) -> ModelSpec:
    """ModelSpec from a models.yaml entry + the model's HF config.json (fetched by hf_id)."""
    entry = read_yaml(path)[name]
    if fetch_config is None:
        from shared.hf import fetch_config  # network/cache IO kept out of the pure path
    hf_config = fetch_config(entry.get("config_from", entry["hf_id"]))
    return ModelSpec.from_hf_config(
        hf_config,
        params=entry["params"],
        weight_bytes=DTYPE_BYTES[entry["weight_dtype"]],
        kv_bytes=DTYPE_BYTES[kv_dtype],
    )
