"""Write a random-weight LoRA adapter (PEFT format) for a model — same compute as a trained one, no training.

    $ENGINE_PYTHON scripts/data/make_random_lora.py --model-dir ~/models/qwen3-0.6b --rank 16 --out ~/loras/r16-a

Many adapters at once (a0 … a{N-1}, seed + i, existing ones skipped):

    $ENGINE_PYTHON scripts/data/make_random_lora.py --model-dir ~/models/qwen3-4b \
        --count 16 --out-root ~/loras/multi

Run with the engine venv's python (needs torch + safetensors). Targets the attention projections
(q, k, v, o) of every layer. Used by the feasibility spike and the multi-LoRA sweep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def write_lora(model_dir: Path, rank: int, seed: int, out: Path) -> None:
    cfg = json.loads((model_dir / "config.json").read_text())
    hidden, layers = cfg["hidden_size"], cfg["num_hidden_layers"]
    head_dim = cfg.get("head_dim") or hidden // cfg["num_attention_heads"]
    q_out, kv_out = cfg["num_attention_heads"] * head_dim, cfg["num_key_value_heads"] * head_dim
    shapes = {
        "q_proj": (hidden, q_out),
        "k_proj": (hidden, kv_out),
        "v_proj": (hidden, kv_out),
        "o_proj": (q_out, hidden),
    }

    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for i in range(layers):
        for name, (fan_in, fan_out) in shapes.items():
            prefix = f"base_model.model.model.layers.{i}.self_attn.{name}"
            tensors[f"{prefix}.lora_A.weight"] = (torch.randn(rank, fan_in, generator=g) * 0.01).to(
                torch.bfloat16
            )
            tensors[f"{prefix}.lora_B.weight"] = (torch.randn(fan_out, rank, generator=g) * 0.01).to(
                torch.bfloat16
            )
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "adapter_model.safetensors"))
    (out / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "base_model_name_or_path": str(model_dir),
                "r": rank,
                "lora_alpha": 2 * rank,
                "lora_dropout": 0.0,
                "bias": "none",
                "target_modules": list(shapes),
                "fan_in_fan_out": False,
                "inference_mode": True,
            },
            indent=2,
        )
    )
    print(f"random LoRA r={rank} ({len(tensors)} tensors) → {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="one adapter → this directory")
    ap.add_argument("--count", type=int, help="N adapters a0 … a{N-1} (seed + i) under --out-root")
    ap.add_argument("--out-root", type=Path)
    a = ap.parse_args()
    if a.count:
        if not a.out_root:
            ap.error("--count needs --out-root")
        for i in range(a.count):
            out = a.out_root / f"a{i}"
            if (out / "adapter_model.safetensors").exists():
                print(f"a{i} exists, skipped")
                continue
            write_lora(a.model_dir, a.rank, a.seed + i, out)
    elif a.out:
        write_lora(a.model_dir, a.rank, a.seed, a.out)
    else:
        ap.error("give --out, or --count with --out-root")


if __name__ == "__main__":
    main()
