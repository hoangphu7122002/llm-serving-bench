"""Feasibility spike: does each risky feature work at all on this GPU / engine version? One case at a time:
start the engine with the feature → wait until ready → send one request → OK / FAIL + evidence.

    ENGINE_PYTHON=/tmp/venvs/sglang/bin/python PYTHONPATH=src uv run python scripts/spike.py
    … --only kv-fp8,lora   (a subset)

Output: results/explore/<date>_spike_<gpu>/report.md (+ one server log per case). Needs the models in
~/models (setup_studio.sh) and, for the LoRA case, adapters made by scripts/make_random_lora.py.
Single-GPU cases only; prefill–decode disaggregation and the MoE model need 2 GPUs (separate session).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

import httpx

from bench.adapters.client import stream_chat
from bench.adapters.engine import Engine, EngineError
from bench.domain.metrics import tpot, ttft

HOME = Path.home()
M = Path(os.environ.get("MODEL_DIR", HOME / "models"))
LORAS = HOME / "loras"
BASE = {"attention-backend": "triton", "sampling-backend": "pytorch"}
SGLANG = {"kind": "sglang", "health": "/health"}

# name → (model dir, extra engine flags, request extras)
CASES = {
    "base-0.6b": (M / "qwen3-0.6b", {}, {}),
    "kv-fp8": (M / "qwen3-0.6b", {"kv-cache-dtype": "fp8_e4m3"}, {}),
    "weights-fp8-4b": (M / "qwen3-4b-instruct-2507-fp8", {}, {}),
    "base-4b": (M / "qwen3-4b-instruct-2507", {}, {}),
    "lora": (
        M / "qwen3-0.6b",
        {
            "enable-lora": True,
            "lora-paths": f"a={LORAS / 'r16-a'} b={LORAS / 'r16-b'}",
            "max-loras-per-batch": 4,
            "max-lora-rank": 64,
        },
        {"lora_path": "a"},
    ),
    "eagle3-4b": (
        M / "qwen3-4b-instruct-2507",
        {
            "speculative-algorithm": "EAGLE3",
            "speculative-draft-model-path": str(M / "eagle3-qwen3-4b"),
            "speculative-num-steps": 3,
            "speculative-eagle-topk": 1,
            "speculative-num-draft-tokens": 4,
        },
        {},
    ),
    "ngram-0.6b": (M / "qwen3-0.6b", {"speculative-algorithm": "NGRAM"}, {}),
    "chunked-512": (M / "qwen3-0.6b", {"chunked-prefill-size": 512}, {}),
    "no-radix": (M / "qwen3-0.6b", {"disable-radix-cache": True}, {}),
}


async def one_request(base_url: str, extra: dict) -> dict:
    async with httpx.AsyncClient(base_url=base_url, timeout=None) as http:
        msgs = [{"role": "user", "content": "Explain the KV cache of a transformer in three sentences."}]
        rec, text = await stream_chat(http, model="default", messages=msgs, max_tokens=64, sampling=extra)
    return {
        "status": rec.status,
        "tokens": len(rec.token_times),
        "text": text[:120],
        "ttft_s": ttft(rec) if rec.token_times else None,
        "tpot_s": tpot(rec) if rec.token_times else None,
    }


def run_case(name: str, out: Path, python: str) -> dict:
    model, flags, extra = CASES[name]
    if not model.exists():
        return {"case": name, "result": "SKIP", "why": f"missing {model}"}
    eng = Engine(
        SGLANG,
        python=python,
        model_path=str(model),
        port=0,
        log_path=out / f"{name}.log",
        overrides={**BASE, **flags},
    )
    t0 = time.monotonic()
    try:
        with eng:
            eng.wait_ready(timeout_s=900)
            ready_s = time.monotonic() - t0
            r = asyncio.run(one_request(eng.base_url, extra))
        ok = r["status"] == "ok" and r["tokens"] > 0
        return {"case": name, "result": "OK" if ok else "FAIL", "ready_s": round(ready_s, 1), **r}
    except EngineError as e:
        return {"case": name, "result": "FAIL", "why": str(e)[-600:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated case names (default: all)")
    a = ap.parse_args()
    python = os.environ.get("ENGINE_PYTHON", "python")
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True
    ).stdout.strip().splitlines()[0:1] or ["nogpu"]
    out = Path("results/explore") / f"{time.strftime('%Y%m%d-%H%M')}_spike_{gpu[0].replace(' ', '-')}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in a.only.split(",") if a.only else CASES:
        print(f"[spike] {name} …", flush=True)
        rows.append(run_case(name, out, python))
        print(f"[spike] {name}: {rows[-1]['result']}", flush=True)
        (out / "report.json").write_text(json.dumps(rows, indent=2))
    lines = ["| case | result | ready | TTFT | TPOT | note |", "|---|---|---|---|---|---|"]

    def fmt(r: dict, key: str, scale: float) -> str:
        return f"{r[key] * scale:.0f}" if r.get(key) is not None else "–"

    for r in rows:
        note = (r.get("why") or r.get("text") or "").replace("\n", " ").replace("|", "/")[:90]
        lines.append(
            f"| {r['case']} | **{r['result']}** | {fmt(r, 'ready_s', 1)} s | {fmt(r, 'ttft_s', 1e3)} ms | "
            f"{fmt(r, 'tpot_s', 1e3)} ms | {note} |"
        )
    (out / "report.md").write_text(f"# Feasibility spike — {gpu[0]}\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
