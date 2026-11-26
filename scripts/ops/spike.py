"""Feasibility spike: does each risky feature work at all on this GPU / engine version?

Each case starts SGLang with one feature, waits until ready, then runs its checks against that engine:
  basic      one streamed chat request returns tokens (TTFT / TPOT recorded)
  exact_len  ignore_eos + min_tokens → exactly max_tokens tokens (workload lengths must hold)
  logprobs   top-k logprobs through the chat API (the tier-2 quality check depends on it)
  long16k    a 16k-token prompt is served (long RAG documents)
  metrics    /metrics is exposed and a repeated prompt reports cached tokens (prefix-cache hit rate)
  lora_all   every registered adapter answers (more adapters than max-loras-per-batch → swapping)

    ENGINE_PYTHON=/tmp/venvs/sglang/bin/python PYTHONPATH=src uv run python scripts/ops/spike.py
    … --only kv-fp8,lora   (a subset)

Output: results/explore/<date>_spike_<gpu>/report.md + report.json + one server log per case.
Needs models in ~/models (setup_studio.sh), the EAGLE3 draft and LoRA adapters (make_random_lora.py).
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

from measure.adapters.client import stream_chat
from measure.adapters.engine import Engine, EngineError
from measure.domain.metrics import tpot, ttft
from quality.adapters.logprobs import greedy_positions

HOME = Path.home()
M = Path(os.environ.get("MODEL_DIR", HOME / "models"))
LORAS = HOME / "loras"
TRITON = {"attention-backend": "triton", "sampling-backend": "pytorch"}
SGLANG = {"kind": "sglang", "health": "/health"}
Q06, Q4, Q4FP8 = M / "qwen3-0.6b", M / "qwen3-4b-instruct-2507", M / "qwen3-4b-instruct-2507-fp8"
LORA4B = [f"r64-{c}" for c in "abcdef"]

# name → (model dir, engine flags (replace TRITON if "backend" given), request extras, checks)
CASES = {
    "base-0.6b": (Q06, {}, {}, ["basic", "exact_len"]),
    "kv-fp8": (Q06, {"kv-cache-dtype": "fp8_e4m3"}, {}, ["basic"]),
    "weights-fp8-4b": (Q4FP8, {}, {}, ["basic"]),
    "fp8-full-4b": (Q4FP8, {"kv-cache-dtype": "fp8_e4m3"}, {}, ["basic", "long16k"]),
    "base-4b": (Q4, {}, {}, ["basic", "exact_len", "logprobs", "long16k"]),
    "lora-0.6b": (
        Q06,
        {
            "enable-lora": True,
            "lora-paths": [f"a={LORAS / 'r16-a'}", f"b={LORAS / 'r16-b'}"],
            "max-loras-per-batch": 4,
            "max-lora-rank": 64,
        },
        {"lora_path": "a"},
        ["basic"],
    ),
    "lora-4b-swap": (
        Q4,
        {
            "enable-lora": True,
            "lora-paths": [f"{n}={LORAS / n}" for n in LORA4B],
            "max-loras-per-batch": 2,
            "max-lora-rank": 64,
        },
        {"lora_path": LORA4B[0]},
        ["basic", "lora_all"],
    ),
    "eagle3-4b": (
        Q4,
        {
            "speculative-algorithm": "EAGLE3",
            "speculative-draft-model-path": str(M / "eagle3-qwen3-4b"),
            "speculative-num-steps": 3,
            "speculative-eagle-topk": 1,
            "speculative-num-draft-tokens": 4,
        },
        {},
        ["basic", "exact_len"],
    ),
    # SGLang-format EAGLE3 draft trained for 2507 (the DeepSeek draft above uses an architecture SGLang lacks)
    "eagle3-4b-2507": (
        Q4,
        {
            "speculative-algorithm": "EAGLE3",
            "speculative-draft-model-path": str(M / "eagle3-qwen3-4b-2507"),
            "speculative-num-steps": 3,
            "speculative-eagle-topk": 1,
            "speculative-num-draft-tokens": 4,
        },
        {},
        ["basic", "exact_len"],
    ),
    "ngram-0.6b": (Q06, {"speculative-algorithm": "NGRAM"}, {}, ["basic"]),
    "chunked-512": (Q06, {"chunked-prefill-size": 512}, {}, ["basic", "long16k"]),
    "prefix-report": (Q06, {"enable-metrics": True, "enable-cache-report": True}, {}, ["basic", "metrics"]),
    "no-radix": (Q06, {"disable-radix-cache": True, "enable-cache-report": True}, {}, ["basic", "metrics"]),
    "flashinfer-4b": (Q4, {"backend": "flashinfer"}, {}, ["basic"]),
    "flashinfer-4b-rerun": (Q4, {"backend": "flashinfer"}, {}, ["basic"]),  # warm JIT cache → faster ready?
}

# the EAGLE3 draft was trained for Qwen3-4B (40k context); 2507 declares 262k → SGLang refuses unless allowed
CASE_ENV = {
    "eagle3-4b": {"SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1"},
    "eagle3-4b-2507": {"SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1"},  # draft trained at 2048 context
}

MSG = [{"role": "user", "content": "Explain the KV cache of a transformer in three sentences."}]
LONG = [{"role": "user", "content": "Summarize this text. " + " hello" * 16_000}]  # ≈ 16k tokens


async def check(name: str, http: httpx.AsyncClient, extra: dict) -> dict:
    if name == "basic":
        rec, text = await stream_chat(http, "default", MSG, max_tokens=64, sampling=extra, exact_length=False)
        return {
            "ok": rec.status == "ok" and len(rec.token_times) > 0,
            "tokens": len(rec.token_times),
            "ttft_ms": round(ttft(rec) * 1e3) if rec.token_times else None,
            "tpot_ms": round(tpot(rec) * 1e3, 1) if len(rec.token_times) > 1 else None,
            "text": text[:80],
        }
    if name == "exact_len":
        rec, _ = await stream_chat(http, "default", MSG, max_tokens=200, sampling=extra, exact_length=True)
        return {"ok": len(rec.token_times) == 200, "tokens": len(rec.token_times)}
    if name == "logprobs":
        pos = await greedy_positions(http, "default", MSG, n_tokens=8, top_k=5)
        return {
            "ok": len(pos) == 8 and all(len(p.top) == 5 for p in pos),
            "positions": len(pos),
            "top_k_seen": [len(p.top) for p in pos],
        }
    if name == "long16k":
        rec, _ = await stream_chat(http, "default", LONG, max_tokens=16, sampling=extra, exact_length=False)
        return {
            "ok": rec.status == "ok" and len(rec.token_times) > 0,
            "status": rec.status,
            "ttft_ms": round(ttft(rec) * 1e3) if rec.token_times else None,
        }
    if name == "metrics":
        body = {"model": "default", "messages": LONG[:1], "max_tokens": 4}
        cached = []
        for _ in range(2):  # the second identical prompt should hit the prefix cache (unless disabled)
            r = await http.post("/v1/chat/completions", json=body)
            usage = r.json().get("usage", {})
            cached.append((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        m = await http.get("/metrics")
        names = sorted({line.split("{")[0] for line in m.text.splitlines() if line.startswith("sglang:")})[:8]
        return {
            "ok": r.status_code == 200,
            "metrics_status": m.status_code,
            "metric_names": names,
            "cached_tokens_1st_2nd": cached,
        }
    if name == "lora_all":
        res = {}
        for n in LORA4B:
            rec, _ = await stream_chat(
                http, "default", MSG, max_tokens=16, sampling={"lora_path": n}, exact_length=False
            )
            res[n] = rec.status
        return {"ok": all(v == "ok" for v in res.values()), "per_adapter": res}
    raise ValueError(name)


def run_case(name: str, out: Path, python: str) -> dict:
    model, flags, extra, checks = CASES[name]
    if not model.exists():
        return {"case": name, "result": "SKIP", "why": f"missing {model}"}
    flags = dict(flags)
    backend = flags.pop("backend", None)
    engine_flags = {**({"attention-backend": backend} if backend else TRITON), **flags}
    eng = Engine(
        SGLANG,
        python=python,
        model_path=str(model),
        port=0,
        log_path=out / f"{name}.log",
        overrides=engine_flags,
        env=CASE_ENV.get(name, {}),
    )
    t0 = time.monotonic()
    try:
        with eng:
            eng.wait_ready(timeout_s=900)
            ready_s = round(time.monotonic() - t0, 1)

            async def run_checks():
                async with httpx.AsyncClient(base_url=eng.base_url, timeout=600) as http:
                    out = {}
                    for c in checks:
                        try:
                            out[c] = await check(c, http, extra)
                        except Exception as e:  # a failing check must not hide the others
                            out[c] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
                    return out

            results = asyncio.run(run_checks())
        ok = all(r["ok"] for r in results.values())
        return {"case": name, "result": "OK" if ok else "FAIL", "ready_s": ready_s, "checks": results}
    except EngineError as e:
        return {"case": name, "result": "FAIL", "why": str(e)[-800:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated case names (default: all)")
    a = ap.parse_args()
    python = os.environ.get("ENGINE_PYTHON", "python")
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True
    )
    gpu = (smi.stdout.strip().splitlines() or ["nogpu"])[0]
    out = Path("results/explore") / f"{time.strftime('%Y%m%d-%H%M')}_spike_{gpu.replace(' ', '-')}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in a.only.split(",") if a.only else CASES:
        print(f"[spike] {name} …", flush=True)
        rows.append(run_case(name, out, python))
        print(f"[spike] {name}: {rows[-1]['result']}", flush=True)
        (out / "report.json").write_text(json.dumps(rows, indent=2))
    lines = ["| case | result | ready | checks |", "|---|---|---|---|"]
    for r in rows:
        if "checks" in r:
            detail = "; ".join(
                f"{c}: {'ok' if v['ok'] else 'FAIL'}"
                + (f" ({v['tpot_ms']} ms/tok)" if v.get("tpot_ms") else "")
                + (f" {v.get('error', '')[:60]}" if not v["ok"] else "")
                for c, v in r["checks"].items()
            )
        else:
            detail = (r.get("why") or "").replace("\n", " ")[-120:]
        lines.append(
            f"| {r['case']} | **{r['result']}** | {r.get('ready_s', '–')} s | {detail.replace('|', '/')} |"
        )
    (out / "report.md").write_text(f"# Feasibility spike — {gpu}\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
