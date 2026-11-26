"""Chapter 3, Step 3 again: the prefill share of GPU time with datasheet speeds and with the calibration of note 12.

    PYTHONPATH=src python3 docs/report/figures/src/ch03_calibrated.py

Inputs : results/traces/prefill_decode.csv (requests, prompt and output tokens per class x hour of day, Step 3),
         results/traces/class_lengths.csv (class median prompt / output, as Step 3 uses them),
         configs/hardware.yaml, configs/models.yaml (+ cached HF config.json), src/predict (the paper model).
Output : docs/report/figures/data/ch03-pd-costs.csv   per-token cost per variant and class (ms)
         docs/report/figures/data/ch03-pd-shares.csv  prefill share by tokens and by GPU time, per variant and class
         docs/report/figures/data/ch03-pd-hourly.csv  the same per hour of day (pooled and per class)
         docs/report/figures/data/ch03-pd-batch.csv   pooled GPU-time share at decode batch 2 to 64 (batch 16 is an assumption)

Method (the same as src/workload/analysis/s3_prefill_decode, only the GPU and model change):
  prefill cost per token = prefill_s(class median prompt) / median prompt
  decode cost per token  = decode_step_s(batch 16, ctx = median prompt + median output / 2) / 16
  GPU time of a class    = sum(prompt tokens) x prefill cost + sum(output tokens) x decode cost
Variants:
  bf16-datasheet  Qwen3-4B bf16 weights and KV, L4 datasheet peaks (this is what Step 3 and note 13 report)
  fp8-datasheet   FP8 weights and KV, datasheet peaks
  fp8-calibrated  FP8 weights and KV, with the two numbers note 12 measured on an idle L4 (run 8a, SGLang, chunk 256):
                  prefill 0.197 ms per token  -> prefill efficiency (calibration.prefill_eff_from_slope)
                  idle TPOT 21.6 ms at ctx 1486 -> fixed overhead per decode step (calibration.decode_overhead_from_tpot)
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))

from predict.adapters import load_gpu, load_model_spec  # noqa: E402
from predict.domain.calibration import decode_overhead_from_tpot, prefill_eff_from_slope  # noqa: E402
from workload.analysis.s3_prefill_decode.domain import token_cost  # noqa: E402

OUT = REPO / "report" / "figures" / "data"
TRACES = REPO / "results" / "traces"
CLASSES = ("chat", "rag", "code")
SPEC_MIX = {"chat": 0.766, "rag": 0.134, "code": 0.10}  # request shares of workloads/specs/assistant-mix.yaml

# note 12, section 4 (results/analysis/predict/calibration.txt): measured on an idle L4, run 8a
PREFILL_S_PER_TOK = 0.197e-3
IDLE_TPOT_S, IDLE_CTX = 21.6e-3, 1486


def variants():
    gpu = load_gpu("L4")
    bf16 = load_model_spec("qwen3-4b", kv_dtype="bf16")
    fp8 = load_model_spec("qwen3-4b-fp8", kv_dtype="fp8")
    eff = prefill_eff_from_slope(fp8, gpu, PREFILL_S_PER_TOK)
    ovh = decode_overhead_from_tpot(fp8, gpu, IDLE_TPOT_S, IDLE_CTX)
    print(f"calibration: prefill efficiency {eff:.4f}, decode overhead {ovh * 1e3:.2f} ms per step")
    return {
        "bf16-datasheet": (bf16, gpu),
        "fp8-datasheet": (fp8, gpu),
        "fp8-calibrated": (fp8, gpu.calibrated(eff, ovh)),
    }


def read_inputs():
    med = {r["class"]: (float(r["in_p50"]), float(r["out_p50"])) for r in csv.DictReader(open(TRACES / "class_lengths.csv"))}
    hourly = [
        (r["class"], int(r["hour_utc"]), int(r["requests"]), int(r["prompt_tokens"]), int(r["output_tokens"]))
        for r in csv.DictReader(open(TRACES / "prefill_decode.csv"))
    ]
    return med, hourly


def share(a: float, b: float) -> float:
    return a / (a + b)


def main(batch: int = 16) -> None:
    med, hourly = read_inputs()
    costs = {}
    rows_c = []
    for name, (model, gpu) in variants().items():
        for c in CLASSES:
            tc = token_cost(model, gpu, *med[c], batch=batch)
            costs[name, c] = (tc.prefill_s_per_tok, tc.decode_s_per_tok)
            rows_c.append((name, c, batch, f"{tc.prefill_s_per_tok * 1e3:.4f}", f"{tc.decode_s_per_tok * 1e3:.4f}"))

    tot = defaultdict(lambda: [0, 0, 0])  # class -> requests, prompt, output
    by_hour = defaultdict(lambda: [0, 0, 0])  # (class, hour) -> ...
    for c, h, n, i, o in hourly:
        for key in (c,):
            tot[key][0] += n
            tot[key][1] += i
            tot[key][2] += o
        by_hour[c, h] = [n, i, o]

    def gpu_s(name, c, i, o):
        p, d = costs[name, c]
        return i * p, o * d

    rows_s, rows_h = [], []
    for name in ("bf16-datasheet", "fp8-datasheet", "fp8-calibrated"):
        P = D = I = O = 0.0
        for c in CLASSES:
            n, i, o = tot[c]
            p, d = gpu_s(name, c, i, o)
            P, D, I, O = P + p, D + d, I + i, O + o
            rows_s.append((name, c, n, i, o, f"{share(i, o):.4f}", f"{share(p, d):.4f}"))
        rows_s.append((name, "all", sum(tot[c][0] for c in CLASSES), int(I), int(O), f"{share(I, O):.4f}", f"{share(P, D):.4f}"))
        # the mix the load generator sends: request shares of the spec, class mean lengths of the trace
        sp = sd = si = so = 0.0
        for c in CLASSES:
            n, i, o = tot[c]
            w = SPEC_MIX[c] / n
            p, d = gpu_s(name, c, i * w, o * w)
            sp, sd, si, so = sp + p, sd + d, si + i * w, so + o * w
        rows_s.append((name, "spec-mix", "", f"{si:.1f}", f"{so:.1f}", f"{share(si, so):.4f}", f"{share(sp, sd):.4f}"))
        for h in range(24):
            P = D = I = O = 0.0
            per = {}
            for c in CLASSES:
                n, i, o = by_hour[c, h]
                p, d = gpu_s(name, c, i, o)
                P, D, I, O = P + p, D + d, I + i, O + o
                per[c] = share(p, d)
            rows_h.append((name, h, f"{share(I, O):.4f}", f"{share(P, D):.4f}", *(f"{per[c]:.4f}" for c in CLASSES)))

    def save(fn, header, rows):
        with open(OUT / fn, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print("wrote", fn)

    save("ch03-pd-costs.csv", ["variant", "class", "decode_batch", "prefill_ms_per_tok", "decode_ms_per_tok"], rows_c)
    save("ch03-pd-shares.csv", ["variant", "class", "requests", "prompt_tokens", "output_tokens", "prefill_token_share", "prefill_time_share"], rows_s)
    save("ch03-pd-hourly.csv", ["variant", "hour", "pooled_token_share", "pooled_time_share", "chat_time_share", "rag_time_share", "code_time_share"], rows_h)
    for r in rows_c:
        print(*r)
    for r in rows_s:
        print(*r)


def sensitivity() -> None:
    """Decode batch is an assumption of Step 3 (16): the pooled GPU-time share at other batches."""
    med, hourly = read_inputs()
    tot = defaultdict(lambda: [0, 0])
    for c, _h, _n, i, o in hourly:
        tot[c][0] += i
        tot[c][1] += o
    rows = []
    for name, (model, gpu) in variants().items():
        for b in (2, 4, 8, 16, 32, 64):
            P = D = 0.0
            for c in CLASSES:
                tc = token_cost(model, gpu, *med[c], batch=b)
                P += tot[c][0] * tc.prefill_s_per_tok
                D += tot[c][1] * tc.decode_s_per_tok
            rows.append((name, b, f"{share(P, D):.4f}"))
            print("sensitivity", name, f"batch {b}", rows[-1][2])
    with open(OUT / "ch03-pd-batch.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "decode_batch", "pooled_time_share"])
        w.writerows(rows)
    print("wrote ch03-pd-batch.csv")


if __name__ == "__main__":
    main()
    sensitivity()
