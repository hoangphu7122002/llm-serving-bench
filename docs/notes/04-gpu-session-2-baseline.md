# 04 — GPU session #2: steady-state measurement works; the first baseline is far below the paper model

*2026-09-27 21:43–23:21 · `inference-devbox-gcp`, 1×L4, SGLang 0.5.20 (Triton attention, PyTorch sampling)
· ~98 min L4 (≈ 1.3 credits, stopped by the 23:15 hard cap)*
Runs: `results/g1-dev-qwen3-0.6b/20260927-144936/` · `results/g2-baseline-qwen3-4b/20260927-151950/`
Workload: `synthetic-1000x250` (1000 prompt → 250 output tokens, one turn, Z = 30 s), sampling T=0.7 / top-p 0.8 / top-k 20.

## 1. The measurement fix works (qwen3-0.6b)

| | strict | standard | relaxed |
|---|---|---|---|
| **steady state (staggered starts, ≥ 200 requests per level)** | **~104** | **~136** | **~176** |
| old method (synchronized burst, n = U) | 30 | 56 | 68 |
| `make predict` | 290 | 355 | 397 |

- Every level now has 200–340 requests; the window adapts (180 s at U=16, ~60 s at U≥128).
- Requests per second match the closed-loop expectation: U=16 → 90 requests / 180 s = 0.5/s ≈ 16 / (30 s + ~1 s).
- A clear cliff, e.g. standard: 136 users → 100 % pass, 144 → 69 %, 160 → 39 %.

## 2. Baseline — Qwen3-4B-Instruct-2507, bf16, 1×L4

| U | strict | standard | relaxed |
|---|---|---|---|
| 1 | 0 % | 100 % | 100 % |
| 16 | 0 % | 97 % | 100 % |
| 17 | 0 % | 70 % | 100 % |
| 20 | 0 % | 38 % | 97 % |
| 30 | 0 % | 26 % | 90 % |
| 32 | 0 % | 23 % | 84 % |

| | strict | standard | relaxed |
|---|---|---|---|
| **measured users** | **0** | **16** | **30** |
| `make predict` | 25 | 140 | 203 |

> **Correction (2026-11-01, CHANGELOG step 195):** the relaxed value at U=30 is 0.897 in `levels/U=30.json`, below the 0.90 pass
> line (the table above rounds it to 90 %); U=28 gives 0.948. The relaxed baseline is therefore **28 users** (holds at 28, fails at
> 30), as the report uses. U=28 is missing from the table above: strict 0 %, standard 35 %, relaxed 95 %.

- **Strict is impossible in bf16** even for one user: batch-1 TPOT is ~31 ms > 30 ms (paper: 26.8 ms at 100 % bandwidth).
  FP8 weights (20.8 ms in the spike) is the only way in.
- **Standard is ~9× below the paper model.** From the U=16 level: 116 requests / 300 s → a user cycle of ~41 s →
  R ≈ 11 s → **TPOT ≈ 44 ms with only ~4 requests in flight**, where the roofline gives ~33 ms.
  The engine slows down far faster with batch size than weight + KV reads explain.

## 3. Diagnosis from data already collected (laptop, no GPU)

Client side (`levels/U=*.parquet`, per-token timestamps; C = mean requests in flight by Little's law):

| U | C | TTFT p50/p90 ms | TPOT p50/p90 ms | ITL p50 / p99 / max ms | ITL > 100 ms |
|---|---|---|---|---|---|
| 1 | 0.2 | 191 / 201 | 33.8 / 34.6 | 34 / 35 / 68 | 0 % |
| 16 | 4.5 | 453 / 866 | 45.7 / 49.4 | 41 / 221 / 1595 | 1.1 % |
| 24 | 7.1 | 587 / 1069 | 51.1 / 56.8 | 45 / 234 / 2473 | 1.7 % |
| 32 | 11.0 | 597 / 2293 | 60.8 / 70.7 | 54 / 243 / 3702 | 1.9 % |

Engine side (`server.log`, "Decode batch … gen throughput" → step time = running / tokens per s):

| running requests | 1 | 4 | 8 | 12 | 16 | 29 |
|---|---|---|---|---|---|---|
| decode step ms | 33.9 | 37.2 | 44.3 | 53.9 | 47.9 | 61.7 |

- CUDA graphs are on for every decode step (1386 / 1386) — not the cause.
- Batch-1 step 33.9 ms vs 26.8 ms roofline → **~79 % of peak bandwidth** (fine).
- Each extra request costs **~1 ms per step** vs ~0.55 ms for its KV reads in the roofline → a per-request
  per-step overhead (sampling over a 151k vocabulary with the PyTorch backend is the prime suspect).
- Decode alone would hit the 50 ms TPOT limit at ~11–12 running requests, but client TPOT crosses it at **C ≈ 5**:
  the gap is **prefill interference** — 1112 prefill batches in the log, each 1000-token prompt pauses every running
  decode (ITL p99 ≈ 230 ms), plus rare multi-second stalls.
- Client ITL (41 ms at C≈4.5) matches engine steps (37–38 ms at 4–5 running) → the client is not the bottleneck.
- After CUDA-graph capture **3.95 GB of GPU memory was still free**; the KV pool itself is 52,311 tokens (7.18 GB, server log), against 92k in the paper model: SGLang picks a
  low memory fraction on L4. (Corrected 2026-10-23: this note first called the 3.95 GB the pool.) Not binding at this load, but it will be for long contexts.
- Little's law check: U = 16, R ≈ 11 s, Z = 30 s → C = 16 × 11 / 41 ≈ 4.3 (measured 4.5) ✓

**Conclusion:** 16 users = (a) a somewhat slow decode step + (b) prefill interfering with decode, (b) dominating —
exactly the project's prefill–decode theme. Levers: sampling/attention backends (a), chunked prefill, mixed chunks,
disaggregation (b).

## 4. Next (cheap diagnostic sweep before any full capacity search)
Fixed-concurrency `sglang.bench_serving` probes (random 1000 → 250, concurrency 1 / 4 / 8 / 16, ~1 min each) for:
Triton + PyTorch sampling (baseline) · FlashInfer attention + FlashInfer sampling · + `--enable-mixed-chunk` ·
+ `--chunked-prefill-size 512` — then a full capacity search only for the winner. Plus the EAGLE3 (2507 draft) case.

## 5. Other outcomes
- EAGLE3 with the DeepSeek draft: the context override works now, but SGLang 0.5.20 has no `Qwen3Eagle3Model`
  architecture and the weights don't match `LlamaForCausalLMEagle3` (q/k-norm, `fc` = 5 × hidden). Replaced by the
  SGLang-format draft `andyjjrt/Qwen3-4B-Instruct-2507-Eagle3` (downloaded; not run yet — the session hit its cap).
- `metadata.json` reported `git_dirty` because the tracked `results/runs.csv` grows during a run → `results/` is now
  excluded from the dirty check.
