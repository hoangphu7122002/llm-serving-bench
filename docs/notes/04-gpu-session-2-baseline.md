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

- **Strict is impossible in bf16** even for one user: batch-1 TPOT is ~31 ms > 30 ms (paper: 26.8 ms at 100 % bandwidth).
  FP8 weights (20.8 ms in the spike) is the only way in.
- **Standard is ~9× below the paper model.** From the U=16 level: 116 requests / 300 s → a user cycle of ~41 s →
  R ≈ 11 s → **TPOT ≈ 44 ms with only ~4 requests in flight**, where the roofline gives ~33 ms.
  The engine slows down far faster with batch size than weight + KV reads explain.

## 3. Hypotheses for the gap (next experiments, in order)
1. **Backends**: Triton attention + PyTorch sampling were chosen to avoid JIT on the Studio. PyTorch top-k/top-p over a
   151k vocabulary per request per step may be expensive; FlashInfer attention had a better TTFT in the spike.
   → rerun the baseline with FlashInfer attention + FlashInfer sampling (the SGLang defaults).
2. **Prefill interference**: every new 1000-token prompt stalls the running decodes (no mixed chunking) → TPOT spikes.
   → look at the ITL distribution per level (the data is in `levels/U=*.parquet`), try `--enable-mixed-chunk`.
3. **CUDA graphs / overlap scheduler**: check `server.log` for capture sizes and fallbacks at these batch sizes.
4. **Client overhead** (unlikely at < 200 tok/s): compare with `sglang.bench_serving` at the same concurrency.

## 4. Other outcomes
- EAGLE3 with the DeepSeek draft: the context override works now, but SGLang 0.5.20 has no `Qwen3Eagle3Model`
  architecture and the weights don't match `LlamaForCausalLMEagle3` (q/k-norm, `fc` = 5 × hidden). Replaced by the
  SGLang-format draft `andyjjrt/Qwen3-4B-Instruct-2507-Eagle3` (downloaded; not run yet — the session hit its cap).
- `metadata.json` reported `git_dirty` because the tracked `results/runs.csv` grows during a run → `results/` is now
  excluded from the dirty check.
