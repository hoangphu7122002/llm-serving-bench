# Roadmap — what to do, in what order, on what machine

Execution strategy from the 2026-09-26 grilling session. Scope is in [project-brief.md](project-brief.md);
decisions in [adr/](adr/). Update the status column as we go.

## Credit budget (30 credits ≈ 18 L4-hours)

| Stage | Machine | Model | Credits | Status |
|---|---|---|---|---|
| S0 Setup: SSH, Docker (CPU), clone, SGLang 0.5.20, Qwen 0.5B + 1.5B | CPU-4 (free) | — | 0 | ✅ done |
| S1 Smoke test: server up + one bench_serving run; Docker test | L4 (+T4) | Qwen2.5-0.5B | ~1.5 actual | ✅ done |
| S2 Explore knobs (prefill/decode, chunked prefill, radix cache, mem fraction) | L4 | Qwen2.5-1.5B | ~9 | todo |
| S3 Report runs E1–E7 | L4 | Qwen2.5-7B (+FP8) | ~12 | todo |
| S4 Reserve: reruns, E9 disaggregation (4×L4, ~1 h) | L4 / 4×L4 | 7B | ~8.5 | todo |

Raise the project key's budget stage by stage ([ADR-0002](adr/0002-project-key-for-automation.md)).

## Order (solo project — one person + Claude, sequential)

| # | When | Work | Needs |
|---|---|---|---|
| 1 | wk 1 (by 04/10) | S0 setup + S1 smoke test + Docker test | CPU-4, ~0.5 credit T4 |
| 2 | wk 2–3 | Trace analysis → workload classes (CPU track below) | free |
| 3 | wk 3–5 | S2 explore on 1.5B | ~9 credits |
| 4 | by 08/11 | **3-slide intro**: topic · data (traces + models) · problems (+ first S2 numbers) | — |
| 5 | 09/11–29/11 | `src/bench` client → S3 report runs; TRT-LLM, Triton | ~12 credits |
| 6 | 30/11–06/12 | Reserve: reruns, E9; plots | ~8.5 credits |
| 7 | 07/12–12/12 | Report, slides, videos, seminar | — |

## CPU-only track (free, any time)
- Trace download + analysis (Azure, BurstGPT, ShareGPT) with Polars/DuckDB → workload classes. Feeds S3 and the 08/11 slides.
- `src/bench` client + metrics, validated against bench_serving (needed for trace replay in E7).

## Backlog (decided, not yet scheduled)
- **Add vLLM** as a second baseline engine: `setup_studio.sh` venv + archive, smoke test with `vllm bench serve`,
  then include it in E7 comparisons. ~1–2 credits. (User decision 2026-09-26: "next time".)

## Open questions
- ~~Does `--gpus all` work?~~ Yes (note 03) → Triton/TRT-LLM containers run on Lightning; RunPod not needed.
- Which attention backend for report runs: FlashInfer (default, JIT cache) vs Triton? Decide in S2.
- ~~Does the teamspace draw from org credits?~~ Yes — GPU machines started without allocating.
