# Roadmap — what to do, in what order, on what machine

Execution strategy from the 2026-09-26 grilling session. Scope is in [project-brief.md](project-brief.md);
decisions in [adr/](adr/). Update the status column as we go.

## Credit budget (30 credits ≈ 18 L4-hours)

| Stage | Machine | Model | Credits | Status |
|---|---|---|---|---|
| S0 Setup: SSH, clone, install SGLang, download models | CPU-4 (free) | — | 0 | todo |
| S1 Smoke test: server up + one bench_serving run; Docker test | T4 | Qwen2.5-0.5B | ~0.5 | todo |
| S2 Explore knobs (prefill/decode, chunked prefill, radix cache, mem fraction) | L4 | Qwen2.5-1.5B | ~9 | todo |
| S3 Report runs E1–E7 | L4 | Qwen2.5-7B (+FP8) | ~12 | todo |
| S4 Reserve: reruns, E9 disaggregation (4×L4, ~1 h) | L4 / 4×L4 | 7B | ~8.5 | todo |

Raise the project key's budget stage by stage ([ADR-0002](adr/0002-project-key-for-automation.md)).

## Parallel CPU-only track (free, any time)
- Trace download + analysis (Azure, BurstGPT, ShareGPT) with Polars/DuckDB → workload classes. Feeds S3 and the 08/11 slides.
- `src/bench` client + metrics, validated against bench_serving (needed for trace replay in E7).

## Open questions
- Team size / who does what.
- Does the Studio run Docker (Triton)? Answered in S1; fallback `lightning vm`, then RunPod.
- Does the teamspace draw from the org's unallocated credits? Answered by the first T4 start.
