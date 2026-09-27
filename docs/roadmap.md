# Roadmap — building the inference system, phase by phase

The long-range plan (rewritten 2026-09-27 after [ADR-0003](adr/0003-build-an-inference-system-with-pluggable-gateway.md)).
Scope: [project-brief.md](project-brief.md) · decisions: [adr/](adr/). Every phase ends with something **runnable**
and an explicit exit check. Update the status column as we go.

## Principles
1. **CPU first, GPU last.** Code + unit tests against the mock backend on free CPU; GPU sessions only run prepared batches.
2. **One vertical slice per phase.** Workload → gateway → backend → results → plot works end to end, then widen.
3. **Explore → report** ([ADR-0002](adr/0002-work-mode-studio-cpu-then-gpu-explore-first.md)): explore on 0.5B/1.5B, report on 7B.
4. **Everything documented as we go:** a note per phase in `docs/notes/`, ADR per decision.

## Phases

| Phase | Dates | Build | Exit check | GPU / credits |
|---|---|---|---|---|
| P0 Environment | ✅ 26/09 | Studio, SGLang, venv staging, smoke test | smoke test passes on L4 | ~1.5 (spent) |
| P1 Foundations | 28/09–11/10 | `src/workloads/` trace download + analysis + generator · `src/bench/metrics.py` + tests · `src/bench/client.py` · `src/mockllm/` | trace plots + workload JSONL; client vs mock gives the metrics the mock was configured with | 0 (CPU) |
| P2 Gateway v1 | 12/10–25/10 | `src/gateway/`: OpenAI-compatible proxy, streaming, backend registry, policy interfaces, round-robin + least-loaded, FCFS, Prometheus metrics · `deploy/` multi-backend launch · `run_experiment.py` (YAML sweeps) | on L4: 2–3 SGLang instances behind the gateway; gateway overhead measured; E1/E2 explore on 1.5B | ~5 |
| P3 Cache-aware | 26/10–08/11 | cache-aware routing (prefix hash/trie) · shared-prefix + multi-turn workloads · `sgl-router` baseline | E5 explore: hit rate + TTFT, ours vs round-robin vs sgl-router | ~4 |
| **Milestone** | **08/11** | **3-slide intro**: topic · data (traces, models) · problems (research questions + first numbers) | slides done | — |
| P4 Triton + TRT-LLM | 09/11–22/11 | TRT-LLM engine build (FP16, FP8) · Triton model repository (preprocessing / tensorrt_llm / postprocessing / ensemble, inflight batching) · plugged into the gateway as a backend | heterogeneous routing SGLang + Triton works; E6 FP8 explore | ~5 |
| P5 Scheduling + report runs | 23/11–29/11 | SJF + SLO-priority scheduling · SLO admission · (optional) P/D-aware routing · full trace-replay matrix on 7B | report runs E1–E7 complete with warm-up + 3 repeats | ~8 |
| P6 Analysis + buffer | 30/11–06/12 | `analysis/` plots + tables · roofline + KV-size analysis · reruns · (backlog) vLLM · (optional) 4×L4 demo | every figure for the report exists | ~5 |
| P7 Deliverables | 07/12–12/12 | final report · slides · 2 presentation videos · seminar documents | submitted **12/12** | — |

Credits: ~1.5 spent + ~27 planned ≈ 28.5 of 30. Seminar (*KV Cache Management Techniques*, theory) runs in parallel:
~2 h/week of reading from the list in project-brief §7, notes in `docs/notes/`, drafted in P6–P7.

## Research questions (system framing)
1. How do prefill and decode behave as prompt length, output length and concurrency change on our L4? (E1–E3)
2. Which **routing policy** gives the best TTFT / goodput under shared-prefix and trace workloads — and do ours beat
   `sgl-router`? (E5, E7)
3. Which **scheduling / admission policy** best protects SLOs when prefills interfere with decodes? (E3, E4, E7)
4. How do backend knobs (chunked prefill, prefix cache, FP8 KV) and engines (SGLang vs Triton + TRT-LLM) change
   capacity and latency inside the system? (E4–E7)

## Backlog (decided, not scheduled)
- **Add vLLM** as another backend (P6 if time): venv + archive, smoke test, register in the gateway. ~1–2 credits.
- **NVIDIA Dynamo** — considered for P/D disaggregation, not added (needs ≥ 2 GPUs + heavy setup).

## Open questions
- Attention backend for report runs: FlashInfer (default, JIT cache) vs Triton? Decide in P2.
- Output-length predictor for SJF: heuristic by workload class vs a small learned model? Decide in P5.
- ~~Does `--gpus all` work?~~ Yes (note 01). ~~Teamspace draws from org credits?~~ Yes.
