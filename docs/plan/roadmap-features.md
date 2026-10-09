# Roadmap by feature

The same plan as [roadmap.md](roadmap.md), cut into features with dependencies. One feature = one unit of work that
ends with a result (numbers, a tool, or a deliverable). Phases G1–G7 and the reasoning stay in `roadmap.md`;
decisions in [ADR/](../ADR). Status 2026-10-08 (F3 done). Where this file and `roadmap.md` §8 differ, this file wins.

Legend: ✅ done · ⏳ in progress / approved · ⬜ not started · 💳 needs GPU credits · 🖥 CPU only

## Dependency graph

```
 F0 env + harness ──┬──► F4 spike 1×L4 ──┐
 F1 paper model ────┤                    ├──► F5 baseline + diagnosis ──► F6 probe ──► F7 FP8 + quality KL
 F2 synthetic       │                    │                                                   │
    workload ───────┴────────────────────┘                                                   ▼
    │                                                                         F8 best 1-GPU capacity
    └──► F3 trace analysis ──► real workload spec ────────────────────────────────►  (synthetic + real)
              │                                                                              │
              ├──► F13 slides 08/11 ◄── F5 (+ F8 if ready)                                   │
              │                                                                              │
              └──► F9 prefix cache, multi-turn ◄─────────────────────────────────────────────┤
                                                                                             │
 F1 ──► F11 predict MoE mode ──┐                                                             │
                               ▼                                                             │
          F12 2×L4: replica vs TP · PD feasibility · MoE spike ◄─────────────────────────────┤
                │                                                                            │
                ├──► F16 full PD + Dynamo ──┐                                                │
                │                           ▼                                                │
                └──────────────────► F18 4×L4 validation + MoE comparison                    │
                                            │                                                │
 (F10 dropped)                               │      F14 vLLM / TRT-LLM ◄── F8                 │
 (F17 dropped: Modal)                       │      F15 multi-LoRA sweep ◄── F8 ──────────────┘
                                            ▼             │
                              F19 final config matrix + GSM8K ◄── F14, F15
                                            │
                              F20 analysis figures ──► F22 report · video · seminar (12/12)
                                            ▲
 3-model platform (core):                   │
 F0 ──► F21a Embedding capacity ──┐         │
 F8 ──► F21b VL capacity ─────────┼──► F21d platform run: co-locate (A) vs dedicate (B) ──┘
 F0 ──► F21c minimal gateway ─────┘         ▲
 F12 ───────────────────────────────────────┘
 F21d + F14 ──► F21e Triton Inference Server vs own gateway — optional
 GPU #4 (F24) ──► F23 $/user: L4 vs L40S (Modal) — planned as GPU #4b; H100 optional
```

```
 F21 target system
                    ┌──────────── gateway (OpenAI-compatible) ────────────┐
 employee ───────►  │ route by request kind / LoRA / session · admission  │
                    └──────┬───────────────┬──────────────────┬───────────┘
                           ▼               ▼                  ▼
                   Qwen3-4B-Instruct  Qwen3-Embedding-0.6B  Qwen3-VL-4B
                   chat · code · RAG  embeds RAG queries    requests with images
```

## Waves (same wave = can run in parallel)

| Wave | Features | Parallel? | Phase |
|---|---|---|---|
| 1 | F0, F1, F2, F4, F5 | – | G1 ✅ |
| 2 | **F3, F6, F11, F21c** | **yes**: F3 + F11 + F21c on the laptop/CPU, F6 on 1×L4 | G1–G2 |
| 3 | F7 | – | G2 |
| 4 | **F8, F13** | **yes**: F13 uses F3 + F5 numbers | G2–G3 |
| 5 | **F9, F12, F14, F15, F21a, F21b** | **yes**, pick by credits; F12 is the 2×L4 session | G3–G4 |
| 6 | **F16, F21d** | **yes** (both multi-GPU; can share a session) | G4 |
| 7 | F18 | – | G5 |
| 8 | F19 | – | G5 |
| 9 | **F20, F23** | **yes** | G6 |
| 10 | F22 | – | G7 |

## Features

| id | feature | needs | output | cost | status |
|---|---|---|---|---|---|
| F0 | Environment (Lightning Studio, SGLang 0.5.20, venv staging) + harness (simulator, metrics, capacity search, recording, quality tools, probe) | – | `make run` / `make probe` / `make quality` | 🖥 | ✅ notes 01, 03 |
| F1 | Paper model: roofline, KV bytes/token, Little's law | – | `make predict` | 🖥 | ✅ |
| F2 | Synthetic workload + token-exact prompts from real text (corpus v1 on HF) | – | `workloads/specs/*`, `make data-pull` | 🖥 | ✅ |
| F3 | Trace analysis (Azure 2024, BurstGPT, ShareGPT; 7 steps, DuckDB/Polars) → real workload spec | F2 | `assistant-mix.yaml` with real numbers, plots for slides | 🖥 | ✅ PRs #2 #3 #6–#13 |
| F4 | Feasibility spike 1×L4 (FP8, prefix cache, chunked prefill, LoRA, FlashInfer, NGRAM, EAGLE3) | F0 | OK/FAIL list | 💳 ~0.8 | ✅ EAGLE3 left to F6 |
| F5 | Baseline Qwen3-4B bf16 1×L4 + diagnosis | F0, F1, F2, F4 | 0 / 16 / 30 users; causes (a) + (b) | 💳 ~1.3 | ✅ note 04 |
| F6 | Probe 7 engine variants × C = 1/4/8/16 (backends, mixed chunk, chunk 512, mem fraction, max running, EAGLE3) | F5 | winning engine config | 💳 ~0.6 | ✅ GPU #3, note 06 (winner flashinfer-mixed) |
| F7 | FP8 weights + FP8 KV on the winner + quality KL vs bf16 | F6 | numerics-safe "best" config | 💳 ~0.5 | ✅ GPU #4/#4c: FP8 ≈ bf16 (acc −0.5 pt, PPL +0.1–0.8 %), ~2× users per tier (note 07) |
| F8 | Full capacity search of the best 1-GPU config (synthetic + real workload) | F7, F3 | users per tier vs baseline | 💳 ~1.5 | ✅ bf16 in GPU #3 (standard C 3 ≈ 201–214 users); quantized best in GPU #4 |
| F9 | Prefix cache on the multi-turn workload (on vs off) | F3, F8 | users gained by caching | 💳 ~1 | ✅ GPU #4: +9 pt standard at U = 498 (hit 15 %) |
| ~~F10~~ | ~~Backlog: torch.compile~~ — dropped 2026-10-09: CUDA graphs already on; INT4 → F24, scheduler → F26 | – | – | – | ❌ dropped |
| F11 | `make predict` MoE mode (experts touched per step: 1 − (15/16)^B) | F1 | paper numbers for 30B-A3B | 🖥 | ✅ PR #27 |
| F12 | 2×L4 session: 2 replicas vs TP=2 · PD feasibility (mooncake) · MoE 30B-A3B FP8 TP=2 / EP=2 spike | F8, F11 | 2-GPU table + MoE OK/FAIL | 💳 ~3 | ⬜ |
| F13 | Introduction slides: topic · data · problems | F3, F5 | 3 slides | 🖥 | ⬜ **due 08/11** |
| F14 | vLLM + TensorRT-LLM: setup on CUDA 13, best config each, same workload | F8 | engine comparison | 💳 ~3 | ⬜ |
| F15 | Multi-LoRA: rank 16 × adapters 1 / 16 / 64, Zipf popularity (3 configs; trimmed 2026-10-09 from a 24-config grid) | F8 | users lost per LoRA setting | 💳 ~1 | ⬜ GPU #6 |
| F16 | Full PD disaggregation (+ Dynamo) on 2×L4, 1P+1D vs colocated, RAG-heavy traffic | F12 | headline PD result | 💳 ~3 | ⬜ |
| ~~F17~~ | ~~Portable Docker image for Vast.ai / RunPod~~ — dropped 2026-10-09: Modal (PR #30) runs the same pinned engine | – | – | – | ❌ dropped |
| F18 | 4×L4 validation (replicas vs 2×TP2, 1P+3D / 2P+2D) + 30B-A3B vs 4B replicas | F12, F16 | "more users or better answers" | 💳 ~5 | ⬜ |
| F19 | Final tables: 3 tiers × 3 classes; 3 repeats only for the baseline and the best config (error bars); quality = the per-class pack (no GSM8K) | F14, F15, F18 | report tables | 💳 ~3 | ⬜ |
| F20 | Analysis: figures, roofline, prediction vs measurement | F19 | report figures | 🖥 | ⬜ |
| F21a | Qwen3-Embedding-0.6B capacity on its own (requests/s and latency vs batch) | F0 | embed load per RAG request | 💳 ~0.5 | ⬜ |
| F21b | Qwen3-VL-4B capacity on its own: "vision" class (image ≈ 1000 tokens), image-encode cost in TTFT | F8 | users lost vs text-only | 💳 ~1.5 | ⬜ |
| F21c | Minimal gateway: OpenAI-compatible proxy, streaming, route by model / LoRA / session, admission control (queue / reject beyond N in flight; was F28) | F0 | `src/gateway/`, tested with the fake engine | 🖥 | ⬜ |
| F21d | 3-model platform run with the mixed workload: co-locate (A) vs dedicate (B) on 2–4×L4; gateway demo at 1.5 N | F21a, F21b, F21c, F12 | "N employees need X GPUs" | 💳 ~4 | ⬜ |
| F21e | NVIDIA Triton Inference Server as the platform front (TRT-LLM backend for the LLM, PyTorch/ONNX for embedding, ensemble embed → LLM) vs our gateway + SGLang | F21d, F14 | "should the company use Triton Server?" | 💳 ~2 | ⬜ optional |
| F23 | Users per $/hour: L4 vs **L40S** on Modal (plan quant-cache, `--gpu L40S`); H100 optional | F24 (GPU #4) | "is a bigger GPU cheaper per user?" | $ ~3.5 (Modal) | ⬜ GPU #4b |
| F22 | Final report, slides, two videos, seminar documents | F20 | deliverables | 🖥 | ⬜ **due 12/12** |
| F24 | INT4 weights (W4A16, `qwen3-4b-w4a16`, 3.4 GB) ± FP8 KV: quality (KL + GSM8K) and capacity | F7 | the cheapest bytes per decode step | 💳 ~2 | ✅ GPU #4c: TPOT −35 % at C ≤ 8, no standard gain, PPL +5–11 % (note 07) |
| F25 | HiCache: KV offloaded to host RAM on the multi-turn workload (users think ~6 min → GPU KV is evicted) | F9 | users gained by keeping KV on the host | 💳 ~0.5 | ✅ GPU #4: no gain at U = 498 (KV pool never full) |
| F26 | Scheduler tuning: max-running-requests 8/16, chunk 256, schedule-policy fcfs vs lpm, conservativeness | F8 | TPOT protected vs TTFT paid | 💳 ~0.5 | 🟡 GPU #4: chunk 256 only (ITL p99 ÷5, TTFT ↑ at C ≥ 16); maxrun / fcfs not run |
| F27 | Cache-aware routing (SGLang router) across replicas | F12 | prefix hits kept when scaling out | 💳 in F12 / F18 | ⬜ GPU #5 |
| ~~F28~~ | ~~Admission control~~ — merged into F21c (2026-10-09) | – | – | – | ↪ F21c |

Credits: ~26 left; 💳 estimates add up to ~33 → the user plans the split between Lightning and Vast.ai / RunPod.
Decided 2026-10-08: the 3-model platform (F21a–d) is **core**, no longer an optional extension.

---

## F3

**Trace analysis → a real workload spec.** CPU only (laptop), no GPU. Input: `data/traces/requests.parquet`
(49 M requests: Azure 2024 conv + code, BurstGPT v2.0 with sessions), from `make traces` or `make data-pull`.
Steps 0–1 are merged (PR #2, #3). Remaining steps, one PR each:

```
 s2 classes ──► s3 prefill vs decode ──┐
 s4 arrivals ──────────────────────────┼──► s7 export spec
 s5 sessions ──► s6 think time ────────┘
```

| id | step | blockedBy | output (`results/traces/`) | acceptance |
|---|---|---|---|---|
| `f3-s2-classes` | Split requests into chat / rag / code. Rule: `azure-code` → code; prompt ≥ 2048 and output ≤ 100 → rag; else chat. Print a sensitivity table for prompt thresholds 1024 / 2048 / 4096. Cross-check with k-means (k = 3) on (log in, log out), **written in numpy (~20 lines), no scikit-learn** → % agreement | – | `classes.csv` (share per source + overall) · `class_lengths.csv` (median / p90 of in and out per class) · `fig_classes.png` | shares add up to 1 per source; sensitivity table printed; agreement % reported |
| `f3-s3-prefill-decode` | Prefill vs decode share per class and hour: Σ prompt vs Σ output tokens, and the same weighted by **GPU time** using the paper model (`predict` domain: prefill time per token vs decode step time on L4 for Qwen3-4B) | s2 | `prefill_decode.csv` · `fig_prefill_decode.png` | token share and GPU-time share both shown; states which phase dominates per class |
| `f3-s4-arrivals` | Requests per minute over the day/week, peak ÷ mean (per hour), inter-arrival CV (> 1 = bursty), per source | – | `arrivals.csv` · `fig_arrivals.png` | peak factor and CV per source |
| `f3-s5-sessions` | BurstGPT conversation sessions: turns per session, prompt growth per turn (history re-sent → prefix-cache potential = share of prompt tokens repeated from earlier turns) | – | `sessions.csv` · `fig_sessions.png` | turns distribution + estimated reusable-prefix share |
| `f3-s6-think-time` | Think time Z per turn = `ts[next] − (ts + elapsed_s)` within a session; drop negatives and gaps > 1 h (a new visit); fit median / p90 | s5 | `think_time.csv` · `fig_think_time.png` | Z median / p90; share dropped |
| `f3-s7-export-spec` | Write `workloads/specs/assistant-mix.yaml` from s2 (shares, lognormal median / p90 per class), s5 (turns), s6 (think time); validate generated sessions against the traces (KS test on in / out per class) | s2, s3, s4, s6 | updated spec + `validation.csv` | `WorkloadSpec.from_yaml` loads it; KS statistic per class reported |

**Rules for every task**
- Folder: `src/workload/analysis/s<N>_<name>/` with `domain.py` (pure rules: thresholds, formulas — no polars,
  numpy allowed) and `adapters.py` (polars + matplotlib) that defines `run(traces: Path, out: Path)`.
  `make analysis STEP=<name>` discovers it — **do not edit `src/cli/analysis.py` or the Makefile**.
- Tests: `tests/unit/workload/test_<name>.py` on a few hand-made rows (see `test_lengths.py`).
- Run the step on the full data before opening the PR; commit its `results/traces/*` outputs.
- Paths from `shared.paths` (`TRACES`, `RESULTS_DIR`, `SPECS_DIR`); never `parents[N]`.
- PR body: What · Why · Results (table) · How to read · How it was tested; ASCII diagram; ~10 min to review.
- `make lint` and `make test` green. No GPU, no new dependency (numpy, polars, matplotlib are there).

## GPU sessions after #3 (decided 2026-10-09)

Lesson of #3 (note 06): the L4 is decode-bandwidth-bound (TPOT 34 ms at C = 1 for every backend), so the
levers are fewer bytes per step (FP8, INT4), shorter prefill stalls (chunking, scheduler) and reuse (prefix
cache, HiCache). Platform rule: 1×L4 on Lightning, multi-GPU on Modal (`scripts/vendors/`).

| session | where | content | question |
|---|---|---|---|
| #4 | Lightning 1×L4 | plan quant-cache: F7 + F24 per-class quality pack · probe bf16 / FP8 / INT4 × chunk 256 / max-running / fcfs (F26) · capacity of the best + steady-state validation · F9 + F25 | how many users do quantization and caching add? |
| #4c | Lightning 1×L4 | plan int4: F24 INT4 (± FP8 KV, chunk 256) + NVFP4 KV check vs FP8 re-probe · quality pack re-run (bf16 reference OOMed in #4) (~2 h) | do 4-bit weights / KV beat FP8? |
| #4b | Modal 1×L40S | ⏸ deferred 2026-10-09 (keep Modal for multi-GPU) · F23: FP8 probe + capacity + multi-U validation, quality reused (~1 h 35, ~$3.1) | is a bigger GPU cheaper per user? |
| #5 | Modal 2×L4 | F12 replicas vs TP=2 + F27 routing · PD feasibility · MoE 30B-A3B spike (MOE=1, cut first) | how to use a second GPU? |
| #6 | Lightning 1×L4 | F14 vLLM + TRT-LLM · F21b VL-4B · F15 multi-LoRA · F21a embedding | is SGLang the right engine? |
| #7 | Modal 2×L4 | F16 full PD · F21d 3-model platform (+ admission in F21c) | does PD pay off; how many GPUs for N employees? |
| #8 | Modal 4×L4 | F18 (replicas vs 2×TP2 vs 1P+3D / 2P+2D; 30B-A3B vs 4B replicas) | more users or better answers? |
| #9 | Modal / Lightning | F19 final matrix (3 tiers × 3 classes × 3 repeats + GSM8K) | report tables |

### Why L40S (decided 2026-10-09)

```
            memory   bandwidth   decode floor bf16 / FP8   Modal price
 L4         24 GB    300 GB/s    ~27 ms / ~13 ms           $0.80/h
 L40S       48 GB    864 GB/s    ~9 ms / ~5 ms             $1.95/h     (×2.4 price for ×2.9 bandwidth, ×2 KV memory)
```

- The L4 is decode-bandwidth-bound (session #3), so bandwidth per dollar decides users per dollar; on L40S even
  bf16 could meet the strict tier (TPOT floor 9 ms < 30 ms).
- `make predict` (assistant-mix lengths, Z 351 s) gives L40S / L4 ≈ 2.2–5× the concurrent requests, but the paper
  model ignores prefill interference and tails (L4 bf16 standard: predicted C 72, measured C 3) — only the measured
  run counts. L40 (non-S) is not offered on Modal and has less compute: skipped.
- Output: one row per GPU × config in the report — users per tier, $/hour, **$ per 1000 users**.
