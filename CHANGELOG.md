# Changelog — study journal for the report

What was done, in order, with the result and why. One section per step; newest at the bottom.
Details live in `docs/notes/NN-*.md`; this file is the storyline for the report and slides.

```
 S0 env ──► S1 smoke ──► plan ──► harness ──► GPU #1 spike ──► GPU #2 baseline ──► diagnosis ──► probe (next)
 09-26      09-26        09-27    09-27       09-27            09-27               09-28         G3
```

---

## Step 0 — Environment (2026-09-26) · note 01

```
 laptop ──git push──► GitHub ──git pull──► Lightning Studio (CPU, free)
                                              │ install SGLang + download models
                                              │ archive venv → ~/cache/sglang-venv.tar.zst
                                              ▼
                                           switch to L4 ──► stage_env.sh (/tmp) ──► run ──► stop
```

- **Did:** SGLang 0.5.20 (torch 2.13, CUDA 13) on a Lightning Studio; code/installs on free CPU, GPU only to run.
- **Why:** GPU minutes cost credits; CPU time on the GCP Studio is effectively free.
- **Result:** works on GCP L4. Pitfalls fixed: FUSE-synced disk lag (→ venv archive staged to `/tmp`),
  `deep_ep` uninstall, uv-managed Python for `Python.h`, `ninja` on PATH.

## Step 1 — Smoke test (2026-09-26)

- **Did:** preflight (driver, Docker GPU, imports) → start server → `sglang.bench_serving`.
- **Result:** Triton and FlashInfer attention backends both start on L4.

## Step 2 — Plan (2026-09-27) · roadmap, ADR-0003

```
 resources (2–4 × L4) ─► model (Qwen3-4B-2507) ─► predict on paper ─► measure ─► optimize ─► extend
                                                       │                 │
                                                  roofline +        user simulator +
                                                  Little's law      capacity search
```

- **Question:** how many concurrent users at an SLO (strict 0.5 s/30 ms · standard 1 s/50 ms · relaxed 2 s/100 ms,
  ≥ 90 % of requests meeting both TTFT and TPOT).
- **Why this order:** measure before building a gateway, so optimization targets the real bottleneck.

## Step 3 — Harness, TDD on the laptop (2026-09-27)

```
 workloads/spec ─► sampler ─► prompts (token-exact, real text: ShareGPT / Wikipedia / code)
                                   │
                                   ▼
 predict (paper) ─┐    bench/users (closed loop: send → stream → think Z → send)
                  │            │ per-token timestamps
                  ▼            ▼
              compare ◄── metrics (TTFT, TPOT, ITL, attainment) ◄── search (double → bisect, 5 %)
```

- **predict:** KV bytes/token, roofline decode/prefill time, max concurrency C, users U = C·(R+Z)/R.
- **workloads:** corpus published as a public HF dataset (tag v1) so every machine uses the same prompts.
- **bench:** closed-loop simulator, capacity search shared across SLO tiers, run recording (command, git, env).
- **quality:** top-k logprob KL vs bf16 (with a bf16-vs-bf16 noise floor) + GSM8K.
- **Why TDD + fakes:** every piece verified without a GPU; 110 tests; layers enforced by `test_architecture.py`.

## Step 4 — GPU session #1: feasibility spike (2026-09-27) · note 03

```
 for each feature:  start engine with 1 flag ──► 1–2 requests ──► OK / FAIL ──► stop
```

| Feature | Result |
|---|---|
| FP8 weights | ✅ TPOT 20.8 ms vs 31.2 ms bf16 |
| FP8 KV cache | ✅ |
| Prefix (radix) cache | ✅ 16 014 cached tokens on a repeated prompt |
| Chunked prefill 512 | ✅ |
| Multi-LoRA (6 × rank 64, 2 per batch) | ✅ swapping works, ~9 % TPOT overhead |
| FlashInfer | ✅ JIT cache reused (ready 133 s → 61 s) |
| NGRAM spec decode | ⚠️ works, first request TTFT 122 s |
| EAGLE3 spec decode | ❌ draft incompatible → replaced by a 2507 SGLang-format draft (not run yet) |

- **Why:** spend one cheap session finding what breaks before planning expensive runs.
- **Also found:** the first capacity run used a synchronized burst (n = U) → wrong numbers.

## Step 5 — Measurement fix (2026-09-27)

```
 before (burst):   U users ──all at t=0──► one wave ──► measure      (30 / 56 / 68 users, 0.6B)
 after (steady):   starts spread over [0, Z] ─► warm-up ≥ Z+R ─► window until ≥ N requests
                                                                    (104 / 136 / 176 users, 0.6B)
```

## Step 6 — GPU session #2: baseline (2026-09-27) · note 04

- **Config:** Qwen3-4B-Instruct-2507 bf16, 1×L4, SGLang (Triton attention, PyTorch sampling),
  workload 1000 → 250 tokens, one turn, Z = 30 s.

| | strict | standard | relaxed |
|---|---|---|---|
| **measured users** | **0** | **16** | **30** |
| paper model | 25 | 140 | 203 |

## Step 7 — Diagnosis on the laptop (2026-09-28) · note 04 §3

```
 client ITL per token          engine server.log
 ┌──────────────────┐          ┌──────────────────────────┐
 │ p50 41 ms        │  match   │ decode step 37 ms @ 4 req │
 │ p99 230 ms ◄─────┼── gap ───┤ 1112 prefill batches      │
 └──────────────────┘          └──────────────────────────┘

 decode A ■■■■ ▓▓▓▓▓▓ ■■■■   ▓ = prefill of a new 1000-token prompt
 decode B ■■■■ ▓▓▓▓▓▓ ■■■■       pauses every running decode
```

- **(a) slow decode step:** ~1 ms per extra request vs 0.55 ms theory (sampling over 151k vocab suspected).
- **(b) prefill interference (dominant):** each new prompt stalls all decodes → TPOT crosses 50 ms at C ≈ 5.
- **Little's law check:** predicted C ≈ 4.3, measured 4.5 ✓.
- **Why it matters:** this is exactly the project's prefill-vs-decode theme.

## Step 8 — Probe tool (2026-09-28)

- **Did:** `make probe` — engine variants × fixed concurrency (1/4/8/16) → TTFT/TPOT/ITL/stall table, ~1 min each.
- **Why:** comparing variants with a full capacity search costs ~30 min each; the probe costs ~5.
- **Next:** GPU session #3 runs `config/experiments/g3-probe-backends.yaml`
  (triton-pytorch · flashinfer · flashinfer-mixed · flashinfer-chunk512 · eagle3-2507).

## Step 9 — Decisions after the diagnosis (2026-10-08) · ADR-0004, note 05

```
 probe 7 variants ──► winner ──► + FP8 ──► capacity search ──► quality KL        (G2, 1×L4)
                                               │
                       replica vs TP vs PD + MoE spike (30B-A3B FP8 TP=2)        (G3, 2×L4)
```

- **Probe** gained two variants: `mem-fraction-static 0.85` (more KV) and `max-running-requests 8` (fewer stalls).
- **Backlog:** torch.compile, INT4 AWQ, W8A8, cache-aware router, HiCache, schedule policy, admission control.
- **MoE kept:** 30B-A3B does not fit 1×L4 in FP8; FP8 TP=2 on 2×L4 is the main option. Fast at few users,
  approaches a dense 30B as the batch touches more experts (1 − (15/16)^B).
- **3-model platform is core** (Instruct + Embedding + VL behind a minimal gateway) — F21a–d in
  [roadmap-features.md](docs/plan/roadmap-features.md).
- **Status:** GPU session #3 approved in principle, not started.
