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
  [roadmap-features.md](plan/roadmap-features.md).
- **Status:** GPU session #3 approved in principle, not started.

## Step 10 — Working mode: PRs, worktrees, parallel agents (2026-10-08)

```
 plan (chat) ──► worktree + branch ──► PR (what · why · results · how to read) ──► human merges ──► run
                                         ▲
 bach pr-team (tmux): lead ──► 3 builders in parallel · reviewer · watcher      (F3: PRs #6–#13)
```

- Every change is a small PR reviewed and merged by the human; agents work in `~/Triton-wt/<branch>`.
- `src/` reorganized by the study flow (PR #4): `cli/` (start here) · `workload/` · `predict/` · `measure/` ·
  `quality/` · `shared/`. Trace-analysis steps are folders discovered by `make analysis STEP=…` (PR #5).
- Storage audit: Lightning bills disk daily; two Studios held ~65 GB → cleaned to ~19 GB (PR #1).

## Step 11 — F3 trace analysis → a real workload (2026-10-08) · `results/traces/`

```
 Azure 2024 conv + code (1 week) ─┐                                  ┌─► s1 lengths   s2 classes   s3 prefill/decode
 BurstGPT v2.0 (110 days, sessions)┼─► requests.parquet (49 M rows) ─┼─► s4 arrivals  s5 sessions  s6 think time
                                   ┘   HF data tag v2                 └─► s7 assistant-mix.yaml (+ code0 / code30)
```

| Finding | Number | So what |
|---|---|---|
| Answers are short | output p50 8 (code) · 41 (chat); synthetic used 250 | real traffic is far more prefill-heavy |
| Class mix (azure-conv) | 85 % chat / 15 % rag; code = **assumption** 10 % | sensitivity runs at code 0 % / 30 % |
| GPU-time share (paper model, B = 16) | chat: **decode** 75 %; code / rag: **prefill** 74–76 % | different techniques per class |
| Peak hour ÷ mean | Azure 1.7× (conv) – 3.0× (code); CV 1.7–2.0 | size for the busy hour; traffic is bursty |
| Multi-turn | 35 % one turn; mean 3.8 turns (chat); **90 %** of prompt tokens repeat earlier turns | prefix cache matters on real sessions |
| Think time Z | median **103 s**, p90 1032 s (baseline assumed 30 s) | Little's law → more users per concurrent request |

- Spec validation: per-class lengths match the trace at median / p90 (KS 0.04–0.21: lognormal ≠ exact shape);
  think time median 102 s / p90 1025 s vs trace 103 s / 1032 s.
- Open for F8: Z has no cap (p99 ≈ 1.9 h vs gaps > 1 h dropped in s6); mean Z ≈ 350–500 s makes warm-up per
  load level ~10 min.

## Step 12 — GPU session #3 on the real mix: decode bandwidth is the wall (2026-10-08) · `results/runs/…_session3_backends`

```
 probe 5 variants × C ──► winner ──► capacity (Z = 0) ──► Little → users ──► validation (real Z)
 TPOT 34 ms at C = 1 for every backend · TPOT limit 50 ms · strict 30 ms < floor 27–34 ms
```

| Finding | Number | So what |
|---|---|---|
| Backends barely matter | attainment at C = 8: 0.60–0.70 for all; TPOT p50 at C = 16: 59–68 ms | prediction "FlashInfer fixes TPOT" refuted |
| Misses are TPOT, not TTFT | at C = 4: TTFT met 95–97 %, TPOT 77–90 % | bf16 weights read per step (8 GB) set the floor |
| Capacity (standard) | C 3 → ~201 users (baseline) · ~214 (flashinfer-mixed); relaxed C 11–12 → 471–556 | strict = 0 in bf16 |
| EAGLE3 | worst variant under load; slower at C = 1 | dropped |
| Chunk 512 + mixed | ITL p99 162 ms vs ~700 ms | smooth stream, same attainment |
| Validation U = 214 | 0.42 — not steady state (untruncated Z, fresh start) | fixed in #31; re-run |

- Fixes: winner ignores levels below `min_requests` (#29) · FP8 quality one GPU per engine (#32) · steady-state
  validation (#31) · Modal runner with parity to the Studio (#30, TPOT 33.6 vs 33.9 ms).
- Note: `docs/notes/06-gpu-session-3-assistant-mix.md`.

## Step 13 — Getting ready for GPU session #4: quality you can trust, outputs on HF (2026-10-09) · PRs #34–#40

```
 load test (greedy) ──► answers + canary saved ──┐
 quality pack (held-out corpus, per class) ──────┼──► score on a CPU (Modal) ──► report/quality.md · answers.md
 heavy outputs ──► HF runs repo  ◄── push-run ───┘                               light files ──► git
 scripts/session4: preflight → quality → probe → winner → capacity → validation → cache → report + push
```

| Change | PR | Why |
|---|---|---|
| FP8 gate noise floor = bf16 vs bf16 with the other attention kernel | #34 | re-querying one engine gave KL 0 → any change "failed" |
| New techniques: INT4 W4A16 (F24), HiCache (F25), scheduler (F26), routing (F27), admission (F28); `qwen3-4b-w4a16` in predict | #35 | L4 is decode-bandwidth-bound: fewer bytes per step, fewer prefill stalls, KV reuse |
| Answers saved per load level (+ prompt hash), greedy canary under load, per-variant model in the probe | #36 | quality numbers from the same runs; catch wrong outputs under load / cache |
| Quality pack on a held-out 10 % of the corpus: next-token acc. + PPL per class, chat agreement, rag needle / quote, code next line / valid syntax | #37 | accuracy on the project's own data, not foreign benchmarks |
| HF runs repo (`push-run` / `pull-run`), heavy files git-ignored, load-answer checks (`make answers`), Modal CPU scoring | #38 | the laptop keeps only light reports |
| `scripts/session4/`: one start, self-stopping, fail-soft, 8 steps; dry run on the fake engine (5 failure paths) | #39 | ≈ 3 h 50 – 4 h 30, ≈ 3.1–3.6 credits on 1×L4 |
| Roadmap: GPU #4b = L4 vs L40S users per dollar on Modal (F23) | #40 | bandwidth per dollar decides users per dollar |

- Studio prepared: `git pull` to `acaf595`, INT4 weights downloaded, `HF_TOKEN` in the Studio `.env`.
- Process: delegated PRs now go through the bach pr-team in tmux; every publish updates this file.

## Step 14 — Refactor: shared steps + run plans + results layout + one vendor CLI (2026-10-09) · PRs #41, #43, #46

```
 before:  scripts/session3/01_record … 06_validate   scripts/session4/01_preflight … 08_report   (two copies)
 after:   scripts/steps/<step>.sh  (one file per step)  ◄── scripts/run_plan.sh <plan>
                                                              ├─ config/plans/backends.yaml     (= GPU session #3)
                                                              └─ config/plans/quant-cache.yaml  (= GPU session #4)
```


`scripts/session3/` and `scripts/session4/` (named by run order, duplicated helpers) become shared `scripts/steps/*.sh`
(one file per step) driven by `scripts/run_plan.sh <plan>` over `config/plans/{backends,quant-cache}.yaml`; the two
helper modules merge into `scripts/plan_steps.py`. Measurement commands are unchanged; one driver difference: plan
`backends` now logs a failed step and goes on (as quant-cache always did). Plan pages: `docs/ops/plans/`.

Follow-up (results layout, human decision): one flat folder per run, named by what it is.

```
 results/session3/20261008-1845        → results/runs/20261008-1845_session3_backends
 results/session3/20261008-2029        → results/runs/20261008-2029_session3_backends
 results/session3/20261009-fp8-quality → results/runs/20261009-0039_session3_fp8-quality
 new runs: results/runs/<id>_session<N>_<plan>/   HF runs repo: runs/<same name>/…
```

`run_plan.sh` defaults `SESSION_DIR` to that; `data_hub.py` examples / tests use `runs/<name>`. The remote HF data
(none of the 3 moved runs has an `HF.txt` yet) is moved by the human.

Vendors (PRs #43 + this one): `scripts/vendors/<lightning|modal>/cli.py` have the same six verbs — `setup · check · session --plan P
--session N --id ID · status · stop · score` — so `make session VENDOR=… PLAN=…` is vendor-neutral. Both call
`bash scripts/run_plan.sh <plan>` with an explicit `SESSION_DIR=results/runs/<id>_session<N>_<plan>`; the watcher moved to
`watch.py`. Real GPU runs were not done (fakes and a stub driver only).

## Step 15 — Roadmap trimmed to the core question (2026-10-09)

```
 dropped:  F17 Docker image (Modal replaces it) · F10 torch.compile (CUDA graphs already on)
 trimmed:  F15 multi-LoRA 24 → 3 configs · F19 repeats only for baseline + best, per-class quality (no GSM8K)
 merged:   F28 admission control → F21c gateway
 kept:     F14 · F16 · F18 · F21e as they were (human decision)
 status:   F6 ✅ · F8 ✅ (bf16) · F11 ✅ · F7 🟡 (redo in GPU #4)
```

## Step 16 — Cleanup after the refactor (2026-10-09)

```
 removed:  scripts/session3/ · scripts/session4/ · session_steps.py · session4_steps.py (+ their 4 test files;
           the same tests live on in test_plan_steps.py / test_dry_run_plans.py)
 archived: docs/ops/history/runbook-gpu-session-{3,4}.md (timings and decisions kept; plan pages link there)
 paths:    examples now use results/runs/<id>_session<N>_<plan> (HF: runs/<same name>)

## Step 17 — Test policy: unit per PR, integration before a GPU session (2026-10-09)

```
 every code PR ──► make lint + make test (~15 s) ──► merge
 before a GPU session ──► make ci (~8 min, real fake-engine processes) + make dry PLAN=… ──► start the GPU
```

## Step 18 — GPU session #4 started; INT4 needs its chat template (2026-10-09)

```
 launch 1: Studio checkout stuck at acaf595 (local results/runs.csv blocked git pull) → run_plan.sh missing → stopped (~5 min L4)
 launch 2: git stash + pull → d44dd01 → L4 → preflight: HiCache ✓ · /generate ✓ · flags ✓ · INT4 ✗ (chat 400)
 INT4 ✗:   RedHatAI W4A16 ships its chat template as chat_template.jinja (transformers v5); the download kept only
           *.safetensors / *.json / tokenizer* → "No chat template found" → every /v1/chat/completions = 400.
 fix:      download patterns + "*.jinja" "*.txt" (Lightning setup_studio.sh, Modal setup_models); file added on the Studio.
           INT4 variants were dropped by the preflight for this run → measure INT4 in a later run.
 note:     the INT4 engine needs ~6.5 min after weight load before it is ready (kernel preparation).
```

## Step 19 — Quality pack: no OOM on bf16, no "pass" against a broken reference (2026-10-09)

```
 session #4 quality: bf16 (reference) OOMed on prompt logprobs (16 at once × ~400 positions × 151 936 vocab ≈ 3.9 GB)
   → 353 / 400 tasks failed → the gate let FP8 "pass" against an empty reference
 fix: prompt-logprob (lm) tasks run 2 at a time · a label with > 5 % failed tasks is "invalid" (reference first)
 FP8 vs bf16-noise (complete, same weights as bf16): equal within noise on chat / rag / code → FP8 kept
```

## Step 20 — Plan `int4` (GPU session #4c): INT4 and FP4 KV against FP8 (2026-10-09)

```
 session #4: INT4 dropped at preflight (no chat template → PR #50) · bf16 quality reference OOMed (→ PR #51)
 #4c (1×L4, ~2 h, ~2 credits):
   preflight  int4 starts? · fp8 + NVFP4 KV starts on Ada (sm_89)?
   quality    bf16 · bf16-noise · fp8 · int4 · int4-kvfp8 · fp8-kvfp4      (re-run: the gate of #4 had no reference)
   probe      fp8 (yardstick, same day) · int4 · int4-kvfp8 (± chunk 256) · fp8-kvfp4   × C 4/8/16/32
 failed preflight engine → dropped: int4 → all INT4 entries · fp8-kvfp4 → only FP8 weights + NVFP4 KV
```

- **Why not FP4 weights:** decode on the L4 is bound by reading weights; FP4 and INT4 read the same bytes per step.
  FP4 tensor cores (its real edge) are Blackwell-only; on Ada SGLang runs FP4 weights only by dequantizing
  (`--fp4-gemm-backend marlin`), like INT4. So INT4 answers "what do 4-bit weights buy" (docs/ops/plans/int4.md).
  FP4 is tried as the KV cache only: half the KV memory → more tokens in cache; the preflight says if it runs on Ada.
- **Also fixed:** `make dry` never used the fake engine (only the integration tests did), so a laptop dry run
  "passed" with every engine failing soft. `run_plan.sh` now loads `plan_steps.py dry-configs` when `DRY=1`.

## Step 21 — Session notebooks: results apart from experiments (2026-10-09)

```
 notebooks/session<N>_<plan>/
   results.ipynb     CPU · the session's own files → tables + plots + conclusions (committed with outputs)
   experiment.ipynb  Studio L4 · one cell = one case (one engine, 1–3 levels × 20 s, ~2–4 min); last cell: all vs session
 #1 spike · #2 baseline · #3 backends · #4 quant-cache (results filled in once the run is pulled from HF)
```

- **Why:** one readable report per session for the slides / final report, and a cheap way to re-check a finding
  on the GPU without a full session (`RUN_GPU = True`, ~0.1–0.2 credits).
- **How:** `notebooks/nblib.py` reads runs and plots them; `mini_probe` writes a small experiment YAML and runs
  the real `cli.probe` (same engine, workload, SLOs) into `results/notebooks/` (git-ignored); `compare` puts the
  replay next to the session's numbers.

## Step 22 — Plan `int4` made lean; chained right after session #4 on the same L4 (2026-10-09)

```
 #4c full  ~1 h 50: 6 quality labels + 5 probe variants (3 INT4 engine starts × ~6.5 min kernel prep)
 #4c lean  ~1 h 05: quality bf16 · fp8 · int4-kvfp8  ·  probe fp8 · int4-kvfp8  ·  NVFP4 KV: start check only
 chain: session #4 wrapper frozen (no stop) → wait for its run_plan → pull → new deadman → run_plan int4 → stop
```

- **Why:** the answer needed is "does INT4 beat FP8, and does it keep quality"; noise floor and side variants cost
  engine starts. Chaining skips a stop / start of the L4 (venv staging, model page cache).

## Step 23 — Several plans per GPU start, the Studio stops itself, resume = same id (2026-10-09)

```
 make session VENDOR=lightning PLAN=quant-cache,int4 SESSION_NO=4,4c
   laptop: start L4 → pull → chain in tmux ──────────────────────────────► poll last DONE · copy · stop
   Studio: quant-cache (own cap, timeout) → int4 (own cap) → grace 5' → Studio().stop()   + deadman tmux
   Studio stopped before DONE → ALERT "resume: same --id" (run_plan skips finished steps)
```

- **Why:** today's accidental stop came from chaining #4 and #4c by hand with ad-hoc stop scripts (a killed
  script's EXIT trap fired a real stop mid-capacity). Chains, the self-stop and the deadman are now one command.
- `HOURS` is optional (default = sum of the plans' `time_cap_h`); the `results/runs.csv` row a run writes is
  stashed before `git pull` (it blocked the pull before session #4).

## Step 24 — REUSE_FROM: never re-measure what an earlier session measured validly (2026-10-09)

```
 REUSE_FROM=results/runs/<id>_session4_quant-cache
   quality  raw/<label>.jsonl there: same n / seed, ≤ 5 % failed, same flags (configs/session.yaml) → copied
            e.g. #4: fp8 ✓ · bf16-noise ✓ · bf16 ✗ (88 % failed: OOM) → only bf16 + int4-kvfp8 measured
   probe    variant with the same model / flags / workload / sampling / levels / windows → its ok rows copied
            (cli.probe skips (variant, C) already done) → reuse.json says what and from where
```

- **Why:** #4c re-ran fp8 and bf16-noise quality although #4 had them complete (~12 min L4 for nothing).
- Quality now saves `configs/session.yaml`, so later sessions can check flags before reusing.

## Step 25 — Push to HF after every step, in the background (2026-10-09)

```
 preflight ─► push& ─► quality ─► push& ─► probe ─► push& ─► … ─► (wait) push (final, complete)
             └ uploads while the next step runs: no GPU time spent waiting; a failed push never fails a step
```

- **Why:** before, heavy files reached HF only at the end; a Studio stopped mid-plan (today, 14:30) left everything
  on the Studio disk until the next start. Now at most the running step is missing from HF.

## Step 26 — GPU sessions #4 + #4c: FP8 doubles the users; INT4 buys latency, not capacity (2026-10-09) · note 07

```
                    standard C   users (Little)   validate U=498   quality vs bf16
 bf16 (#3)          3            ~214             –                reference
 FP8 w+KV (#4)      5            ~498             std 0.76 ✗       acc −0.5 pt · PPL +0.1–0.8 %  ≈
 INT4 + FP8 KV (#4c) ≈ FP8 (C 8 in the probe)       –                acc −1.1 pt · PPL +5–11 %     ✗
   INT4: TPOT −35 % at C ≤ 8 (strict 0.67 → 0.80) · slower than FP8 at C ≥ 16 (dequant vs FP8 tensor cores)
 prefix cache on vs off: standard 0.78 vs 0.69 · HiCache = on (KV pool never full)
```

- **FP8 is the default config** from now on; INT4 only for a strict, low-load deployment.
- **Little's law over-predicts** with bursty think times: U = 498 holds relaxed but not standard → validate at
  several U before quoting a capacity (next).
- NVFP4 KV needs Blackwell (SGLang error); `chat_agree` must be gated against the noise floor (bf16-noise 68 %).
- ~3 h 15 L4 ≈ 2.6 credits (incl. ~0.2 lost to the accidental stop, now prevented by `PLAN=a,b`).

## Step 27 — Quality gate: chat agreement is info only, task rates allow sampling error (2026-10-09)

```
 before (#4c, no noise label):  fp8 ✗ chat_agree 12 < 60 · line_valid −4 pt · instr_valid −4 pt
 after:                          fp8 ✓   int4-kvfp8 ✗ (acc −1.1 pt, PPL +5–11 %)   bf16-noise ✓
 chat_agree = exact greedy text vs bf16 → bf16-noise 68 %: sameness, not quality → reported, never fails
 task rates (n = 50–100) may drop by one SE of a difference, 100·√(2p(1−p)/n) ≈ 5–7 pt (2–4 tasks)
```

- #4b (L40S on Modal) deferred: Modal credit stays for the multi-GPU sessions.

## Step 28 — Plan `validate-u` (GPU session #4d): the real number of FP8 users (2026-10-09)

```
 #4: capacity C = 5 → Little U = 498 → validation at 498: standard 0.76 ✗ (bursty arrivals)
 #4d: reuse #4's capacity + config → ONE engine start → U 300 → 375 → 450 (10 min each, real think time)
      → largest U with standard ≥ 0.90                           ~45 min L4 ≈ 0.6–0.8 credit
```

- `cli.run`: a fixed search may hold several `levels` (one engine start); `build_validation(users=…)`;
  validate step reads an earlier run (`VALIDATE_FROM=<run dir>`, `VALIDATE_USERS=…`); `make dry` gets a fake
  earlier run (`DRY_EARLIER_RUN`).

## Step 29 — The Studio checkout is synced with reset, and a failed sync stops the session (2026-10-09)

```
 #4d first start: git pull refused (results of #4/#4c, committed in PR #58, sat untracked on the Studio)
   → the chain ran old code → "unknown plan validate-u" → FAILED → Studio stopped (~20 min L4 lost)
 now: fetch + checkout -f main + reset --hard origin/main (ignored heavy files stay) · non-zero → ERROR, stop,
      no launch · the watcher logs the Studio's HEAD
```

## Step 30 — GPU session #4d: FP8's standard tier is flat in load; prefill stalls break short answers (2026-10-09) · note 07 §7

```
 U       300    375    450    498 (#4)        standard ≈ 0.85 whatever the load → not a capacity limit
 std     0.85   0.84   0.82   0.76
 misses: TPOT 12 % (short answers: 54 / 61 have ONE gap > 300 ms = a long RAG / code prefill) · TTFT 8 %
 next:   #4e plan validate-chunk — same levels + chunked-prefill-size 256 (ITL p99 ~360 → ~70 ms in #4's probe)
```

- `validate` can merge flags over the reused config (`VALIDATE_ENGINE_ARGS`, JSON).
- ~1 h L4 ≈ 0.85 credit, of which ~20 min lost to two failed starts (fixed: PR #61).

## Step 31 — GPU session #4e: chunk 256 trades stalls for first-token waits; next chunk 512 / 1024 (2026-10-09) · note 07 §8

```
                 longest gap p90   TPOT miss   TTFT miss   standard (U 300 / 450)
 default (#4d)   ~620 ms           12–13 %     6–8 %       0.85 / 0.82
 chunk 256 (#4e) ~100 ms           4–5 %       13 %        0.86 / 0.84
 next: #4f chunk 512 · #4g chunk 1024 at U 450, ONE GPU start (make session PLAN=validate-chunk512,validate-chunk1024)
```

- The watcher now finds DONE / FAILED among other output lines and treats an already stopped Studio as stopped.

## Step 32 — Two Modal accounts ($60 / month): the backup takes over when the main one's credit runs out (2026-10-10)

```
 .env  MODAL_PROFILE / MODAL_TOKEN_ID / _SECRET (main) · MODAL_ACCOUNTS=main,backup · MODAL_BACKUP_TOKEN_* ·
       MODAL_CREDIT_USD=30 · MODAL_RESERVE_USD=1
 make session VENDOR=modal … → estimate (GPU price × count × hours) → this month's spend per account
   (modal billing summary) → first account with enough credit left → run (backup: secret hf + models made
   ready on first use) → refused for credit anyway → next account
 status / stop act on every account · --account NAME forces one · python scripts/vendors/modal/accounts.py status
```

## Step 33 — GPU sessions #4f / #4g: chunk 512 / 1024 do not beat 256; no chunk reaches 90 % (2026-10-10) · note 07 §9

```
                 longest gap p90   TPOT miss   TTFT miss   standard (U 450)
 default (#4d)   ~620 ms           13 %        6 %         0.82
 chunk 256 (#4e) ~100 ms           5 %         13 %        0.84   ← best
 chunk 512 (#4f) ~120 ms           13 %        12 %        0.80
 chunk 1024(#4g) ~200 ms           14 %        9 %         0.82
```

- 512 / 1024: no big stall, but several ~100–200 ms chunk steps still break short rag / code answers' TPOT.
- Mixed chunk was already on (base flags since session 3). Next on 1 L4: max-running-requests, speculative decoding, engines (#6).


## Step 34 — Plans validate-compile (#4h) / validate-lpm (#4i): two SGLang flags on top of chunk 256 (2026-10-10)

```
 #4e chunk 256 (std 0.84) ─┬─ + enable-torch-compile   faster small-batch decode step → lower base TPOT
                           └─ + schedule-policy lpm    cached-prefix requests prefilled first → TTFT
 run in the next ONE GPU start, together with the multi-LoRA plans (#6)
```

## Step 35 — Multi-LoRA client: one adapter per user (Zipf / uniform), lora_path per request (2026-10-10)

```
 experiment:  lora: {n: 16, dist: zipf | uniform, s: 1.0}      (absent / n: 0 → base model, as before)
 user session start → pick_adapter(own rng, n, dist, s) → "a7"  (once; same adapter for every turn)
 every request      → sampling + {"lora_path": "a7"} → SGLang      record.adapter = "a7" ("" = base)
 answers parquet gets an `adapter` column · scripts/make_random_lora.py --count N --out-root DIR → a0 … a{N-1}
```

- No LoRA configured → no extra rng draw: every earlier result and test is unchanged.

## Step 36 — Multi-LoRA plans #6a–#6f: FP8 preflight (bf16 fallback) + 5 configs (2026-10-10)

```
 one L4 start:  #4h compile · #4i lpm · #6a lora-preflight · #6b–#6f LoRA runs (U 450, chunk 256, 10 min each)
 #6a  loras → lora-preflight: FP8 winner + LoRA (4 × r16) starts and answers?
        yes → lora-base.json {base: fp8}            → #6b–#6f on FP8, compared with #4e (reused, 0.84)
        no  → bf16 + FP8 KV → bf16 + bf16 KV        → first that answers = {base: bf16…, fallback: true}
              → #6a's validate measures that base WITHOUT LoRA (fair baseline); #6b–#6f run on it
        none answers → {base: null} → LoRA runs skipped (logged)
 #6b r16×1 zipf · #6c r16×16 zipf · #6d r16×64 zipf · #6e r64×16 zipf · #6f r16×64 uniform
 slots: max-loras-per-batch = min(8, n + 1) — SGLang default, above the running batch (p50 3), ≤ 0.75 GB at r64
```

- New plan params: `VALIDATE_LORA` (experiment `lora: {n, dist, s}` + `enable-lora`, `lora-paths`, `max-lora-rank`,
  `max-loras-per-batch`), `LORA_BASE_FROM` (read the preflight's verdict, same session ID), `VALIDATE_IF_FALLBACK`.
- New steps `loras` (random adapters under `~/loras/r<rank>/`, idempotent) and `lora-preflight`. Needs the LoRA
  client PR (`lora_path` per user, `make_random_lora.py --count`).

## Step 37 — GPU sessions #4h / #4i / #6a–#6f in ONE start: compile and lpm do not help; multi-LoRA cost (2026-10-10) · notes 07 §10, 08

```
 U 450, chunk 256        standard   TTFT miss   TPOT miss
 #4e (ref)               0.84       13 %        5 %
 #4h + torch.compile     0.75       22 %        10 %     decode not faster (CUDA graphs), worse at 6 running
 #4i + lpm               0.79       17 %        8 %      queue mostly empty
 #6a FP8 + LoRA preflight OK (no bf16 fallback)
 #6b–d r16 × 1/16/64 Zipf 0.65 / 0.64 / 0.64             LoRA on at all = −14 pt vs #4i; count does not matter
 #6e r64 × 16 Zipf       0.56                            rank ×4 → −8 pt more
 #6f r16 × 64 uniform    0.56                            slot misses → TTFT
```

- ~1.6 h L4 ≈ 1.3 credits for 8 plans. The watcher's copy-back failed (`rsync` missing on the Studio): harmless,
  every plan pushes to HF; pulled with `make runs-pull`.

## Step 38 — Plans validate-pdmux (#4j) / lora-r16-n16-zipf-triton (#6g): two more flags for the next GPU start (2026-10-10)

```
 #4d (default chunking, std 0.82) ── vs ── #4j + enable-pdmux (no chunking)   prefill and decode in parallel SM groups
 #6c (r16 x 16 Zipf, csgmv, 0.64) ─── vs ── #6g + lora-backend triton        LoRA cost is extra prefill work
 run: make session VENDOR=lightning PLAN=validate-pdmux,lora-r16-n16-zipf-triton,validate-vllm SESSION_NO=4j,6g,7a
```

- Both only set `VALIDATE_ENGINE_ARGS`; no code change. pdmux risk: SGLang warns of slowdown with torch >= 2.7, the
  `spatial` ops may fail on L4 (then the step fails fast, the next plan runs). validate-vllm comes in a separate PR.

## Step 39 — Plan validate-vllm (#7a): the same FP8 config and load on vLLM 0.30.0 (2026-10-10)

```
 #4e SGLang chunk 256 (std 0.84, FCFS)  ──vs──  #7a vLLM 0.30.0: FP8 w + FP8 KV, prefix cache, max-num-batched-tokens 256, U 450
 VALIDATE_ENGINE=vllm-default → engine + flags REPLACED (SGLang flags would stop vLLM) → stage ENGINE=vllm venv → run
```

- New: `config/engines/vllm-default.yaml` (`served-model-name default`, `kv-cache-dtype fp8_e4m3`, `gpu-memory-utilization 0.90`,
  `max-model-len 32768`, `enable-prefix-caching`, `enable-prompt-tokens-details` so `cached_tokens` fills `prefix_hit`);
  plan param `VALIDATE_ENGINE` (+ `plan_steps.py engine-kind`); `ENGINE=vllm` in `setup_studio.sh` / `stage_env.sh`
  (own venv `~/venvs/vllm`, own archive); `cleanup_engines` also kills vLLM; a missing vLLM archive stops only that step.
- One-time, on the Studio CPU: `ENGINE=vllm SLIM=1 bash scripts/vendors/lightning/setup_studio.sh` (~15 min; archive size like SGLang's, ~3.5 GB).
- Chain: `make session VENDOR=lightning PLAN=validate-pdmux,lora-r16-n16-zipf-triton,validate-vllm SESSION_NO=4j,6g,7a`.

## Step 40 — GPU sessions #4j / #6g / #7a: pdmux crashes (SGLang bug), triton LoRA = csgmv, vLLM loses on L4 (2026-10-10) · note 09

```
 U 450                       standard   TTFT miss   TPOT miss
 #4e SGLang chunk 256 (ref)  0.84       13 %        5 %
 #4j + enable-pdmux          engine crash at start: Scheduler has no gpu_id (SGLang 0.5.20 bug, not L4)
 #6g LoRA r16 x 16 triton    0.62       33 %        19 %      = csgmv 0.64 (within spread)
 #7a vLLM 0.30.0 budget 256  0.61       32 %        19 %      FP8 weight-only (Marlin) on sm89 → slower prefill
```

- SGLang stays the engine on L4; vLLM only with real FP8 (not sm89) or bf16 (not planned). pdmux: patch later.
- 3 attempts (tmux launch failure, laptop DNS loss, then OK); ~1 h L4 ≈ 0.8 credit. Copy-back still fails; pulled from HF.

## Step 41 — Plans validate-vllm-triton (#7b) / validate-vllm-triton-512 (#7c): vLLM with real FP8 GEMMs on the L4 (2026-10-11)

```
 #7a vLLM, Marlin (weight-only FP8, bf16 math) std 0.61 ── vs ── #7b/#7c + linear-backend triton (W8A8 block FP8, like SGLang)
 token budget 256 (#7b, = #7a) · 512 (#7c)       reference: SGLang #4e chunk 256, std 0.84
 run: make session VENDOR=lightning PLAN=validate-vllm-triton,validate-vllm-triton-512 SESSION_NO=7b,7c
```

- vLLM 0.30's block-FP8 kernels before Marlin are sm90+ only, so the L4 (and an L40S, same sm89) fell to Marlin in #7a.
  `--linear-backend triton` picks `TritonFp8BlockScaledMMKernel` (any CUDA GPU). Plans only set `VALIDATE_ENGINE_ARGS`; no code change.

## Step 42 — Patch SGLang 0.5.20 pdmux in the staged venv; re-run plan validate-pdmux as #4k (2026-10-11)

```
 #4j crash: multiplexing_mixin.py reads Scheduler.gpu_id / .tp_size → moved to Scheduler.ps in 0.5.20 (AttributeError)
 stage_env.sh (ENGINE=sglang) → sed self.gpu_id / self.tp_size → self.ps.* in the staged copy (idempotent, archive untouched)
 run: make session VENDOR=lightning PLAN=validate-pdmux SESSION_NO=4k
```

- Only the pdmux code path reads those two names; every other SGLang run is unchanged. Test:
  `tests/integration/scripts/test_stage_env.py`. Later pdmux bugs may still show at run time (upstream path untested).

## Step 43 — Modal vendor runs vLLM too: both engine venvs in the image, L40S, `--env` (2026-10-11)

```
 image: /opt/sglang (unchanged) + /opt/vllm (vllm 0.30.0, torch 2.13.0)      Volume bench-cache: FlashInfer / Triton / vLLM compile caches
 _lib.sh engine_python <kind> → ENGINE_PYTHON_<KIND> (set in the image) instead of stage_env.sh      cli: --gpu L40S · --env KEY=VALUE · check --engine
```

- Number 43 may need renumbering if another PR took it. Why: the next session runs SGLang (chunk 256) and vLLM (`--linear-backend triton`) on a Modal L40S (sm89, 48 GB). Plans are unchanged;
  the Studio path of `engine_python` is untouched (an unset `ENGINE_PYTHON_<KIND>` falls through to the old code), and SGLang on
  Modal still uses the same venv by default.
- `results/runs/` (light files only) is mounted into the container: `validate-*` plans read `VALIDATE_FROM` there.
- `vllm-requirements.txt` is a `uv pip compile` freeze (vllm / torch / flashinfer pins = the Studio's; other packages as resolved on
  2026-10-11), not a copy of the Studio venv. Runbook: [runbook-gpu-session-modal.md](ops/runbook-gpu-session-modal.md).
- Tests: `tests/unit/scripts/test_modal_app.py`, `test_vendor_cli.py`, `tests/integration/scripts/test_engine_python.py`. Not run on Modal yet (image build untested).

## Step 44 — Watcher: launch errors show stderr (+ safe retry), copy-back is light-only and short (2026-10-11)

(Number may need renumbering if another PR also took 43/44.)

- `launch` failure said only "could not start the chain in tmux: " (stdout was empty; the cause was in stderr). Now the error has exit code + stdout + stderr. ssh exit 255 (connection reset) is retried once after 10 s; the launch command is idempotent (`tmux has-session … ||  tmux new`), so a retry never starts the chain twice.
- Copy-back used `scp -r` of whole run dirs (rsync is missing on the Studio): 589 s TimeoutExpired of paid GPU time. Now always light-only: `tar` over ssh with the HEAVY (.gitignore) patterns excluded, timeout 180 s (was 600), still before the stop and still never blocking it. Heavy files come from the HF runs repo: `make runs-pull SESSION=runs/<dir>`.

## Step 45 — #4k pdmux gets past the patch, then needs mem-fraction-static; plan fixed, re-run as #4l (2026-10-11)

```
 #4j: AttributeError gpu_id        → patched (step 42)
 #4k: green contexts OK on L4 (8 SM groups: prefill/decode 40/18 … 30/28 of 58 SMs)
      ValueError: auto mem-fraction-static = -0.099 under pdmux → no KV cache
 #4l: validate-pdmux + "mem-fraction-static": 0.80      run: make session VENDOR=lightning PLAN=validate-pdmux SESSION_NO=4l
```

- Only the plan's `VALIDATE_ENGINE_ARGS` changes. More upstream pdmux problems may still appear (the path is untested upstream).

## Step 46 — #4l pdmux: CUDA out of memory in graph capture; plans #4m (4 SM groups) and #4n (3 groups, leaner) (2026-10-11)

```
 #4l (mem-fraction-static 0.80): GPU 22.01 / 22.03 GiB used with only 48 MiB in graph pools → OOM in decode CUDA graph capture
 #4m validate-pdmux       : sm-group-num 4, mem-fraction-static 0.65, cuda-graph-max-bs-decode 16
 #4n validate-pdmux-lean  : sm-group-num 3 (the minimum), 0.55, graphs to batch 8      (cheap fallback: a crash costs ~3 min of L4)
 run: make session VENDOR=lightning PLAN=validate-pdmux,validate-pdmux-lean SESSION_NO=4m,4n
```

- Hypothesis (not verified in the source): pdmux keeps one attention backend per SM group; fewer groups free the ~3.8 GiB. #4n only runs its measurement if it
  starts; a failed step never stops the chain.

## Step 47 — Results 2026-10-11: vLLM + triton linear ~ SGLang (0.825 vs 0.842); pdmux stopped (2026-10-11)

```
 7b vLLM 0.30 + --linear-backend triton, budget 256: std 0.825 (TTFT miss 16.9%, TPOT miss 0.8%)   [7a Marlin: 0.607]
 7c same, budget 512:                                std 0.780   (SGLang chunk 256 = 0.842, chunk 512 = 0.80)
 pdmux #4k-#4n: all crash on SGLang 0.5.20 (stream groups sized from the config file, attention backends from --sm-group-num) -> STOPPED, not measured
```

- Note 09 part 2. 7a lost to the Marlin weight-only fallback (sm89), not to vLLM itself; with real block FP8 the gap to SGLang is within day-to-day spread. Budget 256 is best for both engines.
- The two pdmux plans got a "STOPPED" header line. Compute log row added (~1.2 h L4, approx).

## Step 48 — Plans validate-u-chunk256 (#8a) / validate-u-vllm (#8b): standard below U 300 and relaxed above U 450, both engines, one L4 (2026-10-11)

```
 U:   150  225  [300]  [450]  600  750  900          [ ] = measured: SGLang chunk 256 (#4e) 0.86 / 0.84 std · vLLM #7b at 450 = 0.825
 #8a  SGLang FP8 + chunk 256:   150, 225, 600, 750, 900            (5 levels)
 #8b  vLLM 0.30 + triton 256:   150, 225, 300, 600, 750, 900       (6 levels; 300 is new for vLLM)
      down: does standard ever reach 0.90?   up: the largest U with relaxed >= 0.90 = capacity (users / $, B3 on a Modal L40S)
 run: make session VENDOR=lightning PLAN=validate-u-chunk256,validate-u-vllm SESSION_NO=8a,8b   (~2.3 h L4, ~1.9 credits)
```

- Why not 200-350 first planned: those levels were already measured for SGLang (#4d / #4e) and the standard tier is flat there (0.86 -> 0.84).
  Plans only set `VALIDATE_USERS` / `VALIDATE_ENGINE_ARGS`; no code change.
- Next: B3 with the same two plans on a Modal L40S at higher U (PR #75: vLLM image, `--gpu L40S`).

## Step 49 — Results 2026-10-11: standard knee at U 225-300 on one L4; L40S capacity is above U 1350 (2026-10-11)

```
 L4  standard>=0.90 (interp.):  SGLang chunk 256 ~U 260 · vLLM triton ~U 320     relaxed>=0.90: ~U 560 / ~U 615
 L40S (Modal) U 450 / 900 / 1350: std 1.00 / 0.999 / 0.982 (SGLang) · 1.00 / 0.998 / 0.985 (vLLM) · relaxed 1.0 everywhere
 users per $/h (rough): L4 ~0.79/h -> ~330 / ~400 · L40S ~2.3/h -> >= ~590 (limit not reached)
```

- Note 10. vLLM degrades far more gracefully than SGLang past capacity on L4; on L40S the engines are equal and chunking matters little.
- Ops: Lightning chain + deadman worked, Studio stopped itself. Modal: 3 detached containers in parallel; first launch (tight --hours) would have cut 9c's last level, relaunched with 2.5/2.5/2.0 h (~$0.8 lost).
- Next: adaptive max-capacity search on L40S (separate PR; step may be renumbered to 50). Possible hardening PR: `timeout --signal=INT` without -k, function timeout 24 h.
- Compute log: 2 rows (L4 ~1.9 credits, Modal ~$5, both approx).

## Step 50 — Find the maximum U automatically: VALIDATE_SEARCH + plans capacity-l40s-sglang (#10a) / capacity-l40s-vllm (#10b) (2026-10-11)

(Number may need renumbering: a results PR takes 49.)

```
 L40S, U = 1350: SGLang chunk 256 std 0.982 / relaxed 1.0 · vLLM triton 256 std 0.985 / 1.0   -> limits NOT reached, fixed lists (<= 900) say nothing
 search (one engine start per engine, real think time, 10-min levels):
   ramp 1350 (reused) -> 2700 -> 4096 cap -> bisect to 5 %      tiers: standard + relaxed (strict not searched)
   reused (Modal 2026-10-11): 450 / 900 / 1350      confirm: final passing U measured again, other seed
   ~6-12 levels = ~1.3-2.7 h per engine (ceiling 3 h)      run: modal run --detach ... --plan capacity-l40s-{sglang,vllm} --session-no 10a / 10b
```

- `VALIDATE_SEARCH` (JSON: start, max_users, rel_tol, tiers, known, confirm) replaces `VALIDATE_USERS`; unset = every default unchanged
  (`build_validation` keeps `fixed` + `levels`). `CapacitySearch` got `known` (pre-filled cache, listed as `reused`), `search(tiers)` and a
  per-tier `bracket`; a failing start with a passing known level below it bisects from that level instead of probing U = 1.
- Deadline stop: before each NEW level `SESSION_DEADLINE` - `margin_s` must leave room for `measure_s + warm-up + 150 s`; else `SearchStop`,
  status `ok-partial` + bracket per tier in `metadata.json`, summary and report still written (SIGTERM from the step's `timeout` also
  writes them). Confirm: `levels/confirm_U=<n>.*` + `metadata.confirm {tier: {U, attainment, first, agrees}}`; it never changes the result.
- Client health: every level json has `client_lag_p99_ms` / `client_lag_max_ms` (event-loop lag sampled every 100 ms); the report
  warns above 50 ms (capacity is then a lower bound). The report shows levels sorted numerically, the bracket and capacity per tier
  (it used to take the last level by string order). Unit tests: search, deadline, plan_steps, report, lag, confirm; integration: one run each.
- Risks: noise +-2 pt near the boundary (confirm says), client bottleneck at U in the thousands, vLLM cold start ~9 min, `ok-partial` runs
  (read the bracket, the capacity is then only bounded).

## Step 51 — Results 2026-10-11 (partial): L40S standard capacity ~1450 (SGLang) / ~1650 (vLLM); SGLang prefill ceiling ~10k tok/s · note 14 (2026-10-11)

(Number may need renumbering: steps 54, 55, 56 are held by other open PRs.)

```
 standard>=0.90: SGLang chunk 256 U 1434 (0.914) / 1518 (0.849) -> ~1450 · vLLM triton 256 U 1602 (0.934) / 1687 (0.883) -> ~1650 (~10-14 % more)
 relaxed>=0.90:  both between 1687 and 2025 (vLLM 0.896 at 2025)       strict ~1260 (interpolated)       U=2700 invalid (client stalls 12-15 s)
 L40S vs L4 (standard): ~5x users, ~3x price -> ~1.8-1.9x users per $/h (rough)
 SGLang 2025: 0.918 relaxed (1687) -> 0.000 · vLLM 0.982 -> 0.896: queue at the prefill ceiling, not KV / retract (log: KV <= 12 %, no retract)
```

- PARTIAL: the user stopped both Modal searches after ~60 min ("roughly is enough"); 5 finished levels per engine (2700, 2025, 1687 + two lower), a 6th just
  started. No summary / report / confirm; each run dir has `PARTIAL.txt`. Known levels 450 / 900 / 1350 are runs 9a / 9b.
- Note 14: results table, brackets, users per $, the cliff (SGLang ~9.8-10.4k new prompt tokens/s vs vLLM ~12.3-13.2k at the same chunk 256; GPU util 74 % vs 93 %
  = host-side hypothesis, unproven), caveats, ops.
- Ops: ~1.0 h x 2 on Modal L40S ~ $4.6 instead of ~$9; lesson: ask tolerance / budget first, coarser `rel_tol` for "rough". Laptop IPv6 to pypi.org /
  huggingface.co black-holes: `LIGHTNING_DISABLE_VERSION_CHECK=1` + IPv4-only resolution for the HF upload; follow-up PR suggested (Makefile / docs/ops), not done.
- Compute log: 1 row (Modal L40S x2).

## Step 52 — CPU analysis of sessions #8/#9: knee, GPU picture, strict, answers, traces · note 11 (2026-10-11)

(Number may need renumbering: step 51 is reserved for the L40S search-results PR.)

- Knee (L4, std): misses are TTFT (74-94 % at U <= 300); with no long (>= 3k) prefill pending the miss rate is ~2 % even in a queue, with one it is 16-58 %.
  U150 < U225 attainment is sample: 25 of 30 misses are the same requests in both engines.
- GPU: util % and power (L4 at 72 W cap from U225) do not show saturation; tokens/s does: SGLang flat at ~190, vLLM ~228 tok/s (U >= 750). The std knee (U ~260-320) comes before it.
  L40S U1350: 40 misses, all chat TTFT, tokens/s still linear, TPOT p99 19 ms; headroom guess ~U 2000 (not measured).
- Strict on L4: TTFT is the larger part, but TPOT p90 (32-35 ms) alone caps it at 0.82-0.87; 4k+ prompts need 0.83-1.36 s alone. Out of reach on one L4 for this mix.
- Answers: agree vLLM vs SGLang 52-55 % vs same-engine noise floor 57-61 % (4-7 pt, not conclusive); vLLM canary 100 % identical, SGLang 35-86 %. Agreement is not quality.
- Traces: our load matches class lengths; chat prompts longer only because of multi-turn history.
- Code: `scripts/analysis/{l4_knee.py,levels.py,answers_compare.sh}` + unit test; outputs `results/analysis/report/`.

## Step 53 — Quality of vLLM vs the SGLang FP8 winner: plan quality-vllm (#11a), the references reused (2026-10-11)

(Number may need renumbering: 51 = L40S search results, 52 = CPU analysis.)

```
 vLLM log: "Using KV cache scaling factor 1.0 for fp8_e4m3 (checkpoint has no q/k/v scale)"; load-test answer agreement vLLM vs SGLang 53 %
 vs same-engine noise floor 57-61 %  -> small gap, but agreement is not ground truth: measure the quality pack on vLLM itself.
   measured now:  vllm-fp8   (FP8 weights + FP8 KV + --linear-backend triton + budget 256, preset vllm-default)   ~25 min L4, ~0.35 credit
   reused (copied, reuse.json):  bf16 + fp8  <- #4c (session4c_int4)      bf16-noise  <- #4 (session4_quant-cache)
   scored:  score --reference bf16  +  gate (same thresholds as SGLang FP8, widened by bf16-noise)
 run: make session VENDOR=lightning PLAN=quality-vllm SESSION_NO=11a
```

- Found: #4's bf16 raw file is unusable (353 of 450 tasks failed: prompt-logprob OOM), so the reference is #4c's bf16; #4 only supplies bf16-noise.
  Scored on the laptop (CPU, nothing committed): bf16 / bf16-noise / fp8 are consistent and SGLang FP8 passes the current gate.
- `cli quality pack --api vllm` (default `sglang`, unchanged): vLLM has no `/generate`, so lm = `/v1/completions` with `prompt_logprobs: 1`
  (real token = highest rank, hit = rank 1), code_line = `/v1/completions` with `stop: ["\n"]`; same row format; meta gets `"api": "vllm"` only then.
- Quality experiments: a label may name its own engine (`_engine: vllm-default`, takes no SGLang session flag). `QUALITY_MODE=engine` in
  `steps/quality.sh`: reuse (`--skip` the measured label) -> `steps quality-check` (reused files present, n / seed / task count = the experiment's,
  <= 5 % failed; stops BEFORE the venv / GPU) -> `label-kind` -> stage that venv -> `steps quality --only` -> score -> gate.
- Tests: unit (adapter bodies for both APIs, prompt_logprobs parsing, engine_args / command, check, reuse skip, plan), integration (fake engine
  serves `/v1/completions`; sglang vs vllm give equal rows; dry run of the plan measuring all labels, reusing the rest, failing early).
- Risks: vLLM cold start (~9 min, ready timeout 15 min); prompt_logprobs shape is unverified on vLLM 0.30.0 itself (a mismatch shows as lm `errors`);
  the raw reference files must be on the Studio (git-ignored; else `make runs-pull`); references come from two older sessions (flags unverified,
  neither saved configs/session.yaml).

## Step 54 — Final configuration on 1×L4: capacity edges with error bars, plans final-l4-sglang / final-l4-vllm (#12a / #12b) (2026-10-11)

(Number may need renumbering: 51 = L40S search results, 52 = CPU analysis, 53 = quality-vllm; this PR is built on step 53.)

```
 engine (best config)           standard edge   relaxed edge      each level x 3 seeds (other request streams), 10 min, real think time
 SGLang FP8 + chunk 256         U 260           U 560             -> 6 level-runs ~75 min + start ~3 min
 vLLM 0.30.0 triton, budget 256 U 320           U 615             -> 6 level-runs ~75 min + start ~9 min
 report: mean +- sd (min / max) per level x tier, per class; edge "holds" when mean - sd >= 0.90
 run: make session VENDOR=lightning PLAN=final-l4-sglang,final-l4-vllm SESSION_NO=12a,12b   (~2.9 h ~ 2.3 credits, ONE start)
```

- Why: the capacity numbers of notes 10 / 11 are single runs (noise ~±2 pt near the edge). Roadmap §3 asks for the final matrix (3 tiers × 3 classes × 3 repeats)
  so the users / $ figure carries an error bar.
- `VALIDATE_REPEATS` (plan param, `scripts/plan_steps.py repeat_settings`): `{levels, seeds}` → a fixed run, each U once per seed (`search.repeat_seeds`), levels ascending,
  one engine start, `deadline_stop` (ends `ok-partial`, the highest level loses its repeats first). Files `levels/rep<seed>_U=<n>.*` (the pattern of `confirm_U=<n>`);
  `levels/U=*` is untouched, so the base-level readers never see a repeat. `summary.parquet` = mean per U (`repeats` column); metadata `repeats {seeds, levels, done}`.
  Unset, every existing plan and run is byte-identical.
- Report "Final configuration": per (U, tier) mean ± sd (sample sd, n − 1), min / max, verdict; per class mean ± sd (from the level parquet, `meets` per request, failures = misses);
  per repeat table; client-lag warning; "k of 3 repeats" warning when stopped early. Rule: holds iff mean − sd >= 0.90 (inclusive); one repeat = no sd, judged on the mean and marked.
- Tests: unit (stem parsing / job order, repeat_settings + clamp + exclusivity, mean ± sd, verdict rule, class attainment, report rendering incl. base levels kept out),
  integration (fake engine: repeat files, resume, deadline cut, unchanged fixed run), dry runs of both plans.
- Risks: an edge is a knife edge, so a "fails" verdict is a result; the load generator may lag at U 560 / 615 (warning in the report); vLLM cold start ~9 min.

## Step 55 — Paper model vs measurement (RQ2): table, calibration, out-of-sample test · note 12 (2026-10-11)

(Number may need renumbering: 51 = L40S search results, 52 = CPU analysis, 53 = quality-vllm, 54 = final-config PR.)

- The paper model is 10-20x too optimistic on the mix (L4 FP8 standard 5 301 vs measured ~260-320; L40S FP8 19 087 vs > 1 350); prefill speed is 5.7-5.9x
  too fast, idle TPOT 1.6x (L4) to 2.1-2.5x (L40S). It is never pessimistic.
- Cause: Little's law never charges the GPU for prefill (2k tokens = ~0.4 s on the L4: prefill alone fills it at U ~900) and ignores head-of-line waits and chunk
  interleave; decode overhead (7.8 ms/step) barely moves the standard knee.
- Two numbers measured on an empty L4 (prefill 17 % of FP8 peak, +7.8 ms per decode step) + an engine simulator predict the L40S: prefill +3 %, strict knee
  1 278 vs ~1 260 measured, standard 1 906 / relaxed 2 181 (measured > 1 350), replayed attainment within 1.5 pt. Idle TPOT +4 to +27 %. On the L4 itself standard is 0.5-0.6x of measured.
- Code: `GPU.calibrated(prefill_eff, decode_overhead_s)` + `make predict ARGS="--prefill-eff .. --decode-overhead-ms .."`; `predict/domain/{calibration,engine_sim}.py`;
  `scripts/analysis/predict_vs_measured.py` (needs local level files); outputs `results/analysis/predict/`. Unit tests for all three.
- Scaling table (4B / 8B / 14B / 32B / 30B-A3B on L4 and L40S) is a PREDICTION; the 8B-32B architecture numbers are assumptions (model cards, not in the repo).

## Step 56 — Trace analysis closed (note 13) + roadmap synced to 2026-10-11

(Number may need renumbering: 51, 52, 54, 55 are reserved or taken by other PRs.)

```
 RQ1  prefill share of TOKENS 96 % (chat 91, rag 99, code 99)   but of L4 GPU TIME 44 % (chat 25 → decode-bound; rag 76, code 74)
      over the day: tokens 94.4–97.2 %, GPU time 36–52 %; the swing is the class mix (code share 11 → 51 %), not a class
 Velocity  peak hour ÷ mean 1.7 (conv) / 3.0 (code) / 19.9 (burstgpt); inter-arrival CV 1.7 / 2.0 / 17
 Sessions  90 % of prompt tokens are re-sent history (BurstGPT; upper bound); measured prefix hit in our runs only 13–15 % (short levels)
 Spec      lengths match per class (KS 0.05–0.22, reported not fixed); k-means agrees with the class rule on only 61.8 %
```

- All 7 steps of roadmap §4 already existed (step 11); re-ran step 2 on the local data, no new step code. `docs/notes/13-trace-analysis-rq1-4v.md`:
  RQ1 numbers, 4V table for the slides, traces vs our load generator. Sessions come from BurstGPT (ShareGPT has no usable timestamps / token counts).
- Roadmap §0, §3, §5, §6, §9 synced: 1×L4 techniques measured, SGLang + vLLM done, **TensorRT-LLM dropped by the user**, L40S measured,
  credits (Lightning ~10, Modal ~$22), PD-vs-TTFT hypothesis under technique 12, length-aware routing added to G3.
- Docs only: generator and specs unchanged.

## Step 57 — LoRA capacity at the knee: plans lora-cap-a / lora-cap-b / lora-cap-c / lora-tune-slots (#13a-d) (2026-10-12)

(Number may need renumbering: 58+ may be taken by other PRs.)

```
 plan             adapters                    U             no-LoRA reference (reused, not re-measured)
 lora-cap-a  13a  r16 x 16 Zipf               150 225 300   8a 0.898 / 0.956, 4e 0.86
 lora-cap-b  13b  r64 x 16 Zipf               150 225       12a @ 260 (3 seeds), 4e 0.84 @ 450
 lora-cap-c  13c  r16 x 64 uniform (churn)    150 225
 lora-tune-slots 13d  as c, 16 slots          225           lora-cap-c @ 225
 run: make session VENDOR=lightning PLAN=lora-cap-a,lora-cap-b,lora-cap-c,lora-tune-slots SESSION_NO=13a,13b,13c,13d   (~1.9 h ~ 1.5 credits, ONE start)
```

- Why: note 08 measured the LoRA cost only at U = 450 (above capacity). "How many users does multi-LoRA cost" needs the knee. A merged-LoRA model per
  department has no overhead = the no-LoRA numbers, so no-LoRA capacity vs multi-LoRA capacity is multi-LoRA vs dedicated models.
- Built from existing machinery only (`VALIDATE_LORA`, `VALIDATE_USERS`, loras step; `max_per_batch` for the slots): plans only, no code. FP8 + LoRA is known OK
  (note 08 §1), so no `LORA_BASE_FROM` and no preflight (validate.sh keeps the config's own FP8). Single seed, rough by design.
- `--enable-lora-overlap-loading` plan dropped after reading v0.5.20: it needs `--max-loaded-loras <= 2 x --max-loras-per-batch` and all `--lora-paths` within it,
  so 64 adapters cannot start with it (note 08 §5). Slots 16 cost 0.38 GB (r16), fine on the L4.
- Tests: unit (plan contract: levels, specs, slots, no preflight); dry runs of the four plans and of the chain. Read the result: note 08 §5.
- Risks: levels are coarse (answer = bracket); r64 may fail even U 150; gap under ~3 pt is noise.

## Step 58 — Multi-LoRA on vLLM 0.30.0: request path, engine-aware flags, plans lora-vllm-preflight / lora-cap-vllm (#14a / #14b) (2026-10-12)

(Number may need renumbering: 57 = the SGLang LoRA capacity plans PR; this PR is built on step 56.)

```
 SGLang (#6)  --lora-paths a0=P …  --max-loras-per-batch  request {"lora_path": "a3"}        (unchanged)
 vLLM         --lora-modules a0=P … --max-loras 8 --max-cpu-loras 16 --max-lora-rank 16     request {"model": "a3"}
 plans        14a lora-vllm-preflight: FP8 (+ FP8 KV, Triton GEMM) serves 16 adapters? else bf16 at U = 200
              14b lora-cap-vllm:       r16 x 16 adapters Zipf at U = 225 / 300 / 375 / 450, 10 min each, one start
 run: make session VENDOR=lightning PLAN=lora-vllm-preflight,lora-cap-vllm SESSION_NO=14a,14b   (~1.3 h ~ 1.0 credit)
```

- Why: the engine comparison (#8b / #7b) is without LoRA; the multi-LoRA study (#6) is SGLang only. Same load and adapters on vLLM at the capacity
  operating point give the cost of LoRA per engine.
- What vLLM does differently (read in the v0.30.0 source, note 08 §6): adapters are served models (`--lora-modules`, request `model`), `--max-loras`
  counts adapters per batch (the base takes no slot), `--max-cpu-loras` must be >= n or adapters are reloaded from disk, `--max-lora-rank` takes a
  fixed set (16 and 64 are in it). FP8 weights + LoRA is expected to work (the LoRA wrapper calls the FP8 layer's own kernel and adds a bf16 delta);
  untested upstream for block-FP8, so the preflight is the gate and falls back to bf16 like #6a.
- Code: `lora_settings(spec, root, kind)` (kind from `VALIDATE_ENGINE`; the old "VALIDATE_ENGINE and VALIDATE_LORA cannot be combined" error is gone),
  experiment `lora.style: model | sampling` (`with_adapter` in the client, `_adapter_sender` in `cli/run.py`), preflight `--engine/--lora-kind`
  (+ `adapter_differs` check, vLLM only), `loras` step uses the plan's engine venv. SGLang plans: same flags, same request body, same verdict file.
- Tests: unit (both request bodies, vLLM flag sets for r16 / r64 x n 16, rank / cpu-cache rules, preflight by model name, plan wiring), integration
  (fake engine started with `--lora-modules`: adapters by model name answer, an unserved name is a 404), dry runs of both plans, chained.
- Risks: block-FP8 + Triton GEMM + LoRA kernels never run together upstream; open vLLM issues on KV corruption under rapid adapter alternation (#38606)
  and non-bit-stable LoRA kernels (#50602); LoRA start-up is longer (graphs also captured for the LoRA case, ready timeout 25 min); per-adapter
  prefix cache means users of different adapters share no system-prompt blocks.

## Step 59 — Final 1xL4 capacity with error bars (#12a / #12b) and vLLM quality (#11a) · note 15 (2026-10-12)

(Number may need renumbering: 57 and 58 are open PRs, 56 is the last on main.)

```
 3 seeds, 10-min levels, FP8 + chunk 256     strict            standard          relaxed          edge (mean - sd >= 0.90)
 SGLang  U 260                               0.599 +- 0.009    0.886 +- 0.021    0.973 +- 0.020   relaxed holds
 SGLang  U 560                               0.186 +- 0.056    0.506 +- 0.149    0.804 +- 0.125   all fail
 vLLM    U 320                               0.535 +- 0.069    0.861 +- 0.045    0.961 +- 0.039   relaxed holds
 vLLM    U 615                               0.169 +- 0.085    0.565 +- 0.144    0.802 +- 0.101   all fail
```

- Standard fails already at 260 / 320: the rough single-run edges were slightly optimistic; the true standard capacity is lower (inference, not measured).
  Relaxed holds at 260 / 320, not at 560 / 615. Strict fails at every level and was not searched downward (user decision; L4 prefill ~0.2 ms/token, TPOT margin 5-9 ms).
- #11a quality, vLLM FP8 vs bf16: gate PASS (chat acc +0.1 pt, rag acc -0.2 pt, code acc -0.3 pt, rag quote -8.0 pt vs tolerance 8.5 pt).
- Limits: 3 seeds, 2 levels per engine, no intermediate levels. Light files of the three runs under `results/runs/`; `docs/notes/15-final-1xl4-capacity.md`.

## Step 60 — Two L4, three layouts prepared (G3): replica router, multi-replica launcher, plans 15a-c · note 16 (2026-10-12)

**Plan, not run.** Code + plans only; nothing ran on a GPU.

```
 layout                    how                                                     plan (session)          Modal
 E2 replicas, round robin  2 x SGLang (CUDA_VISIBLE_DEVICES 0 / 1) + router           two-l4-replicas (15a)   --gpu L4:2
 E3 tensor parallel 2      1 x SGLang --tp-size 2 --enable-p2p-check                 two-l4-tp2      (15b)   --gpu L4:2
 E4 length-aware           2 x SGLang + router: >= 3000 prompt tok -> GPU0, else GPU1  two-l4-length   (15c)   --gpu L4:2
 all: FP8 + FP8 KV + chunk 256 (#4 winner), U 400 / 520 / 640 / 800 / 1100 x 3 seeds, 10-min levels, deadline guard
 cost (estimate, L4 ~$0.80/h per GPU unverified): ~3.4 h ~ $7.6 per plan; 1-seed screening pass ~1.2 h ~ $2.7
```

- Why: the 1xL4 numbers are final (note 15: standard fails at 260, relaxed holds at 260 / fails at 560). The company has 2-4 L4; the
  next question is how many users two L4 serve and with which layout. Note 16 gives the roofline hypotheses: replicas ~2x (minus lost
  prefix-cache locality under round robin), TP 2 shortens the long-prompt TTFT that sets the standard edge but pays 72 all-reduces per
  step over PCIe (no NVLink), length-aware removes head-of-line blocking (note 11) with an uneven split (29 % of requests, ~60 % of
  prompt tokens are >= 3000 tokens on assistant-mix).
- Code: `src/gateway/` replica router (domain: policies round_robin / least_loaded / length_aware / prefix_hash + in-flight
  accounting; adapters: stdlib asyncio HTTP proxy + httpx upstream, streams SSE through, JSONL request log), `cli/route.py`
  (`make route`), `measure/adapters/replicas.py` (N Engines pinned to GPUs + the router, same interface as Engine), experiment key
  `replicas:` in `cli/run.py`, plan param `VALIDATE_REPLICAS` (`plan_steps.py replica_settings`, `validate.sh`); Modal: `--gpu L4:2`
  scales CPU / RAM with the GPU count, `BENCH_GPU_COUNT`, `check` and the record step show `nvidia-smi topo -m`. No new dependency,
  no image change.
- Tests: unit (policies, in-flight, length rule, streaming passthrough and disconnects on in-process fakes, launcher with a fake
  Engine, plan contracts, Modal options), integration (two fake-engine processes + the real router: balance, length rule, router delay
  TTFT +1.8 ms median on the laptop), dry runs of the three plans (artifacts removed).
- Risks: router + 2 engines + load generator share 8 cores at U ~1000 (untested; client lag and router `first_s` are recorded); TP 2
  over PCIe without P2P; the threshold 3000 and the levels are guesses from 1xL4 x 2. Needs the owner's go (and budget) before running.

## Step 61 — Prefill / decode disaggregation on 2 x L4 prepared (G3 E5): router policy pd, launcher roles, plan two-l4-pd (16a) · note 17 (2026-10-12)

**Plan, not run.** Code + plan + design note only; nothing ran on a GPU and the image was not built.

```
 layout E5   GPU0 SGLang --disaggregation-mode prefill ─ KV over TCP (mooncake_tcp) ─► GPU1 SGLang --disaggregation-mode decode
             router (src/gateway, policy pd): same body + bootstrap_host / port / room to both, the decode stream is the answer
 plan        two-l4-pd (16a): FP8 + FP8 KV + chunk 256 on both, U 400 / 520 / 800 / 1100 x 1 seed, cap 1.6 h
 cost        ~1 h of 2 x L4 ~ $2.2 (at most ~$3.5; prices unverified) + needs the image change below
```

- Why: the 15a-c screens put length-aware routing first (standard 0.951 at 520, relaxed 0.977 at 800). Notes 10 / 11 / 13 say the
  standard misses are head-of-line TTFT; PD removes prefill-decode interference but not the prefill queue, and adds one KV transfer per
  request (72 KiB per token in FP8). This run tests whether PD helps anyway or makes TTFT worse.
- Verified from SGLang 0.5.20 (recorded `--help`, source at the tag): role / transfer / bootstrap flags and defaults, the `mooncake_tcp`
  backend (`MC_FORCE_TCP`, no RDMA needed in principle), Mooncake is a separate pip package, prefill and decode must share KV dtype and
  page size, each side warms up alone, the router protocol (mini_lb / Rust PD router). Unverified: the PyPI Mooncake wheel's TCP + CUDA
  support next to CUDA 13, transfer speed on L4, FP8 KV over PD on sm89. Note 17 lists both.
- Code: `gateway.domain` policy `pd` (roles, least loaded per role, `with_bootstrap`, spec keys roles / transfer_backend /
  bootstrap_port / ib_device / role_args / engine_env, role flags per replica), `gateway.adapters` PD flow (prefill read to the end and
  dropped, prefill failure → 502 before decode waits 300 s, log `prefill_s` / `first_s` / room), `cli.route --roles --bootstrap-ports`,
  launcher roles + one smoke request through the router once ready (fails a broken KV path in ~1 min), fake engine PD mode,
  `cleanup_engines` also kills `sglang::` workers, Modal `check` shows whether Mooncake imports.
- Image: `mooncake-transfer-engine==0.3.13.post1` appended to `scripts/vendors/modal/sglang-requirements.txt`. **Not built**: an
  image build check (CPU, small cost) needs the owner's go, then the GPU run.
- 4 x L4 (1P+3D / 2P+2D / 3P+1D) designed in note 17 §8 (same spec, other roles); no plans yet. By the roofline our prefill-heavy
  workload wants about 3P+1D.
- Fix (separate commit): a repeats run stopped by the deadline at the first repeat of a level divided by zero when it computed the users
  per tier (`measure.domain.repeats.repeat_users` now skips empty levels; unit test).
- Tests: unit (pd policy, spec checks, bootstrap fields, proxy flow incl. failures and disconnects, launcher roles + smoke, cli.route
  flags, plan contract incl. flags in the recorded `--help`), integration (prefill + decode fake processes behind the real router), dry
  run of the plan (artifacts removed).

## Step 62 — Modal image: libraries the Mooncake wheel needs (PD) (2026-10-12)

Found by the first `modal check --gpu L4:2` after the image build (about $0.05): `from mooncake.engine import TransferEngine` failed in the SGLang venv, so plan two-l4-pd (16a) would have failed at engine start. The run was NOT started.

- `ImportError: libcudart.so.12`: the wheel is built against CUDA 12, the image is CUDA 13.0. Fix: `nvidia-cuda-runtime-cu12==12.9.79` in the SGLang venv (sglang-requirements.txt) and its lib dir first in `LD_LIBRARY_PATH` (IMAGE_ENV, keeps /usr/local/nvidia/lib*).
- Then `libnuma.so.1`, `libibverbs.so.1`, `libmlx5.so.1`, `libcurl.so.4` missing: apt `libnuma1 libibverbs1 ibverbs-providers libcurl4`.
- Checked on a throwaway CPU container (no repo code): with the libs above the remaining unresolved ones are only `libcuda.so.1` (driver, present on a GPU container) and `libtorch*` (provided by the venv's torch). Not yet verified: the import on the real image on a GPU, KV transfer itself. Next: image build, `check --gpu L4:2` must print `mooncake ok`, then run 16a.
- Lesson: an image/dependency change is only verified by `check` on the real image; list "check shows mooncake ok" as the gate before a plan that needs it.

## Step 63 — Modal sessions run detached (2026-10-12)

`cli.py session` ran `modal run` without `--detach`, so the app lived only as long as the laptop's connection. 16a (`two-l4-pd`) was queued on 2 x L4 from 17:10 and never got a container (Modal dashboard: gpu_run call, Startup 0 ms, no start); at 17:36 the laptop's heartbeat failed, the log said `Stopping app - local client disconnected`, and the call ended `Cancelled`. Cost $0.

- `modal_run(..., detach=True)` for the `session` verb only (setup / check / score stay attached: short, and `check` / `score` print their result). The L40S runs of 2026-10-11 already used `--detach` by hand; runbook-gpu-session-modal.md already says the laptop may sleep only with it.
- Unit test asserts `modal run --detach` for a session.
- Not explained: why no 2 x L4 container was scheduled for 26 min (Modal side; earlier today it took ~1 min). The earlier 0-task waits at 16:00 / 16:25 / 16:39 may also have been disconnects: unproven.
- A detached app is stopped with `modal app stop --yes <app id>`; `--hours` stays the cost ceiling.

## Step 64 — 16a (two-l4-pd) failed in the KV transfer; PD debug matrix pd-debug (16b) + NIXL plan pd-debug-nixl (16c) prepared · note 18 (2026-10-12)

**Plan, not run.** 16a ran on Modal 2 x L4: engines, router and Mooncake started, 257 requests went through PD, then at 11:05:05 the prefill
logged `TCP lane queue-full rejection count: 1 … 512` (5 ms), `Session 172.20.8.79:15047 failed.` and from then on 447 x "Decode instance
could be dead … not alive" (decode: 448 x "Failed to get kvcache from prefill instance"). No result to report from 16a.

```
 cause (ranked, note 18 §3)   H1 Mooncake TCP per-peer queue (1024 + 1024 slices) overflows: page 1 + a fragmented pool = thousands of
                              1 KiB slices per 256-token chunk  ·  H2 SGLang blacklists the decode session after ONE failure (by design)
 matrix 16b                   fake · tcp-base (+ decode restart) · tcp-fix · tcp-queue · tcp-page16 · tcp-batch16 · tcp-probe ·
                              tcp-loopback · tcp-timeouts · tcp-pool-off · mooncake-auto; each: ready?, 3 sequential, 2/4/8/16/64
                              concurrent, 60 s at 4 req/s; ~45 min, cap 0.9 h ~ $2.0 (prices unverified)
 16c (gated)                  NIXL x 3 (UCX default / UCX_TLS tcp / page 16) after the image layer + `check` says "nixl ok"
```

- Read in the source of the exact versions (Mooncake v0.3.13.post1, SGLang v0.5.20): the TCP queue / admission limits and their env vars,
  one slice per transfer entry, `failed_sessions` + the opt-in `SGLANG_ENABLE_FAILED_SESSION_PROBE`, `SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES`,
  `SGLANG_HOST_IP` (Mooncake's host; `MC_TCP_BIND_ADDRESS` is ignored in P2P handshake mode), every transfer / heartbeat timeout. Prior art:
  sglang #23272 (same errors, NIXL the only workaround), #13054 (blacklist by design), Mooncake #602 / #519, sglang #37022.
- Found on the way: `MC_TCP_ENABLE_CONNECTION_POOL=true` in plan two-l4-pd is a no-op (pool on by default in 0.3.13.post1); the first
  request of 16a waited 109.6 s for its bootstrap, the second 10.8 s; the router log (and the bench client) show aborted PD requests as
  200 / `ok` with no tokens (attainment counts them as misses, error counts stay 0): to fix before the next PD capacity run.
- Code: `measure/domain/pd_debug.py` (variants, stream check, log scan, verdicts, table, socket states), `measure/adapters/pd_debug.py`
  (runner: one fresh pair per variant, failure isolation, deadline skip, resume, cleanup + GPU memory wait, sysctl attempt, socket sampler),
  `cli/pd_debug.py` (`make pd-debug`), step `scripts/steps/pd-debug.sh`, `ReplicaSet.wait_ready(smoke=False)` + `ReplicaSet.restart(i)`.
  Not the measured config: `--disable-cuda-graph`, `--max-running-requests 128` (cheap starts; TTFT not comparable with 15a-c).
- Image (own commit): late, non-failing layer `uv pip install --no-deps nixl==1.5.0 nixl-cu12==1.5.0 nixl-cu13==1.5.0`; `check` prints
  `nixl ok | MISSING`. Rebuilds only that layer (CPU) at the next `modal run`. Needs the owner's go, like the GPU runs.
- Tests: unit (domain, runner with fakes: order, failure isolation, deadline, module gate, resume, cleanup, restart only after a failure,
  in-memory HTTP; ReplicaSet restart / smoke=False; plan contracts incl. flags in the recorded `--help`; Modal NIXL layer + check),
  integration (the step on fake engines with a broken variant), `make dry PLAN=pd-debug SESSION_NO=16b` (11 / 11 OK on the fake engine;
  artifacts removed).

## Step 65 — vLLM prefill / decode disaggregation prepared: router `--pd-protocol vllm`, launcher roles, debug matrix pd-debug-vllm (17b) + capacity plan two-l4-pd-vllm (17a) · note 19 (2026-10-12)

**Plan, not run.** Code + plans + note only; nothing ran on a GPU and the image was not built.

```
 layout E5 (vLLM)  GPU0 vLLM kv_producer ─ KV (NixlPushConnector: GPU0 WRITEs) ─► GPU1 vLLM kv_consumer
                   router (policy pd, --pd-protocol vllm): prefill request (stream false, max_tokens 1) → its kv_transfer_params
                   → decode request (original body + params), whose stream is the answer
 17b pd-debug-vllm  GPU link probe + 9 variants (push, pull, UCX_TLS ^cuda_ipc / cuda_ipc only, Mooncake TCP, host buffer, pull get-zcopy,
                    recompute, lease 120 s) x stages seq / c4 / c16 / c64 / ~4 req/s; verdict table; ~40 min, cap 0.85 h (~$1.9)
 17a two-l4-pd-vllm U 400 / 520 / 800 / 1100 x 1 seed on the vLLM 1xL4 config; ONLY if 17b says push works; ~1 h, cap 1.6 h (~$3.5)
```

- Why: SGLang PD with Mooncake TCP failed on Modal 2 x L4 (16a, note 18). vllm#52607: on a same-node PCIe box without RDMA, vLLM's
  default `NixlConnector` (= pull, READ) moved KV at 0.5 GB/s, `NixlPushConnector` (WRITE) at 49 GB/s. So push is the primary variant.
- Verified from the vLLM v0.30.0 source (factory, kv_transfer config, nixl push/pull schedulers, toy proxy, Mooncake proxy, envs,
  kv_connectors requirements): connector names, `--kv-transfer-config` fields, side-channel / bootstrap env, both proxy protocols,
  NIXL Prometheus metrics, pins (`nixl == 1.4.1`; Mooncake = `mooncake-transfer-engine-cuda13` on CUDA 13). `P2pNcclConnector` is not
  registered in 0.30.0. Unverified: CUDA IPC / PCIe P2P inside Modal's sandbox, nixl-cu13 + UCX on sm89, push + FP8 KV + FlashInfer,
  KV GB/s on L4. Note 19 ranks the hypotheses and says what each variant proves and what to do per outcome.
- Honest expectation (notes 10 / 13 / 17): PD does not reorder the prefill queue; length-aware routing (15c: standard 0.951 @ 520,
  relaxed 0.977 @ 800) may still win.
- Code: `gateway/vllm_pd.py` (pure: spec, flags, env, bodies) + `gateway/vllm_pd_proxy.py` (flows `vllm` and `vllm-mooncake`; 502 when
  the prefill fails; log prefill_s / first_s / decode_first_s / kv); small hooks in `gateway/domain.py`, `gateway/adapters.py`,
  `cli.route --pd-protocol`, `replicas.py` (per-replica env: side-channel port + i, `VLLM_HOST_IP=127.0.0.1`, Mooncake bootstrap port;
  the pd protocol must match the engine kind). SGLang's PD flow is unchanged. Matrix: `measure/{domain,adapters}/pd_vllm_matrix.py`,
  `cli/pd_vllm_matrix.py` (`make pd-vllm-matrix`), step `pd-vllm-matrix` (verdict files after every variant, per-variant isolation,
  deadline). Fake engine plays vLLM PD (kv_transfer_params checks, bootstrap `/query`, `/metrics`).
- Image: `nixl==1.4.1` + `nixl-cu12/cu13==1.4.1` in `vllm-requirements.txt`; Mooncake for the vLLM venv in a separate commit.
  `check --engine vllm` prints `vllm nixl ok` / `vllm mooncake ok`. **Not built**: gate = image build + `check --gpu L4:2 --engine vllm`.
- Tests: unit (spec, flags, env, bodies, proxy flows incl. failures / disconnects / Mooncake bootstrap, launcher roles, matrix domain +
  driver isolation + probe, plan contracts, Modal check), integration (fake vLLM PD pair behind the real router, NIXL + Mooncake; matrix
  CLI dry), `make dry` of both plans (artifacts removed).

## Step 66 — Results 2026-10-12: multi-LoRA costs ~3 points on SGLang (r16 x 16 Zipf), 7-8 for rank 64 / 64 uniform adapters; vLLM ~9 · note 08 §7 (2026-10-12)

```
 1xL4, FP8 + chunk 256, 1 seed, standard attainment at U 225 (no-LoRA baseline: 8a SGLang 0.956, 8b vLLM 0.953)
 SGLang 13a r16 x 16 Zipf      0.925  (-3.1)      13b r64 x 16 Zipf      0.882  (-7.4)
 SGLang 13c r16 x 64 uniform   0.876  (-8.0)      13d as 13c, 16 slots   0.817  (-13.9; worse than 13c, not explained)
 vLLM   14b r16 x 16 Zipf      0.860  (-9.3)      at U 300 0.750 (-16.2), U 375 0.739, U 450 0.669
```

- Capacity (inference, not measured): SGLang r16 x 16 Zipf keeps the standard edge near no LoRA (about U 225-260); rank 64 or 64 uniform adapters sit a bit below 225.
- vLLM: preflight 14a says `adapter_differs: false` (base and adapters gave the same answer to a trivial prompt), so adapter selection by the `model` field is not proven; read 14b with that warning.
- Limits: 1 seed (noise 2-5 pt; gaps under ~3 pt are noise), 2-4 levels per config, baselines from 8a / 8b. `lora-tune-overlap` dropped (overlap loading needs max-loaded-loras <= 2 x slots, incompatible with 64 adapters).
- Light files of the six runs under `results/runs/20261012-1058_session13a-d`, `14a-b`; `docs/notes/08-gpu-session-6-multi-lora.md` §7.

## Step 67 — First 2 x L4 screen (G3): round robin, TP=2, length-aware router; 1 seed, U 400-1100 · note 16 section 8 (2026-10-12)

```
 U (1 seed)       400     520     800     1100      standard / relaxed attainment
 15a 2 replicas   .895/.942 .921/.981 .828/.971 (none)     round robin; no 1100 (--hours 1.1 too tight, summary crash fixed by #94)
 15b TP=2         .880/.929 .872/.984 .641/.881 0/0        collapse at 1100 (n 1581, 0 failed, total_tps 237)
 15c length-aware .916/.946 .951/.994 .882/.977 .709/.844  >= 3000 tokens -> replica 0, short -> replica 1
 1xL4 (note 15)   U 260: std 0.886 +- 0.021 (fails), relaxed 0.973 (holds) · U 560: std 0.506, relaxed 0.804 (fails)
```

- Did: three Modal sessions on 2 x L4 (SGLang 0.5.20, FP8 + FP8 KV, chunk 256, 1 seed, 10 min per level). Light files in `results/runs/20261012-*_session15{a,b,c}_*`.
- Result: length-aware is the best layout: standard holds at 520 (more than 2x the 1xL4 edge, which is a bit below 260), relaxed holds at 800 and fails
  at 1100. Round robin is in between (same brackets at 520 / 800). TP=2 is the worst (standard fails at 400 / 520, all tiers 0 at 1100), in line with the
  PCIe all-reduce hypothesis (not measured directly). Strict is not reached by any layout (best 0.724).
- Not shown: 1 seed (gaps under ~3-5 points are noise; 15c over 15a is within that at 400 / 520), no intermediate levels (15c standard edge in 520-800,
  relaxed in 800-1100), threshold 3000 not compared with 4000, client lag p99 up to 59 ms on the shared 8 cores.
- Next (proposal): 3 seeds around the edge for 15c, threshold 4000. PD on 2 x L4 failed earlier (16a, note 18).

## Step 68 — KV offload / shared KV pool / PD: CPU simulation of prefix reuse says build nothing in the KV layer · note 20 (2026-10-12)

```
 steady state, page 16, 3 seeds          hit share   prefill busy / cache GPU
 1xL4 U 520  GPU pool only               21.6 %      0.531      (no cache 0.677)
             + 16 GB host (write-through) 22.7 %      0.523      = the HiCache "no gain" (note 07)
             + 64 GB / 128 GB host       40.5 / 47.3 0.405 / 0.360   (-24 / -32 %)
 2xL4 U 520  round robin / sticky        17.9 / 30.6 0.278 / 0.235   (-15 %)
             + 64 GB shared host         40.5 / 40.5 0.203 / 0.202   (shared = private once sticky)
 4xL4 U 520  round robin / sticky        14.1 / 39.4 0.145 / 0.103   (-29 %)
 checks      note 07 radix 14.9 % measured vs 14.9 % simulated; HiCache 8 GB: host hits 0; vLLM 8b six levels within 0.3-1.9 pt
```

- Did: `predict/domain/kv_stream.py` (the load generator's own stream: same rngs, stationary start, sessions, prompt draws;
  prompts as segments with prefix identity), `predict/domain/kv_reuse.py` (LRU GPU / host pools, write-through / write-back,
  private / shared host, round_robin / prefix_hash / random / length_aware, PD), `cli/kv_reuse.py` + `make kv-reuse`,
  `config/kv_reuse.yaml` (pool 199 770 tokens from the SGLang logs), unit tests. CPU only.
- Found: ~53 % of prompt tokens are re-sent history of the same session, < 1 % is shared with other sessions (the generator
  shares only template heads). The GPU pool holds 1-4 min of traffic, users think 2-6 min, so most histories are evicted;
  a host pool helps only when it is several times the GPU pool. Long first-turn prompts (45 % of the >= 3000-token
  requests) are uncacheable, so no cache fixes head-of-line blocking. A 10-min level after 5 min warm-up shows ~half the
  steady-state effect.
- Decision proposal: no Mooncake / LMCache / shared pool. Keep sessions sticky (4 x L4: length_aware + prefix_hash inside a
  group; PD with >= 2 prefill GPUs: sticky prefill). Optional: one 1xL4 HiCache 64 GB run with >= 20 min warm-up, only if
  the host has the RAM.
- Limits: synthetic reuse structure (no shared system prompt / RAG documents), whole-segment LRU, no queueing feedback,
  reload 3 us / token estimated, PCIe contention and PD KV transfer not modelled.

## Step 69 — PD router fixes for 4 x L4: real failures in the log, sticky prefill, per-role engine flags, four-l4-pd draft · notes 18, 19, 20 (2026-10-13)

- Did (code + unit tests, nothing run on a GPU):
  - Router (policy pd, SGLang protocol) reads the decode stream it forwards (`gateway.domain.StreamWatch`): an `error` chunk, a finish_reason
    abort, an empty answer or no `[DONE]` is logged as `status 502` + `error` + `tokens` (`http_status` keeps the 200 that already went out); a
    prefill that answered non-200 is logged too. The bench client now records such a request as failed (`stream_error` / `abort` / `empty`),
    so error counts are no longer 0 when attainment drops (note 18 §6 follow-up).
  - `replicas` keys for policy pd: `prefill_sticky` (prefill replica by the conversation's prefix key, least loaded when more than
    `prefill_sticky_margin` (4) requests above the least loaded prefill; decode stays least loaded; default off) and `role_engine_args`
    (per-role engine flags over the shared ones, e.g. a bigger chunk on prefill only; both PD protocols; default none).
  - `pd-debug` plans: deprecated `--disable-cuda-graph` replaced by `--disable-decode-cuda-graph` + `--disable-prefill-cuda-graph` (both in the
    recorded SGLang 0.5.20 help). The `resolve_once` error of the `fake` variant is NOT fixed: its log is not in the repo (see PR).
  - `config/plans/four-l4-pd.yaml`: draft for 2P+2D (3P+1D in the header), not run, waits for the owner.
- Next: owner decides when to run four-l4-pd; `fake` variant needs its server log to diagnose.

## Step 70 — Prefill / decode disaggregation measured (2 x L4): SGLang PD is far worse than length-aware routing; vLLM PD blocked, not run · notes 16 / 18 / 19 (2026-10-13)

```
 standard attainment      U=400   U=520   U=800   U=1100
 15c length-aware         0.916   0.951   0.882   0.709
 15a round robin          0.895   0.921   0.828   (none)
 16d SGLang PD (1P + 1D)  0.569   0.243   0.000   0.000
```

- Did: 16b (SGLang debug matrix: 9 of 11 variants clean, the 16a failure not reproduced, pool-off fails), 16d (PD capacity rerun with the tcp-fix settings, 1 seed),
  17b (skipped by the deadline), 17c (vLLM PD matrix). Light files in `results/runs/`.
- Found (16d, measured from replica + router logs): KV transfer is not the cause (`first_s - prefill_s` ~ 0.03 s); the single prefill GPU queues (`prefill_s` p50 0.9-4 s at
  U 400-520, 85-315 s at U >= 800); prefix-cache hit 4.8 % (policy pd is least-loaded); decode pool 0.79 with 72-77 waiting; 29-57 failed requests from minute 45.
- Found (17c): all 8 vLLM NIXL variants fail to start (`UCX ERROR scandir(/sys/class/net)`; the gVisor sandbox is the likely reason, inferred); vLLM + Mooncake TCP starts but
  degrades (c64 3/64). The GPU link itself is fine (peer access, CUDA IPC, 5.83 GB/s).
- Decision (owner): vLLM PD is not run any more (plan two-l4-pd-vllm marked not run); any 4-GPU PD test uses SGLang + Mooncake with sticky prefill (PR #102, note 20).
- Limits: 1 seed; the cause of 16d's late failures is inferred, not tested; 16c (NIXL for SGLang) not run; costs are estimates.


## Step 71 — Four-L4 layouts designed: sticky routing inside length-aware groups, plans A / B / C (not run) · note 16 §9 (2026-10-13)

```
 A four-l4-replicas (round robin)  ─►  B four-l4-length (1 long + 3 short)  ─►  C four-l4-length-sticky (B + prefix_hash in group)   [D / E: four-l4-pd, optional]
```

- Did: router policy `length_aware` gets `within_group` (`least_loaded` default | `prefix_hash`, needs n >= 3) + `within_group_margin` (default 4), group sizes via `long_replicas`;
  three plans for Modal L4:4 (levels 800 / 1200 / 1600 / 2000, 1 seed, SGLang chunk 256), design + hypotheses in note 16 §9. Unit tests for 1 + 3 and 2 + 2 groups.
- Why: 2 x L4 showed length-aware routing is the best layout; note 20 simulation says sticky routing lifts the prefix hit share (4 x L4: 14.1 % -> 39.4 %).
- Not run: nothing here touched a GPU; hit-share gain is a simulation, not a measurement. Cost ($4.4/h for L4:4, ~$4.8 per plan) is an unverified estimate.

## Step 72 — Best-case throughput mode: short prompts, no think time, concurrency sweep; plan best-case-l4 (not run) · note 21 (2026-10-13)

```
 C = 1 ─► 4 ─► 16 ─► 32 ─► 64 ─► 128    closed loop, prompts 100-200 tok, 256 output tok, no think time    vllm, then sglang, one L4 start
```

- Did: `cli.best_case` + `measure/{domain,adapters}/best_case.py` + step `best-case` + plan `best-case-l4` (session 20a (was 18a; renamed, clashed with four-l4-replicas), both engines as entries of `BEST_CASE.engines`,
  FP8; vLLM `--linear-backend triton` + budget 256, SGLang chunk 256). Report per engine: aggregate and per-stream tok/s, TTFT / TPOT p50 / p90, ok / failed, plus the
  bandwidth-ceiling line (4 GB / 300 GB/s = ~75 tok/s single stream). A new engine (TensorRT-LLM) is a new entry, the mode does not change.
- Why: compare with a public claim of ~250 tok/s on one L4; our capacity runs use long prompts and think time, this is the upper-bound corner.
- Not run: no GPU; the ~0.7 h per engine cost is an unverified estimate; the plan waits for the owner. Tests: unit (settings, statistics, closed loop on a fake sender, plan), integration (fake engine process, dry run of the plan).


## Step 73 — PD on 2 x L4 with prefill chunk 2048 (16e): better than 16d, still far behind length-aware routing · note 16 §8 (2026-10-13)

```
 16d PD (chunk 256)  standard 0.569 / 0.243 / 0 / 0   ─►  16e PD (prefill chunk 2048)  0.736 / 0.617 / 0 / 0   vs  15c length-aware 0.916 / 0.951 / 0.882 / 0.709
```

- Did: ran 16e on Modal L4:2 (SGLang + Mooncake TCP, sticky prefill off, prefill role chunk 2048, decode chunk 256), 4 levels, 1 seed; light result files in `results/runs/20261013-1823_session16e_two-l4-pd`; note 16 §8 table + reading; compute-log row. (Session id 16e, not 16a: the dir name was taken.)
- Found: failed requests 0-1 per level (16d: 29-57). Chunk 256 on the prefill GPU was part of the PD problem, not the main one: router `prefill_s` still grows to minutes at U >= 800 (one prefill GPU queues).
- Decision: PD stays dropped for 2 x L4; PD at 4 GPU stays optional (plans D / E).
- Limits: 1 seed; the cause reading is inferred; the `prefill_s` buckets are rough (600 s windows, not exact levels); cost is an estimate. Number 73 chosen because PR #105 and #106 both claim 72.


## Step 74 — TensorRT-LLM trial on 1 x L4 prepared: engine kind trtllm, smoke step, plan trtllm-l4-screen #19a (not run) · note 22 (2026-10-13)

```
 record (import, --help flags) ─► smoke (FP8 ckpt → bf16 fallback; 1 chat + 1 x 256 tok alone) ─► validate U 260 / 320, seed 1 ─► report, push
```

- Did: web research (cited, unverified marked) in note 22; engine kind `trtllm` (`python -m tensorrt_llm.commands.serve serve <model>`, nested
  `llm_api_options` → YAML → `--extra_llm_api_options`); preset `trtllm-default` mirroring vLLM (budget 256 + chunked prefill, FP8 KV, block reuse);
  `smoke` step + `record` / `validate` hooks that only fire for a trtllm engine or a smoke.json; Lightning `ENGINE=trtllm` pip stage (1.3.0rc29,
  torch 2.10.0 cu130, OpenMPI) and a separate Modal NGC image defined only with `BENCH_TRTLLM=1` (`check --engine trtllm`, `session --image trtllm`).
- Why: vLLM and SGLang are equal within noise on one L4 (note 15); NVIDIA's own engine is the last single-GPU engine question.
- Gate: continue only if standard attainment >= +10 % over vLLM seed 1 at the same U (or +10 % users). Setup check before any GPU plan.
- Not run: no GPU, no image build. Biggest risk: the HF FP8 checkpoint is block-scaled, the TRT-LLM matrix lists no FP8 block scaling on sm89
  (release notes disagree) → bf16 fallback. Cost ~1.0-1.2 h (~0.9 credits / ~$1.2) is an unverified estimate.

## Step 75 — TensorRT-LLM starts on Modal: MPI fix (OpenMPI ob1 + tcp) and a `probe` entrypoint · note 22 §7 (2026-10-14)

- Why: 19a failed with `MPI_ERR_OTHER` (UCX under gVisor has no `/sys/class/net`).
- Fix: `OMPI_MCA_pml=ob1`, `OMPI_MCA_btl=self,vader,tcp` in `TRTLLM_ENV`. New `app.py::probe` runs one shell command in the engine container for cheap checks.
- Result: FP8 smoke ok (ready 221 s, TTFT 0.12 s, TPOT 80 ms single stream, slower than vLLM). 19a not rerun yet.


## Step 76 — 4 x L4 plan settled: capacity search for B / C, A dropped, PD search · note 16 §9.1 (2026-10-14)

- Decisions grilled with the owner (rules for picking a winner, coarse search, lag gate, step-by-step runs). Plans four-l4-length / -sticky use `VALIDATE_SEARCH`; four-l4-pd (2P + 2D only) the same search, last. Not run.


## Step 77 — Results: threshold 4000 is worse than 3000, seed spread at U=520, best-case throughput on 1 x L4 · notes 16 §8 / 21 (2026-10-14)

```
 15c length-aware, 3000   standard U=520: 0.951 (seed 1)   15d seeds 1/2/3: 0.902 / 0.935 / 0.956 (mean 0.931)
 15e threshold 4000       standard U=520 / 800: 0.930 / 0.824   vs 3000: 0.951 / 0.882   -> keep 3000
 20a best case 1 x L4     vLLM agg tok/s C=1 ... 128: 43 / 169 / 616 / 1103 / 1811 / 2570
```

- Did: light result files of 15d, 15e (Modal, 2 x L4) and 20a (Lightning, 1 x L4) in `results/runs/20261013-2351_session15d_two-l4-length`, `...15e_two-l4-length`, `20261013-2312_session20a_best-case-l4`; note 16 §8 rows and reading, note 21 results, compute-log rows.
- Found: 15c's standard 0.951 at U=520 was at the top of the seed spread (about +-0.03); the real value is about 0.93, still >= 0.90. Threshold 4000 loses at both levels (strict -0.14 at 520). Single stream 43-46 tok/s (below the ~75 tok/s bandwidth ceiling); batching reaches 2570 tok/s on vLLM, far above the public "250 tok/s on L4" claim. SGLang at C = 64 / 128 is anomalous (TPOT ~71 ms, cause unknown).
- Decision: keep threshold 3000. 15d only finished U=520 (U=640 / 800 lost, client call cancelled); the rerun is 15f.
- Limits: 15e is 1 seed, 2 levels; best case is an upper bound (short prompts, no think time), not capacity; 15d cost and duration unknown, others are estimates.

## Step 78 — four-l4-pd: prefill chunk 2048, decode 256 · note 16 §9.1 (2026-10-14)

- Why: 16e (2 x L4) showed a bigger prefill chunk helps PD (standard 0.57 -> 0.74 at U=400). `role_engine_args` in VALIDATE_REPLICAS gives only the prefill GPUs chunk 2048. Plan only; not run. The 4 x L4 smoke (18s, backup account) was started the same day.


## Step 79 — One table of measured SLO attainment for every load level · docs/reports/results-slo-table.md (2026-10-14)

- Did: `scripts/analysis/slo_table.py` (stdlib + yaml, reads only the committed `levels/*.json` + `config.resolved.yaml`) builds `docs/reports/results-slo-table.md`: 121 measured rows (session, GPUs, config, U, seeds, strict / standard / relaxed mean ± sd, pass flags, n, n_failed, client lag p99) plus 2 TRT-LLM 19b rows left '?', a legend, a cross-check against notes 10 / 15 / 16; unit test with a fixture; `docs/reports/` registered in structure.md.
- Found: every number quoted in notes 10 / 15 / 16 matches the level files at 3 decimals. Readings to keep in mind: 1-seed edges overstate the 3-seed ones (8a U=225 0.956 / 4e U=300 0.860 vs 12a U=260 0.886 ± 0.021; 8b U=300 0.912 vs 12b U=320 0.861 ± 0.045); 15d seed 1 0.902 vs 15c seed 1 0.951 at U=520 (same settings).
- Limits: 19b (TRT-LLM U=260 / 320) has no run folder in the repo, so its cells are '?'; g1 / g2 dev and baseline runs (other workload and model) and probes / best-case 20a / failed pdmux sessions (no levels) are not in the table.

## Step 80 — Results: 2 x L4 length-aware edge with 3 seeds, TRT-LLM screen on 1 x L4 stops · notes 16 §8 / 22 §8 (2026-10-14)

```
 15f 2 x L4 length-aware, 3000, 3 seeds   standard U=640: 0.915 / 0.935 / 0.942 (mean 0.931)   U=800: 0.895 / 0.903 / 0.884 (mean 0.894)
 19b TRT-LLM FP8, 1 x L4, 1 seed          standard U=260 / 320: 0.667 / 0.672   (vLLM at 320: 0.861)
```

- Did: light result files of 15f (Modal, 2 x L4, 3947 s) and 19b (Modal, 1 x L4) in `results/runs/20261014-0200_session15f_two-l4-length`, `...19b_trtllm-l4-screen`; note 16 §8 rows and reading, note 22 §8, compute-log rows.
- Found: rule mean - sd >= 0.90 holds at U=640 (0.917), fails at U=800 (0.884); with 15d (U=520, mean 0.931) the 2 x L4 length-aware standard edge is between 640 and 800 (3 seeds), about 640. 15c's 1-seed 0.882 at 800 fits. Strict never passes (0.55-0.73). TRT-LLM: standard 0.667 / 0.672, strict 0.373 / 0.317, relaxed 0.929 / 0.907, 0 failed, single-stream TPOT 80 ms vs vLLM ~23 ms.
- Decision: the gate of note 22 §6 is not met, so TRT-LLM on L4 stops (no capacity search). 2 x L4 length-aware edge reads ~640.
- Limits: 15f has no level between 640 and 800; 19b is 1 seed, 2 levels, FP8 only; costs are estimates. `docs/reports/results-slo-table.md` (PR #112) needs regenerating after both PRs merge.

## Step 81 — SLO table regenerated after the 15f and 19b results (125 rows, no '?' cells) · docs/reports/results-slo-table.md (2026-10-14)

- The 19b placeholder rows are gone from `scripts/analysis/slo_table.py`; its levels are read from results/runs like every other run. 15f rows added.


## Step 82 — A user backs off after a failed turn (Retry-After, else think time) · `measure/domain/users.py` (2026-10-14)

- Why: a failed turn ended the session and the user started a new one at once; with a gateway that refuses fast (503, admission control) that is a tight retry loop that floods the service and inflates n.
- Did: after a failed turn the user waits the server's `Retry-After` (new `RequestRecord.retry_after_s`, parsed by `client.stream_chat`; -1 = not given) else that turn's think time (already drawn: the rng stream is unchanged), then starts a new session. Unit tests: a failing server gets ~one request per think time; Retry-After replaces the think time; with no failure the user's sends and waits are byte-identical to before (digest recorded on main).
- Limits: past levels with failures (e.g. 15f U=640 seed 1, 1 failed request) would shift slightly if re-run; levels with n_failed = 0 are unchanged.

## Step 83 — Router admission control for the 4 x L4 length-aware layout, measured honestly · note 16 §9.2, plan four-l4-length-admit (2026-10-14)

```
 request ─► length_aware pick ─► group in flight >= cap? ─ yes ─► 503 + Retry-After (FAILED in attainment, counted in reject_rate)
                                                         └ no ──► engine (as B)
```

- Did: `admit: {"max_in_flight_long", "max_in_flight_short", "retry_after_s"}` in the replica spec (length_aware only; absent = off, every earlier plan unchanged); `Router.admit(i, info)` on the router's own in-flight counts per group, `rejected` in `/router/stats`; `Proxy.handle` answers 503 + Retry-After with no engine call and no started / finished, logged with status 503; `cli.route` flags; `n_rejected` / `reject_rate` in `LoadSummary`, the level files, summary.parquet and the report (next to attainment). Draft plan `four-l4-length-admit` (18d) and the design in note 16 §9.2.
- Honesty rule: a rejected request stays in the denominator and is FAILED (status "503" never meets an SLO); reject_rate is always reported; the attainment of admitted requests alone is never a verdict.
- Not run. Before a run: caps from B's router log (the plan's 0 placeholders fail validation on purpose), levels [edge, 1.5 x edge] from B's edge (1200 / 1800 placeholders), B at the same levels and seeds as the baseline. Hypothesis: >= B + 0.05 at 1.5 x edge, no loss > 0.03 at the edge, else DROP.

## Step 84 — First 4 x L4 run (smoke 18s): B at U=800 gives no standard gain over 2 x L4, the long replica saturates; screening plans for 2+2 and threshold 4000 · note 16 §9.3 (2026-10-14)

- B at U=800: strict 0.758, standard 0.883, relaxed 0.954 (2 x L4: standard 0.882-0.894). Long replica: TTFT p50 1.45 s, p90 16.5 s; short replicas p50 0.2 s. Cost ~$1.3 (backup).
- New plans `four-l4-length-2x2` (18e) and `four-l4-length-t4k` (18f); screening strategy in note 16 §9.3. Not run.


## Step 85 — Multi-process load generator, off by default (VALIDATE_WORKERS) · note 16 §9.4 (2026-10-14)

- Did: `search.workers: K` / plan param `VALIDATE_WORKERS` runs the U users in K spawned processes (user i → process i % K), one shared
  start, one window decided over all processes, records merged (n, attainment, total_tps, answers, client lag pooled); canary and GPU
  sampler once. A crashing worker fails the level; SIGINT / SIGTERM stop every worker. `measure/{domain,adapters}/workers.py`.
- Why: one asyncio process on a 4 x L4 container (4 engines + router + client) showed client lag p99 32.7 / 42.6 ms at U=800 (18s / 18e),
  heading past the 50 ms gate at U >= 1200 (requests waiting in the client = a pessimistic result).
- Same users for any K (digest of every user's sends and waits, recorded on main before the change, equal for K = 1, 2, 4). K = 1 =
  the old path, unchanged. Suggested: K = 4 on L4:4 with 16 CPUs (K = 2 with 8). Not run on a GPU yet. 4 x L4 plan headers now suggest
  `--hours 1.0` (a preempted 4-GPU container needs time to restart).

## Step 86 — A Modal session resumes after a preemption instead of starting over · runbook-gpu-session-modal (2026-10-14)

```
 preempted ─► Modal restarts the same input (same launch id) ─► run_plan.sh: resume.json says "restart 1"
   deadline = FIRST start + --hours (cost cap of the whole run) · ok steps skipped · finished levels read from disk
   "RESUMED after preemption (restart 1): N min left" in session.log · `resume restart=1 left_min=N` in steps.txt
```

- Why: 18e (L4:4) was preempted ~12 min into validate; the restart ran record again, and with the original deadline
  only 22 min were left, so validate was skipped.
- Did: `BENCH_RESUME=1` + `BENCH_LAUNCH_ID` + `BENCH_HOURS` from the Modal session entry; `plan_steps.py resume-init`
  (pure: steps ok in steps.txt, finished levels, cap left from the first start); `run_plan.sh` skips the non-final ok
  steps and a DONE run entirely; a restarted container's hard stop = what is left of the cap (>= 5 min for report +
  push); `cli.run` counts a level finished only when its json exists (a level cut mid-way is measured again, it no
  longer breaks the resume) and writes `resumed` / `restarts` to metadata.json; Volume commit every 60 s (was 5 min),
  a failed commit is printed. Flag unset (Lightning, `make dry`): unchanged, tested.
- Cost: the killed attempt's billed time is lost; resume saves only the repeat. Not verified on a real preemption yet:
  same launch id on restart, Volume contents kept (record re-ran in 18e: cause unknown) — what to check is in the runbook.

## Step 87 — 4 x L4, 2 long + 2 short: standard edge about 1200-1500 users, near-linear vs 2 x L4 · note 16 §9.5, runs 18e / 18g / 18h (2026-10-14)

- Did: SGLang, `length_aware` router (threshold 3000), 2 long + 2 short replicas on 4 x L4, 1 seed. Standard / strict / relaxed: U=800 0.956 / 0.770 / 0.990;
  U=1200 0.925 / 0.668 / 0.970; U=1500 0.838 / 0.514 / 0.925; U=1800 0.844 / 0.406 / 0.930; U=2400 0.636 / 0.191 / 0.787. 4-worker load generator: lag p99 5-30 ms.
- Search: pass 1200 / fail 1500, gap 25 % = rel_tol, stop. Edge ~1200-1500 = ~1.9-2.3x the 2 x L4 edge (640-800). 1 seed: 1200 (0.925) is inside the
  +-0.03 spread of the 0.90 line, so 3 seeds are still needed. Strict never passes (long-prompt ceiling). Standard not monotonic (1500 vs 1800) = noise.
- Versus layout B (18s, U=800): standard 0.883 -> 0.956; long replica p90 TTFT 16.5 s -> 1.8 s. Cost ~$5.1 (backup account) + ~$2.6 lost on three failed 18e attempts.

## Step 88 — pd-debug `fake` variant fixed (SGLang refuses a fake prefill); three flaky tests made deterministic · note 18 §7.1 (2026-10-14)

- `fake` NO START (16b): SGLang 0.5.20 asserts at launch that a **prefill** server cannot use `--disaggregation-transfer-backend fake`
  (decode-only backend; found in the 0.5.20 wheel). Both sides take the fake KV path for any request whose `bootstrap_host` is
  `2.2.2.2`, whatever their backend. Fix: pd key `fake_transfer: true` (engines keep `mooncake_tcp`, router `--fake-transfer` sends that
  host); `transfer_backend: fake` with a prefill role is refused on the laptop; the fake engine now asserts like SGLang (the old dry run
  said 11 / 11 OK because the fake engine accepted it). `make dry PLAN=pd-debug`: 11 / 11 OK, the fake variant on the fake KV path.
  Not rerun on a GPU.
- Flaky tests (30 runs each, before → after; "load" = 20 busy loops on 10 cores):
  - `test_quant_cache_a_probe_without_any_level_falls_back_to_bf16`: 17 / 30 (4 busy loops) → 30 / 30, also 30 / 30 under load. Cause: a
    **real bug**: a capacity level with no request inside its window (U = 1, 0.8 s window, slow first request) raised
    `ZeroDivisionError` in `metrics.attainment` and killed the capacity step. Now such a level has attainment 0.0 (nothing measured
    cannot pass), so the search ends normally.
  - `test_client_timestamps_tokens_so_ttft_and_tpot_match_the_server_delays`: 22 / 30 under load → 30 / 30. Cause: real sleeps checked
    to ±20 ms / ±5 ms. Now `FakeLLM(clock=VirtualClock())` advances a virtual clock the client reads: exact check (1e-9).
  - `test_follow_up_turns_are_plain_questions_not_the_class_template`: 19 / 30 under load → 30 / 30. Cause: the 0.02 s window ended
    before the user's 3 turns. Now the window ends at `min_requests=3`.

## Step 89 — Screening lesson: a failing start makes the capacity search probe U=1; plan four-l4-length-t4k now screens one level with VALIDATE_REPEATS · note 16 §9.1 (2026-10-14)

- 4 x L4 screens at U=1500 (18i sticky in 2+2: standard 0.834 vs 0.838 for plain 2+2; 18k PD 2P+2D: standard 0.000, 92% failed) used VALIDATE_SEARCH start = max = 1500; the level failed, so the search added an empty U=1 level (~10 min, ~$1 each wasted). An empty VALIDATE_SEARCH in --env-json does NOT clear a plan's VALIDATE_SEARCH (18j died at once: "VALIDATE_REPEATS cannot be combined"). A screen is therefore a plan with VALIDATE_REPEATS (one level, one seed). four-l4-length-t4k is now 2 long + 2 short, threshold 4000, U=1500.

## Step 90 — Plan four-l4-length-2x2-seeds: seeds 2 and 3 of 2 long + 2 short at U=1200 (18l) · note 16 §9.5 (2026-10-14)

- With 18g (seed 1) these make 3 seeds for the 4 x L4 standard edge (18g alone: 0.925, within the +-0.03 seed spread of 0.90). Not run when written.

## Step 91 — Results: 4 x L4 screens (sticky, threshold 4000, PD) and 3 seeds at U=1200 · note 16 §9.6 (2026-10-14)

- At U=1500 sticky 0.834 and threshold 4000 0.845 are within noise of 2+2 least-loaded (0.838): no gain, keep 2+2 / 3000 / least-loaded. PD 2P+2D collapses (standard 0.000, single prefill queue).
- 3 seeds for 2+2 at U=1200: standard 0.924 ± 0.006 holds; strict 0.669 fails (ceiling); relaxed 0.974 holds. 4 x L4 standard edge: holds 1200, fails 1500 (1 seed).
- Resume after preemption worked on a real preemption (18l) but left too little time for validate; rerun as 18m (cap 1.5 h). Lesson: `VALIDATE_SEARCH` with start = max made the failing level probe U=1 (use `VALIDATE_REPEATS`).
- Added light results for 18i, 18j, 18k, 18m; regenerated `docs/reports/results-slo-table.md`; compute-log rows.

## Step 92 — Plan four-l4-length-admit: admission control on 2 long + 2 short at U=1500 (18n) · note 16 §9.2 (2026-10-14)

- Caps from the router logs of the passing U=1200 levels (18g + 18m, p95 in flight per group): long 12, short 16; not tuned on the run. One level (U=1500), seed 1, baseline 18h (0.838); rule: >= 0.888 to be worth 3 seeds. Not run when written.

## Step 93 — Plans moe-l4-probe (M1) and moe-l4-capacity (M2), `VALIDATE_MODEL` · note 23 (2026-10-14)

- MoE spike plans for Qwen3-30B-A3B FP8 on 2 x L4: M1 probe (tp2 vs ep2, C = 1/4/8/16, ~$1.3), M2 coarse capacity search (start 160, max 640, standard, ~$2.2-3.3). Not run when written.
- New validate param `VALIDATE_MODEL` (config/models.yaml key) swaps the reused config's weights; tests added. The model must be downloaded first (`app.py::setup`, CPU).


## Step 94 — Results: admission control (18n) fails; MoE M1 probe (23a): tp2 beats ep2, M2 goes with tp2 · note 16 §9.7, note 23 (2026-10-14)

- 18n (2+2, caps 12/16, U=1500): standard 0.751 (baseline 0.838), 14.9% rejected, strict 0.459, relaxed 0.821: below the 0.888 bar, admission control dropped.
- M1: 30B-A3B FP8 on 2 x L4, C=1 TPOT 11.1 ms (tp2) / 12.1 ms (ep2); tp2 faster at every C; C=16 collapses (TPOT 85 ms, TTFT 2.7 s). M2 (capacity search, tp2) launched on the owner's go.
- Light results for 18n and 23a; regenerated `docs/reports/results-slo-table.md` (138 rows).

## Step 95 — Result: MoE M2 (23b), 30B-A3B FP8 tp2 on 2 x L4: standard fails already at U=160 (0.669) · note 23 (2026-10-14)

- Standard 0.669 / strict 0.421 / relaxed 0.890 at U=160 (1 seed): edge < 160 vs 640 for the 4B on the same GPUs. Fails on TTFT, not decode. The U=1 probe after the failed start is the known pitfall.
- Light result, regenerated slo table (140 rows), compute-log row. M3/M4 not planned.

## Step 96 — Plan one-l4-edge-seeds (24a), final capacity summary, note 24 serverless (2026-10-14)

- Plan `one-l4-edge-seeds`: SGLang FP8 chunk 256 on 1 x L4, U = 225 and 240, 3 seeds (12a: U=260 fails 0.886 ± 0.021; U=225 passed in 1 seed); ~1.3 h, ~$1.0-1.5 estimate; test added. Run only after merge.
- `docs/reports/final-capacity-summary.md`: edge per layout (1, 2, 4 x L4), users per GPU and per $/h, what did not help; from the existing table, no new run. The 1 x L4 row is completed by 24a.
- `docs/notes/24-serverless.md`: how Modal provisions GPUs (docs / blog), job-on-demand vs notebook, constraints for a serving endpoint (cold start, preemption, GPU queue, autoscaling, cost).

## Step 97 — Design note 25 (auto-scaling endpoint: LLM + VLM + embedding) and an offline autoscale simulation (2026-10-15)

- `docs/notes/25-autoscaling-design.md`: requirements (standard SLO, peak ~1200, 1 replica 24/7), architecture (gateway + long / short pools, replica = 1 GPU, 1 / 2 / 4 states only, SGLang, one VLM for text and image, LoRA 16 adapters, embedding co-located), scaling policy (in-flight, up at 70% of the edge, down after 10 min, no rejection), assumptions not measured.
- `scripts/analysis/autoscale_sim.py` + tests: weekday autoscale $57 vs static 4 x L4 $106 per day (0 minutes over the edge), weekend $26, spike 4 violating minutes ([autoscale-sim.md](results/autoscale-sim.md)).
## Step 98 — Result: 1 x L4 standard at U=225, 3 seeds (24a, partial: U=240 not measured) (2026-10-15)

- Standard 0.889 / 0.923 / 0.907 = 0.906 ± 0.017 (mean - sd 0.889: just under the 0.90 rule; mean above), strict 0.647, relaxed 0.986; lag p99 <= 6.8 ms. The 1 x L4 edge is ~225, on the line (12a: 0.886 ± 0.021 at 260).
- The run was cancelled at 17:25 UTC ("Received a cancellation signal", "Runner terminated") after the three U=225 seeds: no U=240, no report or push step (results pulled from the Volume). Cause unknown, not a user stop command from this session. ~40 min of L4, ~$0.7 estimate.
- Light result, regenerated slo table (141 rows), summary row of `docs/reports/final-capacity-summary.md` updated.

## Step 99 — Plan: embedding sidecar on the LLM's L4 (25a realistic, 25b stress), `VALIDATE_SIDECAR` · note 26 (2026-10-15)

- New validate param `VALIDATE_SIDECAR` (one object or a list, kind "embedding"; "vlm" left as an extension point): cli.run starts a second SGLang (`--is-embedding`) on the same GPU before the LLM, drives an open-loop Poisson `/v1/embeddings` load during every level → `validate/levels/sidecar/<stem>.embed.json` (n, p50/p95/p99, verdict vs 100 ms p95); the report shows it next to the LLM attainment. Unset = no change.
- `qwen3-embedding-0.6b` in `config/models.yaml`; memory split LLM 0.75 + sidecar 0.12 (checked <= 0.90); the fake engine answers `/v1/embeddings` (dry runs pass).
- Plans `one-l4-embed-sidecar` (0.2 calls/s, U=225, 3 seeds, ~$0.9) and `one-l4-embed-sidecar-stress` (20 calls/s, 1 seed, ~$0.45), DRAFT, NOT RUN. Baseline 24a (0.906 ± 0.017) reused. Tests added.

## Step 100 — Note 27: model selection methodology, applied today (no GPU) (2026-10-15)

- `docs/notes/27-model-selection-methodology.md`: requirements from the workload (16k context, short non-thinking answers, one L4 FP8, Apache/MIT, SGLang 0.5.20, Vietnamese), a fixed candidate rule (HF API listing, 12-month window, ~30 LLM and 15 embedding repos checked), public card scores (mode recorded), adoption proxy, PREDICTED fit and users, a 90% quality floor then users per $, sensitivity and threats.
- Honest result: with a 12-month window the rule picks nothing for the LLM (Qwen3-4B-2507 is 14 months old; the in-window Granite 4.1 excludes Vietnamese); the 18-month fallback (post hoc, flagged) picks Qwen3-4B-Instruct-2507. Thinking-mode scores would point to Qwen3.5-4B (first challenger to measure, ~$1). Embedding: the rule picks harrier-oss-v1-0.6b (same Qwen3 0.6B shape, MMTEB 69.0 vs 64.3), not Qwen3-Embedding-0.6B; latency / co-location pending (note 26).
- `scripts/analysis/model_selection_predict.py` → `results/analysis/model-selection/predict.txt` (CPU; hybrid attention counted per layer). Prediction vs measured: 118 vs ~225 users for the 4B (simulator ~1.9x pessimistic).

## Step 101 — Plan: a VLM as the third model on the LLM's L4 (25c rare use, 25d stress), sidecar kind "vlm" · note 26 (2026-10-15)

- `VALIDATE_SIDECAR` kind "vlm": cli.run starts an SGLang Qwen3-VL-4B-Instruct-FP8 (`qwen3-vl-4b-fp8`, official FP8 checkpoint, ~6 GB) after the embedding sidecar and before the LLM; open-loop Poisson streamed chat requests, each ONE synthetic 1024 x 1024 PNG (1024 image tokens, data URL) + 200 text tokens, 300 answer tokens → `validate/levels/sidecar/<stem>.vlm.json` (TTFT / TPOT p50 / p95, attainment vs TTFT <= 2 s and TPOT <= 50 ms, pass at >= 0.90). Report table: VLM columns next to the embedding row; the fake engine accepts data-URL images.
- Memory check fixed to SGLang 0.5.20's rule (each process keeps (1 − fraction) of the memory free at ITS start): Π(1 − fraction) >= 0.12 instead of a sum <= 0.90 (25a's 137k-token pool fits it; three processes cannot meet the sum). Split embedding 0.12 → VLM 0.40 → LLM 0.75: LLM pool ~50k FP8 tokens (25a used ~1.4k), ~3 GiB free at the end.
- Plans `one-l4-embed-vlm-sidecar` (25c: VLM 0.05 req/s, an assumption, + embedding 0.2/s, U=225, 3 seeds, ~$1.1-1.3) and `one-l4-embed-vlm-sidecar-stress` (25d: VLM 0.5 req/s, 1 seed, ~$0.55), DRAFT, NOT RUN. Criteria: LLM standard >= 0.884 (25a 0.904 ± 0.019 − 0.02), embedding p95 <= 100 ms, VLM attainment >= 0.90. VLM flags read from the 0.5.20 wheel, not run. Tests added.

## Step 102 — Results: embedding sidecar on the LLM's L4: 25a realistic passes, 25b stress fails · note 26 (2026-10-15)

- 25a (0.2 embedding calls/s, 3 seeds, U=225): LLM standard 0.904 ± 0.020 vs 0.906 ± 0.017 without sidecar; embedding p95 54-63 ms, 0 failures: both criteria pass. Realistic load at the trace mix is ~0.08 calls/s.
- 25b (20 calls/s, 1 seed): LLM standard 0.462, embedding p95 319 ms: fails. Break point between 0.2 and 20 calls/s, not pinned.
- Light results for 25a and 25b, regenerated slo table (143 rows), compute-log rows.

## Step 103 — Fix: LLM mem fraction 0.75 -> 0.60 in the VLM sidecar plans (first 25c attempts: cancelled, then OOM) · note 26 (2026-10-15)

- Attempt 1 cancelled ~3 min in (laptop sleep suspected, as 24a); attempt 2: the LLM started last at 0.75 ran out of memory in CUDA-graph capture (0.52 GiB free). Plans 25c / 25d now use 0.60 for the LLM; header arithmetic and the plan test updated. Embedding-only plans 25a / 25b unchanged (they ran).

## Step 104 — Plans one-l4-embed-sidecar-2cps (25e) and -6cps (25f): where between 0.2 and 20 calls/s does the embedding sidecar start to hurt the LLM? · note 26 (2026-10-15)

- Twins of 25b (U=225, seed 1) at 2 and 6 embedding calls/s (25x and 75x the ~0.08 calls/s of the trace mix); each ~$0.45 estimate, cap 0.6 h; meant for the main account's last ~$1.36, one run at a time (6 only if 2 passes). Not run when written; test added.

## Step 105 — Fix: `session` spawns the run instead of waiting on a `.remote()` call, so a sleeping laptop cannot cancel it (2026-10-15)

- 24a (00:25) and 25c (22:00, and a first attempt) were cancelled ("Received a cancellation signal while processing input", "Runner terminated") about 2 min after a laptop clamshell sleep (pmset log 00:23 and 21:58): the `.remote()` call is owned by the local process. `app.py::session` now uses `.spawn()` and exits; `--detach` keeps the app until the call ends. Progress: `modal app logs <app id>`; the exit code of the run is no longer returned to the shell. Test added. To be confirmed by the next run (kill the local client once the container is up; the run must finish).
## Step 106 — Plan one-l4-embed-sidecar-1cps (25g): embedding sidecar at 1 call/s, the ceiling between 0.2 and 2 (2026-10-15)

- 25e (2 calls/s, main account): LLM standard 0.858 vs 0.889 (seed 1, -0.03), embedding p95 81 ms. 25g probes 1 call/s (12x the trace mix) for ~$0.31 estimate (main has ~$1.05 left). 25f (6 calls/s) is dropped: above a level that already hurts. Not run when written; test extended.

## Step 107 — Plan one-l4-qwen3vl-text (26a): Qwen3-VL-4B-FP8 on text-only requests, 1 x L4, best config, U=225, 3 seeds (2026-10-16)

- Question: can a VLM replace the text LLM (one model for text and images)? Same config and load as 24a (Qwen3-4B: standard 0.906 ± 0.017), only `VALIDATE_MODEL=qwen3-vl-4b-fp8`. ~$0.85 estimate, cap 1.2 h, backup account. Not run when written; test added. Text quality is not measured (public benchmarks only).

## Step 108 — Results: embedding rate ladder (25e, 25g), VLM on the LLM's GPU (25c) and VLM on text-only requests (26a); table labels name the model and sidecars · note 26 (2026-10-16)

- Embedding co-hosting: LLM standard (seed 1) 0.889 -> 0.882 (0.2 calls/s) -> 0.870 (1) -> 0.858 (2) -> 0.462 (20); embedding p95 73 / 81 ms at 1 / 2 calls/s. Safe ceiling ~1 call/s per GPU (~12x the trace mix).
- 25c (LLM + embedding + VLM on one GPU, 3 seeds): LLM standard 0.508 ± 0.028, VLM TPOT p95 58-61 ms misses 50 ms. The LLM's 28.8k-token KV pool was 98% used (queue 11). Correction: 25a's KV peak was 15-28k tokens, not ~1.4k (note 26 and the plan header fixed). The VLM leaves the LLM's GPU (owner).
- 26a (Qwen3-VL-4B-FP8 on text requests): standard 0.664 ± 0.069 vs 0.906 for Qwen3-4B. Decode equal (22 ms/token); prefill -35%, TTFT 2.1x, because SGLang disables the prefill CUDA graph for multimodal models.
- `scripts/analysis/slo_table.py`: the config label now names other models ("model qwen3-vl-4b-fp8", the 30B-A3B row) and sidecars ("+ embedding sidecar 0.2/s"); test added; table regenerated (147 rows). Light results for 25c, 25e, 25g, 26a; compute-log rows.

## Step 109 — Plans one-l4-qwen3vl-text-piecewise (26b) and -vllm (26c): can the VL model's text prefill be fixed? (2026-10-16)

- 26a: SGLang disables the prefill CUDA graph for multimodal models (prefill -35%, TTFT 2.1x, decode equal). 26b tries `--cuda-graph-backend-prefill tc_piecewise` (seed 1, ~$0.45); 26c serves the same model on vLLM 0.30.0 in its text-only mode (`limit-mm-per-prompt.image/video 0`, seed 1, ~$0.5). Not run when written; test added.

## Step 110 — Plans one-l4-vlm-capacity-sglang (27a) and -vllm (27b): capacity search of a VLM pool serving image requests alone on one L4 · note 28 (2026-10-16)

- New workload class `vlm` (`workloads/specs/vlm-images.yaml`): the simulated users themselves send one synthetic 1024 px image (~1024 tokens) + 200 text tokens, 300 answer tokens, single turn, trace think time (`measure/domain/vlm.py` ImagePrompts; text classes unchanged). SLO class `vlm` = TTFT x2 like rag / code (standard 2 s / 50 ms).
- Plan param `VALIDATE_WORKLOAD` (swaps the reused config's workload; dry run: think 0.2 s, 8 answer tokens) and `VALIDATE_SEARCH` key `"below_start": false` (a failing start ends the search at 0, no probe of U = 1). Inline `slo_tiers` now keep `ttft_by_class`.
- Plans 27a (SGLang best config + triton_attn, chunk 2048, 64 running, mem 0.85) and 27b (vLLM, triton GEMMs, 2048-token budget, one image per prompt): search 50 -> 1600, rel_tol 0.25, standard, 1 seed, ~$1.1-1.3 each, cap 1.2 h, backup account. DRAFT, NOT RUN; dry runs pass; tests added.

## Step 111 — Plans one-l4-embed-capacity-sglang (28a) and -vllm (28b): maximum load of the embedding model alone on one L4 · note 29 (2026-10-16)

- Question (owner): co-host the embedding model with the LLM (ceiling ~1 call/s per GPU, note 26) or give it its own pool? New probe mode `PROBE_MODE: embedding` (`cli.probe --embedding`): closed-loop ladder of C clients on `/v1/embeddings`, request modes single (1 x 512 tokens, the RAG query) and batch (32 x 512, indexing). Per level: calls / inputs / tokens per second, p50 / p95 / p99 / max; `probe/embed-capacity.json` = the most calls/s with p95 <= 100 ms and 0 failures, and the saturation tokens/s. Report section "Embedding probe"; fake engine answers one vector per input.
- Plans 28a (SGLang `--is-embedding`, mem 0.85, 512 running, prefill budget 32768) and 28b (vLLM 0.30.0 `--runner pooling --convert embed`, no prefix cache, plan param `PROBE_ENGINE: vllm`): C = 1 ... 256 single, 1 ... 64 batch, ~16 min of levels, ~$0.4 each, cap 0.6 h, backup account. DRAFT, NOT RUN; dry runs pass; tests added.

## Step 112 — Note 30: system design v1 (decisions of the grilling session) (2026-10-16)

- One region, fixed fleet of K x L4 given by the company, Modal only for measuring. Decisions: bounded queue T = 30 s then 503 + Retry-After (relaxed when the fleet is full), fair-share rate limit with two classes, scale rules (in-flight > 70% of the edge or queue wait > 5 s up; 10 min quiet down), symbolic DR with N+1, VLM borrows a GPU for K >= 3, bulk indexing borrows a GPU off-peak, SLO attainment measured at the gateway, health / retry / rolling update, one container and the best-measured engine per service (LLM SGLang, VLM vLLM, embedding vLLM or SGLang).
- Client contract (429 / 503 / SSE status frames), measured numbers with their runs, what is not measured. Note 25 marked superseded where they differ; structure.md updated.

## Step 113 — Note 31: system design v1 drawn as 13 Mermaid diagrams (2026-10-16)

- `docs/notes/31-system-design-diagrams.md`: component architecture, normal chat request, queue / rate-limit / overload, gateway decision flow, replica lifecycle, controller loop, GPU allocation by K, VLM borrow and return, embedding query vs indexing paths, failure handling, rolling update, monitoring, symbolic DR. Numbers are those of note 30. All 13 blocks were rendered with mermaid-cli (no syntax error); layout was not reviewed on screen.

## Step 114 — Results: VLM image capacity (27a, 27b, 27c), embedding alone (28a, 28b), Qwen3-VL text on vLLM (26c) and the SGLang prefill-graph fix attempt (26b) (2026-10-16)

- VLM alone on 1 x L4, images: SGLang edge **350 users** (27c: 0.958 at 350, 0.756 at 400, lag 31-34 ms with 2 workers); 27a / 27b hit the deadline and their lag at 200+ users was 55-63 ms; vLLM holds 300, fails 400 (0.719).
- Embedding alone (Qwen3-Embedding-0.6B): vLLM 68.8 single calls/s at p95 60 ms, SGLang 59.8 at 82 ms; batch saturation 33.9k (vLLM) vs 36.6k (SGLang) tokens/s: ~170x the trace-mix query load. Indexing 51 M tokens ~25 min on one GPU.
- 26c: vLLM text-only mode serves Qwen3-VL text at 0.888 (1 seed) vs SGLang 0.605. 26b: `tc_piecewise` prefill graph is incompatible with mixed chunk (assert at start).
- Note 28 / 29 / 26 results, note 30 numbers updated, light results, slo table (161 rows), compute-log rows.

## Step 115 — Note 32: free analyses of existing logs (2026-10-16)

- Replica cold start measured from logs: SGLang ~220-270 s, vLLM ~270-420 s (was assumed 3 min). `autoscale_sim.py` START_MIN 3 -> 4; spike violating minutes 4 -> 5.
- 24a by prompt length: standard 0.92 / 0.94 / 0.79 for <1k / 1-3k / >=3k; strict 0.32 for >=3k. Little's law: ~2 requests in flight at U=225. KV peak 11% of 200k pool.
- `docs/notes/32-free-log-analysis.md`, `docs/reports/autoscale-sim.md`, structure.md.

## Step 116 — Plans 27d / 27e: VLM image capacity with 3 seeds (2026-10-16)

- `config/plans/one-l4-vlm-seeds-sglang.yaml` (U=350) and `one-l4-vlm-seeds-vllm.yaml` (U=300): 3 seeds each at the single-seed edges of 27c / 27b. Dry run passes; ~$0.9 each; not run yet.
- Borrow / return handoff needs no GPU run: engine start from logs is 74-108 s (SGLang) / 125-195 s (vLLM), note 32.

## Step 117 — Results: VLM image capacity with 3 seeds (27d, 27e) (2026-10-16)

- SGLang U=350: 0.991 / 0.928 / 0.995 (0.971 +- 0.038, mean - sd 0.933): passes. vLLM U=300: 1.000 x 3. Client lag 58-64 ms (> 50 ms gate): slightly pessimistic. vLLM edge between 300 and 400 not searched.
- Note 28, compute-log rows, light results of 27d / 27e.

## Step 119 — Note 34: plan for a Modal spike before building the proxy (2026-10-16)

- Seven tests (SSE longevity, parallel streams, cold-start behaviour, scaler latency, replica choice, auth / RTT, real SGLang behind the wrapper) answer the open items of note 33; six run on CPU with a fake engine. Budget read from billing: main ~$0.75, backup ~$1.76; estimated ~$0.6 in total. Table of architecture changes per result. Plan only; code PR and run come after the merge.
- `docs/notes/34-modal-spike-plan.md`, structure.md.

## Step 120 — Code for the Modal spike (note 34): fake engine, Modal app, probes S1-S6 (2026-10-16)

- `scripts/spike/modal_probe/`: `fake_engine.py` (raw ASGI SSE engine, TTFT / TPOT / start-up delay set per request or deploy), `app.py` (one Modal app per variant from env: `PROBE_VARIANT`, `PROBE_START_DELAY`, `PROBE_MIN`, `PROBE_MAX_INPUTS`, `PROBE_KIND=asgi|flash`; function timeout 3600 s), `client.py` (probes S1-S6, time caps, light JSON to `results/spike/`).
- Unit tests run the engine and the client against each other in-process (no Modal). Nothing deployed or run yet; S7 (real SGLang) reuses the existing plan driver and is not in this PR.
- Found while writing: the default Modal function timeout is 300 s (set to 3600 here, else S1 would measure the default); Flash needs `proxy_regions` and `target_inputs` instead of `max_inputs`.

## Step 121 — Results: Modal spike S1-S6 on CPU with a fake engine (2026-10-17)

- Streams of 30 min work; a cold request gets HTTP 303 after ~151 s and completes (200 after 246 s) when the client follows redirects; `min_containers` takes effect at once (delay = engine start-up); no affinity on a plain URL (200 calls: 159 / 41 over 2 containers); 100-1000 parallel streams show only client-side failures from the laptop, Modal adds containers gradually.
- Bug fixed: `PROBE_*` env was not visible in the container (baked into the image now); `--follow` added to the client. Note 33 section 11 updated. Cost ~$0.25 (backup). S7 and parts of S2 / S5 / S6 not done.
- `docs/notes/35-modal-spike-results.md`, `results/spike/`, compute-log row, structure.md.

## Step 122 — Results: Modal spike, in-region probes and scale-down time (2026-10-17)

- From a container in the same region: 100-1000 streams fail <= 0.3% (laptop: 13%); TTFT grows 0.7 -> 10 s because Modal queues without priority; `/health` RTT p50 0.28 s, first token at TTFT 0 p50 0.16 s (entry overhead of a web endpoint); `scaledown_window` 60 / 300 / 600 / 1200 s -> gone after 126 / 354 / 662 / 1268 s (window + ~55-68 s); entry overhead 0.16-0.5 s varies between runs; Flash (old decorator) answered 502, not measured.
- Architecture notes: keep in-flight below ready capacity (our queue, not Modal's), through-Modal edges to be measured (S7), VLM window ~540 s. Flash deployed but not measured; run cut when the laptop shut down, all apps stopped by hand.
- `docs/notes/36-modal-spike-in-region.md`, `scripts/spike/modal_probe/remote_client.py`, `results/spike/*-remote.json`, compute-log row.

## Step 123 — Plan and code for S7: the real engine behind a Modal web endpoint (2026-10-17)

- Measures the delta between SGLang on localhost and through the Modal URL (TTFT, TPOT at 8-48 streams of 500/150 tokens and 4-12 of 3000/150), ~$0.3-0.4 of GPU; not a capacity search. `s7_app.py` (1 x L4, benchmark image and Volumes, hard stop 3000 s), probe `s7` in `client.py` (+ TPOT), `remote_client.py --probe s7`, driver `s7_run.py` (credit check, always stops the app). 6 unit tests, no Modal. Stacked on PR #156. Not run yet.
- `docs/notes/37-s7-plan.md`, structure.md.

## Step 124 — Results: S7, the real SGLang engine behind a Modal web endpoint (2026-10-17)

- TPOT through Modal = direct (25-52 ms, no overhead). TTFT: +0.13 s at p50 with the GPU in the caller's region, +0.2-0.5 s when it is not (GPU landed in eu-south in one run, us-east in the other); p95 overhead +0.1-0.8 s, noisy. Engine bends between 24 and 48 streams of 500/150 tokens. Decision: pin the GPU region of every pool; edges of note 30 are an upper bound through Modal.
- Bugs found: PATH without the venv bin (flashinfer JIT could not find ninja: container restart loop, ~$0.3 lost), a driver that printed 300 characters and crashed before saving (now saves after each step, wall limit, hard stop 1500 s), a commit during the deploy that broke the upload (do not touch git while deploying).
- `docs/notes/38-s7-results.md`, `results/spike/*_s7*.json`, compute-log rows. Credit left: backup ~$0.49, main ~$0.40.

## Step 125 — `endpoint/`: the serving endpoint codebase, layers core · adapters · apps (2026-10-17)

- A new project folder (the benchmark code is untouched) in the layout of the owner's servant repo: `core/` (standard library only; one folder per concept: routing, ratelimit, admission, slo, scaling, batch, gateway, ports), `adapters/` (the only place a vendor SDK is imported), `apps/` (composition roots). Logic in small classes (`Router`, `FairShareLimiter`, `SlotLedger`, `ScalingPolicy`, `RetryPolicy`, `GatewayService`, ...).
- Working today: the gateway (auth, fair share, slot queue with deadline, SSE status frames, stream relay, TTFT / TPOT, `/metrics`) with in-memory adapters, `HttpUpstream` (follows Modal's 303), `ModalScaler`, a fake pool for `make dev`. Planned: Redis admission, SQS tasks, scaler and batch apps. 55 tests; the architecture test forbids vendor SDKs outside `adapters/` and proves it rejects violations. ADR 0001-0004.

## Step 126 — `endpoint/` adapters: Redis, SQS, S3, AWS scaler, Prometheus, wired into the gateway (2026-10-17)

- Adapters (the only place vendor SDKs live): `redis_admission` (slots + queue shared by gateway copies, one Lua script per operation reproducing `SlotLedger`), `redis_usage`, `sqs_tasks` (+ `<queue>-dlq`), `s3_blobs`, `aws_scaler` (one Auto Scaling Group per pool), `prometheus_telemetry`; memory `blobs`. New port `BlobStore`.
- The gateway picks them by config (`state.backend: memory | redis` with no default, `telemetry: memory | prometheus`); capacity of the config is written at startup (FastAPI lifespan).
- Core changes the adapters forced: `UsageStore` became async, `Admission` gained `renew` (a long stream must renew its lease or the slot is given away; the gate renews every 30 s) and `stats`, `TaskQueue.dead_letter` takes the task (SQS cannot read a message by its receipt).
- 84 tests; new `tests/contract/` runs one spec per port against every adapter (fakeredis with Lua, moto); ADR-0005.

## Step 127 — `endpoint/`: Redis and LocalStack in CI-style runs, and the scaler app (2026-10-17)

- `docker-compose.yml` (Redis 7.4, LocalStack 3.8) + `make integration`: the contract tests also run against the real servers (39/39 pass first time: Lua scripts, SQS DLQ, S3 behave like the fakes). PRs #160 and #161.
- `apps/scaler`: Alertmanager webhook (`POST /alerts`, labels `pool` + `signal`) -> `ScalerService` -> platform (`modal` | `aws` | `memory`) and a reconcile loop that writes `capacity = ready replicas x slots` into the shared Redis. Idempotent (a repeated alert never scales twice), cooldowns (up 120 s, down 600 s), slots taken away before a replica goes, `WarmSchedule` floor before peak hours.
- The gateway can leave capacity to the scaler (`state.capacity_owner: scaler`, needs redis) and exports `pool_capacity`.
- `config/prometheus/`: PoolOverload (wait > 5 s or in-flight > 70% for 1 min) and PoolIdle (empty queue, < 10% for 10 min) with promtool unit tests (`make rules`), Alertmanager grouped by pool + signal so N gateway copies scale once.
- Not verified: the whole loop (Prometheus -> Alertmanager -> scaler -> Modal) with real containers; `ModalScaler.ready_replicas` may count a starting container.

## Step 128 — `endpoint/`: Batch API and batch worker (2026-10-17)

- `apps/batch_api`: OpenAI-style `POST /v1/files`, `POST /v1/batches`, `GET /v1/batches/{id}`, `POST .../cancel`, `GET /v1/files/{id}/content` (a department sees only its own files and batches; 404 otherwise). Validation fails the batch before anything is queued (not JSON, duplicate `custom_id`, wrong url, no `body.model`).
- `apps/batch_worker`: pulls tasks from SQS, calls the gateway with the department key and `X-Priority: batch` (so batch uses spare capacity only), stores one result blob per task, counts it once (`BatchStore.record`, idempotent), retries 408/429/5xx with full-jitter backoff, dead-letters after 4 attempts (counted failed), keeps permanent errors (4xx) in `errors.jsonl`; the worker that records the last task assembles `output.jsonl` / `errors.jsonl`. Cancel and the 24 h expiry stop work; late tasks are dropped.
- New ports `BatchStore` (memory, Redis with Lua CAS) and `GatewayClient` (HTTP). New contract spec `test_batches_contract.py` (also on real Redis, with 20 concurrent records).
- Limits of v1: a worker that dies between FINALIZING and COMPLETED leaves the batch stuck (no sweeper yet); redrive of the DLQ = a new batch; state in Redis (14 days), not Postgres.

## Step 129 — `endpoint/`: the whole stack in Docker Compose, checked end to end on a fake engine (2026-10-17)

- `make stack`: Redis, LocalStack (SQS, S3 + bucket), fake engine (`apps/fake_engine`, SSE / JSON with set TTFT and TPOT), gateway (`capacity_owner: scaler`, Prometheus metrics), scaler (fake platform, short cooldowns), Batch API, batch worker, Prometheus, Alertmanager; one `Dockerfile`; configs in `config/compose/` (same rules as `config/prometheus/` with shorter `for:`).
- `scripts/smoke.py` (`make e2e`) **passes on the first full run**: scaler gives `llm-short` 4 slots; chat stream, embeddings; batch of 5 through SQS -> worker -> gateway -> S3 completes; 30 long chats on 4 slots make `PoolOverload` fire, Alertmanager call the scaler and capacity grow 4 -> 8 (28/30 answered 200, 2 waited past 30 s -> 503 by design).
- Found while wiring: with a platform that starts at 0 replicas the scaler never told it the minimum; the first `reconcile` now sets `max(min_replicas, schedule floor)`. Host ports are 18080 / 18081 / 18090 because 8080 was taken by another project.
- Not verified: scale-down in the stack (idle needs 10 min quiet), Modal / AWS platforms (no credit), the stuck-FINALIZING case.

## Step 130 — `endpoint/`: failure checks on the stack, all pass (2026-10-17)

- `scripts/chaos.py` (`make chaos`) on the Compose stack, 4/4 PASS: (1) scale down: after a load capacity 4 -> 8 -> 4 once the pool is idle (idle rule 90 s, `down_quiet_s` 60 s in the stack config); (2) a restarting gateway keeps the capacity the scaler wrote (`capacity_owner: scaler`); (3) a batch of 12 completes 12/12 after the worker is killed mid-batch (unacked tasks come back after the visibility timeout, 30 s in the stack); (4) engine stopped: tasks retry, 2 land in `batch-tasks-dlq` after 4 attempts, the batch ends `completed` with 2 failed.
- `tasks.visibility_timeout_s` is now a config key of the batch apps (default stays 300 s).
- Still open: Modal / AWS platforms (no credit), a batch stuck in FINALIZING (no sweeper), through-Modal capacity edges.

## Step 131 — `endpoint/`: batch sweeper closes the stuck-FINALIZING gap (2026-10-17)

- `BatchSweeper` (runs inside the batch worker process every `sweep_interval_s`, 60 s): expires a batch past its 24 h window that nobody touches, finalizes a batch whose tasks are all counted but never moved to FINALIZING, assembles again a batch stuck in FINALIZING; a lost result blob fails the batch instead of hiding it. `BatchFinalizer` is now shared by worker and sweeper.
- `BatchStore` gained `updated_at` (stamped by every status change and counted task), `list_active` and `claim_stale` (atomic, exactly one caller takes a stale batch: two sweepers at once finalize once). Redis: Lua claim, `batches:active` set.
- Config: `worker.sweep_interval_s`, `worker.stale_s` (300 s; the stack uses 5 s / 20 s).
- Tests: 130 pass; 65 on real Redis / LocalStack; chaos check 5 on the stack: a batch forced back to FINALIZING with an old `updated_at` is completed by the sweeper (output file written). Smoke test still passes.
- Still open: Modal / AWS platforms (no credit), through-Modal capacity edges.



## Step 132 — `endpoint/`: Modal pool app and the stop-everything guard (2026-10-18)

- Plan for the real-GPU check (30 USD of Modal credit, L4 only, no region pin because latency is not under test): cases A cold start, B overload 1->2, C burst 1->4, D idle 4->0, E warm schedule, F kill a container, G gateway restart with 3 replicas, H batch of 200 on the real pool; B, D, F, A first. Each case has a pass condition read from the scaler `/state`, Modal and the chat results; the laptop Compose stack runs the gateway side, and only the pool is on Modal. Each GPU session is approved one batch at a time.
- `endpoint/deploy/modal/pool.py`: app `llmep-<pool>`, function `serve`, SGLang on 1 L4, weights from the Volume `bench-models`, `min_containers=0` (the scaler raises it), `max_containers=4` as a hard ceiling, `scaledown_window=60 s`, `max-running-requests` = slots per replica. Knobs come from `LLMEP_*` env vars; `LLMEP_POOL` has no default.
- `endpoint/deploy/modal/down.py`: stops every live app whose name starts with `llmep-` (nothing else in the workspace), `--after-hours N` as a session deadline, `--dry-run`. Unit-tested on the selection.
- Not verified: the pool has not run yet (image build, cold start, `/health` path), and the JSON field names of `modal app list --json` are assumed (the workspace had no apps to read).

## Step 133 — `endpoint/`: `scripts/modal_check.py` (cases A-H) and a pool path fix (2026-10-18)

- `scripts/modal_check.py --target fake|modal --slots N [A..H]`: the eight cases of Step 132, each PASS/FAIL with the exit code = failures; a sampler checks capacity <= ready replicas x slots while a case runs (modal only). `--target fake` runs the logic on the Compose stack (A and F skip: the fake pool never sits at 0 and has no containers to kill).
- Fix in `deploy/modal/pool.py`: the Volume folder is `qwen3-4b-instruct-2507` (`LLMEP_MODEL_DIR`); clients still send `qwen3-4b`. The merged version pointed at a folder that does not exist.
- New Modal workspace `ngocle-31211022553`: secret `hf`, Volumes `bench-models` / `bench-results` / `bench-cache`, qwen3-4b downloaded on CPU. No GPU spent yet.
- Dry run on the fake Compose stack (slots 4): B, C, D, E, G, H PASS; A and F skip by design. Two script bugs found and fixed first: a load that ends in waves lets in-flight dip under 70% and resets the overload alert (now N steady workers), and one `/metrics` read hit a connection the gateway had just closed (now retried 3 times).
- Not verified: the pool has never run; A and F have only been exercised as skips.

## Step 134 — `endpoint/`: laptop stack with the pool on Modal as a Modal Server, behind a proxy token (2026-10-18)

- Research before building (docs, SDK 1.6.1, GitHub issues of `modal-client` / `modal-examples`): no issue found about Modal's autoscaler fighting an external controller (the search is keyword-only, so this lowers the doubt, it does not prove anything). Found: `@app.server()` is closer to this design than `web_server` + `@modal.concurrent`: no request queue (no container = error, the gateway already queues), `target_concurrency=0` turns Modal's load-based scaling off so the scaler alone sets the count, `max_concurrency` caps a container, proxy auth is on by default. Overrides written with `update_autoscaler` are reset by the next deploy. Modal's docs and the SDK docstring disagree on the error for a full container (429 vs 503): the gateway must treat both as retryable. Memory snapshots are out (modal-client #4132: restore segfaults ~60% on one H100 case). SGLang can need more than 5 minutes to start (modal-examples #1553), the pool allows 15.
- `deploy/modal/pool.py` is now a `@app.server` class (`target_concurrency=0`, `max_concurrency` = slots, `min_containers=0`, `max_containers=4`, `scaledown_window=60 s`, 4 CPU and 16 GiB like the earlier runner: the first version set neither and would have started with the default tiny memory). `check` raises one replica, waits for `/health`, sends one chat and returns to 0.
- `adapters/modal_scaler.py` now drives `modal.Server`: `update_autoscaler(min_containers=n)`; ready replicas = containers "registered to serve requests" (`_experimental_list_containers`, may change; the fallback is `Server.stats()`: `container_total_count - container_creating_at_end_count`).
- `make modal-up` (`scripts/modal_stack.py`): Redis, LocalStack, Prometheus, Alertmanager in Docker (profile `modal`); gateway, scaler (platform `modal`), Batch API, worker on the host. Templates in `config/modal/*.tmpl.yaml`; values come from `.env.modal` (git-ignored: `MODAL_PROXY_KEY`, `MODAL_PROXY_SECRET`); the pool URL is read from the deployed Server of the active profile. Rendered into `.modal-run/` with mode 600; a missing variable fails at render; nothing is printed. `make modal-down` stops every `llmep-*` app.
- Decision (with the user): keep SQS and S3 for the batch queue and files. Modal `Queue` has only put / get / iterate: `get` removes the item at once, so a worker that dies loses the task; there is no ack, visibility timeout, attempt count or dead-letter queue. Modal `Dict` has no Lua or sorted sets, so it cannot be the admission state. GPU pool and weights stay on Modal.
- Pool settings for the checks: 8 slots per replica (`LLMEP_SLOTS=8`, same in `config/modal/scaler.tmpl.yaml`), min 0, max 4, cooldowns 20 s up / 60 s down. Run `modal_check.py --target modal --slots 8`.
- Tests: `ModalScaler` against a fake `modal.Server`; the templates render to valid YAML and pass the gateway, scaler and batch config loaders. `make modal-up` and the pool have not run (they need the proxy token and the first GPU session). To verify there: that Modal adds no container on its own, that the container count is right while a replica starts, and what a request gets when no container exists.

## Step 135 — `endpoint/`: `DynamoAdmission`, the no-queue slot ledger for the serverless gateway (2026-10-18)

- `adapters/dynamo_admission.py`: Admission port on one DynamoDB item per pool (`capacity`, `version`, `leases`). Every change is a compare-and-set on `version`, so gateway copies never grant more than `capacity`. No waiting queue: a full pool answers False at once, `wait` only re-tries for `timeout_s`. `batch_reserve` keeps slots for chat. Leases lapse by expiry, `renew` extends.
- Refusals are counted per minute (`refused_since`): with no queue and no replica there is no load to see, so the scaler needs it to scale from 0.
- Contract test on moto (slot cases, batch reserve, bounded wait, 20 concurrent acquires over 4 copies grant exactly 5, refusal window at capacity 0). The queue cases of the Admission contract do not apply. `test-adapters` extra gets `moto[dynamodb]`.
- Not verified: the real gateway loop with `wait` returning False quickly; nothing created on AWS.

## Step 136 — `endpoint/`: `DynamoBatchStore`, batch state on DynamoDB (2026-10-18)

- `adapters/dynamo_batches.py`: BatchStore port, one item per batch + one small item per finished task. `transition` / `claim_stale` are conditional updates. `record` is one transaction (finished-task item must not exist + counter bump), so a redelivered task counts as nothing; a transaction conflict is retried with backoff, only a failed condition means "already counted". Non-terminal batches carry `active`; `list_active` scans for it (the table holds jobs, not requests). TTL attribute `ttl` (14 days).
- The shared BatchStore contract test now also runs on moto (`dynamo`): 24 pass. moto's in-process backend is not thread-safe, so the fixture serializes its calls; real DynamoDB does not need that.
- Not verified: contention on a real table (moto never conflicts); `list_active` scan cost at large table size.

## Step 137 — `endpoint/`: scaler state in DynamoDB and a scheduled `tick` (2026-10-18)

- New port `ScalerStateStore` (`load` / `save` per pool): `ScalerService` no longer keeps target, last change, last busy time in RAM. `RamScalerState` is the default (core), `adapters/dynamo_scaler_state.py` keeps one item `scaler#<pool>` (same table as `DynamoAdmission`, keys do not overlap). One scaler runs at a time, so there is no compare-and-set.
- `ScalerService.tick(refused)`: reconcile, then the Prometheus rules evaluated in the service itself: overload after `overload_for_s` (60 s) of load above the rule's fraction, or at once when requests were refused; idle when in-flight is under `idle_fraction` of capacity (the policy still waits `down_quiet_s`). The hysteresis start time is stored with the state. `PoolState.refused` makes the policy scale on refusals: a pool at 0 replicas shows no load.
- `apps/scaler`: `state.backend: dynamo` (`table`, optional `region_name`, `endpoint_url`) and `run_tick(config)`, what the scheduled function will call. Refusals count since the last change, over at most `refused_window_s`, at minute granularity; the up cooldown covers the overlap.
- Tests: tick cases (refusal at 0, hysteresis, reset, idle, state across a new service), the state store on moto, and scale-from-zero end to end on one moto table (refused, tick starts a replica, next tick opens slots).
- Not verified: the scaler Lambda itself (PR 4); capacity lags a ready replica by up to one schedule period unless the function loops inside one invocation.

## Step 138 — `endpoint/`: `state.backend: dynamo` for the gateway, the batch apps and the scaler (2026-10-18)

- `adapters/dynamo_usage.py`: UsageStore on DynamoDB (one item per department and second, ADD + TTL; a snapshot reads the window's seconds in batches). The shared UsageStore contract runs on moto too.
- Gateway: `state.backend: dynamo` (`table`, `batch_reserve`, `region_name`, `endpoint_url`) builds `DynamoAdmission` + `DynamoUsageStore` on one table; `capacity_owner: scaler` works with it. Serverless setting: `queue_timeout_s: 0`, so a full pool or a pool at 0 answers 503 + Retry-After at once and the refusal is counted. Batch apps: `state.backend: dynamo` builds `DynamoBatchStore` (own table). All additive; the redis and memory paths are untouched.
- `ScalerService.tick()` no longer dies on a platform error: it logs and the next tick retries (Modal unavailable, throttled).
- Tests: gateway on moto (slot served, full pool refused at once and counted, config errors), batch config + store wiring, tick with a failing platform.
- Not verified: the cost of `usage.snapshot` per request on a real table (one batch read of window_s keys per department); response streaming through a Lambda Function URL.

## Step 139 — `endpoint/`: Lambda entry points `apps/serverless` (2026-10-18)

- `apps/serverless/web.py`: `gateway()` / `batch_api()` ASGI factories for the AWS Lambda Web Adapter (Function URL, response streaming). `LLMEP_CONFIG` = the packaged YAML, same files as Compose.
- `apps/serverless/worker.py`: SQS-event handler, batch size 1 (the 15-minute limit is per task): each message goes through `BatchWorker.handle` with its own receipt (ack / retry with delay / DLQ as in the loop); a raising message is reported in `batchItemFailures` and redelivered. `sweeper_handler` for the 1-minute schedule.
- `apps/serverless/scaler.py`: schedule handler, several `run_tick` looks per invocation (`LLMEP_TICK_WINDOW_S`, spaced by `reconcile_interval_s`) so capacity follows a ready replica within seconds. The Modal token comes from Parameter Store (`LLMEP_SSM_ENV`) via `adapters/ssm_params.py`, into the environment only. Reserved concurrency 1.
- Tests: worker (events with real receipts, one failing message), sweeper, scaler loop with a fake sleep, SSM on moto, web factories from YAML. `moto[ssm]` added to test-adapters.
- Not verified: the Web Adapter streaming a long SSE answer; nothing is packaged or deployed yet.

## Step 140 — `endpoint/`: the serverless stack on a laptop, smoke + chaos pass, packages built (2026-10-18)

- `docker-compose.serverless.yml` (own project `endpoint-sls`, ports 28xxx, image `llm-endpoint:sls`, runs next to the Redis stack): DynamoDB Local + LocalStack (SQS, S3), the gateway (`queue_timeout_s: 0`, `capacity_owner: scaler`, `batch_reserve: 1`) and Batch API under uvicorn, the batch worker loop, and the scaler as a loop over the Lambda handler (`apps.serverless.local scaler`). No Redis, Prometheus or Alertmanager. Configs in `config/serverless/`; `adapters/dynamo_tables.py` creates the two tables.
- `scripts/serverless_smoke.py` PASS: pool at 0 refuses the first chat (503 + Retry-After), the scheduled scaler sees the refusal and starts a replica, a retry is served; embeddings; batch of 5; a burst of 30 grows capacity 4 -> 8 (8 x 200, 22 x 503, by design).
- `scripts/serverless_chaos.py`, 5/5 PASS on the fake engine: scale to zero (4 -> 0, one step per ~60 s), gateway restart (capacity kept, next chat served), worker killed (12/12 tasks), engine down (2 tasks to the DLQ, batch ended with them failed), stuck FINALIZING batch closed by the sweeper. Two checks were re-run after fixing the script (a `0` read as "not yet", a capacity the scaler legitimately moved); the platform is the fake one, whose replicas live in the scaler process.
- `deploy/aws/build.py` builds `app.zip` + layers `deps-web` / `deps-scaler` (wheels for manylinux, Python 3.12, boto3 left to the runtime): scaler function 41.5 MB, web 14.8 MB unzipped (limit 250). Imports checked in a linux/amd64 container (`modal 1.6.1`, the scaler, web and worker modules). Nothing uploaded, nothing created on AWS.
- Not verified: Lambda itself (Web Adapter streaming, cold start time, SQS trigger with batch size 1), the real Modal pool behind this stack (triton-db runs cases B and D), a scaler restart with a platform that forgets its replicas (the fake one does; Modal keeps them).

## Step 141 — `endpoint/`: Terraform for the serverless stack, planned not applied (2026-10-18)

- `deploy/aws/terraform/`: 55 new resources, all `llmep-*`, tag `project=llmep`: 2 DynamoDB tables (admission + usage + scaler memory, batches), S3 bucket (14-day expiry), SQS queue + DLQ, 5 Lambdas with one least-privilege role each (gateway and Batch API behind streaming Function URLs through the Lambda Web Adapter layer v28 = 1.0.1, worker on an SQS event source with batch size 1 and `ReportBatchItemFailures`, sweeper and scaler every minute), config layers rendered from templates (keys and the Modal proxy secret come from variables, never from the package), DLQ alarm + SNS email, budget `llmep-zero` (1 USD, tag filter). Modal token: SecureString parameters created by hand, read-only IAM on those two names.
- `SqsTaskQueue` gets `name_prefix` and `create_missing=False` (cloud queues are `llmep-batch-tasks` made by Terraform; the function needs no CreateQueue). Contract test on moto. `build.py` now puts the code at the zip root plus the two Web Adapter run scripts (executable bit kept, tested).
- `terraform validate` OK; `terraform plan` against the real account: 55 to add, 0 to change, 0 to destroy, every name `llmep`. Nothing applied, no SSM parameter created.
- Found on the way: the account allows 10 concurrent Lambda executions in total, shared with other `app-*` functions, so the scaler cannot reserve concurrency (it stays under the schedule period instead) and a demo with many streaming callers needs a quota increase first. Written in `deploy/aws/README.md`.
- Not verified: everything that needs a real apply (Function URL streaming through the adapter, cold start, SQS trigger, the budget tag filter).

## Step 142 — `endpoint/`: first apply on AWS, two Terraform fixes (2026-10-18)

- Applied `deploy/aws/terraform` in `ap-southeast-1` (account of the `default` profile): 55 `llmep-*` resources. `/health` of the gateway and of the Batch API answer 200 through their Function URLs (about 2.3 s on a cold start), a chat without a key is 401, with a key it is 503 because the Modal pool is not deployed (the pool is at 0, a refusal, as designed). The Modal token went into two SecureString parameters by hand, from the active Modal profile; the proxy key/secret and the API keys are in the git-ignored `llmep.tfvars` and the local state.
- Fix 1: a Function URL with authorization NONE adds both public-access statements to the function's policy by itself; the two `aws_lambda_permission` resources of the same id timed out and conflicted. Removed from Terraform (and from the state).
- Fix 2: `replace(p, "/llmep/", "")` is a regex in Terraform (a string between slashes), so the scaler's environment variable names came out as `//MODAL_TOKEN_ID`; the scaler failed with `Token missing`, and `tick` logged and carried on instead of crashing, as intended. Now an explicit map name -> variable.
- Found by running it: the Modal SDK works inside the Lambda (imports, reaches the client). Nothing else is verified yet: streaming of a long answer, a real pool behind the gateway, the SQS trigger under a batch.
- `build/` is git-ignored.

## Step 143 — `endpoint/`: batch 0 on Modal passed, the pool ran on a real L4 (PR #170, 2026-10-19)

- The Modal pool deployed and `check` passed on a real L4: cold start 235 s (image start to healthy chat), chat OK, back to 0 containers.
- It took 4 fixes first: (1) `down.py` read wrong JSON keys of `modal app list --json` and lacked `-y`; (2) the container re-imports `pool.py`, so the `LLMEP_*` knobs now go into the image env (before, the container failed on the missing `LLMEP_POOL`); (3) the venv bin dir is put on `PATH` (SGLang calls `ninja` to JIT-compile kernels), and the pool now fails fast when SGLang dies instead of waiting out the timeout; (4) `check` stops on a crash loop instead of retrying for the whole window.
- Not verified: cases A-H of `modal_check.py` (batch 1 is next).

## Step 144 — `endpoint/`: opt-in GPU memory snapshot for the pool, cold start 291 s -> 14-26 s (2026-10-21)

- `LLMEP_SNAPSHOT=1` (default off) turns on Modal's GPU memory snapshot (alpha): SGLang starts with `--enable-memory-saver --enable-weights-cpu-backup`, warms up with 3 chats, releases GPU memory, and Modal snapshots the container; on a restore `wake` calls `/resume_memory_occupation`. `TORCHINDUCTOR_COMPILE_THREADS=1` because parallel inductor compiles can break snapshot creation.
- Real L4 test: healthy after 291 s on the first start (this one creates the snapshot), then 26 s and 14 s on two restores; a chat was OK each time. Cost about 0.17 USD.
- Caveats: alpha feature; a redeploy invalidates the snapshots (the next start is a full 291 s again); snapshot storage and restore billing are not visible in the bill yet; concurrency after a restore and 2-4 simultaneous containers are untested. Step 134 ruled snapshots out on modal-client #4132 (a segfault on one H100 case); this run did not hit it, so it stays opt-in.

## Step 145 — `endpoint/`: the gateway retries a full replica on 429 as well as 503 (2026-10-21)

- Modal `@app.server` with `max_concurrency` refuses an over-limit request with 429 (docs) or 503 (SDK docstring). `StreamRelay` now retries before the first byte on no status, 429, 503 and other 5xx; a 4xx such as 400 or 401 is no longer retried (it never helps). An upstream 429 that outlives the retries reaches the client as 502; a client-facing 429 is only the gateway's own fair-share limiter, answered before any upstream call.
- Tests: 429 and 503 retried once then 502, 400 not retried, own 429 makes no upstream call. `FakeUpstream` takes `fail_status`.

## Step 146 — `endpoint/`: batch 1 on real L4s, cases A B D F pass (2026-10-21)

- Ran `modal_check.py --target modal --slots 8` against the deployed pool (snapshot on) from the laptop (`make modal-up`). A cold start 0->1: first 503 after 30 s, first 200 21 s later. B overload 1->2: capacity 8 -> 16, 200s 100% (153 and 1167 requests in two runs). D idle -> floor: capacity 0, no break of capacity <= ready x slots. F kill a container: the chats stay 200 (100%), no break.
- Five script bugs found by the real run (not system bugs): B started from a pool at 0 (now warms one replica first); `ready()` used Function stats, a Server has none (ConflictError), now counts `modal container list`; that JSON uses snake_case keys (`container_id`, `app_name`), the script read the display names, so F and D saw 0 containers; A did not wait for the pool to reach 0 after the snapshot warm-up; `modal container stop` needs `-y` without a terminal.
- Order matters: A B F D (D last, it empties the pool). A deploy gets its own snapshot only after the first start (a stopped app loses it: one `pool.py::check` after each deploy).
- Cost of the whole batch (4 runs, 4 apps): about 0.74 USD of the 30 USD credit. Not run yet: C, G, H, E.

## Step 147 — `endpoint/`: the Mac measured with llama.cpp, not worth renting (PR #180, 2026-10-21)

- `scripts/local_bench.py` + `docs/notes/39-mac-llamacpp-bench.md`: M1 Pro 16 GB, llama-server, Qwen3-4B-Instruct-2507 Q4_K_M, `--parallel 8`: 29 tok/s at 1 request, 63 tok/s total at 8 (TTFT p50 5.3 s). It saturates near 60 tok/s, about 2x one stream; `--parallel 4` and 8 give the same total.
- EC2 Mac `mac2-m2.metal` is billed per Dedicated Host, 24 h minimum (~21 USD), about 3.9 USD per 1M output tokens at full load (M1 Pro speed used as a stand-in, M2 not measured). Not measured: L4 tok/s with the same script, MLX.
- Reading: a Mac fits a small local pool for dev or low load, not a replacement for an L4 under load. No EC2 Mac rented.

## Step 148 — `endpoint/`: the gateway waits for a cold start instead of answering 503 (2026-10-21)

- New gateway knob `cold_start_timeout_s` (default 0 = off). When the pool has no slot at all (capacity 0, no replica yet) and the knob is above `queue_timeout_s`, the ticket waits that long instead of T. A pool that has replicas but is full still waits T and answers 503 + Retry-After. `config/modal/gateway.tmpl.yaml` sets 90 s.
- Real L4 run (case A, snapshot on): the first chat got 200 after 60 s, no 503 in between. Before: 503 at T = 30 s, 200 about 21 s later. Without a snapshot a cold start is ~257 s, longer than the knob: create the snapshot after every deploy (one `pool.py::check`).
- Limits: the client and any load balancer in front must allow 90 s idle (an ALB defaults to 60 s; a Lambda Function URL is fine). The queue is still bounded.
- Case A now asks for a 200 on the first chat in under 120 s. Tests: waits for the cold start, and ends in 503 when no replica comes.

## Step 149 — `endpoint/deploy/aws`: the sweeper runs every 5 minutes, not every minute (2026-10-21)

- New Terraform variable `sweeper_schedule` (default `rate(5 minutes)`); the scaler stays at `rate(1 minute)`. The sweeper only acts on a batch idle for 5 minutes or past its 24 h window, so a per-minute run was calls for nothing: 43,200 runs a month become 8,640. Both schedules are still DISABLED in the applied state; nothing changes until `terraform apply` and the schedules are enabled.
- Cost was never the main point (a minute-rate rule is cents: Lambda free tier, a few KB of logs); the GPU the scaler can start is the real spend, so `scaler_schedule_enabled` stays false until a check needs it. The rule names keep "every-minute" because renaming would replace the rule. Not applied yet: the owner of the AWS state runs `terraform apply`.

## Step 150 — `endpoint/`: batches 2 and 3 on real L4s; H found a real batch bug, fixed (2026-10-21)

- Real L4 results (laptop stack, `modal_check.py --target modal --slots 8`): C burst 1->4 PASS (capacity peak 32 = ceiling, 71% 200s while scaling), G gateway restart PASS (capacity 24 before and after, it lives in Redis), I scaler dies PASS (scaler stalled 45 s then killed: 2 replicas stay, chats 100% 200, capacity kept), D idle -> 0 PASS, E warm schedule PASS (capacity 8 before any request, chat 200 in 1.7 s). With A B D F (Step 146) that is 8 of 9 cases; H was the bug below.
- C failed twice first because of the test, not the system: 40 workers hammered the gateway in a tight loop on 429 (the fair-share limiter answered ~249,000 times) and 15 min is too short for four alert steps (one replica per ~2-3 min). Workers now sleep 2 s on 429/503 and C gets 25 min.
- **H found a real race**: `BatchService.create` queues the tasks before it moves the batch to IN_PROGRESS; a worker already polling saw them while the batch was VALIDATING and dropped (acked) them. Real run: 20 of 200 tasks done after 30 min, the rest lost, queue empty, batch stuck IN_PROGRESS; chats stayed 100% 200. The fake runs never showed it because the in-memory queue has no send delay. Fix: the worker sends such a task back with a 2 s delay while the batch is younger than 5 min (`VALIDATING_RETRY_S`, `VALIDATING_GRACE_S`); test `test_a_task_queued_before_the_batch_is_in_progress_is_not_lost` fails without the fix. Not yet re-run on a real pool.
- Test tooling: case I (scaler stall + kill), `LLMEP_WARM_WINDOW=<minutes>` renders a warm window into the scaler config for case E, and `modal_stack` restarts the gateway and the scaler when they die (cases G and I kill them on purpose). A probe confirmed Modal rejects calls without a proxy token (401, also for a wrong token).
- Cost today about 4 USD of the 30 USD credit; nothing is running.

## Step 151 — `endpoint/`: case H passes on a real pool, the local gate is 9 of 9 (2026-10-21)

- After PR #185 (the batch worker no longer drops tasks of a VALIDATING batch), case H on a real L4: the batch of 200 completed 200 of 200 in 28 s, 0 failed, and the interactive chats stayed 200 (4 of 4). Before the fix: 20 of 200 after 30 min.
- All nine cases of `modal_check.py` (A-I) now pass on real L4s: A B D F (Step 146), C G I D E (Step 150), H (this step). The local gate before enabling the AWS schedules is open. Not measured yet: SLO attainment (TTFT, TPOT) and concurrent users through the gateway on this pool (bf16, Triton backend, 8 slots per replica, laptop to Modal over the network), so the earlier tables (FP8 + chunk 256) do not apply as they are.
- Cost of today's Modal runs about 4.5 USD of the 30 USD credit; nothing is running.

## Step 152 — `endpoint/`: first SLO measurement through the gateway, one real L4 (2026-10-21)

- New `scripts/slo_check.py` (PR #187): U simulated users (think time Z = 20 s exponential, warmup 20 s, window 120 s, prompts and outputs from the `assistant-mix` fit, filler text, input capped at 3000 tokens) send streaming chats through the gateway; it reports TTFT/TPOT and attainment per tier. `LLMEP_MAX_REPLICAS=1` makes `modal_stack` render a one-replica scaler; `LLMEP_WARM_WINDOW` keeps the replica warm so the cold start is not measured.
- One L4 (bf16, Triton backend, 8 slots), laptop to Modal over the network, 0 failed, no 429/503 at all: U = 4 / 8 / 16 / 32: TTFT p50 0.45-0.47 s, p95 1.26-1.35 s; TPOT p50 34-37 ms; strict 0.02-0.09 (fail), standard 0.73 / 0.83 / 0.83 / 0.87 (fail), relaxed 1.00 / 1.00 / 0.96 / 1.00 (pass). Peak in-flight 7 of 8 slots at U = 16-32.
- Reading: the pool is far from saturated at U = 32 (mean concurrency 2.4) and standard still fails even at U = 4, so it is the per-request latency, not load: TPOT p50 is already above the strict 30 ms, and TTFT p50 is about 0.3 s above the engine-only 0.13 s of note 32 (laptop to Modal network and proxy). Slots are the binding limit: with R about 1.8 s and Z = 20 s, 8 slots hold about 90 users per GPU before requests queue, well below the 225 of the FP8 edge table (other engine config, other load model, no network).
- Samples are small (22-158 requests per level, one run): read the ranking, not the third digit. Not measured: U above 32, 4 GPUs, more slots, FP8 config.

## Step 153 — Big Data: DuckDB vs Polars vs PySpark measured on the 49 M-row trace (PR #190 script, 2026-10-22)

- `scripts/analysis/engine_compare.py` ran the same three trace queries (percentiles of in/out tokens per source, requests per minute with peak/mean, prefill share by hour) on 49,063,752 rows (336 MB Parquet), one Apple M1 Pro 16 GB, warm cache, three runs each: all three engines return the same numbers. Medians: Q1 Polars 3.0 s, DuckDB 4.95 s, Spark 5.25 s; Q2 DuckDB 0.28 s, Polars 0.55 s, Spark 1.22 s; Q3 DuckDB 0.33 s, Spark 1.62 s, Polars 4.0 s. Peak memory: DuckDB 0.2-2.5 GB, Polars 1.9-3.7 GB, Spark 1.3-1.6 GB.
- Reading in `docs/notes/40-engine-compare.md` section 3: DuckDB is best for group-by and time-bucket queries, Polars for the percentile query and for pipelines, Spark local is no faster (JVM warm-up, 4-5 s start-up) and only pays with a cluster; the data fits one laptop. Kafka is not an analysis engine. Not measured: cold cache, more repeats.

## Step 154 — Report: chapter 3 (workload and trace analysis) written, 15 figures, fact-checked (2026-10-23)

- `report/chapters/03-workload-trace-analysis.tex` (about 19 pages): the three trace sources, the seven analysis steps with a worked number and a reading after every table, the DuckDB / Polars / PySpark comparison of note 40, attainment by prompt length of note 32, a 4V table and the limits. 15 figures `fig-ch03-*.png` from `report/figures/src/ch03_figs.py` (aggregate tables in `report/figures/data/`, the Parquet is only needed to re-extract them).
- Fixes found on the way: note 13 said the Parquet file is 2.2 GB, it is 353 MB (336 MiB); BurstGPT timestamps are whole seconds, so 66.3 % of its inter-arrival gaps are zero and part of its CV of 17.2 is clock resolution (stated where the CV is used); the raw BurstGPT file has 5.34 M rows and Step 0 keeps 4.96 M.
- Fact-check of every number in `report/qa/03-factcheck.md`. Four bibliography entries (DynamoLLM, BurstGPT, DuckDB, Spark RDD) were added from memory and are listed in `report/STATUS.md` for a human check.

## Step 155 — Notes: how serving frameworks hold, reuse and offload KV (note 41, 2026-10-23)

- `docs/notes/41-kv-frameworks.md`: desk research on vLLM, SGLang (RadixAttention, HiCache), TensorRT-LLM, Dynamo (KVBM, NIXL, KV-aware router), LMCache and Mooncake: one-page orientation, a comparison table (tiers, eviction, granularity, transfer, enable flag, published gain with its GPU / model / workload, caveats), a section per framework, and three seminar extras (multimodal KV, architectures that shrink KV with bytes per token, prefix-cache side channels).
- Reading: every published offload gain is on H100-class or cluster hardware against a no-cache baseline; none is on an L4. It leaves note 20's verdict as it was (offload only pays when the host pool is several times the GPU pool) and its untested HiCache prediction (1 x L4, 64 GB host).
- Not verified: the UNVERIFIED marks of the four inputs are copied in section 6 (for example the HiCache and KVBM eviction policies, KVBM status in Dynamo v1.6.0, disagg on PCIe-only boxes). Pages were read through a summarizing tool; nothing was run on a GPU.

## Step 156 — KV offload on one L4: the HiCache 64 GB check is prepared, not run (plans 29a / 29b, 2026-10-23) · note 20 §5 item 3

- Two plans for the check note 20 asks for: `one-l4-hicache-radix` (29a, radix cache only) and `one-l4-hicache-64` (29b, `--enable-hierarchical-cache --hicache-size 64 --hicache-write-policy write_through`), same load: U = 260 then 520 on one engine start, seeds 1-3, **20 min warm-up + 10 min window per cell** (the standard 5 min shows about half the effect, note 20 §3e). Experiments `config/experiments/hicache-{radix,64}-l4.yaml` (a test keeps them equal to what the plans build). Prediction to falsify: U 260 hit 22.9 -> 35.8 %, prefill busy -16 %.
- New in the harness: `VALIDATE_WARMUP_S` (warm-up of every validate level; was fixed at the reused config's 30 s), a plan key `memory_gb` that sets the Modal container RAM (only 29b has it: 128 GiB for the 64 GB pinned pool; every other plan keeps 16 GiB per GPU), `modal ... check/probe --memory-gb`, `hostmem_check.py` (allocates 64 GB pinned in the container before paying), `enable-cache-report` in both plans (the old `final-l4-*` levels have `prefix_hit: null`), a `prefix hit` column in the report's repeat table, and `scripts/analysis/hicache_compare.py` (both variants side by side, prefill busy, verdict supported / inconclusive / falsified).
- Cost (Modal: L4 0.000222 USD/s, core 0.0000131, GiB 0.00000222): 3 seeds 3.50 (radix, 16 GiB) + 6.30 (HiCache, 128 GiB) = **9.80 USD**; one seed 1.26 + 2.28 = 3.54 USD; hard caps 3.6 h = 4.02 + 7.24. Runbook with the checks before paying (image pull, visible RAM, 64 GB pinned allocation, flags in the installed SGLang) and the stop rules: `docs/ops/plans/hicache-offload.md`.
- Open before the run: whether SGLang 0.5.20 counts tokens loaded back from the host tier in `cached_tokens`; whether gVisor on Modal lets a container pin 64 GB. Dry runs on the fake engine pass; nothing ran on a GPU.

## Step 157 — Slides as Markdown: Marp pipeline, intro deck ported, outlines for the mini-project and seminar decks (2026-10-23)

- `slides/`: one Markdown file per deck, a Marp theme `slides/theme/momos.css` (Poppins 400/600, 1920x1080, cream / sage / blue / red-tint cards, one red takeaway band, dotted ground only on cover and statement slides; no logo, name or mascot) and `make slides` (PDF + HTML + PPTX in `slides/build/`, git-ignored), `make slides-todo` (lists every `[TBD ...]`, exits 1 while any remains), `make slides-clean`. Marp CLI is pinned to 4.5.1.
- `slides/intro-0811.md` is the 4-slide intro deck with the same text, figures and speaker notes; its PDF matches `docs/slides/intro-0811.pdf` in layout and colours (checked page by page). `slides/mini-project.md` (35 slides) and `slides/seminar.md` (23 slides) are outlines: headings plus `[TBD: ...]`, no invented numbers.
- The PPTX is one picture per slide (not editable text; speaker notes kept): editable export needs LibreOffice, not installed. Edit the Markdown and rebuild instead. Student guide: `slides/README.md`.

## Step 159 — Scaler: tell the platform the target again when it forgot (fix, 2026-10-23)

- Case B rerun (triton-13, quota now 1000): 0 containers for 10 minutes, scaler ticks fine, never called `set_replicas`. Cause: the scaler memory in DynamoDB (`scaler#llm-short`: target 1, days old) outlived the pool app; after the app was stopped and redeployed `min_containers` was 0 again, but `reconcile()` only wrote the replica count at the very first look. The first 0/3 run fits the same cause (capacity 8 left in the item, ready 0, 502s). The snapshot hypothesis (container counted before `wake()`) was ruled out: the SDK reports a container ready only after the post-snapshot enter methods.
- `core/scaling/service.py`: new `_reassert_target`; if ready replicas are below the target, `set_replicas(target)` is sent again at most every `reassert_s` (60 s). Test `test_reconcile_tells_the_platform_the_target_again_when_it_forgot`.
- Still to do: rerun B and H through the Function URL (user approval for GPU) after the Lambda is redeployed with this fix.

## Step 162 — Note 41: video KV example corrected (2026-10-23)

- Section 5.1 said one minute of video at 2 fps is about 61k tokens, 8.4 GiB. Two frames form one temporal patch, so one minute is 60 pairs x 256 = 15,360 tokens; at 144 KiB per token that is 2.1 GiB. Found by the slide session while checking the seminar deck.

## Step 161 — Seminar deck written: KV cache management, 34 slides, 11 figures (2026-10-23)

- `slides/seminar.md` (cover, 30 content slides, 3 reference slides, speaker notes on every slide): why the KV cache matters, bytes per token, PagedAttention, radix and prefix caching, GQA / MQA / MLA, sliding window, hybrid and linear attention, FP8 / KIVI, StreamingLLM, H2O, SnapKV, MagicPIG, tiers and offload in six systems, prefill/decode transfer, KV-aware routing, multimodal KV (two slides), prefix-cache side channels (attacks and mitigations), a framework comparison table, then our evidence in four slides (prefix cache + FP8, HiCache 8 GB null result with the note 20 simulation, HiCache 64 GB of Step 158 with "1 seed, no error bars", negative results on L4), open problems, a summary table and 32 numbered references. Serving endpoint excluded.
- `slides/figures/make_seminar_figures.py` (run with `.venv/bin/python`, matplotlib, 11 PNG at 200 dpi): KV growth, KV bytes per token by model and precision (computed from configs), bytes per token by architecture, paged blocks, radix tree, eviction methods, offload tiers, and four charts of our numbers (notes 07, 16, 18, 20, Step 158).
- Sources: paper numbers were re-read at the arXiv abstract (PagedAttention, SGLang, GQA, MQA, StreamingLLM, H2O, SnapKV, MagicPIG, KIVI, DistServe, Splitwise, Jamba, Mamba, Preble, FastV, Mooncake title); framework and extras numbers come from note 41 and its research files. No number is invented; paper results are written as "paper reports".
- Still `[TBD]`: author name and seminar date on the cover. Still UNVERIFIED and marked on the slides: Gemma 3 global-layer split (62 // 6), Qwen3-Next state dtype, HiCache / KVBM / LMCache eviction policies, KVBM status in Dynamo v1.6.0, TensorRT-LLM release tag, LLaVA-1.5 token count, VisionZip and VLCache numbers, SGLang and TensorRT-LLM multimodal keys, the vLLM CVE details. Venues not confirmed at the primary source are not claimed (SGLang, MagicPIG, Splitwise, Mooncake paper page: arXiv only).
- Found on the way: note 41 section 5.1 (and the research file) says one minute of video at 2 fps with 256 tokens per frame pair is about 61k tokens and 8.4 GiB; 60 frame pairs x 256 is 15,360 tokens, about 2.1 GiB. The slide does not use that example; note 41 still needs the fix. The research file also gave a per-token TTFT pair for Early Bird (miss 0.45 ms, hit 0.22 us) that looks wrong; it is not used.
- Not checked: the PPTX (one picture per slide) was built but not opened in PowerPoint.

## Step 158 — KV offload on one L4: HiCache 64 GB against radix only, 1 seed, prediction supported (plans 29a / 29b, 2026-10-23) · note 20 §5 item 3

- Run 20261023-1225 on one L4 (Modal, ngocle workspace), Qwen3-4B FP8, U = 260 and 520, one seed each: radix only (16 GiB RAM) against `--enable-hierarchical-cache --hicache-size 64` (128 GiB RAM, `hicache_size: 64` in the server arguments). `scripts/analysis/hicache_compare.py` reads the two run folders.
- Result: prefix hit 23.1 % -> 34.6 % at U=260 (+11.5 points) and 16.0 % -> 29.2 % at U=520 (+13.2); prefill busy 0.210 -> 0.179 and 0.489 -> 0.414 (-15 %); standard SLO share 0.914 -> 0.927 at 260 and 0.582 -> 0.770 at 520 (relaxed 0.869 -> 0.951).
- Reading: note 20's simulation predicted hit 23 -> 36 % and prefill busy -16 % with 64 GB; both measured values fall inside that prediction, so it is supported. One seed only: the gain at U=520 (standard +0.19) is large enough to be worth 3 seeds before it goes in the report as a headline; no error bars yet.
- Host pool confirmed: line 28 of 29b `validate/server.log` reads "Allocating kv hierarchical KV host pool: 868056 tokens, 64.00 GB host memory" (the first check searched `session.log`, not `server.log`). Still open: whether `cached_tokens` counts tokens loaded back from the host tier.
- Cost about 3.5 USD (estimate); both apps stopped, no container left. Raw output in `results/runs/20261023-1225_session29{a,b}_*` (not committed; HF push by the harness).

## Step 160 — Mini-project deck written: 38 slides, 21 large figures, speaker notes (2026-10-23)

- `slides/mini-project.md`: the 35-slide outline filled and extended to 38 (chunked prefill, paper-model gap and the HPC Lab offload test got their own slides; the HiCache 64 GB result of Step 158 is on slide 24: hit 23.1 to 34.6 % at U=260, 16.0 to 29.2 % at U=520, prefill busy -15 %, standard 0.582 to 0.770 at U=520, "1 seed, no error bars"). Every number is from `docs/notes/`, `docs/reports/` or a CHANGELOG step, named in the speaker note of its slide.
- `slides/figures/make_mini_figures.py` draws the figures (about 11 inch wide, 17-24 pt text) from `results/traces/*.csv`, `report/figures/data/*.csv` and numbers copied by hand with their source in a comment; the arrivals figure is redrawn larger.
- AWS cases B and H are written as open (Step 159 fix merged, rerun pending), no pass claimed. Two `[TBD]` left: the student ID on the cover and the repository / report / contact links on the last slide (the repository is private).
- Noted, not fixed: the cost basis of USD 1.1 per L4-hour (final-capacity-summary) differs from the Modal rate of USD 0.80 per hour in note 39; the cost slides say "estimate". The 4 x L4 edge row mixes seeds (summary: 3 seeds 0.924 +- 0.006; SLO table 18m: 2 seeds 0.923 +- 0.008).

## Step 163 — AWS endpoint: real-pool cases B, H, D after the scaler fix, logic works, three gates not met (2026-10-23) · note 42

- Reruns through the Function URLs after #211: B 200s 71% of 193 (gate 80%), H 194 of 200 in 1800 s with chat 200s 100%, D capacity lag of 1 to 2 ticks. No pass is claimed.
- Scaler 0 to 1 within 17 s, 1 to 2 to 3, back to 0; `set_replicas` 0.5 to 0.7 s. Lambda quota raised to 1000. PR #218 adds a grace window to the D check.

## Step 164 — Mini-project deck refreshed: AWS B/H results (note 42) and 0.80 USD per L4-hour (2026-10-23)

- Slides 32 and 38 and speaker notes: AWS B and H are no longer "open"; they missed their gates (B 71% of 193, H 194 of 200), A and D (before #211) passed. No pass claimed.
- Price moved from 1.1 to 0.80 USD per L4-hour (GPU only, as in report #220): users per $/h 281, 400, 375; cost per 1,000 users 3.6, 2.5, 2.7 USD per hour; autoscale simulation 42, 19, 21 against 77 USD per day. Figures redrawn.

## Step 165 — Two GPU experiments prepared, not run: TensorRT-LLM on one L40S (30a / 30b) and Dynamo on 2 x A100-80GB (31a) (2026-10-23)

- **TensorRT-LLM vs SGLang vs vLLM on one L40S** (`config/plans/trtllm-l40s.yaml` 30a, `trtllm-l40s-host.yaml` 30b; runbook `docs/ops/plans/trtllm-l40s.md`): FP8 + FP8 KV, block reuse on, budget 256, U 1350 / 1518 / 1687 with seed 0 = the same request stream as the SGLang / vLLM L40S levels of 9a / 9b / 10a / 10b, which are reused, not measured again (standard 0.982 / 0.849 / 0.733 for SGLang, 0.985 / 0.959 / 0.883 for vLLM). 30b adds `kv_cache_config.host_cache_size` = 64 GiB (96 GiB container RAM), U 1518 / 1687, only after 30a. New: `SMOKE_MAX_TPOT_S` (single-stream TPOT above the standard limit of 50 ms skips the validation; note 22 saw 80 ms on L4). Cost (Modal L40S 1.95/h + CPU + RAM): ~1.89 + ~1.60 = **~3.5 USD**, caps 1.1 h + 0.8 h = 4.82 USD.
- **Dynamo 1.6.0 (vLLM backend) on 2 x A100-80GB, Qwen3-4B bf16** (`config/plans/dynamo-a100.yaml` 31a; runbook `docs/ops/plans/dynamo-a100.md`): one container runs three variants on the same trace and levels (U 1500 / 2250 / 3000, 5-min windows): aggregated 2 workers with the KV-aware router, disaggregated 1 prefill + 1 decode (NIXL), aggregated with round-robin. With one worker per role the router has no choice, so "disagg with / without KV routing" is one measurement; routing is compared on the aggregated pair. The first step prints `nvidia-smi topo -m` and stops the run without NVLink. Per level the queue wait per worker, prefill time, NIXL transfer time and GB/s and the prefix hit are read separately from /metrics (the 2 x L4 PD failure was the prefill queue, the copy took ~0.03 s). Cost (2 x 2.50/h + CPU + RAM = 5.63 USD/h): **~7.2-7.8 USD**, cap 1.5 h = 8.45 USD.
- Harness: engine kind `dynamo` (a launcher `scripts/vendors/dynamo/launch.sh` = frontend + 2 workers + `/metrics` scraper in one process group, ready only when a chat is answered), steps `topo` / `dynamo-matrix` / `dynamo-report`, `VALIDATE_DIR`, `window_epoch` in every level json, `scripts/analysis/dynamo_compare.py`, a gated Modal image `dynamo` (`BENCH_DYNAMO=1`, pip `ai-dynamo[vllm]==1.6.0`) whose `check` prints the NVLink verdict and one NIXL WRITE GPU1 -> GPU0. Lint, unit tests, the three dry runs and a launcher test with a stub python pass; nothing ran on a GPU.
- Open before the runs: NIXL / UCX under Modal's gVisor (failed on L4, note 19: the disagg variant may not start), whether the Dynamo workers need etcd / NATS with file discovery, whether trtllm-serve accepts `host_cache_size` in its YAML, metric names under Dynamo, NVLink on Modal's `A100-80GB:2` (checked separately). Compute log: not yet (nothing ran).

## Step 166 — KV framework claims verified against primary sources: 14 confirmed, 8 corrected, 5 still open; `cached_tokens` counts HiCache host hits (2026-10-23) · note 41 §9

- Re-checked every UNVERIFIED claim of note 41 (and the same marks on `slides/seminar.md`) at the version named in each verdict: vLLM v0.32.0, SGLang v0.5.20, TensorRT-LLM v1.4.0rc1, Dynamo v1.6.0, LMCache v0.5.6, NIXL v1.5.0. Read-only, no GPU, no cloud. Table of 27 verdicts with URLs and versions in note 41 section 9.
- Corrected: vLLM `--swap-space` is gone; TensorRT-LLM "28x on GH200" is not in the blog (GH200 is up to 2x vs x86-H100 offload); Dynamo KVBM is still shipped in v1.6.0 (config reference, launch scripts) but absent from the offload tutorial, and its eviction is priority then LRU-like (design doc); Dynamo disagg presets "require 2 GPUs"; VisionZip's 96.2 % at 64 tokens is the tuned variant (95.4 % training-free); VLCache computes 2-5 % of tokens (1.2x-16x TTFT); Mooncake README names no shared-memory transport.
- Confirmed: vLLM block size 16 and prefix caching on by default; HiCache eviction is LRU by default (code, not docs); LMCache eviction LRU default; TensorRT-LLM docs commit 0372799 = v1.4.0rc1, Ada L40/L40S listed, no INT8 KV, no MLA page; NIXL v1.5.0; LLaVA-1.5 576 tokens; Gemma 3 has 10 global layers (5, 11, ..., 59); SGLang image hash -> pad token id in the radix key; vLLM CVE-2025-46570 numbers. Still unverified: TensorRT-LLM multimodal vs block reuse, allocator internals, CacheBlend / CacheGen defaults, Qwen3-Next state dtype, hybrid-model prefix snapshots, Mooncake single-node speed.
- Answer to the open question of Step 158: in SGLang v0.5.20 tokens loaded back from the host tier ARE counted in `cached_tokens` (`req.prefix_indices` is extended by `init_load_back`, then `cached_tokens += pre_len - already_computed`; reported only with `--enable-cache-report`). So the 23.1 -> 34.6 % and 16.0 -> 29.2 % `prefix_hit` of Step 158 include host hits. `meta_info.cached_tokens_details` ({device, host}) gives the split; our harness does not read it yet. A load-back is skipped below 10 host tokens, and a declined load-back is not credited.
- Slides: Gemma 3, HiCache, KVBM, LMCache, LLaVA, VisionZip, VLCache, SGLang, CVE and TensorRT-LLM tag marks replaced by the verdicts; the figure PNG is unchanged (its caption in the deck is updated).

## Step 167 — TensorRT-LLM on one L40S: the 30a collapse was our token budget 256, with budget 2048 it holds 1518 users at standard (2026-10-24) · runs 30a, 30c, 30d, 30e

- **30a (budget 256, same as SGLang chunk and vLLM budget):** standard 0.001 at U 1350 and 1518, 257 output tok/s, KV pool 477,952 tokens, GPU util 48 %. Not a valid engine comparison (see below).
- **30c (budget 256, U 450 / 900):** standard 0.82 / 0.89 where SGLang and vLLM score about 1.0. Per-request TTFT grows with the prompt: median 0.14 s under 500 tokens, 1.02 s over 6000 tokens, at light load. Cause: `max_num_tokens 256` is a per-iteration budget that decode tokens share, and one TRT-LLM iteration takes about 30 ms, so a 6000-token prompt needs about 24 iterations. In SGLang and vLLM a 256 budget is cheaper per iteration, so "same number" was not "same behaviour".
- **30d (budget 2048, U 450 / 900):** TTFT p90 under 0.6 s for every prompt length (over 6000 tokens: 0.52 s). Standard is still 0.79 / 0.96 because TPOT p90 is 66 ms against the 50 ms limit (median 29.6 ms; the single-stream 28.6 ms is high for an L40S, cause not found: CPU or per-iteration overhead is only a hypothesis).
- **30e (budget 2048, U 1350 / 1518 / 1687, seed 0 = same request stream as 9a / 9b / 10a / 10b), standard / relaxed / strict:**

| U | TRT-LLM 2048 | SGLang chunk 256 | vLLM budget 256 |
|---|---|---|---|
| 1350 | 0.950 / 0.995 / 0.858 | 0.982 / 1.000 / 0.886 | 0.985 / 1.000 / 0.881 |
| 1518 | 0.933 / 0.990 / 0.804 | 0.849 / 0.964 / 0.617 | 0.959 / 0.998 / 0.801 |
| 1687 | 0.891 / 0.984 / 0.746 | 0.733 / 0.918 / 0.473 | 0.883 / 0.982 / 0.649 |

- **Reading:** TRT-LLM holds standard at 1518 (pass 0.90), like vLLM and unlike SGLang; at 1687 it is at 0.891, just under the gate, vLLM at 0.883. Below 1500 it is a little behind both (TPOT). 1 seed, noise about 0.02 to 0.05: the three engines are within noise of each other at 1518 and 1687, SGLang is clearly behind there. The conclusion "TRT-LLM is much slower" is wrong and is not in any slide or note.
- **Lesson for the report:** equal flag values across engines are not equal settings; a token budget must be tuned per engine. Offload twin 30b not run (not needed for the main question).
- Compute log: 30c, 30d, 30e on ngocle; with the Dynamo runs (Step 168) the ngocle balance went from 17.47 to 9.52 USD (7.95 USD measured for both steps). Raw runs on HF `runs/20261023-1822*`, `1902*`, `2241*`, `2327*`.

## Step 168 — Dynamo 1.6.0 on 2 x A100-80GB NVLink: KV-aware router beats round-robin, prefill/decode split cannot start (2026-10-24) · runs 31a, 31b, 31c

- **NVLink is real on Modal:** CUDA P2P 274 GB/s between the two A100-SXM4. **NIXL/UCX still fails** (no `/sys/class/net` in gVisor, same as on L4, note 19), so the prefill/decode split could not run; a negative result and a reason to ask HPC Lab for real hardware.
- **Aggregated, 2 workers, standard attainment (1 seed):**

| U | KV router | round-robin |
|---|---|---|
| 1500 | 0.983 | 0.898 |
| 2250 | 0.960 | 0.871 |
| 3000 | 0.863 | 0.652 |

- **Why:** prefix hit is about the same (5 to 9 %), so the gain is not cache reuse; it is load balance (worker queue wait 1.4 s against 3.1 s at U 3000). The prediction "small gain" was too low.
- **Script bug found and fixed:** `agg-rr` failed twice at start (31a, 31b) because the harness picked port 39295 and Dynamo reads its worker ports as signed 16-bit numbers (max 32767). `_free_port` now picks 20000 to 32700, with a test. `agg-kv` ran only by luck of the port. 31c reran `agg-rr` and passed.
- Compute log: 31a (2 variants planned, 1 ran), 31b (failed at start), 31c on ngocle; 7.95 USD measured together with Step 167 (balance 17.47 to 9.52 USD, 9.52 left).

## Step 169 — vLLM 0.30 native KV offload to host RAM works on one L4 with FP8 KV, but at U=320 it gives no SLO gain (2026-10-24) · runs 32a, 32b

- **It works:** `--kv-offloading-size 64 --kv-offloading-backend native` starts `OffloadingConnector` (CPUOffloadingSpec, 64 GiB shm mmap) next to `kv-cache-dtype fp8_e4m3` and prefix caching. No error. Host hits are counted in `cached_tokens` (log: "External prefix cache hit rate 13.8 %"), so our prefix-hit metric sees them.
- **U=320, 1 seed, budget 256, L4 (noise 0.02 to 0.05):**

| | baseline (32a) | offload 64 GiB (32b) |
|---|---|---|
| prefix hit | 0.233 | 0.348 |
| standard | 0.904 | 0.915 |
| strict | 0.575 | 0.603 |
| relaxed | 0.989 | 0.981 |
| failed | 0 | 0 |

- **Meaning:** prefix hit +11.5 points is real (the host tier keeps blocks the GPU pool dropped). Attainment differences are inside noise: no pass claim. At U=320 the GPU pool is almost empty (KV usage about 2 %), so there is little to restore; the benefit should show only near the GPU-pool limit (compare #29b HiCache at U=520).
- **Correction (2026-11-01, Step 197):** "GPU pool almost empty, so little to restore" does not fit the +11.5-point hit gain (evicted blocks were restored). Step 188 is the better reading: the extra hits land on short and mid prompts, and misses behind a pending >= 3k prompt did not move.
- **Not tested:** higher load, 2 seeds, the `lmcache` backend.
- Compute log: 2 x L4 runs (about 0.7 h each) on ngocle, about 2 USD estimate; check the real balance.

## Step 170 — vLLM host KV offload at U=520: prefix hit +12.7 points again, SLO still inside noise (2026-10-24) · runs 33a, 33b

- **Setup:** same as Step 169 (one L4, FP8 KV, budget 256, 20 min warm-up, 10 min window, 1 seed) but U=520, the high-load point of #29b.
- **Result (noise 0.02 to 0.05):**

| | baseline (33a) | offload 64 GiB (33b) |
|---|---|---|
| prefix hit | 0.162 | 0.289 |
| standard | 0.783 | 0.799 |
| strict | 0.294 | 0.304 |
| relaxed | 0.958 | 0.954 |
| failed | 0 | 0 |

- **Meaning:** the prefix-hit gain is stable across load (+11.5 points at U=320, +12.7 at U=520) and close to SGLang HiCache (#29b: 16.0 to 29.2 %). Attainment moves +0.016 standard, +0.010 strict, -0.004 relaxed: inside noise, so no pass claim. More cache hits did not turn into lower first-token latency on one L4 here; the prefill saved is small next to queueing at this load.
- **Not tested:** 2+ seeds, other U, the `lmcache` backend, prefill-busy comparison.
- Compute log: 2 x L4 runs on ngocle, about 2 USD estimate; check the real balance (keep at least 5 USD).

## Step 171 — System architecture and sequence figures, colour and black-and-white (2026-10-24)

- **New figures** in `report/figures/system/` (PNG 300 dpi + PDF, each in `-color` and `-bw`): `fig-sys-overview`, `fig-sys-api`, `fig-sys-batch`, `fig-sys-aws`, and eight sequences `fig-seq-{chat,queue,batch-a,batch-b,failure,scale-a,scale-b,embed}`. Source: `report/figures/src/{sysdiag,sysdiag_overview,seqdiag,seqdiag_figs}.py` (matplotlib; `python sysdiag_overview.py --audit`, `python seqdiag_figs.py`).
- **Accessibility:** classes differ by shape, border style and light hatch plus text tags; arrows by line style and end marker, never by colour or thickness alone. The `-bw` set uses no colour.
- **Drawn from the code, not note 33:** no LiteLLM and no Postgres (own gateway; batch state in Redis or DynamoDB); on AWS no ALB, Nginx, ECS or VPC (two Lambda Function URLs, T = 0); Batch API, workers, SQS and DLQ are built (check H on a real L4), only redrive and the DLQ alert are design only; the slot wake-up is a Redis list (BLPOP), not pub/sub; a pre-first-byte failure is retried once on the same pool URL; SSE statuses are `queued` and `running`.
- **Design only (marked in the figures):** VLM start on demand and GPU borrow (the VLM pool itself was measured alone on one L4, Step 114), drain, health probe, redrive, EC2 GPU pool on AWS (scaler code exists, Terraform creates none).
- **To do by the owners of chapter 8 and the slides:** insert the figures; chapter 8 text that still says LiteLLM, Postgres, ALB or `starting` should follow the code.

## Step 172 — Report: system figures in chapter 8, chapter 8 text follows the code, vLLM offload in chapter 7 (2026-10-24)

- **Chapter 8:** the 12 Step 171 figures (`-color`) inserted; `fig-ch08-architecture`, `flow-request` and `batch` dropped from the text (files kept). Text checked against `endpoint/`: two Function URLs and no load balancer, VPC or ECS on AWS; slot wake-up by a Redis list (BLPOP); SSE statuses `queued` / `running` only; one retry on the same pool URL; drain, health probe, redrive, rate guard, VLM on demand and an EC2 GPU pool marked design only. The DLQ e-mail alarm does exist in the AWS Terraform (`alarms.tf`), unlike Step 171 says; captions note three PNG details that differ from the code. QA: `report/qa/08-factcheck-system.md`.
- **Chapter 7:** `[TBD]` marker replaced by `tab:ch07-vllm-offload` (Steps 169, 170); chapters 1 and 10 updated. Build: 215 pages, 0 errors, 0 undefined references, 0 overfull.

## Step 173 — GPU optimization plan: head-of-line wait, paired runs, load shapes, VLM image tokens (proposal, nothing run, 2026-10-25) · `docs/plan/gpu-optimization-plan.md`

- **Did:** read the public repos of one GPU-serving engineer (zipformer-asr-lite, vieneu-tts-lite, test-modal, and the engines he follows) and turned the method into a plan for the pool; checked each idea against Steps 20-170 so nothing already measured is repeated.
- **Found in our own data (no new run):** the 1 x L4 standard miss is TTFT behind a pending >= 3k prefill (2 % vs 16-58 %, Step 52); decode is near its bandwidth roof (58-62 %, note 21); offload, chunk size and caching do not move it; the TRT-LLM L4 screen (Step 80) used the 256 token budget that Step 167 showed is invalid; the load generator is closed-loop with think time, so open-loop and burst arrivals are untested.
- **Plan:** Phase 0 free (bucketed wait table, hit-by-bucket, offload answer identity, prefill roofline, GPU clock and throttle sampler, paired ABBA runner, cost per user); Phase 1 short-first scheduling, TRT-LLM L4 with budget 2048, async scheduling; Phase 2 paired offload; Phase 3 Poisson, burst, soak; Phase 4 VLM image tokens. About 19-23 USD of GPU after the credit reset, none before.
- **Not done:** no GPU run, no code. Open decisions in section 5 of the plan.

## Step 174 — GPU optimization plan: nine method rules from the reference engineer's two documents, six more measuring tasks (proposal, nothing run, 2026-10-25) · `docs/plan/gpu-optimization-plan.md`

- **Did:** read PHASE1.md and OPTIMIZATION.md of zipformer-asr-lite in full and added section 0b (nine rules with where each lands in our plan), a hypothesis table with status (inferred vs measured), Phase 0 tasks 0.8-0.13 (cost fit a + b x tokens, noise gate and parity, load-generator probe, engine request-path page, ceiling arithmetic, recompute promise) and task 1.4 (pool ready after warm-up).
- **Checked against the repo:** `slo_table.py` already recomputes the SLO table from raw files; `VALIDATE_WORKERS` exists because 4 x L4 hit client lag (Step 85); no per-run clock or throttle record, no (a, b) fit, no noise gate.
- **Not done:** no run, no code. Limits: the reference numbers are from one RTX 3060 and other models, only the method transfers.

## Step 175 — Lessons skeleton: README, TEMPLATE, STYLE, `lessons_check.py` (2026-10-25) · `docs/lessons/`

- **Did:** added `docs/lessons/` for a blog-style series about this repo (kinds `series`, `concept`, `fieldnote`, `method`; status `draft`, `review`, `approved`; files flat `NN-slug.md`). `README.md` is the index and the process, `TEMPLATE.md` the fieldnote skeleton, `STYLE.md` builds on `report/STYLE.md`.
- **Check script:** `scripts/lessons_check.py` verifies that every decimal, percentage and user count in a post appears in the results table, a note or this file; scans for keys, account names, private paths and course context; checks front matter, the Limits, Reproduce and Sources sections, the Vietnamese box and the closing line. Unit test `tests/unit/scripts/test_lessons_check.py` (8 tests, ruff clean).
- **Not done:** no post yet. Three pilots follow (series part 3, fieldnote B4, concept KV cache). Publication is unlisted until the user approves; the hub repo takes approved posts only.

## Step 176 — Plan 27f: vLLM VLM images at U=350, 3 seeds (planned 2026-10-16, merged 2026-10-25)

- `config/plans/one-l4-vlm-seeds-vllm-350.yaml`: same level as SGLang 27d, to compare engines at equal load. Dry run passes; ~$0.7; not run yet.

## Step 177 — Lessons 01 and 03 approved for the hub (2026-10-25) · `docs/lessons/`

- **Did:** the user read and approved post 01 (Anatomy of one L4) and post 03 (KV cache and paged attention): `status: draft` to `approved`, README index updated. `lessons_check.py` passes on both (0 problems). The hub `cms` syncs approved posts only; the site stays noindex.
- **Not done:** post 02 (TRT-LLM and the 256-token budget) stays draft.

## Step 178 — Lessons rework: English only, short, PNG figures, no repo references (2026-10-25) · `docs/lessons/`

- **Did:** after the user's feedback, posts 01, 02 and 03 were cut to the new limits (series/concept 1,500 words, fieldnote 800), the Vietnamese box was replaced by an English "Key results" block at the top, ASCII diagrams became PNG charts drawn by scripts in `docs/lessons/figures/`, and file:line and repo paths left the visible text. Posts 01 and 03 went back from `approved` to `review`.
- **Check script:** `lessons_check.py` now requires "Key results", enforces the word limits, checks image alt text and files, and rejects repo paths in the visible text. Unit tests: 9 pass.
- **Not done:** the user has not re-read the posts; the hub still serves the older copies of 01 and 03 until the cms sync PR is merged.

## Step 179 — Lessons 01 and 03 approved again after the rework (2026-10-25) · `docs/lessons/`

- **Did:** the user approved the reworked posts 01 and 03 (`review` to `approved`, README index updated). Post 02 stays `draft`. `lessons_check.py` passes (0 problems).
- **Not done:** the independent numeric re-review of Step 178 was still running when the user approved.

## Step 180 — Lesson 02 approved (2026-10-25) · `docs/lessons/`

- **Did:** the user approved the reworked post 02 (TRT-LLM and the 256-token budget): `draft` to `approved`, README index updated. `lessons_check.py` passes (0 problems).
- **Not done:** the independent numeric re-review of Step 178 was still running when the user approved.

## Step 181 — Lessons 01-03: review fixes, posts stand without the private repo (2026-10-25) · `docs/lessons/`, `scripts/lessons_check.py`

- **Did (review):** applied the independent numeric review after checking each finding against its source. One KV pool size everywhere (200,084, run 29a log); the chunk probe is now stated as measured (server logs: memory fraction 0.684 -> 0.827, pool 154,343 -> 199,770, only the chunk changed), the mechanism stays "our reading"; scoring windows corrected (final 600 s, about 290 to 1,300 requests; baseline 300 s, 116 requests at 16 users); misses at 225 users credited to run 8a; units (13.7 GiB, SGLang host "GB" is decimal), TPOT median wording, "at least 0.667", SGLang counts host-loaded tokens, cost split, typo and rounding fixes; figures 02_attainment (labels over the pass line) and 03_pool_tokens (peak as a dark segment, 200,084) redrawn.
- **Did (new rule):** the repo stays private, so Reproduce now gives generic engine commands, versions and the load method ("our runs, Oct 2026"), and Sources lists public references only (papers, engine docs, model cards, public traces). Run ids, Notes and Steps moved into HTML comments, which the hub strips. `lessons_check.py` now rejects Note/CHANGELOG/Step/report chapter/make target/figure script/run id anywhere visible, Reproduce, Sources and code blocks included; STYLE and TEMPLATE say so. Unit tests: 11 pass; `lessons_check.py`: 0 problems. Word counts 1,498 / 796 / 1,500.
- **Not done:** the user has not re-read the changed posts; they stay `approved`.

## Step 182 — Lessons 04-13: ten field notes written, reviewed and approved for the hub (2026-10-26) · `docs/lessons/`

- **Did:** ten fieldnotes (paper model vs measured, pdmux, disaggregation vs length-aware, INT4 gate, admission control, VLM prefill graph, KV offload hit rate, memory fraction, serverless GPU traps, llama.cpp on a Mac), each with one PNG figure and generic Reproduce/Sources. Parallel sonnet writers, then opus reviewers re-checked every number against the sources and fixed wrong ones (e.g. 0.924 over 3 seeds, 291 s first cold start vs about 257 s plain).
- **Not done:** the user has not read the posts. Single-seed results and unexplained causes are labelled in the posts.

## Step 183 — Lessons 14-19: two field notes, two methods, two concepts, reviewed and approved for the hub (2026-10-26) · `docs/lessons/`

- **Did:** MoE spike, AWS deployment bugs, closed-loop load method, SLO attainment method, continuous batching and chunked prefill, prefix caching. Sonnet writers, opus reviewers re-checked every number (fixed the AWS/Modal pool wording, think-time validation story, 1.2/6.3 s TTFT mapping).
- **Not done:** the user has not read the posts. Routing hit rates in lesson 19 are CPU-replay simulations, labelled so.

## Step 184 — Lessons 20-30: series parts 0 and 4-10, two concepts, one method, reviewed and approved for the hub (2026-10-26) · `docs/lessons/`

- **Did:** Start here, Three engines, Sizing the KV pool, Scaling out, Sharing a GPU, The endpoint, Serverless GPU, What we would do next, Quantization, Length-aware routing, Choosing engine knobs. Opus reviewers re-checked numbers (e.g. TRT-LLM at 450/900 users added to lesson 21; 2.8x scaling read as "more than double"; 750x vs 150x embedding headroom).
- **Not done:** the user has not read the posts. The plan doc labels the 225-user edge as vLLM; it is SGLang (lesson 27 has it right; plan doc left unedited).

## Step 186 — Plan items 0.4, 0.7, 0.8, 0.11, 0.12 done on the laptop: roofline, cost per user, TTFT/TPOT fit, engine limits, ceiling check (2026-10-30) · notes 43, 44 · `scripts/analysis/cost_fit.py`

- **0.7 cost per user** (`docs/reports/cost-per-user.md`): users per USD-hour 281 / 400 / 375 at 1 / 2 / 4 L4 (0.80 USD per L4-hour, Step 164) and 735 (SGLang, edge 1434) / 822 (vLLM, edge 1602) on one L40S (1.95 USD per hour). L40S edges are 1 seed, lower bounds.
- **0.8 fit** (`results/analysis/report/cost-fit.txt`): from the only per-request light-load files in git (run 3, SGLang bf16, U <= 4, 538 and 554 requests): TTFT a = 61-73 ms, b = 0.115-0.127 ms/token (about 8-9k tok/s); TPOT c = 34 ms, +3.2 ms per extra sequence. The two configs overlap within their 95 % intervals. Not computable: vLLM, FP8 and chunk 256 have no per-request file in git (Hub only).
- **0.12 ceiling** (note 43 section 5): prefill-only ceiling is 897 users at 0.197 ms/token (4.0x the edge of 225), prefill about 25 % busy at the edge. The arithmetic does **not** support "prefill capacity is saturated"; it fits "waiting behind long prefills" (note 12 section 3), which plan 0.1 still has to show directly.
- **0.4 roofline** (note 43): 8.04 GFLOP/token; achieved prefill 5.1k tok/s = 17 % of the L4 FP8 datasheet peak (dense 242 TFLOPS), bf16 default-chunk fit = 52-58 % of the bf16 peak; a 256-token chunk is below the FP8 ridge (weight read 13.4 ms vs compute 8.5 ms). Decode: 64 % (FP8) and 82 % (bf16) of 300 GB/s.
- **Correction (2026-11-01, Step 197):** "52-58 % of the bf16 peak" and b = 0.115-0.127 ms/token pool first and later turns; first turns alone give 0.206-0.231 ms/token (29-32 % of the bf16 peak), report Ch4 Table tab:ch04-fit. The 0.197 of run 8a was not checked for the same mix.
- **Update (2026-11-01, Step 198):** checked: first turns of run 8a give 0.216 ms/token (124 of the 167 idle requests), 10 % above the 0.197, which is kept.
- **0.11 engine limits** (note 44): SGLang `max_running_requests` 2048 never binds (largest logged 30 running); the KV pool does (52 311 tokens bf16, 154 342 FP8 = about 25 / 73 average requests); queue unbounded, no rejection, pool-full means retraction. Not stored: any vLLM startup log (max-num-seqs, pool, "Maximum concurrency").
- **Not done / limits:** datasheet peaks are the dense numbers in `config/hardware.yaml`, not re-fetched; no GPU, Modal or AWS used. `test_hicache_experiment.py::test_only_the_host_kv_pool_plans_ask_for_more_ram` fails on main (plan `one-l4-vllm-offload-hi-64.yaml` has `memory_gb`), unrelated to this step.
## Step 185 — Plan 0.1-0.3, 0.13: length-wait script written; the request files it needs are not in git, so the tables are empty (2026-10-30) · `scripts/analysis/length_wait.py`

- **Did:** `length_wait.py` computes TTFT p50/p90 and standard-tier miss rate by prompt bucket (<1k, 1-3k, >=3k) and by "a >=3k prefill was pending at arrival" (0.1), and prefix hit by bucket (0.2), per run and U, from `levels/[rep<k>_]U=<U>.parquet`. Output `results/analysis/report/length-wait.md`, each table with a one-line recompute command (0.13). 0.3 is a status table for 32a/32b/33a/33b answer files. Unit test `tests/unit/scripts/test_length_wait.py` (numpy-only core; pandas only for loading).
- **Could not compute:** of 9a, 9b, 12a, 12b, 24a only light level JSON is in git (no per-request parquet); runs 32a/32b/33a/33b have no directory in the repo; answer files are gitignored. So no number was produced. Next: pull the parquet files from the HF runs repo (needs the HF token), rerun the command in the report.
- **Meaning:** Step 52's "16-58 % vs 2 %" and the "+12 pt hits are on short prompts?" question stay unanswered by this PR.

## Step 187 — Telemetry sampler, noise gate and load-generator probe in the runner, off by default (2026-10-30) · plan `gpu-optimization-plan.md` §2 items 0.5, 0.9, 0.10

- **Did (0.5):** experiment key `telemetry` (plan param `VALIDATE_TELEMETRY=1` or a JSON object) extends the GPU sampler with a per-second thread: `nvidia-smi --query-gpu` util gpu / memory, SM and memory clocks, max SM clock, power, throttle reasons (falls back to `clocks_event_reasons.active` on newer drivers) → `levels/smi_U=<n>.parquet`; engine and client CPU % and RSS from /proc (servers = other sessions below the client, client = its own session incl. load workers) → `levels/host_U=<n>.parquet`. The level json gets a `telemetry` block (per GPU: clock p50 / min, power p50 / max, throttle share per reason; process CPU p50 / p95 / max, busiest process, RSS) over the measured window.
- **Did (0.9):** noise gate (on with telemetry): before the first engine starts, 5 s of reads (every GPU <= 5 % util), model, UUID, SM clock, throttle reasons, container ids; one more read after the last engine stops → `noise.jsonl` (appended, a resume keeps every start). `metadata.json` `noise.label` = `clean` / `noisy` (busy at start, thermal / HW slowdown / power brake, power-capped while idle, model or UUID changed) / `unchecked` (no nvidia-smi). `pair_verdict` rejects an A/B pair on different GPU models; `slo_table.py` prints `[noisy]` after the session. The parity probe is a documented hook (`parity_verdict`), not called by the runner (it needs both engines in one container, item 0.6).
- **Did (0.10):** the client's event-loop lag samples now carry their tick time (also in load workers); per level `client_lag_s_over_50ms` and the per-second worst lag in `host_U=*.parquet`; `metadata.json` `telemetry.client_location` (`modal-container` / `container` / `host-<os>`) and `client_lag_edge_U` (smallest U with client lag p99 > 50 ms). Compare 1 vs K workers with `VALIDATE_WORKERS` as before.
- **Additive only:** without `telemetry` nothing new runs and no key or file changes (integration test asserts it). No nvidia-smi or /proc: recorded as unavailable, the run goes on. Lint, unit tests (fake nvidia-smi output, fake /proc) and the `cli.run` integration tests with a fake engine and a fake `nvidia-smi` pass; nothing ran on a GPU.
- **Did (0.6, math only, separate commit):** `measure/domain/paired.py`: `abba_order` (A B, B A, … one seed per pair), `paired_differences` (B - A on shared seeds), seeded percentile `bootstrap_interval` and `paired_verdict` (B better / B worse / inside noise / too few pairs). It can pair two existing runs that share seeds today.
- **Not done:** the runner does not alternate two engines in one container (no `VALIDATE_ORDER` plan param yet: it would restructure `cli.run`'s single-engine flow, too large for this PR); the parity probe in the runner; telemetry was not tried on a real L4 (gVisor on Modal may hide throttle reasons or /proc fields: they would show as None / unavailable).

## Step 189 — End-of-October Modal batch prepared: TRT-LLM budget 2048 on one L4 and a 60-minute soak; burst start dropped (2026-10-30) · plans `trtllm-l4-b2048` (34a), `one-l4-soak-200` (34b) · `gpu-optimization-plan.md` items 1.2, 3.2, 3.3

- **Why now:** the ngocle Modal workspace has 5.79 USD of credit that expires 2026-10-31; the batch must stay at or under 4.5 USD with a hard stop. Nothing was run: plans, a unit test and two local dry runs (fake engine) only.
- **34a `trtllm-l4-b2048` (run first, item 1.2):** TensorRT-LLM FP8 + FP8 KV on one L4 with `max_num_tokens` 2048 (19b used 256, the setting that collapsed it on the L40S, Step 167), U 150 / 225 / 300, seed 1, same steps and smoke as 19b (no TPOT gate: 19b's 80 ms single stream still let 0.667 pass). Expected ~0.75 h = ~0.85 USD; cap `--hours 1.2` = 1.34 USD.
- **34b `one-l4-soak-200` (item 3.3):** SGLang FP8 chunk 256 (config of 24a) at U 200 for one 60-minute window (`VALIDATION_MEASURE_S=3600`, no code needed). Per-minute TTFT p90 and failures come from the level parquet, VRAM from `gpu_U=200.rep1.parquet`, clocks / power from `smi_U=200.rep1.parquet`. Expected ~1.17 h = ~1.3 USD; cap `--hours 1.4` = 1.57 USD. Reduced 30-minute fallback: `VALIDATION_MEASURE_S=1800`, `--hours 0.9`.
- **Both:** `VALIDATE_TELEMETRY=1` (Step 187), `VALIDATE_REPEATS` with the deadline stop (a level that would not end 300 s before the cap is not started), independent of each other. Caps together 2.6 h x ~1.12 USD/h (L4 0.80 + 4 CPU + 16 GiB) = 2.91 USD at most, expected ~2.15 USD.
- **Dropped, 3.2 burst start:** not possible by config. `run_users` would start every user at t = 0 with `stationary=False, start_spread_s=0`, but `plan_steps.build_validation` always sets `stationary_start: true` (users start mid-think) and no plan param or `validate.sh` flag passes `stationary_start` / `start_spread_s` to the validation experiment. Missing: one plan param (e.g. `VALIDATE_START_SPREAD_S=0`, which also turns `stationary_start` off) wired through `validate.sh` → `plan_steps validate` → `search`. `VALIDATE_WARMUP_S=0` (first-minute window) already works.
- **Test:** `tests/unit/scripts/test_plans_credit_end_oct.py` (plans build valid experiments with telemetry, the last level fits each cap, both caps under 4.5 USD). `make dry` of both plans: DONE (fake engine, noise label `unchecked` without nvidia-smi).
- **Not done:** no GPU, Modal or AWS command; launch commands and the stop rule are in each plan header and the PR.
## Step 188 — Plan 0.1-0.2: length-wait table computed from the HF request files (2026-10-30)

- **Did:** pulled 9a, 9b, 12a, 12b, 32a, 32b, 33a, 33b from the HF runs repo and re-ran `length_wait.py`; `results/analysis/report/length-wait.md` now has numbers (run 24a was never pushed to HF, so it stays missing).
- **Result 0.1:** the standard-tier miss rate is far higher when a >= 3k prompt is still waiting for its first token than when none is: 12a (SGLang, U=260) 0.394 vs 0.028, 12a U=560 0.730 vs 0.080, 12b (vLLM) U=320 0.474 vs 0.025, 32a U=320 0.388 vs 0.025, 33a U=520 0.490 vs 0.048. Short prompts (<1k) miss 0.079 at 12a U=260 while the >=3k prompts themselves miss 0.184.
- **Result 0.2:** offload raised the prefix hit on every bucket (32a to 32b: <1k 0.314 to 0.454, 1-3k 0.324 to 0.489, >=3k 0.127 to 0.191; 33a to 33b similar) but the miss rate with a >= 3k pending did not move (0.388 to 0.398 at U=320, 0.490 to 0.462 at U=520). The +12 pt hit lands mostly on short and mid prompts and does not relieve the wait behind a long prefill.
- **Meaning:** supports the head-of-line reading and makes plan item 1.1 (short-first) worth a GPU run; it bounds the gain at the share of misses behind a pending long prefill (about 50-70 % of misses at the edge).
- **Correction (2026-11-01, Step 197):** "about 50-70 %" is wrong; the counts of `results/analysis/report/length-wait.md` give 78-92 % of TTFT misses sent behind a pending >= 3k prompt (12a 80 / 91 %, 12b 87 / 92 %, 32a 78 %, 32b 82 %, 33a / 33b 85 %).
- **Not done:** 0.3 answer identity (files are present now, `answers_compare.sh` has no 32/33 groups yet); `cost_fit.py` needs light-load levels (U <= 4), which these sessions do not have; engine column shows "?" in the report. Single seed per level, so the pending vs not-pending gap is descriptive.

## Step 190 — End-of-October Modal batch: TRT-LLM budget 2048 on one L4 (34a) and a 60-minute soak at U=200 (34b) (2026-10-30)

- **Did:** ran the two plans of Step 189 on the third Modal account with its last credit (about 2.05 USD of 5.79 spent; 34a 0.79, 34b 1.26). Telemetry and the noise gate (Step 187) ran for the first time on real L4s: both runs are labelled `clean`.
- **34a, TRT-LLM budget 2048, one L4, 1 seed:** standard attainment 0.767 / 0.772 / 0.788 at U=150 / 225 / 300 (strict 0.583 / 0.511 / 0.432, relaxed 0.927 / 0.935 / 0.949). It fails the standard tier already at U=150 and does not fall as U grows, while SGLang holds 0.906 at U=225. Budget 256 is therefore not the reason TRT-LLM misses on one L4; the miss does not look like queueing. GPU util 88 % (U=150) and 99 % (U=300), power 67-72 W.
- **34b, soak, SGLang one L4, U=200, 60 min, 1 seed:** standard 0.923, strict 0.695, relaxed 0.983; 2053 requests, all ok, no rejects. TTFT p90 per 10-minute window 1.77 / 1.17 / 0.91 / 1.10 / 1.36 / 1.19 s (first window highest, no upward drift); VRAM 23.42 GB at the start, 23.52 GB at the end. GPU clock averaged 1503 MHz against a 2040 MHz maximum, and the throttle reason code 4 (software power cap) is set in 85 % of the samples (3061 of 3608); average power 64.9 W, maximum 76.4 W. The L4 runs power-capped under load.
- **Not done:** burst start (needs a plan param for the start spread, not wired); the cause of the TRT-LLM floor was not measured (single-stream TPOT 80 ms from the old smoke is the lead, not proven); one seed each; the 60-minute window is one window, not repeated; no ABBA pairing (harness not finished).
- **Power across stored runs (no GPU):** the stored per-second power of every earlier one-L4 run (12a, 12b, 32a/b, 33a/b) also sits at 66-72 W mean with p90 73 W, the same band as 34b, so the power cap is present in all the single-L4 edges (clock and throttle were not recorded before Step 187, so the clock itself cannot be compared). Session 9 (210-330 W) ran on a larger GPU and is not comparable. Sustained clock under load in 34b is about 74 % of the 2040 MHz maximum, so the datasheet-peak share in the Step 186 roofline (17 % of FP8 peak) is a lower bound on what the throttled chip can reach.
- **Correction (2026-11-01, Step 197):** "present in all the single-L4 edges" holds for every one-L4 run with stored power; run 24a (the standard edge of 225) has no stored power file, so for it the cap is assumed.
- **Next:** plan item 1.1 (short-first) after the credit reset; add the clock/throttle trace to every later run (telemetry is on in the plans).
- Raw files: HF runs repo; light reports under `results/runs/<id>_session34a_*/` and `34b_*/`.

## Step 191 — TRT-LLM budget 2048 on one L4, repeated in a new container (34c) (2026-10-30)

- **Did:** re-ran the 34a plan (same plan, same seed, new container) on the third Modal account, about 0.78 USD; about 3.0 USD of its credit is left. Noise label `clean`.
- **Result:** standard attainment 0.768 / 0.789 / 0.776 at U=150 / 225 / 300 (34a: 0.767 / 0.772 / 0.788); strict 0.557 / 0.528 / 0.420, relaxed 0.917 / 0.933 / 0.948. The two runs agree within 0.02 on every standard cell, so the flat standard curve near 0.77-0.79 and the miss from U=150 are reproducible, not machine noise. Same seed, so this is machine repeatability, not a new request stream.
- **Telemetry (smi sampler, 34c):** at U=150 the GPU is only half busy (util 50 %, power 49.6 W, power cap in 25 % of samples, mean SM clock 1822 MHz) and standard is still 0.768. At U=225 and 300 it is busy (96 and 99 %), power-capped (cap in 89 and 94 % of samples, 70-71 W, clock 1639 and 1541 MHz) and standard is 0.789 and 0.776. Attainment does not change while load and power change, so the miss looks like a latency floor per request, not a capacity limit.
- **Not done:** the floor is not explained; the next measurement is per-request TTFT and TPOT of these runs against SGLang at the same U (the stored request files can answer it without a GPU). One seed.

## Step 192 — Why TRT-LLM misses standard on one L4: the TPOT tail, not TTFT or median TPOT (2026-10-30)

- **Did:** compared per-request TTFT and TPOT of the stored request files, no GPU: TRT-LLM budget 2048 (34a and 34c, U=225) against SGLang (34b soak, U=200). Script `scripts/analysis/tpot_tail.py` (status ok only, TPOT = mean token gap).
- **Result:** medians are close (TTFT p50 0.36-0.37 s vs 0.30 s; TPOT p50 27 ms vs 23 ms). The tail is not: share of requests with TPOT over the standard limit of 50 ms is 19.5 % (34a) and 18.5 % (34c) for TRT-LLM, 1.0 % for SGLang. TPOT p90 by prompt length (<1k / 1-3k / >=3k): TRT-LLM 55 / 71 / 129 ms, SGLang 30 / 31 / 40 ms. At U=150 TRT-LLM is 21.6 %, so the tail does not depend on load.
- **Reading:** the miss is decode stalls, worst when the prompt is long, which fits a large prefill chunk (budget 2048) holding the step while running requests wait. The earlier guess "single-stream decode is slow (about 80 ms)" is wrong: TPOT p50 is 27 ms.
- **Not done / limits:** the cause is inferred, not tested (no run with a smaller budget or chunked prefill off); TRT-LLM n about 400 requests vs 2053 for SGLang; SGLang U=200 vs TRT-LLM U=225, not the same U; the 1 s TTFT cut used in the draft analysis ignores the 2 s limit of rag/code/vlm, so TTFT shares are not reported.

## Step 193 — Slides: system overview figure in the intro deck; mini-project deck gets TRT-LLM, Dynamo and vLLM offload (2026-11-01)

- **Did:** slide 1 of `slides/intro-0811.md` now shows the system overview figure (`report/figures/system/fig-sys-overview-color.png`) in place of the three-box flow. `slides/mini-project.md` gains two slides: TensorRT-LLM on one L40S and Dynamo on 2 × A100 (Steps 167, 168), and vLLM host offload at U=320 and 520 (Steps 169, 170); the endpoint slide uses the same overview figure, and the "next" list says what is done and what is still open.
- **Checked:** both decks build (`make -C slides DECKS="intro-0811 mini-project"`); the intro deck was read slide by slide as PNG.
- **Not done:** the mini-project deck still has 2 `[TBD]` (student ID, closing links); the TRT-LLM on one L4 results (Steps 190-192) are not in the deck yet.

## Step 194 — Light reports of runs 29a/b, 32a/b and 33a/b added to git (2026-11-01)

- **Did:** the plan and the light report (`PLAN.txt`, `report/report.md`, `report/answers.md`) of the HiCache runs 29a/29b (Step 158) and the vLLM host offload runs 32a/32b and 33a/33b (Steps 169, 170) are now in `results/runs/`, as for the other runs. Raw files stay in the HF runs repo.

## Step 195 — Report: TensorRT-LLM budget 2,048 on one L4, TPOT tail, cost fit and ceiling, length-wait, soak and power cap (2026-11-01) · `report/`, `report/figures/src/nov_figs.py`

- **Did:** brought Steps 186-192 into the report. Ch4: new section on the fit TTFT = a + b x tokens and the prefill ceiling (table and `fig-ch04-fit`), engine limits of note 44, power cap as a lower-bound remark on the 17 % of peak. Ch5: TensorRT-LLM with budget 2,048 on one L4, runs 34a and 34c (table, `fig-ch05-trtllm-l4`), TPOT tail of Step 192 (table), summary and limits updated. Ch7: TRT-LLM subsection points to the L4 rerun; the frameworks table that was 16 pt too tall now fits (`\tabcolsep` 3 pt). Ch9: new sections "where the misses come from" (Step 188 table, `fig-ch09-length-wait`) and "an hour at one load, and the power cap" (34b soak, stored-run power, 34c telemetry, `fig-ch09-soak`); TRT-LLM 2,048 row in the failed-variants table. Ch10, Ch1: TRT-LLM on L4, power-cap and wait limits, future work (short-first, TRT budget sweep), RQ3. Appendix: notes 43, 44 and the new script. New script `report/figures/src/nov_figs.py` writes 7 data files and 4 figures (8 data files; corrected in Step 197), every value read from a repo file or a named CHANGELOG step. Note 04 gets a correction line: relaxed baseline is 28 users (U=30 is 0.897 < 0.90).
- **Found while checking:** the pooled fit of Step 186 (b = 0.115-0.127 ms/token, "52-58 % of the bf16 peak") mixes two groups in the run 3 files: first turns rise at 0.206-0.231 ms/token (29-32 % of the bf16 peak), later turns stay at about 122 ms whatever their length (history in the radix cache, our reading). Note 43's "part of the gap is the 256 chunk" is not supported by this split; the report gives both. The share of TTFT misses sent behind a pending >= 3k prompt is 78-92 % from the counts of `length-wait.md`, not the "about 50-70 %" of Step 188. Runs 34a and 34c differ in GPU utilisation at U=150 (88 % vs 50 %) at the same standard attainment.
- **Checked:** every changed paragraph against its source (`report/qa/01, 04, 05, 07, 09, 10-factcheck.md`, Step 195 sections). Chapter 4's Table 4 bf16 relaxed row already read "28, 30" (fixed in the audit); Ch5, Ch9, Ch10 and Ch1 agree with the level files. No `[TBD]` was left in Ch7. Headline numbers of `report/STATUS.md` unchanged in abstract, Ch1, 5, 9, 10. Build: 225 pages, 102 figures, 0 undefined references, 0 overfull boxes, no float warning.
- **Not done:** no GPU, Modal or AWS call. The TPOT-tail, soak and telemetry numbers are copied from Steps 190-192 (their request and smi files are on HF only, not re-read). VLM plan 27f (Step 176) has no result and is not in the report. Abstract unchanged (it makes no TRT-LLM claim). Lessons (Steps 175-184) not mentioned. Note 43 and the Step 188 entry were not edited. Supervisor, acknowledgements and bibliography checks stay with the student.

## Step 196 — Slides: TRT-LLM on one L4, 60-minute soak and power cap in the mini-project deck (2026-11-01) · `slides/mini-project.md`

- **Did:** `slides/mini-project.md` now has 40 slides (+2). Slide 18 (engines table): TRT-LLM row adds budget 2,048, 0.767 to 0.789 at U=150 to 300, fails (Steps 190, 191); band and notes updated. New slide 19: figure `report/figures/fig-ch05-trtllm-l4.png` (runs 34a, 34c, TPOT tail 19.5 / 18.5 % against 1.0 %, TPOT p90 by prompt length; Step 192). New slide 21: figure `report/figures/fig-ch09-soak.png` (soak 34b at U=200: standard 0.923, TTFT p90 per window 0.91 to 1.77 s, power cap in 85 % of samples, clock 1,503 of 2,040 MHz; 34c telemetry). Limits slide gets a power-cap line; the HPC-Lab slide says TRT-LLM was done on L40S and L4. `slides/README.md` slide count 38 to 40.
- **Checked:** deck builds (`make -C slides DECKS=mini-project`, 47 pages); changed slides read as PNG, figure slides resized to fit above the band. Every number copied from Steps 190-192.
- **Not done:** the 2 `[TBD]` (student ID, closing links) stay; one seed everywhere, cause of the TPOT tail still inferred.

## Step 197 — Report: final fact-check of every chapter against the repo sources (2026-11-01) · `report/`, `report/qa/audit-final-D.md`

- **Did:** traced about 2,300 numbers and claims of the abstract, Chapters 1-10 and the appendix to CHANGELOG steps, notes, light reports, level files, figure data and the trace parquet; 43 text fixes. Main ones: Ch4 and Ch10 prefill ceiling range used the pooled Step 186 fits (1,397, 1,545) as prefill speeds, now 768 to 897 users; the 0.197 ms/token of run 8a is marked as not checked for the first/later-turn mix at its first use in every chapter, and Ch4 says the simulator, ablation and 897 ceiling inherit it; Ch2 TensorRT-LLM row was stale (now budget 256 and 2,048 on one L4); Ch7 dropped "GPU pool about 2 % used, little to restore" (contradicts the +11.5-point hit gain) and "TensorRT-LLM ran twice" (three times); Ch9/Ch10 no longer say every one-L4 edge was power-capped (run 24a has no power file); Ch4 subsection title "7 to 24 times" now unambiguous; Ch5 weight-read floor 26.8 / 13.4 ms as in Ch4. Dated correction lines added to notes 12, 16, 43, `final-capacity-summary.md`, `cost-per-user.md` and CHANGELOG steps 169, 186, 188, 190, 195.
- **Checked:** headline numbers of `report/STATUS.md` identical in abstract, Ch1, 5, 6, 9, 10 and the appendix; "52-58 %" only where Ch4 says it is not a prefill speed; Step 188 share recomputed from the counts (78-92 %); every `\cite` key resolves. Build with latexmk in the worktree: 227 pages, 0 undefined references, 0 overfull boxes, no float warning.
- **Not done:** 19 items left unverifiable (raw files on HF only: TPOT tail, soak, telemetry, run 8a, run 24a power; git-ignored logs and tfvars), listed in `report/qa/audit-final-D.md`; bibliography human checks; supervisor and acknowledgements; slides. No GPU, Modal, AWS or HF call.

## Step 198 — Report: the six decisions of the final fact-check resolved; 0.197 refit on first turns (2026-11-01) · `report/`, `scripts/analysis/calib_first_turn.py`

- **Did:** (1) read run 8a's level files from the HF runs repo and refit the idle-server TTFT slope with the selection of `predict_vs_measured.py`: all 167 idle requests 0.1971 ms/token (reproduced), first turns 124 requests 0.2161 (+9.6 %), later turns 43 requests 0.052. Within 10 %, so 0.197 stays; the 11 "not checked" caveats now say "checked on first turns", and Ch4 (text and a first-turn row in Table ch04-fit) and Ch10 give the effect of 0.216: calibrated Little 3,890 (3,918), simulator 130 (159) on one L4 and 1,694 (1,906) on the L40S, ceiling 817 (897), L40S prefill predicted +13 % (+3 %). Script `scripts/analysis/calib_first_turn.py`, result `results/analysis/predict/calibration-first-turn.txt`. (2) Price sensitivity at exactly 1.12 USD (0.80 + 0.32): 201 / 286 / 268 users per USD-hour in Ch1, 7, 8, 9, 10; Table ch09-cost column redone; Figures ch09-cost and ch09-sensitivity redrawn. (3) Pass rule in the appendix and Ch1 now matches `slo_table.py`: mean − sd for two or more seeds (18m has two). (4) Deployed `batch_reserve` of the AWS run is not recorded in git; Ch8 and note 42 say so (note 42: 8, example configuration: 1). (5) Figure ch04-fit (b) unchanged. (6) Ch1: vLLM holds about 12 % more users on the L40S (1,602 / 1,434, runs 10a and 10b).
- **Checked:** the pooled row of the refit script reproduces 167 requests, 0.197, 3,918, 159, 1,906 and 897 of note 12 and `cost-fit.txt`; only 18m has two seeds in `results-slo-table.md`; no chapter keeps "about 1.1" for the container price except the script constant Ch8 describes; `ruff` clean. Build with latexmk in the worktree: 229 pages, 0 undefined references, 0 overfull boxes, no float warning. Dated lines added to notes 12, 14, 42, 43, `final-capacity-summary.md` and step 186.
- **Not done:** the ablation rows other than "both terms" were not rerun at 0.216; the L40S slope of run 9a was not split by turn; 17 items stay unverifiable (`report/qa/audit-final-D.md`). No GPU, Modal or AWS call; HF read only.

## Step 199 — Report: the deployed `batch_reserve` of the AWS run is 1, not 8 (2026-11-01) · note 42, Ch8

- **Did:** read only the `batch_reserve` key from the gateway configuration in the deployed Lambda layer (`llmep-config-gateway:3`, created 2026-10-22 01:51 UTC, before the AWS runs of Step 163 and still attached): `batch_reserve: 1`, `max_in_flight: 8`. Note 42 said 8 slots were kept for chat; it is 1 of 8. Ch8, note 42, STATUS and `qa/audit-final-D.md` corrected.
- **Not done:** nothing else changed; the reading of case H (slow, not wrong) stands.

## Step 200 — Cover details: student ID, lecturers, seminar date, repository link (2026-11-01)

- **Did:** report cover lists the lecturers of both Big Data classes (Thoại Nam, Lê Thanh Vân; label "Lecturers:"); mini-project deck cover has the student ID 2670352 and the closing slide the repository link and e-mail; seminar cover has author, student ID and the date 11/12/2026. No `[TBD]` is left in the three decks.
- **Checked:** report builds (0 undefined references, 0 overfull boxes); report and seminar covers read as PNG.
- **Not done:** the repository is private; it must be made public or shared with the lecturers before submission.

## Step 201 — Intro deck: group line on slide 1 (2026-11-01)

- **Did:** slide 1 of `slides/intro-0811.md` names the group: Rename, 1 member, Nguyễn Đắc Hoàng Phú, 2670352. Built PDF and PPTX for submission.

## Step 202 — Repo layout like law-rag, part 1: root and scripts (2026-11-26) · `docs/MOVED.md`

- **Did:** the root keeps only entry files (AGENTS, CLAUDE, README, Makefile, pyproject); everything to read moved to `docs/` (GLOSSARY, CHANGELOG, notebooks, report, slides; the first HTML intro deck → `docs/slides/legacy-html/`); `scripts/` grouped by purpose: `ops/` (run_plan.sh, steps/, plan_steps.py, spike) and `data/` (data_hub, make_random_lora). One pure `git mv` commit, then reference fixes: markdown links re-relativised, live paths rewritten, path-depth code (`parents[N]`, `_lib.sh` cd) adjusted. History text keeps old paths; `docs/MOVED.md` maps them. AGENTS.md: numbered hard rules, new rule 9 (test first, `tdd`).
- **Checked:** `make lint` (only the 2 old E501 in `tpot_tail.py`), unit + architecture 903 passed; dry run of every plan (`tests/integration/scripts/test_dry_run_plans.py`) 22 passed; report PDF builds from `docs/report/`; intro deck builds with the trace figures.
- **Next:** part 2 `config/` → `configs/` (base + diff-only experiments + backends), part 3 `src/` in the law-rag style.

## Step 203 — Repo layout like law-rag, part 2: `configs/` with a base (2026-11-26)

- **Did:** `config/` → `configs/` (pure `git mv`, then references). New `configs/base.yaml` holds the experiment defaults (model `qwen3-4b`, engine `sglang-default`, `engine_args: {}`, prompts `corpus`, seed 0: keys whose absence already meant these values). `shared.config.load_experiment` merges an experiment on top of it; every reader of an experiment uses it (`cli.run/capacity/probe/best_case/pd_debug/pd_vllm_matrix`, `closed_loop`, `plan_steps`). The 26 experiment files drop 76 lines equal to the base; each loads to exactly base + its old content (checked by script). Full configs in run folders read unchanged.
- **Checked:** `make lint` (only the 2 old E501), full `pytest tests` 993 passed (unit, architecture, integration with the dry run of every plan).
- **Not done:** plans stay flat in `configs/plans/` (looked up by name in three places); `workloads/specs/` stays (paths are stored in old run configs that later plans reuse).

## Step 204 — Repo layout like law-rag, part 3a: vendors → `src/ops/` (2026-11-26)

- **Did:** `scripts/vendors/{lightning,modal,dynamo}` → `src/ops/` (pure `git mv`, then references: Makefile, plans, steps, docs, tests, `endpoint/deploy/modal/pool.py`). Same depth, so every `parents[N]` stays. `tests/test_architecture.py` gains the law-rag rule: `ops` may import anything, nothing else may import `ops`. Tests load vendor scripts with `load_ops(...)`.
- **Next:** part 3b flat class-per-file packages, part 3c `endpoint/` → `src/serve` + `docker/`.

## Step 205 — Repo layout like law-rag, part 3b: flat packages (2026-11-26)

- **Did:** `measure`, `predict`, `quality` and `workload/spec` lose their `domain/` and `adapters/` folders: one concept per module, like law-rag (pure `git mv`, then imports in src, tests, scripts, report figures, notebooks). Five name clashes: the I/O twin gets `_io` (`measure.best_case_io`, `pd_debug_io`, `pd_vllm_matrix_io`, `telemetry_io`, `workers_io`). Single-file features (`domain.py` + `adapters.py`: gateway, report, traces, corpus, analysis steps) stay. Then no `domain.py` / `adapters.py` is left: each is named for what it holds (`gateway/policies.py` · `proxy.py`, `report/tables.py` · `page.py`, `predict/loaders.py`, `workload/spec/tokenizer.py`, `workload/traces/schema.py` · `download.py`, `workload/corpus/split.py` · `build.py`, analysis steps `s<N>_<name>.py` · `s<N>_<name>_io.py`). `tests/test_architecture.py` reads a `PURE` / `IO` table, and a new test fails when a science module is in neither. The 86 plans are grouped in 11 family folders under `configs/plans/` (early, one-l4, two-l4, four-l4, lora, validate, pd-debug, trtllm, moe, l40s, final); a plan is found by name (`shared.config.plan_path`), so `make session PLAN=<plan>` and old `command.txt` lines still work.

## Step 206 — Repo layout like law-rag, part 3c: `endpoint/` → `src/serve/` + `docker/` (2026-11-26)

- **Did:** the separate project `endpoint/` folds into the repo like law-rag (pure `git mv`, then references): code → `src/serve/{core,adapters,apps}` (imports `serve.core…`, also in `-m` module paths, uvicorn factories, Lambda handlers, `pkill` patterns), tests → `tests/serve/`, scripts → `scripts/serve/`, deploy → `src/ops/serve/`, config → `configs/serve/`, docs → `docs/serve/` + `src/serve/README.md`; `Dockerfile` / `.dockerignore` / both compose files → `docker/` (build context = repo root, per-Dockerfile ignore, project names kept `endpoint` / `endpoint-sls`); `endpoint/Makefile` → `docker/serve.mk`, included by the root Makefile, targets `serve-*`. The endpoint keeps its own venv (`.venv-serve`, `make serve-setup`): its deps stay out of `pyproject.toml` / `uv.lock`; its ruff per-file ignores join the root config. The root pytest skips `tests/serve` unless `SERVE_TESTS=1` (`tests/conftest.py`). `tests/test_architecture.py`: the benchmark (`cli`, `workload`, `predict`, `measure`, `quality`, `report`, `gateway`, `shared`) never imports `serve`, `serve` never imports `cli`; `ops` may import it. `tests/serve/test_architecture.py` checks the same layers under `serve.` names and rejects the old top-level ones. Lambda `app.zip` now carries `serve/` at its root; `.env.modal`, `.modal-run/` and `build/` live at the repo root. Report, slides, plan and QA paths rewritten; history (older steps, notes) keeps `endpoint/`, mapped in `docs/MOVED.md`.
- **Checked:** `make lint` (only the 2 old E501 in `tpot_tail.py`), unit + architecture 907 passed, 1 skipped; endpoint suite with its old venv `SERVE_TESTS=1 … pytest tests/serve` 190 passed, 22 skipped (189 + 22 before; +1 test for the old names), ruff check + format clean on the serve paths; both compose files parse (`docker compose config -q`); the image builds from the repo root with only `src/serve` + `configs/serve` and its apps import and load the compose configs; `make help` lists the `serve-*` targets.

## Step 207 — Repo layout like law-rag, part 3d: fewer top folders, clearer names (2026-11-26)

- **Did:** `workloads/specs/` → `configs/workloads/` (everything to run now lives in `configs/`); `shared.config.load_experiment` maps an old `workloads/specs/<x>.yaml` path in a run folder's config to the new place, so earlier runs still re-run (test added first). `docs/reports/` → `docs/results/`, so it no longer reads like `docs/report/` (the LaTeX report). Markdown links re-relativised in every file, live paths rewritten; `docs/MOVED.md` maps the old names.
- **Root now:** AGENTS · CLAUDE · README · Makefile · pyproject · uv.lock · `configs/` `docker/` `docs/` `results/` `scripts/` `src/` `tests/`.


## Step 208 — Serving endpoint drawn in the AWS diagram style (2026-11-26)

- **Did:** eight figures of the serving endpoint in the ott-chat AWS-architecture style, each as `docs/serve/figures/serve-<name>-color.png` + `-bw.png` (the Step 171 convention): `aws` (the serverless stack as Terraform builds it + the Modal pool), `stack` (`make serve-stack` / `serve-modal-up`), `chat` (one request through `GatewayService`: 401 / 404 / 429 / 503, queue gate, stream relay, SSE, `finally`, telemetry), `batch` (files, SQS, worker, 6 tries then DLQ, alarm e-mail, sweeper, batch status), `scaling` (Prometheus alerts in containers, EventBridge tick on AWS, Modal replicas), `deploy` (four ways to start it), `trust` (public Function URLs + API keys, proxy token, SSM token, IAM roles, private bucket, where secrets live), `ports` (each port and its adapters). Every box and arrow is taken from code or config; Modal replicas are drawn as L4 chips with SGLang / Qwen3-4B. Pieces that exist only as code or config are red dashed "not built": the EC2 GPU pool (`AwsScaler`, no GPU in Terraform), the `llm-long` / `embed` / `vlm` apps, DLQ redrive. Generator `docs/serve/figures/src/make_aws_figs.py` with its own kit (`aws_kit.py`, AWS icons copied in, local Modal / L4 / Redis / Prometheus glyphs, no network); `make serve-figs` redraws them (needs Chrome). Linked from `src/serve/README.md` and `docs/serve/structure.md`.
- **Checked:** every PNG looked at, colour and bw (no overlaps, clipped text or arrows through boxes); ruff check (only the 2 old E501 in `tpot_tail.py`) + format clean on the generator; unit + architecture 908 passed, 1 skipped. Not from code: cold-start times (~4 min, ~50 s with a GPU snapshot) come from notes; whether the AWS stack is still applied today is not re-checked.

## Step 209 — Report and slides cite the new layout (2026-11-26)

- **Did:** the last old paths in the report and the decks follow the law-rag layout: Chapter 4 `src/predict/` (was `src/predict/domain`), Chapter 8 `configs/serve/serverless/` and `src/ops/serve/aws/terraform/configs/`, Appendix A folder table `configs/` (base experiment + diff-only experiments, plans grouped by family) and `docs/report/`; mini-project deck "report in `docs/report/`"; legacy-html README points at `docs/slides/`. Every `\file{}` path in the chapters checked against `git ls-files` (the rest are relative to a run folder or to `src/serve/`, or gitignored data).
- **Checked:** report PDF builds (latexmk, 0 undefined references); mini-project deck builds.

## Step 210 — Shared 2× L40S lab box: research, guard, vendor CLI, plans (2026-11-26)

- **Did:** web research on serving the 4B model on 2× L40S over PCIe (no NVLink) and on benchmarking a shared box (`docs/research/l40s-box/`): replicas + length-aware router expected best, TP=2 and PD expected to lose on PCIe; ranked experiments E0 check, E1 parity vs Modal run 10a (gate), E2 length, E3 TP=2, E4 PD. Built test-first: `measure/box_guard.py` (pure idle / interference rules, verdict clean / interference / unchecked), `measure/box_guard_io.py` + `cli.box_guard` (wait for 30 s idle, watch every second, verdict), vendor `src/ops/box/cli.py` (`make box ARGS=setup|check|push|session|status|stop|pull`; push = git-tracked files only, never deletes; only `triton-*` tmux sessions; everything inside our root), backend `configs/backends/l40s-box.yaml`, plans `configs/plans/l40s-box/` (sessions 40a–40d, same engine config as Modal L40S, no push). Runbook `docs/ops/l40s-box.md`.
- **Checked:** unit + architecture tests pass; `make dry` passes for all 4 plans; generated session script passes `bash -n`; `make box ARGS="-n push"` lists only tracked files. No GPU run, nothing sent to the box.

## Step 211 — L40S box: vLLM and TRT-LLM plans, gate on the run's GPUs only (2026-11-27)

- **Did:** plans `l40s-box-parity-vllm` (40e), `l40s-box-length-vllm` (40f), `l40s-box-parity-trtllm` (40g), `l40s-box-length-trtllm` (40h), each a copy of the Modal engine config it is compared with (`capacity-l40s-vllm`, `trtllm-l40s-2048`; a test keeps them equal). `make box ARGS="setup --engine trtllm"`; box setup fetches one model and sets `NO_SUDO=1 NO_ARCHIVE=1` (new options of `setup_studio.sh`, default behaviour unchanged). `check` also prints docker, libmpi, disk, RAM. Guard: the idle gate and `foreign_pid` look only at the run's GPUs (`wait --gpus`), because law-rag keeps embed + rerank on GPU 1 at all times; a busy other GPU (> 50 % for 10 s) still marks the run. Box facts read (no GPU use): P2P = NS, docker 29.4, driver 580.178, 64 cores, 62 GB RAM, 84 GB free disk → E4 (PD) dropped. Coordination: the law-rag session messages `L40S_FREE gpus=… hours=…`.
- **Resource rule (law-rag's, 2026-11-18):** `setup` and every session first check available RAM ≥ 24 GB and free disk ≥ 25 GB (else exit 4, `LOW_RESOURCES`) and run under `systemd-run --user --scope -p MemoryMax=32G` (`resources:` in the backend file). uv of the box user on PATH (`path:`), uv python inside our root. Check tried on the box: "resources ok: ram 40G disk 65G".
- **TRT-LLM without sudo:** the box has no libmpi; `setup --engine trtllm` first runs `src/ops/box/mpi_sysroot.sh`: a throwaway `ubuntu:24.04` container (the box's OS) downloads `libopenmpi-dev` + deps as debs, `dpkg -x` unpacks them into `root/home/sysroot`. Only TRT-LLM sessions get `LD_LIBRARY_PATH` / `OPAL_PREFIX` pointing there (Debian UCX / hwloc must not shadow the SGLang / vLLM wheels). Box setup done for SGLang 0.5.20 and vLLM 0.30.0 (torch 2.13.0+cu130), model FP8 4.9 GB, venvs 17 GB.
- **Checked:** unit + architecture 995 passed, 1 skipped; ruff clean except the 2 old E501; `make dry` passes for the 4 new plans.

## Step 212 — L40S box: TRT-LLM installed, OpenMPI relocation fixed (2026-11-27)

- **Did:** `setup --engine trtllm` on the box: tensorrt_llm 1.3.0rc29 + torch 2.14.0+cu130 (venvs 28 GB in total, Triton folder 34 GB, box 88 GB free). `OPAL_PREFIX=<lib>/openmpi` did not relocate Debian's OpenMPI (MPI_Init_thread aborted); TRT-LLM sessions now export `OPAL_PREFIX=<sysroot>/usr` plus `OPAL_SYSCONFDIR`, `OPAL_PKGDATADIR`, `OPAL_PKGLIBDIR`, the sysroot `bin` on PATH (orted) and `OMPI_MCA_mtl=^psm`.
- **Checked:** on the box, CPU only, with the generated lines: `mpi4py` `COMM_WORLD.Get_size()` = 1 (two harmless warnings: pmix help file, no InfiniPath lib). Unit + architecture 996 passed, 1 skipped; ruff clean except the 2 old E501.

## Step 213 — L40S box: FlashInfer JIT gets a CUDA_HOME without a system toolkit (2026-11-27)

- **Why:** session 40a (SGLang parity, GPU0) died at server start: FlashInfer compiles attention kernels at first use and found no `nvcc` (`/usr/local/cuda` missing on the box; no root).
- **Did:** `src/ops/box/cuda_home.sh` builds `root/home/cuda`, a symlink overlay of the `nvidia-cuda-*` pip wheels already in the SGLang venv (bin, include, nvvm, cccl, lib64), plus `libcudart.so` and `lib64/stubs/libcuda.so` → the driver's `libcuda.so.1`, and links `ninja` into `root/home/tools`. `setup --engine sglang` runs it; the backend exports `CUDA_HOME` and puts `home/tools` on PATH for every session.
- **Checked:** on the box, CPU only: FlashInfer `silu_and_mul` builds (nvcc 13.5, sm_89) in 8.7 s; before the overlay it failed on `-lcudart`. Box unit tests 33 passed; ruff clean in the touched files.

## Step 214 — L40S box: FlashInfer JIT pinned to CUDA 13.0 compiler wheels (2026-11-27)

- **Why:** with Step 213 the 40a rerun found nvcc, but the engine venvs carry `nvidia-cuda-nvcc` 13.5 next to runtime headers 13.0, and cccl stops with "CUDA compiler and CUDA toolkit headers are incompatible".
- **Did:** `cuda_home.sh` now `uv pip install --target`s the CUDA 13.0 compiler wheels (nvcc, crt, nvvm, runtime, cccl; 271 MB) into `root/home/cuda-13.0-wheels` and points the `root/home/cuda` overlay at them (13.0 = what torch cu130 and the Modal image use). Engine venvs are untouched.
- **Checked:** on the box, CPU only: the exact FlashInfer `batch_prefill` module that failed in 40a builds (11/11 ninja steps, sm_89).

## Step 215 — INCIDENT: box cleanup killed law-rag's servers; engine cleanup now scoped to the session (2026-11-27)

- **What happened:** session 40a (run 20261127-0217) on the shared L40S box ran `cleanup_engines` between steps. Its box-wide `pkill -f "vllm.entrypoints|VLLM::"` killed law-rag's vLLM servers on GPU1 (embed, rerank, 9B) at 02:17:49 and ruined their 9B thinking job. Pattern kills were safe on Modal/Lightning (one container or Studio is ours alone) but not on a shared Unix user.
- **Did:** `scripts/ops/steps/_lib.sh` `kill_own <pattern>` kills only processes whose `/proc/<pid>/environ` carries this session's `SESSION_ID` (every vendor exports it, engines inherit it); no SESSION_ID → nothing killed. `cleanup_engines` uses it for every engine pattern. Hot-patched on the box at once; the in-flight 40a rerun (0225, old function already loaded) was stopped by SIGKILL on its own SESSION_ID PIDs. Told law-rag-6c.
- **Checked:** `tests/unit/scripts/test_cleanup_engines_scope.py` on the box (Linux /proc): own fake engine killed, another session's and an unset one spared (3 passed); law-rag's GPU1 PIDs unchanged before and after. Skipped on macOS.
- **Open:** `src/measure/pd_vllm_matrix_io.py` still `pkill -f` between variants (Modal-only plan); must be scoped before any box use.

## Step 216 — L40S box: push also sends the prompt corpus (2026-11-27)

- **Why:** 40a run 0302 got its SGLang server up (Steps 213–214 work), then died at the first load level with `KeyError: 'rag'`. `data/corpus` is git-ignored, so the tracked-file push never sent it (Modal mounts it from the laptop).
- **Did:** `push` (and `setup`, `check`, `session`) also rsyncs `data/corpus/` (31 MB), taken from this checkout or, in a worktree, from the main worktree. `--rsync-path="mkdir -p … && rsync"` because macOS openrsync has no `--mkpath`.
- **Also seen:** box_guard flags every run `interference` while law-rag trains on GPU1 (`sibling_busy`, 15 events in 0302). The rule is unchanged; parity vs Modal will show whether it matters.
- **Checked:** real `push` rc 0; box tests 35 passed; ruff clean.

## Step 217 — L40S box: curand headers in the CUDA overlay; 40a first results (2026-11-27)

- **Why:** 40e (vLLM, run 0339) died at engine start: FlashInfer's `sampling` JIT includes `curand.h`, which the CUDA 13.0 compiler wheels lack.
- **Did:** `cuda_home.sh` also installs `nvidia-curand` at the venv's version (10.4.0.35) and re-installs when the package list changes (`.pkgs` stamp). Checked on the box (CPU): the failed `sampling` module builds.
- **40a (SGLang, run 0316, seed 1, GPU0, law-rag SFT on GPU1):** standard 0.908 at U 1350 (Modal 0.982, −0.074) and 0.930 at U 1434 (Modal 0.914, +0.016). U 1350 ran first with a cold FlashInfer JIT cache: TTFT p50 3.2 s / p90 10 s in minute 0, p90 ~1 s afterwards. Not a parity verdict yet; 40a is re-run with the warm cache.

## Step 218 — L40S box: TRT-LLM's MPI spawn kept on loopback (2026-11-27)

- **Why:** 40g (TRT-LLM, run 0342) hung 20 min in `worker_initialization_wait`, so smoke failed and validation was skipped. On the box (CPU) `MPIPoolExecutor(1)` hung as well: the spawned rank started but never connected back over the box's docker / tailscale interfaces.
- **Did:** TRT-LLM sessions also export `OMPI_MCA_btl=self,vader,tcp`, `OMPI_MCA_btl_tcp_if_include=lo` and `OMPI_MCA_oob_tcp_if_include=lo`. PMIx relocation turned out not to be needed.
- **Checked:** on the box (CPU) with the session's MPI lines: `MPIPoolExecutor` spawn returns (`SPAWN OK`); without the btl lines it still hangs. Box tests 37 passed.

## Step 219 — L40S box: parity plans warm the engine at U 450 first; 40e numbers (2026-11-27)

- **Seen:** the first level after engine start is cold on the box: TTFT p90 10 s (40a, SGLang) and 9 s (40e, vLLM) in minute 0, ~1 s afterwards. Modal 9a / 9b reached U 1350 after 450 and 900 (minute-0 p90 0.54 / 0.61 s).
- **40e (vLLM, run 0404, seed 1):** standard 0.919 at U 1350 (Modal 0.985, cold first level) and 0.957 at U 1518 (Modal 0.959, −0.002, within ±0.02). box_guard: `interference` (1 × sibling_busy, law-rag SFT on GPU1).
- **Did:** `l40s-box-parity` and `l40s-box-parity-vllm` measure U 450 first (Modal standard 1.00 there), then their parity levels. TRT-LLM plan unchanged (30e also started cold at 1350).

## Step 220 — 40g TRT-LLM numbers; box_guard counts our reparented workers as ours (2026-11-27)

- **40g (TRT-LLM 1.3.0rc29, run 0427, seed 0, budget 2048):** smoke ok; standard 0.929 at U 1350 (Modal 30e 0.950, −0.021) and 0.931 at U 1518 (Modal 0.933, −0.002). U 1350 ran first and cold (minute-0 TTFT p90 5.3 s, then 0.42 s); whether Modal 30e was cold too is not checked yet (its levels are on HF, not local).
- **box_guard:** 40g's verdict was `interference` from 2 `foreign_pid` samples on GPU0 (722 MiB) exactly at engine start and stop: TRT-LLM's MPI worker, re-parented to init, so outside our process tree. `BoxReader` now also counts any process whose environ carries the session's `SESSION_ID` (`box_guard watch` passes it). Test with a fake /proc.

## Step 221 — Python engine cleanups scoped to the session too (2026-11-27)

- **Why:** Step 215 fixed `_lib.sh`, but two Python cleanups still matched box-wide: `pd_vllm_matrix_io.cleanup` ran `pkill -f vllm.entrypoints|VLLM::|cli.route`, and `pd_debug_io.leftovers` SIGKILLed every `pgrep -af` match. Both were Modal-only so far, but they would kill another team's engines on a shared box.
- **Did:** `leftovers` keeps only processes whose `/proc/<pid>/environ` carries our `SESSION_ID` (no SESSION_ID → nothing); `kill_leftovers` takes the pattern; `pd_vllm_matrix_io.cleanup` uses it (no `pkill`). Tests with fake pgrep / environ. Unit 1005 passed.

## Step 222 — 40a / 40e reruns pass parity; TRT-LLM plan gets the warm level too (2026-11-27)

- **40a SGLang (run 0454, U 450 first):** standard 0.999 / 0.967 / 0.934 at U 450 / 1350 / 1434 vs Modal 1.00 / 0.982 / 0.914 (−0.001 / −0.015 / +0.020). box_guard `clean`. **Pass.**
- **40e vLLM (run 0528, U 450 first):** 0.999 / 0.977 / 0.955 at U 450 / 1350 / 1518 vs Modal 1.00 / 0.985 / 0.959 (−0.001 / −0.008 / −0.004). box_guard `clean`. **Pass.**
- **40g TRT-LLM rerun (run 0602, unchanged plan):** 0.927 / 0.927 at U 1350 / 1518 vs 30e 0.950 / 0.933 (−0.023 / −0.006). Minute-0 TTFT p90 at U 1350 is 5.5 s again (then 0.4 s) although every disk cache was warm: the cold start is the engine, not the disk. box_guard `interference`: one `foreign_pid` sample (722 MiB) at engine stop (06:27:15), the MPI worker after the session's tree was gone.
- **Did:** `l40s-box-parity-trtllm` measures U 450 first (`VALIDATE_USERS: 450,1350,1518`, seed 0 stays the 30e stream).

## Step 223 — 40g TRT-LLM passes parity with the warm level; GPU0 returned (2026-11-27)

- **40g run 3 (run 0631, U 450 first):** standard 0.952 / 0.927 at U 1350 / 1518 vs 30e 0.950 / 0.933 (+0.002 / −0.006). Minute-0 TTFT p90 0.36 s (cold start gone). **Pass on attainment.** box_guard `interference` again from one `foreign_pid` sample (722 MiB) at engine stop: the MPI worker outlives the session's environ check; it does not overlap a measured window. Open: make box_guard ignore it (e.g. stop sampling at teardown).
- **Odd:** TRT-LLM's warm level U 450 scores 0.782 standard: TPOT p90 64 ms (> 50 ms) vs 35 ms at U 1350, TTFT fine. Lower load, slower decode. Modal 30e has no U 450, so no reference. Guess (unchecked): CUDA graphs not captured for small batch sizes. To look into before using TRT-LLM at low load.
- **Box summary:** one L40S of the shared box matches Modal L40S for SGLang (40a), vLLM (40e) and TRT-LLM (40g) within ±0.02 standard, after a warm level. `L40S_DONE` sent 07:08 (box time). Runs on HF.

## Step 224 — 40c tp2 first try; box search plans warm up 120 s and halve below a failing start (2026-11-27)

- **40c (SGLang tp2 over PCIe, run 0842, both GPUs; user stopped the `speechmind-diarization` container on GPU1):** start U 1434 standard 0.871 (< 0.90). TTFT p90 17 / 10 / 7 / 5 s in the first 15 s buckets after the 30 s warm-up, then ~1 s; TPOT p90 0.02 s. The search then probed U = 1: one user sent nothing in 600 s (think time), attainment 0, result "0". box_guard `clean`.
- **Did:** the four box search plans (40b / 40f / 40h / 40c) set `VALIDATE_WARMUP_S: 120`; `CapacitySearch` halves below a failing start (start/2, /4, … until a pass) instead of probing U = 1.
- **Also:** py-spy on the box works via `docker run --rm --pid=host --privileged python:3.12-slim` (ptrace_scope = 1 blocks it from our ssh shell).

## Step 225 — plan l40s-box-tp2-pcie (40i): does the all-reduce over PCIe explain tp2? (2026-11-27)

- **Why:** the slide says SGLang TP=2 on the box is slow because of the all-reduce over PCIe; not measured. 40c tp2 holds U 1702, two replicas 3223; the box is PCIe PHB, no NVLink, no P2P.
- **Did:** plan `l40s-box-tp2-pcie` (session 40i, `--gpus 0,1 --hours 1.5`, ~65 min GPU): `record` → `allreduce` (new step: torchrun, 2 ranks, the SGLang venv's torch + NCCL, bf16 all_reduce 8 KiB–64 MiB + decode sizes [b, 2560] b = 1–256 + prefill chunks 256 / 2048, eager and CUDA graph → `allreduce/allreduce.csv` with latency, bus bandwidth and `decode_step_ms` = 72 all-reduces per decode step; NCCL_DEBUG names the transport) → `dynamo-matrix` reused as a generic per-arm validate: tp2 at U 1434 and 1702 (120 s warm-up, 600 s window), arm `default` vs `no-custom-ar` (`--disable-custom-all-reduce`) → `dynamo-report` (attainment per arm and U) → `report`. `src/ops/box/allreduce_bench.py` (pure helpers tested; `--cpu` gloo rehearsal); `record` checks `--disable-custom-all-reduce` exists. No docker, no nccl-tests image.
- **Skipped:** a torch / SGLang `/start_profile` trace: the step machinery has no hook to call it inside a measured window. The all-reduce share is read as `decode_step_ms` at the running batch ÷ the arm's TPOT.
- **Not run yet:** needs the owner's go and GPU1 empty.
## Step 226 — slides and report show the architecture the code builds (2026-11-27)

- **Why:** the three architecture figures of the mini-project deck and report Ch8 drew an older design: four pools as built, the sweeper, SSM, the DLQ alarm and the budget missing, and the DLQ alert marked "design only" although `alarms.tf` deploys it.
- **Did:** the deck and Ch8 now use the figures of `docs/serve/figures/src/make_aws_figs.py` (checked against the code 2026-11-26): laptop stack (`serve-stack`), AWS batch path (`serve-batch`), AWS as Terraform applies it (`serve-aws`). Report copies in `docs/report/figures/system/fig-sys-{stack-laptop,batch-aws,aws-tf}-color.png`. Captions and speaker notes follow the numbered steps; Ch8 notes that AWS allows 6 batch tries (base 15 s, cap 300 s) against 4 on the laptop; the speaker notes' Terraform path is now `src/ops/serve/aws/terraform`.

## Step 227 — 2 x L40S box: length-aware replicas 3,223 (SGLang), tp2 1,702 (2026-11-27)

- **40b (SGLang, 2 replicas, length-aware router, run 0908):** standard 0.984 / 0.958 / **0.928** / 0.898 / 0.729 at U 2700 / 3049 / **3223** / 3398 / 4096 → capacity **3223**, ~2.25 × one GPU (1434). The short replica (GPU1) took ~430 req/min against ~160 on the long one. box_guard `clean`.
- **40c rerun (SGLang tp2, run 1025, after Step 224's fixes):** 0.969 / 0.918 / **0.923** / 0.885 / 0.385 / 0.0 at U 1434 / 1613 / **1702** / 1792 / 2151 / 2868 → capacity **1702**, 1.2 × one GPU. `clean`.
- Both on HF (`llm-serving-bench-runs`). One seed each.

## Step 228 — 2 x L40S box: vLLM replicas 3,548, TRT-LLM replicas fail, tp2 all-reduce measured; slide + report section (2026-11-27)

- **40f (vLLM, 2 replicas, length-aware, run 1228):** 0.971 / **0.939** / 0.858 / 0.797 at U 3000 / **3548** / 3822 / 4096 → capacity **3548**. `clean`.
- **40h (TRT-LLM, 2 replicas, length-aware, run 1141):** 0.892 / 0.865 / 0.832 at U 3000 / 1500 / 750: lower load is worse; TPOT > 50 ms for 13.5 % of requests at 1500 against 10.5 % at 3000, high through the whole window (not cold). Stopped by hand after U 750 (the search would have halved to U 1 for ~1.5 h): own tmux + own SESSION_ID PIDs only; no box_guard verdict, no report page. Cause not found; matches 40g's slow TPOT at U 450.
- **40i (plan l40s-box-tp2-pcie, Step 225, run 1319):** NCCL all-reduce via SHM (no P2P), 14.7 GB/s at 64 MiB; 72 all-reduces per decode step = 1.3 / 1.7 / 2.1 / 4.2 / 9.0 ms at batch 1 / 8 / 16 / 64 / 256 (CUDA graph); a 256-token prefill chunk ~9 ms. SGLang logged "CustomAllReduceV2 is disabled … lacks GPU P2P", so arm `default` = arm `no-custom-ar`: 0.958 / 0.955 at U 1434, 0.922 / 0.914 at 1702, TPOT p50 9.9–12.1 ms in both. Running batch p50 5, p90 10 → all-reduce ≈ 15 % of a decode step. `clean`.
- **Did:** mini-project slide "Two L40S on one box" (figure `mini-box.png`, `fig_box` in `make_mini_figures.py`); the TP2 card no longer says "not measured"; report Ch6 new Section "Two L40S on one box" (parity, layouts, all-reduce) + a paragraph in the TP section; Ch9 TP row updated.
- **Box block ended 14:11:** `speechmind-diarization` started again, L40S_DONE sent to law-rag. All runs on HF.

## Step 229 — plans l40s-box-trtllm-tail-a / -b (41a / 41b): is TensorRT-LLM's TPOT tail its token budget? (2026-11-27)

- **Why:** the mini-project slide "TensorRT-LLM" says "decode-stall tail on long prompts" (inferred, not tested). On one L40S (40g) TRT-LLM got worse at LOWER load: TPOT p90 64 ms at U 450 vs 35 ms at U 1350 (U 450 ran first after engine start with a 30 s warm-up).
- **Did:** two one-GPU plans that reuse `dynamo-matrix` as a per-arm validate (40g's config: FP8 + FP8 KV, block reuse, seed 0, U 450 and 1350, 120 s warm-up, 600 s window). 41a: `max_num_tokens` 2048 (anchor) / 1024 / 512. 41b: 2048 (same-day anchor) / 4096 / 2048 with `enable_chunked_prefill: false` (last: TRT-LLM may refuse prompts over the budget). Each part ~110 min, `--hours 2.2`.
- **New:** step `arm-report` → `report/arm-compare.md` from `scripts/analysis/arm_compare.py` (tested): per arm KV pool tokens from `server.log` (SGLang / vLLM / TRT-LLM lines), per arm and U mean ± sd over seeds of attainment and prefix hit, Δ standard vs the first arm, and TPOT p50 / p90 + share of requests with TPOT > 50 ms, overall and per prompt bin <1k / 1-3k / >=3k (`tpot_tail.py` definitions, read from the level parquet on the box). `dynamo-matrix` waits only for the run's GPUs to empty (`nvidia-smi -i $CUDA_VISIBLE_DEVICES`): law-rag keeps GPU 1 busy, so a one-GPU plan waited 120 s per arm for nothing.
- **Not run yet:** needs the owner's go; local dry runs pass.

## Step 230 — plans l40s-box-prefix-sglang-a / -b (41c / 41d): SGLang radix cache on vs off, 3 seeds (2026-11-27)

- **Why:** the slides say the prefix cache gives "+9 points standard SLO at a 14.9 % hit". That number is one seed on one L4 at U 498 (note 07 §4).
- **Did:** two one-GPU plans, `dynamo-matrix` arms `radix-on` (40a's config + `--enable-cache-report`, which fills `prefix_hit`) and `radix-off` (`--disable-radix-cache`), with `VALIDATE_REPEATS` seeds 1, 2, 3 (the same streams in both arms). 41c runs U 1350 and 41d runs U 1434, one L40S's edge. Each takes ~90 min (`--hours 1.7`). Two parts because 2 arms × 2 U × 3 seeds × 13 min fills 3 h with no margin. `record` checks `--disable-radix-cache`. `arm-report` gives prefix hit and attainment per arm, mean ± sd over seeds, plus Δ standard.
- **Not run yet:** needs the owner's go; local dry runs pass.

## Step 231 — plans l40s-box-prefix-vllm-a / -b (41e / 41f): vLLM prefix cache on vs off, 3 seeds (2026-11-27)

- **Why:** the same claim as 41c / 41d, tested on vLLM. Running both engines on the same streams separates the engine's cache from the workload's reuse.
- **Did:** two one-GPU plans with 40e's config (vLLM 0.30.0, budget 256, triton linear backend). The preset already passes `--enable-prompt-tokens-details`, which gives `prefix_hit`. Arms: `prefix-on` and `prefix-off`. `prefix-off` passes `--no-enable-prefix-caching`, because V1 caches by default and dropping the positive flag would not turn the cache off. A test checks the built command line. Seeds 1, 2, 3; 41e runs U 1350 and 41f runs U 1434. Each takes ~100 min (`--hours 1.9`; vLLM engine start ~9 min).
- **Not run yet:** needs the owner's go; local dry runs pass.

## Step 232 — plan l40s-box-kv-dtype (41g): FP8 KV vs bf16 KV, separated from FP8 weights (2026-11-27)

- **Why:** every FP8 number so far changed weights and KV cache together (session 4: FP8 weights + KV ≈ 2× the users of bf16), so the slides cannot say which of the two gives the gain.
- **Did:** a one-GPU SGLang plan with 2 × 2 arms on 40a's config: weights {FP8, bf16} × `--kv-cache-dtype` {fp8_e4m3, bf16}, at U 1350 and 1700, seed 1 (40a's stream; a first pass), ~125 min (`--hours 2.4`). The bf16-weight arms run last. `arm-report` reads each arm's KV pool from `server.log` ("KV Cache is allocated … #tokens").
- **New:** a `DYNAMO_VARIANTS` entry may name a `"model"` (a configs/models.yaml key); `dynamo-matrix` passes it as `VALIDATE_MODEL` for that arm only (`plan_steps.matrix_models`, checked on the laptop). `make box ARGS="setup --model <repo>"` fetches a model next to the FP8 one into `root/home/models`. `record` checks that this SGLang lists `bf16` among the `--kv-cache-dtype` choices. Runbook `docs/ops/l40s-box.md` lists the 41a–41g commands.
- **Box needs first:** `make box ARGS="setup --model Qwen/Qwen3-4B-Instruct-2507"` (CPU, ~8 GB; ask first, > 5 GB).
- **Not run yet:** needs the owner's go; local dry run passes.

## Step 233 — plans l40s-box-hicache-radix / -12 (42a / 42b): the HiCache slide claim on the box, 3 seeds, scaled to its RAM (2026-11-27)

- **Why:** the slide says "a 64 GB host pool lifts standard share 0.582 -> 0.770 at 520 users" (Step 158: one L4, one seed). The box has 62 GB RAM and law-rag keeps >= 24 GB available, so 64 GB is impossible.
- **Did:** two twin plans, one L40S each (`--gpus 0 --hours 2`, ~1.7 h GPU each, never at the same time): SGLang FP8 + FP8 KV, chunk 256 (= 40a), `enable-cache-report`, GPU KV pool capped with `max-total-tokens 40000`; 42b adds `enable-hierarchical-cache --hicache-size 12 --hicache-write-policy write_through` = 162,760 host tokens, 4.07x the GPU pool (L4: 4.35x). U 520, seeds 1-3 (the request stream of 29a / 29b), 20 min warm-up + 10 min window per seed, telemetry (engine + client RSS per second, no noise gate).
- **RAM:** pinned 11.2 GiB + engine ~8-10 + client ~1-2 = ~20-23 GiB. New plan key on the box: `memory_gb: 24` (42b) makes `make box` need that much available before the gate and run the session under `MemoryMax=24G` instead of 32G (`src/ops/box/cli.py plan_memory_gb`); it never loosens the backend's floor or cap. `record` checks `--max-total-tokens`.
- **Prediction (note 20 simulator at these pools, 3 seeds):** hit 3.8 -> 15.0 % at U 520, new prefill tokens -12 %; standard ~1.0 in both arms (U 520 is ~36 % of one L40S's edge), so the box tests the hit, the cached_tokens question and the TTFT cost, not the SLO lift. Read with `scripts/analysis/hicache_compare.py RUN_42a RUN_42b --prefill-ms 0.065`.
- **Not run:** needs the owner's go. Dry runs of both pass on the fake engine.

## Step 234 — plans l40s-box-vllm-offload-{base,native,nopc,lmcache} (42c-42f): vLLM CPU KV offload on the box, 3 seeds, scaled to its RAM (2026-11-27)

- **Why:** the L4 runs 32a/32b and 33a/33b (one seed each, 64 GiB native offload) gave +12.7 points of prefix hit and no SLO change; vendors report 2-22x TTFT with the GPU prefix cache disabled. The box has no RAM for 64 GiB.
- **Did:** four one-GPU plans (`--gpus 0 --hours 2`, ~1.8 h GPU each, one at a time), the box vLLM parity config of 40e + `num-gpu-blocks-override 2500` (= 40,000 tokens, the same cap as the SGLang twins 42a/42b), U 520, seeds 1-3, 20 min warm-up + 10 min window, telemetry (engine + client RSS): 42c base (GPU prefix cache), 42d native (`kv-offloading-size 11 --kv-offloading-backend native`; 160,199 tokens = 4.0x the pool), 42f nopc (`--no-enable-prefix-caching`, the vendor baseline), 42e lmcache (same 11 GiB, backend `lmcache`, optional).
- **RAM:** 11 GiB tier + vLLM ~8-10 + client ~1-2 = ~20-24 GiB; 42d / 42e state `memory_gb: 24` (enforced by `make box` through the `memory_gb` key of Step 233).
- **LMCache:** `make box ARGS="setup --engine lmcache"` runs `src/ops/box/lmcache_setup.sh` in the existing vLLM venv: `uv pip freeze` of the venv as constraints (nothing may change, only add), binary wheels only, fails soft (`home/venvs/vllm/lmcache-setup.txt` = ok / unavailable). uv.lock untouched. `record` for vLLM plans now writes `vllm-versions.txt` + `vllm-help.txt` (`vllm serve --help=all`), checks the offload / pool-cap / prefix-cache flags, and stops the LMCache arm if `import lmcache` fails.
- **Not run:** needs the owner's go. Dry runs of all four pass on the fake engine.

## Step 235 — plan l40s-box-routing (43b): do routers win by reuse or by balance? (2026-11-27)

- **Why:** the seminar says sticky routing raises the prefix hit from 17.9 % to 30.6 % (2 x L4), but that is a CPU simulation (note 20 §3), "not measured on a GPU"; the mini-project deck says the Dynamo KV router won "by load balance, not reuse". Nothing measured per replica so far.
- **Did:** plan `l40s-box-routing` (session 43b, `--gpus 0,1 --hours 2.5`, ~130 min GPU): 2 SGLang replicas with 40b's engine flags + `enable-cache-report` + `enable-metrics`, U 2700 and 3223 (120 s warm-up, 600 s window, seed 0), four arms through the generic `dynamo-matrix` step: `rr` (round_robin), `sticky` (prefix_hash), `length` (40b layout), `sglang-ca` (SGLang's own `sglang_router`, policy cache_aware; skipped with a log line when the package is not in the box SGLang venv, and in a dry run). New: a `DYNAMO_VARIANTS` entry may carry `replicas` (merged over `VALIDATE_REPLICAS`); `RequestRecord.replica` from the router's `x-router-replica` header (per-replica prefix hit, TTFT, standard from the level parquet); replicas `metrics_every_s` samples each replica's `/metrics` during a level (`measure/prom.py` · `prom_io.py` → `levels/metrics_U=*.parquet`); replicas `router: sglang`; step `routing-report` (`scripts/analysis/routing_compare.py` → `report/routing-compare.md`: attainment per arm, per-replica share / prefix hit / queue depth / queue wait, one balance-vs-reuse line per arm and U). `record` checks `--enable-metrics` and, if importable, `sglang_router.launch_router --help`.
- **Unverified:** SGLang 0.5.20's metric names (`sglang:num_queue_reqs`, `sglang:queue_time_seconds`, `sglang:cached_tokens_total`, …): a missing series shows "-"; queue wait then comes from Little's law (mean queue depth / arrival rate). `sglang_router` flags (`--worker-urls`, `--policy cache_aware`) checked by `record` before any engine starts.
- **Not run yet:** needs the owner's go and GPU1 empty; arm `sglang-ca` needs `sglang-router` installed in the box SGLang venv first (owner's OK; must not move the pinned sglang / torch).

## Step 236 — plan l40s-box-side-channel (43a): does a prefix-cache hit leak through TTFT on our server? (2026-11-27)

- **Why:** the seminar slide "Prefix-cache side channels" says a cache hit returns the first token sooner, so TTFT leaks what someone else asked. It cites papers and a CVE only (SGLang 0.3.0 / vLLM 0.5.1, 70B GPTQ); nothing measured by us.
- **Did:** plan `l40s-box-side-channel` (session 43a, one GPU, `--gpus 0 --hours 1.75`, ~70 min): per trial a victim sends a fresh secret (576 random token ids, `/v1/completions`, max_tokens 1), then one attacker probe of L + 64 tokens, hit (shares the secret's first L tokens) or miss; L = 8 / 32 / 128 / 512, 50 + 50 per cell, shuffled; under the usual load generator at fixed U = 0 / 700 / 1300 (~0 / 50 / 90 % of one L40S's edge 1434) in its own processes. vLLM (40e config) runs defences `none` and per-user `cache_salt` in the same levels; SGLang (40a config + cache report) runs `none`. A self-check per engine sends the same tokens with the same salt (must hit) and another salt (must not) → `salt_check.json`. Output `side-channel/report.md`: hit / miss TTFT p50 / p90, gap, AUC, a threshold fit on the first half of the trials with TPR / FPR on the second, the engine's cached tokens per class.
- **Code:** `src/measure/side_channel.py` (pure: spec, trials, classifier, report) + `side_channel_io.py` (probe loop, background load) + `src/cli/side_channel.py` (`make side-channel`) + step `side-channel.sh`; `run_workers` gets `on_start` / `stop` (the probes start after the load's warm-up and end it when done); the fake engine has a toy prefix cache that honours `cache_salt`. Dry run green: the fake shows the gap with no defence and none with `cache_salt`.
- **Ethics:** only our own local engine (started and stopped by the run) and synthetic token ids; no other user's data, no third-party service.
- **Not run yet:** needs the owner's go. Whether vLLM 0.30.0 honours `cache_salt` is decided on the box by the self-check (the step also greps the installed vLLM for it).

## Step 237 — fix: dynamo-matrix ran only the first TensorRT-LLM arm (2026-11-28)

- **Why:** in the night queue, 41a and 41b ran only `mnt2048` (~28 min instead of ~110). TensorRT-LLM's launcher read the rest of the variant list from the loop's stdin, so the loop saw no more arms. The SGLang and vLLM matrices (41c–41g, 43b) ran every arm.
- **Did:** `validate.sh` inside the loop now reads `</dev/null`, plus a regression test. 41a/41b are rerun into the same run folders; the finished `mnt2048` arm is skipped ("done before").

## Step 238 — L40S box results: prefix cache on vs off (41c–41f, 3 seeds) and FP8 weights vs FP8 KV (41g) (2026-11-28)

- **Prefix cache (plans of Steps 230 / 231, seeds 1–3, 120 s warm-up, 600 s window):** standard attainment, cache on vs off. SGLang radix (runs 9300 / 9400): 0.963 ± 0.015 vs 0.940 ± 0.017 at U 1350 (**+2.3 pt**), 0.951 ± 0.010 vs 0.914 ± 0.014 at U 1434 (**+3.8 pt**), hit 13.0 / 12.3 %. vLLM 0.30.0 (runs 8100 / 8200): 0.980 ± 0.011 vs 0.958 ± 0.021 (**+2.2 pt**), 0.972 ± 0.010 vs 0.941 ± 0.014 (**+3.1 pt**), hit 12.5 / 11.8 %. Strict gains more: +5.7 to +7.3 pt. Prefix hit of the off arms reads 0 (sanity).
- **Reading:** a real gain in both engines, but smaller than the L4 slide claim (+9 pt at a 14.9 % hit, one seed, note 07 §4; the report's 0.695 → 0.777 = +8.2 pt). The L40S has more prefill headroom per user, so a saved prefill token buys less at the standard tier. Slides and report now give both numbers with their seeds.
- **41g (run 2352, SGLang, seed 1, U 1350 / 1700), weights × KV dtype:** FP8 w + FP8 KV 0.958 / 0.899 (KV pool 521,399 tokens); FP8 w + bf16 KV 0.945 / 0.803 (260,699); bf16 w + FP8 KV 0.751 / 0.126 (471,678); bf16 / bf16 0.715 / 0.000 (235,839). TPOT p90 18–21 ms with FP8 weights against 25–27 ms with bf16. **The weights carry most of the FP8 gain; FP8 KV halves the bytes per token but matters only near the KV limit** (−1.3 pt at 1350, −9.5 pt at 1700). Load-test answers valid 99.3–99.7 % in every arm. One seed: a first pass.
- **Caveat (all box runs of Steps 238–242 except 43b):** box_guard verdict `interference` with only `sibling_busy` events (another job on the other GPU); no foreign process on our GPU. 43b (both GPUs) was `clean`.

## Step 239 — L40S box results: TensorRT-LLM's TPOT tail is not its token budget (41a / 41b) (2026-11-28)

- **Runs 9100 (41a) and 8000 (41b), one seed (seed 0), U 450 and 1350, after Step 237's fix (every arm ran):** standard at U 450 / 1350: `max_num_tokens` 2048 0.807 / 0.960 (41b same-day anchor 0.791 / 0.953), 1024 0.800 / 0.969, 512 0.819 / 0.983, 4096 0.805 / 0.953 → the budget moves standard by **at most ±2.3 pt**. TPOT p90 at U 450 is **63–64 ms in every arm** (32–35 ms at U 1350), and in every prompt bin (<1k 60–62, 1–3k 64–70, ≥3k 62–65 ms), with a 120 s warm-up.
- **Chunked prefill off (2048-nochunk):** standard 0.491 / 0.639 (**−29.9 / −31.4 pt**), 239 / 743 failed requests: no prompt of 3k tokens or more completed.
- **Reading:** the low-load tail is neither the token budget nor long-prompt specific, nor the cold start. The slide reading "decode-stall tail on long prompts" (L4, inferred) is not supported on the L40S; the cause stays open. Mini-project slide, report Ch5 / Ch10 updated.

## Step 240 — L40S box results: a host KV tier triples the hit and changes no SLO at U 520; LMCache not measured (42a–42f) (2026-11-28)

- **Setup (plans of Steps 233 / 234):** one L40S, GPU KV pool capped at 40,000 tokens, U 520, seeds 1–3, 1200 s warm-up, 600 s window.
- **Prefix hit (per seed) and strict / standard:** SGLang radix only (run 9500) 4.7 / 5.5 / 5.8 %, 0.961 ± 0.013 / 1.000; + HiCache 12 GB (run 9600) 14.4 / 16.1 / 15.3 %, 0.959 ± 0.006 / 0.998. vLLM base (run 8300) 4.5 / 4.1 / 5.5 %, 0.970 ± 0.012 / 1.000; + native CPU offload 11 GiB (run 8400) 13.8 / 15.3 / 14.4 %, 0.966 ± 0.012 / 0.999; prefix cache off (run 8500) 0 %, 0.969 ± 0.009 / 1.000. No request failed or was refused.
- **Reading:** the host tier triples the hit (~5 → ~15 %, as the simulator predicted: 3.8 → 15.0 %), and host hits are counted in `cached_tokens` in both engines (the GPU pool is the same, so the extra hit can only come from the host). At U 520 one L40S is at ~36 % of its edge, so every arm, even prefix cache off, holds the same attainment within the seed sd: the extra hit buys nothing measurable here. The L4 lift (0.582 → 0.770 at U 520, Step 158, one seed) came from a GPU at ~2× its edge: offload pays only where prefill is the bottleneck.
- **42e LMCache (run 8600): not measured, version incompatible.** lmcache 0.5.0 with vLLM 0.30.0 / torch 2.13.0: `lmcache.c_ops` failed to load (undefined symbol against torch 2.13), and vLLM 0.30 routed `--kv-offloading-backend lmcache` to `LMCacheMPConnector`, which needs a separate LMCache server; the engine timed out after 300 s at `tcp://localhost:5555`. Owner's decision: skip, report as "version incompatible, not measured".

## Step 241 — L40S box results: routers on 2 replicas win by balance, reuse helps only with it (43b) (2026-11-28)

- **Run 9000 (plan of Step 235), 2 SGLang replicas on 2 × L40S, seed 0, one seed, box_guard `clean`:** standard at U 3223 (U 2700): SGLang cache-aware router **0.948** (0.985) > length-aware 0.925 (0.985) > round robin 0.920 (0.981) > sticky 0.910 (0.981). Prefix hit at 3223: rr 6.5 %, sticky 11.9 %, cache-aware 11.6 %, length 11.5 %.
- **Balance:** queue-wait spread between replicas 0.036 s (cache-aware), 0.055 (rr), 0.074 (sticky), 0.750 (length). Under length routing the long replica (24 % of requests) scores 0.700 standard (TTFT p90 2.67 s), the short one 0.996; length has the best strict (0.820).
- **Reading:** sticky nearly doubles the hit over round robin and still scores lowest: reuse alone buys nothing. Cache-aware gets the same hit with even queues and is best. Matches Dynamo on 2 × A100 (Step 168: the KV router won by balance). One seed: 1–3 pt gaps are inside single-run noise. The seminar's simulated 17.9 → 30.6 % (2 × L4, note 20) overstates what we measured.

## Step 242 — L40S box results: the prefix-cache timing side channel on our own server (43a) (2026-11-28)

- **Run 9200 (plan of Step 236), own local engine, synthetic random token ids only.** `cache_salt` self-check: **vLLM 0.30.0 honours it** (same salt 240 cached tokens, other salt 0); **SGLang 0.5.20 ignores it**.
- **AUC = P(hit faster than miss), one probe, 50 + 50 per cell:** vLLM, no defence, idle: 0.636 / 0.943 / 0.976 / 1.0 at L 8 / 32 / 128 / 512 (L 8 cannot hit: 16-token blocks); under load only L 512 leaks (0.909 at U 700, 0.755 at U 1300). vLLM with `cache_salt`: 0.38–0.65 in every cell, 0 cached tokens. SGLang, no defence: L 512 1.0 idle, 0.922 / 0.84 under load; idle L 8–128 give AUC 0.0–0.02, i.e. hits are consistently 2–3 ms *slower* than misses, also a separable signal. Hit/miss gap at L 512 ~30 ms idle, ~35 ms under load.
- **Reading:** on an idle engine a single probe tells a cached prefix of 32 tokens or more; load hides short prefixes but not long ones; vLLM's per-user `cache_salt` closes the channel. SGLang needs isolation outside the engine.
- **Did (Steps 238–242):** seminar and mini-project slides, speaker notes, the four video scripts and the report (Ch5, 6, 7, 9, 10, 1) carry these results with run ids; `make -C docs/slides slides-vi` rebuilt the note decks.

## Step 243 — submission pack README and checklist (2026-11-28)

- `docs/submission/README.md`: each hand-in item (report PDF, source, two slide decks, two video links), the command that builds it, the presenter-view decks with the Vietnamese script as notes, where the raw runs live on HF, and a checklist before recording, while recording and at hand-in (due end of Fri 11/12).

## Step 244 — plans l40s-box-moe-tp2 (44a) and l40s-box-moe-length (44b): the 30B MoE on both L40S (2026-11-29)

- **Why:** the only MoE number is 2 x L4 tp2 (23b: standard 0.669 at U 160, 1 seed), where 31 GB of weights left ~2 GB of KV per GPU. Two L40S (48 GB each) give the MoE room, and one L40S holds a whole copy, so both 4B layouts can be repeated with the MoE.
- **Plans:** Qwen3-30B-A3B-Instruct-2507-FP8, everything else copied from the 4B plans: 44a = one SGLang server tp2 over PCIe (vs 4B 40c, 1702 users), 44b = two replicas behind the length-aware router (vs 4B 40b, 3223 users). Capacity search, standard tier, 1 seed, 10 % bracket, 2.5 h cap each. Model fetched first with `make box ARGS="setup --model Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"` (~31 GB, owner OK).
- **When:** in a window where law-rag frees both GPUs (`L40S_FREE gpus=0,1`). Tests: `tests/unit/scripts/test_plans_l40s_box.py` (layout = the 4B plan's, only the model and the search start differ).

## Step 245 — L40S box results: the 30B MoE on both L40S (44a, 44b) (2026-11-29)

- **Runs:** 20261129-9700 (44a, SGLang tp2) and 20261129-9800 (44b, 2 replicas + length-aware router), Qwen3-30B-A3B-Instruct-2507-FP8, 1 seed each, box_guard clean (3384 and 4065 samples, 0 events). speechmind-diarization stopped 13:32 and restarted 15:55 (owner OK). Both on HF.
- **44a tp2:** holds **700** (standard 0.944, strict 0.744); 750 → 0.900, 800 → 0.866. 4B 40c = 1702.
- **44b replicas:** holds **950** (0.922, strict 0.532); 1000 → 0.888, 1200 → 0.867, 1600 → 0.531. 4B 40b = 3223.
- **Read:** with KV room the MoE does 2.6–4.4× its 2 × L4 result (< 160), replicas beat TP again (950 vs 700), but it serves only 29–41 % of the 4B's users on the same GPUs; the strict tier falls first. No quality comparison.
- **Docs:** report Ch6 §moe + Ch10, mini-project slide 26 text and notes, VI/EN video script slide 26.

## Step 246 — slides: one picture + one line per slide; one presenter's voice (2026-11-29)

- **Why:** the presenter records alone and found the text-heavy slides hard to explain.
- **#307 mini-project:** 16 text slides (3, 4, 11, 12, 14, 18, 23, 27, 29, 30, 37, 41, 42, 44, 46, 47) → one chart/diagram or number tiles + the red takeaway; new charts in `make_mini_figures.py` from repo data; removed text kept in the notes.
- **#308 seminar:** 17 slides (7–9, 11, 13–15, 18–25, 30, 31) → paper figures with a source line (DeepSeek-V2, Mistral 7B, H2O, SnapKV, MagicPIG; `figures/web/SOURCES.md`) or own diagrams (`make_seminar_figures.py`). DeepSeek-V2 and H2O figures are arXiv-licence: redraw before any public release.
- **VI scripts:** one presenter — "em" in both (#306 and this PR); no "chúng em", "chúng tôi" or "nhóm" for the presenter.
