# Optimization plan: GPU speed of the serving pool, from the head-of-line miss to the hardware picture

Date: 2026-10-25. Status: **proposal, nothing run**. Phase 0 (free analyses, telemetry, paired harness) can start now;
every GPU step waits for the Modal credit reset (about 90 USD, expected 2026-11-01). Scope: one pool of
Qwen3-4B (FP8 weights, FP8 KV) on L4, vLLM 0.30.0 and SGLang 0.5.20, as measured in notes 06-22 and Steps 167-170.
Inputs: [`roadmap.md`](roadmap.md), notes 07, 10, 11, 15, 16, 20, 21, 22, 28, 40, 41, `docs/reports/results-slo-table.md`,
`docs/ops/compute-log.md`, and a reading of the public repos of one GPU-serving engineer (zipformer-asr-lite,
vieneu-tts-lite, plus the engines he follows: guidellm, DeepInfer, DeepGEMM, beta9). From that reading we take a
**method** (profile before fixing, paired measurement, quality under load, short requests behind long ones), not code.

Labels: **[measured]** in this repo (cite the Step), **[claim]** vendor or blog, **[est]** estimate from reading or arithmetic.
Every gain below is a hypothesis until a run says otherwise; each item has a stop rule.

Settled (do not reopen): strict SLO on 1 x L4 is out of reach and not searched (user decision, Step 59); INT4 weights closed by the
quality gate (acc -1.1 pt, PPL +5-11 %, Step 20/22); FP8 KV passes quality (Step 59); a vLLM or SGLang rewrite, new kernels and
Hopper-only libraries (DeepGEMM needs sm_90a, the L4 is sm_89) are out. Already measured and **not repeated** (rule "reuse before
measure"): chunk 256/512/1024 (Steps 31-33), FlashInfer vs triton attention (note 06), EAGLE3 and NGRAM (note 09, roadmap), PD on 2 x L4
(Steps 61-73), multi-LoRA, MoE, embedding and VLM sidecars, cold start with GPU snapshot (Step 144), the Mac with llama.cpp (Step 147).

---

## 0. Primer: where one L4 loses its users, from what we already measured

```
 1 x L4, vLLM FP8, standard SLO (1 s TTFT / 50 ms TPOT), edge ~225 users (3 seeds, Step 98)
 misses       74-94 % of misses are TTFT at U <= 300 (Step 52)           -> the loss is waiting for the first token
 cause        no long (>= 3k tokens) prefill pending: ~2 % miss  |  one pending: 16-58 % miss    -> head-of-line behind long prompts
 GPU picture  util % and power do not show saturation; L4 sits at its 72 W cap from U 225; output tok/s is flat (Step 52)
 decode       single stream 43-46 tok/s vs a ~75 tok/s bandwidth ceiling (58-62 %, note 21)        -> decode is near its roof
 prefill      ~0.2 ms/token = ~5k tok/s (Step 59). 8 GFLOP/token x 5k = ~40 TFLOPS [est]            -> compare with the L4 FP8 peak (check the spec sheet)
 tried        chunk 256/512/1024: stalls vs first-token waits trade, no chunk reaches 90 % (Step 33)
              prefix cache +9 pt at a 15 % hit; HiCache and host offload raise the hit +12 pt but the SLO stays inside noise (Steps 169, 170)
              TRT-LLM on L4: standard 0.667 at U 260 (Step 80), run with a 256 token budget -- the same setting that wrongly collapsed it on L40S (Step 167)
```

Reading: the pool is **prefill-bound with head-of-line blocking**, not decode-bound. That points at scheduling (who gets the
GPU next), not at faster arithmetic. Three things follow: (1) any change that does not touch the wait behind a long prefill is
unlikely to move the standard edge (this matches offload and chunk results); (2) the L4 power cap may be a hidden limit, nobody
logged SM clocks; (3) our deltas of 0.01-0.03 are inside seed noise (sd 0.02-0.05, Step 59, 167), so small effects need paired runs.

Hypotheses behind this reading (his rule 5: write inference as inference, each with its check):

| Claim | Evidence now | Status | Check |
|---|---|---|---|
| Standard misses come from waiting behind a long prefill | 2 % vs 16-58 % miss by pending long prefill (Step 52) | measured, per run only | 0.1 by bucket and engine |
| L4 is power-capped and clocks drop under load | util and power flat at 72 W from U 225 | inferred, clocks never logged | 0.5 sampler |
| Decode is near its roof | 43-46 of ~75 tok/s single stream (note 21) | measured | none |
| Prefill ceiling ~5k tok/s explains the edge | 0.2 ms/token (Step 59) | inferred | 0.12 arithmetic |
| The client does not cap high-U edges | 4 x L4 needed 4 worker processes (Step 85) | unknown | 0.10 probe |
| Offload hits are on prompts that were never the problem | hit +12 pt, SLO flat (Steps 169, 170) | inferred | 0.2 |

What the reference engineer's method adds, in four rules we adopt: profile what the GPU is doing before changing anything
(his GPU was 20-60 % busy, the cause was CPU waiting, found only by sampling); one change per run with a switch to turn it off;
check that answers do not change under load; and look at **short requests waiting behind long ones** by length bucket (his short
sentences waited 2.87 s behind a FIFO queue vs 0.10 s alone).

---

## 0b. Method: nine rules taken from PHASE1.md and OPTIMIZATION.md of zipformer-asr-lite

Same question as ours ("how many users does one GPU serve inside a latency limit"). He answers it in two documents: first
understand and measure the unmodified server, then change one thing at a time. What we copy, and where it lands:

| # | His rule (example) | Our application | Where |
|---|---|---|---|
| 1 | Read the baseline's code and write its request path and **built-in limits** (15 decoding at once, unbounded queue, reject only > 300 s) before measuring | One page for vLLM/SGLang on 1 x L4: max concurrent sequences, token budget, KV pool tokens, max model length, queue behaviour, what the engine rejects | 0.11 |
| 2 | The baseline must match before comparing (his Python port was 4-10 % slower than C++, so C++ stayed the baseline) | Every variant first matches the base at light load (our parity probe); a variant that fails parity is not compared at high load | 0.9 |
| 3 | One request alone first: fixed cost plus a per-unit cost ("90 ms + 5 ms per second of audio") | TTFT = a + b x prompt tokens and TPOT vs batch size, per engine and config | 0.8 |
| 4 | Name each load shape by its real-world twin and give the arithmetic (N speakers -> one request every 10/N s) | Table U -> offered requests/s and tokens/s for our closed loop; open-loop and burst named the same way | 0.12, 3.x |
| 5 | "Why capacity stops there" is written as **inference, not profiled**, each claim with its check | Hypothesis table in section 0 (claim, evidence, status: inferred / profiled / measured) | section 0 |
| 6 | A "Limits" list in every document (one machine, one run per level, order not interleaved, few requests at small levels) | Every Step in the CHANGELOG for this plan ends with Limits; run rows carry machine and order | all phases |
| 7 | Anyone recomputes every table from raw per-request files without a GPU, and the rerun command and cost are printed | `scripts/analysis/slo_table.py` already does this for the SLO table; extend the same promise to each new table, and write the rerun cost per plan | 0.13 |
| 8 | Every optimization states **what it costs** ("at light load each sentence is slightly slower") and the failed attempt is written down | Each phase result has "cost" and "tried and failed" lines (short-first: long-prompt wait; async: ?) | all phases |
| 9 | Warm to the boundary before serving (largest batch at start, so memory peaks before traffic) | Pool "ready" only after the longest prompt has run once; first-request latency after cold start measured | 1.4 |

Two habits that are free: pass criteria written before the run ("every request succeeds and P90 <= limit"), and an
arithmetic cross-check of a measured ceiling (his "about 410 audio-seconds per second, measured ~350"). Ours is 0.12.

---

## 1. Goal and measurable targets

Goal: say with evidence what limits one L4, lift the standard edge if scheduling can, and make every small claim in chapter 7
survive a paired re-run. We do not promise a gain; a clean "no" with the reason is an acceptable result.

| Metric | Baseline (source) | Target | Stop rule |
|---|---|---|---|
| 1 x L4 vLLM standard edge (users, mean - sd >= 0.90, 3 seeds) | ~225 (Step 98) | >= 260 with short-first scheduling (1.1) | no gain beyond seed noise after 3 seeds: report as negative |
| TTFT p90 of requests < 1k tokens at U 225 | not tabulated by bucket | table by bucket, before and after 1.1 | - |
| TRT-LLM on 1 x L4 with budget 2048, standard at U 260/320 | 0.667 / 0.672 at budget 256 (Step 80) | >= vLLM (0.861 at U 320) to reopen the question | stays below vLLM: keep "stops", now with a valid comparison |
| Paired effect of host KV offload at U 520 | +0.016 standard, unpaired, two containers (Step 170) | paired ABBA, 3 rounds, effect with interval | interval contains 0: say "no SLO effect" |
| Hardware picture of the knee | util % and power only | SM clock, throttle reasons, memory util, engine CPU % per second at U 150/225/320 | - |
| Quality under load and on cache hits | vLLM canary identical across runs (Step 52); offload answers not compared | 100 % identical tokens (temperature 0) for hit vs miss and load vs alone, or a listed diff | any diff: report rate and cause |
| Cost per user | no table | users per USD-hour for 1/2/4 L4 and L40S | - |

Why these: the standard edge is the number the report leads with; the others make it believable or explain it.

---

## 2. Phase 0: free analyses, telemetry and a paired harness (do first, no GPU)

**Why:** most of the question can be answered from logs we already have, and the harness changes decide whether later GPU
hours are readable. Everything here costs laptop time only.

| Task | Files | Why |
|---|---|---|
| 0.1 Bucketed wait table: TTFT p50/p90/miss rate by prompt-length bucket (< 1k, 1-3k, >= 3k) and by "a >= 3k prefill was pending at arrival", from the stored request logs of 9a/9b, 12a/12b, 24a, 32/33 | `scripts/analysis/` (new `length_wait.py` beside `l4_knee.py`), report page `results/analysis/report/` | Turns Step 52's "16-58 % vs 2 %" into a table per engine and per run; shows who is hurt and how much a short-first policy could win at most |
| 0.2 Cache-hit by bucket for 32/33: is the +12 pt prefix hit on short or on long prompts? | same script | Explains why offload raised hits but not the SLO (hits on prompts that were never the problem?) |
| 0.3 Answer identity for offload: compare token ids or text of 32a vs 32b and 33a vs 33b (same request stream) | `scripts/analysis/answers_compare.sh` (exists, Step 52) | First look at the identity target without any GPU |
| 0.4 Prefill roofline on paper: FLOP/token of Qwen3-4B, L4 FP8 and bf16 peaks from the NVIDIA sheet, 5k tok/s achieved, share of peak; same for decode bytes | `docs/notes/` new note | The hardware picture in numbers; a note for the seminar (compute-bound vs bandwidth-bound) |
| 0.5 Telemetry sampler: per second `nvidia-smi --query-gpu=utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw,clocks_throttle_reasons.active` plus engine process CPU % and RSS, written into the run summary next to the existing GPU util and power samples | `src/measure/` (extend the existing GPU sampler; additive keys only) | Answers "power-capped? CPU-bound?" in every later run at zero extra GPU cost |
| 0.6 Paired design in the runner: `VALIDATE_ORDER` A B B A inside one container, same seed per pair, summary reports the paired difference with a bootstrap interval | `src/measure/`, a plan field, unit test | Removes machine drift (Modal gives a different L4 each container) for effects below noise |
| 0.7 Cost table: users per USD-hour from the edges (225 / 640 / ~1200 users at 1 / 2 / 4 L4, L40S edge) and price per hour from the compute log (0.80 USD per L4-hour, Step 164) | `docs/reports/` and chapter 7 table | One readable cost number per layout |
| 0.8 Fit the fixed and per-unit cost: from light-load requests of existing runs, TTFT = a + b x prompt tokens (per engine, per config) and TPOT vs concurrent sequences; report a, b with intervals | `scripts/analysis/` (new `cost_fit.py`), table in `results/analysis/report/` | One calibrated pair per engine instead of loose numbers (~0.2 ms/token); feeds `predict_vs_measured.py` and lets two configs be compared by (a, b) |
| 0.9 Noise gate and parity: before and after each run record GPU model and UUID, SM clock, throttle reasons, GPU idle at start (<= 5 % for 5 s), container id; a run is labelled `noisy` if any check fails, and an A/B pair with different GPU models is rejected; a variant must match the base at light load (parity probe) before high-load levels run | `src/measure/` (additive keys in the run record), `slo_table.py` shows the label | Machines differ per container (Modal); this is the guard the ABBA order (0.6) needs to be believable |
| 0.10 Load-generator probe: event-loop lag and CPU of the client process per second, client location (inside the Modal container or not), and the U where lag exceeds 50 ms; compare 1 vs K workers | `src/measure/` sampler, plan `VALIDATE_WORKERS` (exists, Step 85; 4 L4 already needed it) | Shows whether the measuring client caps the high edges (1200 users) before we trust them or run Poisson at high rate |
| 0.11 Engine request-path page: built-in limits of vLLM and SGLang as we launch them (max sequences, token budget, KV pool tokens and the "maximum concurrency" the engine prints at start, queue and rejection behaviour) | `docs/notes/` new note, read from startup logs of stored runs, no GPU | Rule 1: know the limits before explaining the knee; also material for the seminar |
| 0.12 Ceiling arithmetic: requests/s capacity = prefill tokens/s / mean prompt tokens, users = req/s x (think + turn time); compare with the measured edge 225 and with the paper model (note 12) | same script as 0.8 | Cross-check of the knee from numbers alone; if it matches, the prefill-bound reading is supported; if not, something else limits |
| 0.13 Recompute promise: each new table has a one-line command that rebuilds it from the raw request files, and each plan states its rerun cost | `scripts/analysis/`, plan pages | Rule 7 |

- **Expected gain:** none directly; it may make 1.1 unnecessary or sharper. **Risk:** low; log files may lack the request-level
  fields (prompt length, pending-prefill flag); if so 0.1 needs the stored `requests.jsonl` from HF, still no GPU.
- **Acceptance:** 0.1 table for at least three runs; 0.5 sampler on a 2-minute smoke on a laptop with the fake engine; 0.6 test
  passes; 0.4 note reviewed.
- **Effort:** 6-7 days (0.1-0.7 about 3-4, 0.8-0.13 about 3). **Decision:** none.

---

## 3. Phases by impact / effort (GPU, after the credit reset)

One GPU start per batch of plans (rule "batch GPU sessions"); all plans are PRs first, user merges, then run.

### Phase 1: attack the head-of-line wait

**Why this phase:** the only mechanism our own data ties to the standard edge. Offload, chunk size and caching did not move it.

#### 1.1 Short-first scheduling on one L4

- **Idea:** the reference server admits short requests first and never makes a short sentence wait for a long batch. In vLLM the
  same effect is `--scheduling-policy priority` plus a per-request `priority` [est: check it is available in 0.30.0 and how it
  interacts with chunked prefill and preemption]. The gateway sets priority from prompt length bucket (known at admission).
- **Tasks:** engine preset variant `vllm-priority`; gateway or measure client sets the priority field; plan
  `one-l4-vllm-priority-{base,prio}` using the ABBA order of 0.6 at U 225 and 260, 3 seeds each.
- **Expected gain:** up to the share of misses behind a pending long prefill (Phase 0.1 bounds it) [est]. **Risk:** long
  requests wait longer (starvation); SLO tiers may judge them by TTFT too. Mitigation: aging (priority drops with waiting time) if
  the engine supports it, else report the long-bucket cost next to the short-bucket gain.
- **Acceptance:** edge >= 260 or a clear bucketed table showing where the gain is; no rise of failed requests; long-bucket
  TTFT p90 below its tier limit.
- **Effort:** 2 days code, ~$3. **Decision:** whether trading long-prompt latency for short-prompt latency is acceptable for the
  SLO tiers (likely yes for chat, check RAG).

#### 1.2 TRT-LLM on one L4 with a valid token budget

- **Why:** Step 167 showed "equal flag values across engines are not equal settings"; the L4 screen (19b) used the 256 budget that
  collapsed it on L40S, and the decision "TRT-LLM on L4 stops" (Step 80) rests on it. One L40S fix does not prove the L4 result is
  wrong: the single-stream TPOT of 80 ms (vLLM ~23 ms) is separate and unexplained.
- **Tasks:** plan `trtllm-l4-b2048` at budget 2048 (and 1024), U 260/320, 1 seed; if standard >= 0.86 run 3 seeds. Log the
  single-stream TPOT and the new sampler (0.5) to look for the CPU or per-iteration cause.
- **Expected gain:** a valid engine comparison on L4. **Risk:** low; TRT engine build time on Modal (note 22). **Stop rule:** below
  vLLM at U 320 with budget 2048: keep "stops" and write the reason.
- **Acceptance:** one table with budgets 256 / 1024 / 2048. **Effort:** 1 day, ~$2. **Decision:** none.

#### 1.3 Async scheduling on the engine

- **Why:** DeepInfer overlaps CPU batch scheduling with GPU execution ("zero-overhead scheduler"). If Phase 0.5 shows engine CPU %
  near one core at the knee or GPU idle gaps, the overlap can matter. [est: vLLM V1 has `--async-scheduling`; verify the
  default in 0.30.0 and the interaction with FP8 KV and prefix caching before running.]
- **Tasks:** flag in the engine preset, ABBA at U 225 and 320, 3 rounds. **Expected gain:** small unless the GPU has idle gaps.
  **Risk:** low. **Stop rule:** do not run if 0.5 shows no CPU-bound signature. **Effort:** 0.5 day, ~$1.5.

#### 1.4 Pool "ready" means warmed to the boundary

- **Why:** rule 9. After a GPU-snapshot restore (Step 144, 14-26 s) the first requests may hit lazy initialisation or graph capture;
  the scaler marks a pool ready when it answers, not when it is warm.
- **Tasks:** measure TTFT of the first 20 requests after cold start vs after the longest prompt has run once; if different, add a
  warm-up request to the pool start path (`src/ops/serve/modal/pool.py`) and a readiness flag. **Expected gain:** removes a cold-start
  latency spike in scale-up tests [est]. **Risk:** low. **Stop rule:** no difference: report and drop.
  **Effort:** 0.5 day, ~$0.5. **Decision:** none.

### Phase 2: make the small claims safe

| Task | Why | Gain | Effort |
|---|---|---|---|
| 2.1 Re-run offload at U 520 as a paired ABBA, 3 rounds, same container (extends plans 33a/33b; base and 64 GB offload alternate) | Step 170 compared two parallel containers; the +0.016 is inside the noise either way, pairing says whether it is real | a defensible sentence in chapter 7 | 0.5 day, ~$3 |
| 2.2 Identity check on GPU if 0.3 finds differences or cannot decide: 50 prompts, temperature 0, cache hit vs miss, alone vs U 520 | The SLO says nothing about correctness of a cache path | confidence or a bug | 0.5 day, ~$0.5 |
| 2.3 Same paired design for anything else claimed within +-0.03 (list from `results-slo-table.md`) | Step 59 and 167 give sd up to 0.05 | trims weak claims before the report freeze | analysis only |

### Phase 3: load shapes the generator does not make yet

**Why:** the simulator is closed-loop with think time and a random start offset (`measure/users.py`). A closed loop slows
itself when the server slows, so its edge is optimistic against an open arrival process, and the start offset hides burst
arrival. guidellm separates these as `concurrent`, `constant`, `poisson`, `sweep` rate types.

| Task | Why | Effort |
|---|---|---|
| 3.1 Open-loop Poisson at the mean request rate the edge users produce (rate = U / (mean think + mean turn time) from the logs), U 225 and 300 equivalent | Does the edge hold when arrivals do not wait for answers? | 1 day, ~$2 |
| 3.2 Burst start: all U users start in the same second (offset 0), U 225, 3 seeds | TTFT of the first minute; a deploy or a retry storm looks like this | 0.5 day, ~$1 |
| 3.3 Soak: 60 minutes at 0.9 x edge (about U 200), per-minute TTFT p90, VRAM, failed count | Our levels last 10 minutes; drift or fragmentation would show only here | 0.5 day, ~$1 |

- **Risk:** low. **Acceptance:** each result is one row in the SLO table with its load shape named. **Decision:** whether a
  lower open-loop edge changes the headline number (then both are reported, the closed-loop one stays the comparable one).

### Phase 4: VLM image-token density

**Why:** the VLM pool edge (SGLang 0.958 at 350 users, fails at 400, Steps 114, 117) depends on how many visual tokens each image
costs; MiniCPM-V reports 75 % fewer tokens per image for the same pixels and credits TTFT and memory. Our VLM requests may use more
tokens than needed. **Tasks:** sweep `max_pixels` (or the processor resize) at three sizes and rerun the capacity search on
Qwen3-VL-4B-FP8 (vLLM and SGLang as in 27a/27b); quality check on the image tasks used in note 28. **Expected gain:** edge moves
with token count [est]. **Risk:** lower resolution costs accuracy on small text. **Acceptance:** edge vs tokens-per-image curve
and the accuracy at each size. **Effort:** 1.5 days, ~$4-5. **Decision:** which accuracy loss is acceptable.

### Phase 5: hardware picture for the report and the seminar (no extra runs)

Uses 0.4 and the sampler data of every run in Phases 1-3: SM clock vs idle, throttle reason, memory bandwidth use, power at the cap;
one figure "what the L4 is doing at U 150 / 225 / 320" and one paragraph in chapter 7. If SM clocks drop under the power cap, the
L4 knee is partly thermal-power, and the L40S comparison (no cap at that load) gets a physical explanation. **Effort:** 1.5 days.

---

## 4. Order and dependencies

```
Phase 0 (0.1-0.7) ──┬─> 1.1 short-first  ──┐
                    ├─> 1.3 async (only if 0.5 shows CPU gaps)
                    ├─> 2.1 / 2.2 paired offload, identity
                    └─> 3.x load shapes
1.2 TRT-LLM (independent)    4 VLM tokens (independent)    5 hardware picture (needs sampler data from 1-3)
```

Week by week (proposal; ~5 working days each; GPU weeks assume the credit reset on 2026-11-01):

| Week | Work | Exit check |
|---|---|---|
| W1 (10-26 to 11-01) | Phase 0 (0.1-0.7 first, 0.8-0.13 as time allows), no GPU; write the plans for 1.1, 1.2, 2.1, 1.4 as PRs | Bucketed wait table, paired harness merged; decision on 1.1 and 1.3 |
| W2 (11-02 to 11-08) | One GPU start: 1.1 + 1.2 + 2.1 (one batch); 08/11 intro slides use Phase 0 facts only | Edge with or without short-first; TRT-LLM L4 verdict |
| W3 (11-09 to 11-15) | 1.3 if the signal exists; Phase 3 as one start; analysis and CHANGELOG | Load-shape rows in the SLO table |
| W4 (11-16 to 11-22) | Phase 4 (VLM tokens); Phase 5 figure; chapter 7 integration by triton-05 | Chapter 7 draft with all new rows |
| W5 (11-23 to 11-29) | Buffer, re-runs of anything inside noise, freeze of new GPU runs | Report numbers frozen |

Budget: ~19-23 USD of GPU at 0.80 USD per L4-hour [Step 164] plus a reserve of the same size for reruns, well inside the 90 USD
credit; no run is started without the user's word.

---

## 5. Open decisions for the user

| # | Decision | Options | Blocks | Recommendation |
|---|---|---|---|---|
| 1 | Accept long-request delay for short-first scheduling | yes (chat) / only for chat bucket / no | 1.1 | Run it, report the long-bucket cost, decide with the table |
| 2 | Headline number if open-loop edge is lower | keep closed-loop as comparable and add open-loop / switch | 3.1 | Keep closed-loop, show both |
| 3 | VLM accuracy loss allowed for fewer image tokens | e.g. <= 2 pt on image tasks / none | Phase 4 | <= 2 pt, per task |
| 4 | Credit account for the batch | which account, with the reset | all GPU | confirm on 11-01 |
| 5 | Owners | this session writes plans and analysis; triton-05 integrates chapter 7; triton-14 slides | W2-W4 | as stated |

---

## 6. Out of scope / rejected

| Item | Reason |
|---|---|
| Weight-only INT4/AWQ again | Closed by the quality gate (Step 22); the pool is prefill-bound, so fewer weight bytes help decode, which is near its roof |
| Speculative decoding (NGRAM, EAGLE3, DeepInfer MTP) | Decode is not what fails the standard SLO; EAGLE3 was harmful (note 09); it could only matter for strict, which is out of reach |
| DeepGEMM, FlashMLA, DualPipe | Hopper-only or training-side; the L4 is sm_89 |
| Custom CUDA graphs or kernels | We run vLLM/SGLang as built; the reference engineer needed them because he wrote his own server |
| Re-running chunk sweeps, FlashInfer vs triton, PD, cold start | Already measured (see Settled) |
| GPU-less Mac benchmarking | Done in Step 147 |

---

## 7. Measurements

(Filled as results arrive, one subsection per phase, with the run ids and the Step number. Nothing measured yet.)
