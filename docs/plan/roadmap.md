# Roadmap

The plan for the whole project, agreed on 2026-09-27, updated 2026-10-08 after the baseline (ADR-0004), synced to reality 2026-10-11. Decisions and reasons: [adr/](../ADR) · system and measurement
diagrams: [architecture.md](../reference/architecture.md) · course context: [project-brief.md](../reference/project-brief.md).

## 0. Where we are (2026-10-11)

```
 G1 ✅ paper model · harness · spike · baseline · trace analysis (note 13)
 G2 ✅ 1×L4 techniques measured (notes 06–11) ──► ▶ final 1×L4 matrix with repeats · paper vs measured
 engines: ✅ SGLang  ✅ vLLM  ✗ TensorRT-LLM ran 2026-10-14, lost (note 22)         L40S: ✅ measured on Modal (note 10)
 G3 ✗ 2×L4 (TP vs replicas, PD, length-aware routing, MoE)   G4–G5 ✗ 4×L4   slides 08/11 ✗
```

- Baseline Qwen3-4B bf16, 1×L4: **0 / 16 / 28 users** (strict / standard / relaxed; 30 scores 0.897, below the 0.90 rule) vs 25 / 140 / 203 on paper (note 04)
- 1×L4, status 2026-10-11 (SGLang 0.5.20, vLLM 0.30.0; notes 06–11):
  - FP8 weights + FP8 KV: the winner, ~2× the users of bf16 (quality ≈ bf16, note 07); INT4 only helps latency at low load
  - Chunk 256 best of 256 / 512 / 1024: stalls gone, but TTFT waits rise; standard 0.84 at U 450; no chunk reaches 90 % there
  - Mixed chunk, attention/sampling backends: small effects (note 06); torch.compile and `lpm` schedule: no gain
  - Prefix cache: +9 pt standard at a 15 % hit rate; HiCache nothing (KV pool never full)
  - Multi-LoRA (U 450): −14 pt just for LoRA on; rank 64 and uniform traffic cost more; adapter count under Zipf ~nothing (note 08)
  - EAGLE3: harmful; PD multiplexing (pdmux): **stopped** after 5 SGLang 0.5.20 failures (note 09)
  - vLLM + triton linear ≈ SGLang (0.825 vs 0.842 at U 450); vLLM degrades more gracefully past capacity (note 10)
  - Capacity (note 10): standard ≥ 0.90 at ~U 260 SGLang / ~U 320 vLLM (interpolated single runs; the three-seed edge on 1 x L4 is ~225, borderline, see final-capacity-summary.md); relaxed ~U 560 / ~615; strict never reached
  - Main loss after chunk 256 = TTFT behind long prompts (head-of-line), not TPOT (note 11)
- **L40S on Modal** (note 10): standard held at U 1350; ≥ ~590 users per $/h vs ~330–400 on L4 (lower bound)
- **TensorRT-LLM:** dropped 2026-10-11, then run once on 2026-10-14 (plan 19b, 1 x L4, 1 seed): standard 0.667 / 0.672 at U 260 / 320, gate not met, stopped (note 22).
- Remaining: 1×L4 final matrix with repeats · paper-vs-measured · G3 (2×L4: TP vs replicas, PD, length-aware routing,
  MoE) · G4–G5 (4×L4) · slides 08/11
- Story so far: [docs/CHANGELOG.md](../CHANGELOG.md) · technique pictures: [note 05](../notes/05-techniques.md)

## 1. The scenario

- A company hands us **one model** and **2–4 NVIDIA L4 GPUs** and asks:
  - How many **concurrent users** can we serve while meeting a latency SLO?
  - Which **configuration** (engine, precision, parallelism, knobs) gets the most users without hurting quality?
  - Later: can we serve **one LoRA adapter per department** on the same GPUs, and what does it cost in users?
- We answer it in this order, top-down:
  - **Resources** → 2–4 L4 (24 GB, 300 GB/s, 121 TFLOPS bf16 / 242 FP8 each)
  - **Model** → the best-quality model that fits
  - **Prediction on paper** → roofline + KV cache size + Little's law → expected TTFT, TPOT, users
  - **Measurement** → real runs; compare with the prediction and explain the gap
  - **Optimization** → try techniques one by one; keep what adds users without losing quality
  - **Extension** → multi-LoRA, gateway, cost/energy model
- Measure and optimize **first**; build the gateway/system **after**, driven by the numbers.

## 2. Key decisions

- **Models**
  - Main: **Qwen3-4B-Instruct-2507** (8 GB bf16 / 4 GB FP8; beats GPT-4.1-nano on its model card)
  - Development and smoke tests: **Qwen3-0.6B** (same family → same tokenizer, chat template, LoRA layout)
  - Comparison at the end: **Qwen3-30B-A3B-Instruct-2507 FP8** (MoE, 3.3B active; ~31 GB → needs ≥ 2 L4, TP=2)
    - Fast at few users; approaches a dense 30B as the batch touches more experts (note 05)
    - Company question: *4 replicas of 4B, or 2 replicas of 30B-A3B — more users or better answers?*
  - Rule: write and debug everything on 0.6B; switch `MODEL=` to 4B and run once
- **SLO tiers** (a load level "passes" when ≥ 90 % of all requests, failures included, meet both limits —
  SLO attainment as in DistServe; P50/P90/P95/P99 are still reported. Defined in `configs/slo.yaml`)
  - Strict: TTFT ≤ 0.5 s, TPOT ≤ 30 ms — instant chatbot
  - **Standard: TTFT ≤ 1 s, TPOT ≤ 50 ms — internal assistant (headline number)**
  - Relaxed: TTFT ≤ 2 s, TPOT ≤ 100 ms — summarization, documents
  - To do: cite MLPerf Inference LLM latency targets as justification
  - Metric names follow *Inference Engineering* (Baseten) §1.4: TTFT, perceived TPS vs total TPS, ITL, P50–P99
- **What "users" means**
  - The engine sees **C concurrent requests**; a chat user is busy only while waiting for an answer
  - One user loops: send → wait for the answer (R) → read and think (Z) → send again
  - Little's law: **U = C × (R + Z) / R**
    - Example: C = 30, R = 10 s, Z = 30 s → U = 120 concurrent chat users
  - We **predict** U with Little's law and **measure** U with a user simulator; report both C and U
  - Optional last step: users → employees, via a "share of staff online at peak" assumption
- **Workload: "internal assistant" mix** (shares come from the trace analysis; placeholders below)
  - Chat ~60 %: short–medium prompts, medium answers
  - RAG / documents ~30 %: long prompts (2–8k tokens), short answers → prefill-heavy
  - Code ~10 %: medium prompts, long answers → decode-heavy
  - RAG requests are just long prompts: retrieval and embedding are assumed to run elsewhere
- **Quality guardrail** (only for changes that alter the numerics: FP8 weights, FP8 KV, LoRA)
  - Tier 1: skip knobs that don't change outputs (TP, replicas, chunked prefill, prefix cache, limits)
  - Tier 2: logprob KL divergence and top-1 agreement vs bf16 on ~200 workload prompts (prefill only, ~30 s)
  - Tier 3: GSM8K (~250 questions) for the final configuration and the bf16 baseline only
- **Compute platforms**
  - Spend the **free Lightning credits first** (L4 on GCP 0.79/h, 2×L4 2.37/h, 4×L4 4.78/h)
  - Then **Vast.ai** as the main paid platform (2×L4 ≈ $0.65/h, L40S ≈ $0.60–0.80/h)
  - **RunPod** as fallback, especially for 4×L4 (L4 ≈ $0.44–0.49/h)
  - Comparisons that are compared directly run on the **same platform**; re-run the baseline once when switching
- **Technology**
  - Data: Parquet + DuckDB (SQL, out-of-core) + Polars (lazy/streaming); SciPy and scikit-learn for statistics
  - Measurement: our async user simulator, engine `/metrics` (Prometheus), NVML GPU sampling (util, memory, power)
  - Figures: Matplotlib for the report; Prometheus + Grafana for live monitoring
  - Experiment results are stored as Parquet too, so one analysis stack serves traces and results

## 3. What we measure

- **Baseline** ✅: SGLang (Triton attention, PyTorch sampling), Qwen3-4B bf16, 1 L4 → 0 / 16 / 28 users
- **Twelve techniques** (pictures: [note 05](../notes/05-techniques.md)) — each measured against the baseline,
  then stacked. Status 2026-10-11: 1–10 measured on 1×L4 (see §0); 11 and 12 wait for 2×L4. (a) = slow decode step, (b) = prefill interference
  1. Continuous batching — on in the baseline
  2. CUDA graphs — on in the baseline
  3. Prefix caching (shared system prompts, RAG documents, multi-turn history) — needs the multi-turn workload
  4. Chunked prefill size — (b), long prompts stop stalling other users' tokens
  5. Mixed chunk (prefill + decode in one batch) — (b)
  6. Attention / sampling backend (Triton vs FlashInfer) — (a)
  7. Speculative decoding (EAGLE3 2507 draft; NGRAM) — helps at low load, may hurt at high load
  8. FP8 weights (8 → 4 GB; spike TPOT 31 → 21 ms; the only way into the strict tier) — quality check
  9. FP8 KV cache (2× the tokens in memory) — quality check
  10. Multi-LoRA — see below
  11. 2×L4: tensor parallel (TP=2) vs 2 replicas; 4×L4: 4 replicas vs 2×TP2 (one validation run)
  12. **Prefill–decode disaggregation** — the project's headline experiment, removes (b) entirely
      - 2×L4: 1 prefill + 1 decode GPU vs colocated
      - 4×L4: 1P + 3D and 2P + 2D
      - Expectation: loses at Relaxed SLO, wins at Strict SLO with RAG-heavy traffic
      - KV transfer over PCIe (~25 GB/s): a 4k-token prompt of 4B = ~590 MB ≈ 25 ms
      - Also run through NVIDIA Dynamo; Dynamo is the fallback if SGLang's own PD mode fails
      - Hypothesis (note 11, 2026-10-11): after chunk 256 the main loss is TTFT head-of-line behind long prompts
        (13–17 % of requests have 4k+ tokens; with a long prefill pending 16–58 % miss, without ~2 %). PD alone may not
        fix TTFT: a 4–8k prompt still takes ~1–1.4 s to prefill on one L4. Test with length-aware routing
        (long prompts to their own GPU) beside plain PD, on 2×L4
- **Engine knobs** (in the probe): `mem-fraction-static` (baseline left only 3.95 GB for KV), `max-running-requests`
- **Backlog** (as time allows, ADR-0004): torch.compile · INT4 AWQ · W8A8 FP8 · schedule policy ·
  cache-aware router · HiCache · admission control
- **Engines**: SGLang (main) · vLLM — both done (note 10). TensorRT-LLM: one L4 screen on 2026-10-14 failed its gate (note 22)
  - Same model, dtype, workload and client; compare each engine's **best** configuration
- **Multi-LoRA** (random-weight adapters — same compute as trained ones, no training cost)
  - Rank 8 / 16 / 64 · number of adapters 1 / 4 / 16 / 64 · uniform vs Zipf traffic
  - Output: users lost vs no LoRA, TTFT added by adapter loading
- **Final configuration**: the best techniques combined
  - All 3 SLO tiers × 3 workload classes, 3 repeats
  - Compared against Qwen3-30B-A3B on the same GPUs
- **Every result is a table like**: "configuration X on 2×L4 → 40 / 70 / 110 users at strict / standard / relaxed"

## 4. Trace analysis (the Big Data part)

- **Sources**
  - Azure LLM Inference Trace 2024: ~1 week, millions of rows (timestamp, prompt tokens, output tokens; chat + code)
  - BurstGPT: real Azure OpenAI logs with bursty arrivals, chat vs API
  - ShareGPT: ~90k real multi-turn conversations (text, no timestamps)
- **Seven steps** (diagram: [notes/img/trace-analysis.svg](../notes/img/trace-analysis.svg))
  0. Clean and unify: CSV/JSON → Parquet with one schema (`ts, source, kind, in_tok, out_tok`); drop errors
  1. Request lengths: p50/p90/p99, CDFs, log histograms → the long tail (Variety)
  2. Three classes: rule-based split (long input + short output = RAG), checked with k-means
  3. **Prefill vs decode share**: Σ prompt vs Σ output tokens per class and hour → which techniques matter most
  4. Arrivals: requests per minute over the day, peak ÷ average, inter-arrival CV (> 1 = bursty) (Velocity)
  5. Sessions (ShareGPT): turns per session, context growth, share of re-sent history → prefix-cache potential
  6. Think time Z: reading time + typing time + pause (not present in any trace, so it is modelled)
  7. Export a **workload spec** file; validate generated traffic against the traces (QQ-plot, KS test)
- **Uses**
  - The spec drives every capacity run
  - The peak factor sizes the system for the busiest hour
  - Plots and the Volume / Variety / Velocity table go into the 08/11 slides and the report
  - Extra: the same queries on DuckDB vs Polars vs PySpark (local) → a measured reason for the tool choice

## 5. Schedule

- **G1 — Foundations** (28/09 → 11/10) · CPU, free
  - ✅ Download and analyze the traces → workload spec `assistant-mix` fitted on the traces (note 13; code share and follow-up length still assumptions)
  - ✅ Paper model: roofline, KV bytes per token, Little's law → predicted users
  - ✅ Harness: user simulator, metrics, capacity search, quality tools (KL, GSM8K), probe
  - ✅ Download Qwen3-0.6B, 4B, 4B-FP8 on CPU; prompt corpus v1 on HF
  - ✅ **Feasibility spike** (1×L4): FP8 weights/KV, prefix cache, chunked prefill, multi-LoRA, FlashInfer OK;
    NGRAM slow first request; EAGLE3 → new 2507 draft, still to run
  - vLLM ✅ (done in G2, 0.30.0) · TRT-LLM screen on 2026-10-14 failed its gate (note 22) · PD over PCIe, MoE (moved to the G3 2×L4 session)
  - ✅ Baseline done early (0 / 16 / 28) + diagnosis (note 04)
- **G2 — Single-GPU techniques** (12/10 → 25/10) · 1×L4 · status 2026-10-11: techniques done early (sessions #3–#9, ~2 weeks ahead), final matrix left
  - ✅ (10-08/09) Probe 7 variants (GPU session #3, ~0.6 credits): backends, mixed chunk, chunk 512, mem fraction,
    max running, EAGLE3
  - ✅ Winner + FP8 weights / FP8 KV → capacity search → quality KL vs bf16 (note 07); engines compared (notes 09–10)
  - ✅ Prefix cache on the multi-turn workload (note 07 §4); backlog: compile, lpm done (no gain)
  - ▶ Left: final 1×L4 matrix, 3 tiers × 3 classes with repeats; paper-vs-measured (G6 figures)
- **G3 — Multi-GPU + slides** (26/10 → 08/11) · 2×L4
  - Technique 11 (TP vs replicas), technique 12 PD feasibility run, **length-aware routing** (new idea, note 11)
  - MoE spike on the same 2×L4: 30B-A3B FP8 TP=2 / EP=2 / INT4 on 1×L4; `make predict` MoE mode (ADR-0004)
  - **08/11: three introduction slides** — topic · data · problems (research questions + first baseline numbers)
- **G4 — Engines, LoRA, PD** (09/11 → 22/11) · 1–2×L4, some 4×L4
  - ✅ vLLM (done early) · TensorRT-LLM screened and stopped (note 22) · ✅ multi-LoRA sweep (done early, note 08) · full PD + Dynamo
  - Build the portable Docker image (needed once Lightning credits run low)
- **G5 — Synthesis** (23/11 → 29/11) · 2–4×L4
  - 4×L4 validation, Qwen3-30B-A3B comparison
  - Final configuration: full matrix + repeats
- **G6 — Analysis + extensions** (30/11 → 06/12)
  - Figures, tables, roofline, prediction-vs-measurement
  - Extensions from §8 as time and money allow
- **G7 — Deliverables** (07/12 → 12/12)
  - Final report, slides, two presentation videos, seminar documents
- **Seminar** runs in parallel: ~2 h of reading per week (see §7)

## 6. Credits and money

- Lightning: ~26 credits on 2026-10-08 → **~10 left on 2026-10-11** (~16 spent in 3 days on sessions #3–#9, more than the plan: G1–G2 planned ~4)
- Modal: ~$22 left of the credit after the L40S capacity search (2026-10-11); L40S runs cost ~$2.3/h
- Planned Lightning spend (2026-10-08): G1–G2 ~4 · G3 ~3 · G4 ~8 · G5 ~12 — now mostly spent early; 2×L4 / 4×L4 sessions
  (2.37 / 4.78 per hour) will need Vast.ai / RunPod or Modal once the ~10 are used (switch below ~5)
- After that: Vast.ai / RunPod / Modal, about $5–10 for reruns, the hardware comparison and extensions
- Rules
  - Stop the Studio / destroy the instance at the end of every session
  - Ask before any GPU run longer than 20 minutes
  - Log every session in [compute-log.md](../ops/compute-log.md) (credits and $)
  - Switch platform when Lightning credits drop below ~5

## 7. Deliverables

- **08/11 slides**
  - Topic: the company scenario + the prefill / decode picture
  - Data: traces (size, two key plots, 4V) + models and hardware (KV bytes per token, L4 specs)
  - Problems: the four research questions + method + first baseline number
- **Research questions**
  1. Is a real internal-assistant workload prefill-heavy or decode-heavy, and how does that change over the day?
  2. How many users can Qwen3-4B serve at SLO on one L4, and how close does the paper model get?
  3. Which techniques and which engine add the most users without losing quality?
  4. On 2–4 L4: many 4B replicas or a 30B-A3B MoE? And how many users does multi-LoRA cost?
- **Seminar: KV Cache Management Techniques for Efficient LLM Inference** — each part backed by our own numbers
  1. What the KV cache is and how big it gets — KV bytes/token table, 89k tokens on paper vs ~52k measured on one L4
  2. Memory management: PagedAttention, RadixAttention / prefix caching — technique 3
  3. Compression: MQA/GQA, MLA, FP8 / INT4 (KIVI), hybrid linear attention — technique 9
  4. Eviction and sparsity: StreamingLLM, H2O, SnapKV, MagicPIG (LSH) — links to course chapters
  5. Tiered storage: CPU/SSD offload (LMCache, HiCache), Mooncake
  6. KV transfer for PD disaggregation: DistServe, Splitwise, Mooncake — technique 12
- **12/12**: final report, slides, videos, source code, seminar documents

## 8. Extensions

- **Extension #1 — the 3-model company platform** (decided 2026-09-27; G6, ~1 week, ~4–6 credits or Vast.ai $)
  - Models, all Qwen3 family, Apache-2.0
    - Qwen3-4B-Instruct-2507 — chat, code, RAG answers (the core model)
    - Qwen3-Embedding-0.6B — embeds RAG queries (one embed per RAG request; ~1.2 GB)
    - Qwen3-VL-4B-Instruct — requests with images (same language backbone as the core model + ~0.4B vision encoder)
  - Question: *with 4 L4 and 3 models, how should the GPUs be split to serve the most employees?*
    - A: co-locate — Instruct + Embedding on every GPU (embedding takes a small memory share)
    - B: dedicate — e.g. 3 GPUs Instruct, 1 GPU VL + Embedding
    - The answer depends on the request mix from the traces (share of RAG → embed load, share with images → VL load)
  - Steps: capacity of Embedding and VL on their own → platform runs with the mixed workload → "N employees need X"
  - The minimal gateway (below) is what routes each request to the right model
- **Planned** (only after the core is done)
  - Minimal gateway (~1 week)
    - OpenAI-compatible proxy, streaming passthrough
    - Routing by model (instruct / embedding / VL), LoRA adapter and chat session
    - Admission control at the measured capacity N (queue instead of everyone missing the SLO)
    - Demo on 2×L4 at 1.5 N users: without vs with the gateway
  - Users per $/hour: L40S ✅ measured 2026-10-11 on Modal (note 10; moved up); H100 still open (Vast.ai, ~$2–3)
- **Menu** (pick in G6 by value and remaining time)
  - **Vision-language details** (part of extension #1): Qwen3-VL-4B-Instruct (4.44B, Apache-2.0, official FP8)
    - Same language backbone as Qwen3-4B (36 layers, 8 KV heads → same 144 KiB KV/token) + ~0.4B vision encoder
    - New "vision" workload class (document / screenshot image + question); an image ≈ ~1000 tokens at 1024²
    - Measures: image-encode cost in TTFT, users lost vs text-only, encoder cache, encoder disaggregation (TRT-LLM EPD)
    - Known gaps: no ready EAGLE3 draft for the VL model; LoRA / PD support per engine unverified
    - Text quality at 235B is on par with the text-only model (±2 points); 4B unpublished → check with GSM8K
  - Energy: tokens per joule, users per watt (NVML already records power)
  - Cost and autoscaling model: users → GPUs → $/month, peak vs off-peak
  - Reasoning workload (R1-Distill or Qwen3 thinking mode): very long outputs
  - RL-rollout workload (verl): B × n requests sharing one prompt, makespan — [note 02](../notes/02-verl-and-rl-rollout.md)
  - Train one real LoRA for one domain: does it actually help?
  - KV offload to CPU (E8, SGLang HiCache)
  - Other KV architectures: Qwen3.5 (hybrid linear attention), DeepSeek-V2-Lite (MLA)
  - Long context (32k–128k)
  - Structured output (JSON schema) overhead
  - Full gateway: SJF / SLO-priority scheduling, comparison with `sgl-router`, Triton ensemble

## 9. Open items

- MLPerf latency targets to justify the SLO tiers
- Attention backend for report runs: FlashInfer (default, JIT cache) vs Triton → decided by the probe
- Class shares, think time and peak factor: done in note 13 (code share, follow-up length stay assumptions)
- ✅ EAGLE3 with the 2507 draft: starts, harmful at our load (2026-10)
- NGRAM first-request TTFT of 122 s — investigate before using technique 7 with NGRAM
- ✅ vLLM runs (0.30.0, note 09–10); TRT-LLM screened 2026-10-14, stopped (note 22)
- Length-aware routing vs PD (note 11 hypothesis) — G3
- Post-baseline order, technique backlog and MoE plan: [ADR-0004](../ADR/0004-optimization-order-after-baseline-diagnosis.md)
