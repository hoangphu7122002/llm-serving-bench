# Project Brief — Modern Architectures for Large-Scale LLM Serving

> Research scope, data, models, experiments and timeline. Moved verbatim from the original CLAUDE.md.
> Repo layout lives in [structure.md](structure.md); compute/workflow in [compute-strategy.md](compute-strategy.md).

---

## 1. Project overview

> **Scope update 2026-09-27:** we build an **inference system** — our own gateway with pluggable routing /
> scheduling / admission policies in front of SGLang and Triton + TRT-LLM backends — and use the benchmarks below
> to evaluate it. See [ADR-0005](adr/0005-build-an-inference-system-with-pluggable-gateway.md); phased plan and the
> updated research questions in [roadmap.md](roadmap.md).

**Title:** Modern Architectures for Large-Scale LLM Serving: A Prefill–Decode Perspective

**Course:** Big Data (Semester 1, 2026–2027), HPC Lab, Faculty of Computer Science and Engineering, HCMUT.
Group size: 2–3 students. This is a group-proposed topic (topic #15 in the course list).

**One-paragraph summary.**
This project explores modern LLM serving architectures through the lens of the two inference phases:
**prefill** (processing the whole prompt at once and building the KV cache; compute-bound) and
**decode** (generating tokens one by one while re-reading the KV cache; memory-bandwidth-bound).
Using large-scale real-world workload traces to generate realistic traffic, we benchmark and optimize
serving systems (SGLang, TensorRT-LLM, Triton Inference Server) on GPUs and evaluate techniques such as
continuous batching, chunked prefill, prefix caching, KV cache management/offloading, and
(optionally) prefill–decode disaggregation.

### Research questions
1. How do prefill and decode behave differently as prompt length, output length and concurrency change?
   Where exactly does each phase become the bottleneck on our GPU?
2. How much do scheduling techniques (continuous batching, chunked prefill) change TTFT, TPOT and throughput,
   and what are the trade-offs between them?
3. How does KV cache management (prefix caching, quantization FP16 vs FP8/INT8, offloading) affect
   capacity and latency under realistic workloads?
4. How do SGLang and TensorRT-LLM (served directly and via Triton) compare under the same workload?

### Why this fits Big Data + HPC (keep this framing in all reports and slides)
- **HPC:** GPU parallelism, compute-bound vs memory-bound analysis (Roofline model), performance metrics
  (throughput, latency, efficiency, speedup), scheduling and load balancing, distributed inference.
- **Big Data (4V):**
  - *Volume*: the KV cache grows with users × context length and can exceed model weights in size;
    workload traces contain millions of requests.
  - *Velocity*: continuous request streams and real-time token generation (link to the Data Streaming chapter).
  - *Variety*: request lengths range from tens to tens of thousands of tokens.
  - Links to course chapters: approximate attention with **LSH** (MagicPIG, Finding Similar Items chapter),
    sliding-window KV retention (StreamingLLM, Data Streaming chapter).
- A dedicated **large-scale workload trace analysis** step (§3) makes the Big Data part concrete.
  Use Polars or DuckDB for it; Spark/Kafka are intentionally out of scope.

---

## 2. Deadlines and deliverables

| Date | Deliverable |
|---|---|
| 26/09/2026 | Group registration (done) |
| 08/11/2026 | Project introduction: **3 slides** — topic, data source, problems |
| 12/12/2026 | Mini-project final: slides, final report, source code, link to presentation video (30% of grade) |
| 12/12/2026 | Seminar: slides + documents + link to presentation video (20% of grade) |

**Seminar topic** (must differ from the 10 lecture chapters; may be derived from the project):
*KV Cache Management Techniques for Efficient LLM Inference* — theory-focused. The mini-project is the experimental part.

## 3. Data: workloads and traces

### Large-scale traces (the Big Data component)
Candidate public datasets — Claude Code should locate the official sources, verify licenses and formats, and record
the exact source URL and version in `workloads/README.md`:
- **Azure LLM Inference Traces** (Microsoft Azure public dataset; request timestamps + input/output token counts).
- **BurstGPT** (real-world LLM serving traces with bursty arrival patterns).
- **ShareGPT** conversations (real prompt contents; commonly used for serving benchmarks).

Trace analysis tasks (`src/workloads/analyze_traces.py`):
- Distributions of input length, output length, and input/output ratio (histograms, CDFs, percentiles).
- Arrival patterns: request rate over time, burstiness, inter-arrival time distribution.
- Derive 3–4 representative workload classes (e.g. chat, long-context/summarization, code, bursty).
- Output: plots in `results/traces/` and a summary table used to parameterize benchmarks.

### Synthetic workloads (for controlled sweeps)
- Fixed input/output lengths, e.g. input ∈ {128, 512, 2K, 4K, 8K, 16K}, output ∈ {64, 256, 1K}.
- Arrival: closed-loop fixed concurrency ∈ {1, 4, 16, 64, 128} and open-loop Poisson at several request rates.

### Trace replay
- Scale real traces to our hardware (time compression / rate scaling) and replay them against each server.

---

## 4. Models

| Stage | Model | Notes |
|---|---|---|
| Development & debugging | `Qwen/Qwen2.5-1.5B-Instruct` | ~3 GB, fast download and engine build |
| Main results | `Qwen/Qwen2.5-7B-Instruct` (FP16, plus FP8 or AWQ/INT8 variant) | ~15 GB in FP16; leaves limited room for KV cache on a 24 GB GPU, which is useful for studying memory pressure |
| Alternative | `meta-llama/Llama-3.1-8B-Instruct` | Gated on HF: requires accepting the license |

Download only needed files:
```bash
hf download Qwen/Qwen2.5-1.5B-Instruct \
  --include "*.safetensors" "*.json" "tokenizer*" \
  --local-dir "$MODEL_DIR/qwen2.5-1.5b"
```
(Older `huggingface_hub` versions use `huggingface-cli download` with the same options.)
Run downloads in the background while installing dependencies to save time.

---

## 5. Frameworks (in order)

1. **SGLang** — first; pip-installable, OpenAI-compatible server, RadixAttention prefix caching,
   chunked prefill. Built-in benchmark tool `sglang.bench_serving` can be used to cross-check our client.
2. **TensorRT-LLM** — build engines (FP16, FP8), serve through its OpenAI-compatible server (`trtllm-serve`) if available
   in the installed version.
3. **Triton Inference Server + TensorRT-LLM backend** — production-style serving; use `perf_analyzer` / `genai-perf`
   to cross-check. Requires matching Triton and TRT-LLM versions → prefer the official combined container.
4. **vLLM** — planned as a second baseline engine (decided 2026-09-26, to be added in a later session): pip-installable,
   reuses the Studio setup pattern (venv archive + stage + preflight), `vllm bench serve` for cross-checks.
   NVIDIA Dynamo (P/D disaggregation over SGLang/vLLM/TRT-LLM) was considered and **not** added for now.

Before using any server flag, verify it with `--help` for the installed version (flags change between releases).
Relevant knobs to look for: chunked prefill size, enabling/disabling prefix (radix) cache, KV cache memory fraction,
max batch size / max running requests, KV cache dtype, CPU offloading options.

---

## 6. Metrics (implemented in `src/bench/metrics.py`)

- **TTFT** — time to first token (dominated by queueing + prefill).
- **TPOT** — time per output token after the first = (E2E − TTFT) / (output_tokens − 1).
- **ITL** — inter-token latency distribution (from streaming timestamps).
- **E2E latency** per request.
- **Throughput** — requests/s, output tokens/s, total tokens/s.
- **Goodput** — requests/s meeting an SLO (e.g. TTFT ≤ 1 s and TPOT ≤ 100 ms; make thresholds configurable).
- Report **mean, p50, p90, p99** for latency metrics.
- **GPU metrics** — utilization and memory, sampled with `nvidia-smi --query-gpu=... -lms 500` or NVML in a background thread.

Rules for fair benchmarking:
- Same model weights, dtype, max context, and workload file across frameworks.
- Warm-up requests before measuring; discard warm-up results.
- Repeat each configuration at least 3 times; report mean and spread.
- Save the exact config and `git rev-parse HEAD` into `metadata.json` for every run.

---

## 7. Experiment plan

| ID | Experiment | Goal |
|---|---|---|
| E0 | Environment check + hello-world generation on each framework | Validate setup |
| E1 | Prefill scaling: vary input length at output=1 and concurrency=1 | Show prefill is compute-bound; TTFT vs input length |
| E2 | Decode scaling: fixed short input, vary concurrency/batch size | Show decode is memory-bound; TPOT and tokens/s vs batch |
| E3 | Mixed prefill + decode interference: long prompts arriving while decodes run | Show TPOT spikes / head-of-line blocking |
| E4 | Chunked prefill on/off and chunk size sweep | TTFT vs TPOT trade-off |
| E5 | Prefix caching on/off with shared-prefix workloads (system prompts, multi-turn) | Cache hit rate, TTFT reduction |
| E6 | KV cache precision (FP16 vs FP8) and weight quantization | Capacity (max concurrent requests) vs quality/latency |
| E7 | Framework comparison under trace replay (SGLang vs TRT-LLM vs Triton) | Realistic end-to-end comparison |
| E8 | (Optional) KV cache offloading to CPU | Behavior when GPU memory is exhausted |
| E9 | (Optional, needs 2 GPUs) Prefill–decode disaggregation vs colocated | Goodput under SLOs |

Analysis to include: Roofline-style explanation of prefill vs decode (arithmetic intensity vs GPU peak compute and bandwidth),
theoretical KV cache size per token for each model (layers × KV heads × head_dim × 2 × bytes) vs measured capacity.

---

## 8. Timeline

| Period | Work |
|---|---|
| 26/09 – 04/10 | Repo setup, Lightning verification (GPU, Docker support), SGLang hello-world (E0) |
| 05/10 – 18/10 | Benchmark client + metrics, trace download & analysis, E1–E2 on 1.5B |
| 19/10 – 01/11 | TensorRT-LLM engines, switch to 7B for main runs, E3 |
| by 08/11 | **3-slide project introduction** (topic, data source = traces + models, problems = research questions) |
| 02/11 – 22/11 | E4–E7, Triton (Lightning or RunPod) |
| 23/11 – 06/12 | Optional E8–E9, full analysis, plots |
| 07/12 – 12/12 | Final report, slides, presentation videos, seminar materials |

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Lightning cannot run Docker → no Triton | Do Triton on RunPod (small budget) |
| Free credits run out early | Develop on 1.5B, keep runs short, log usage; RunPod as fallback |
| 4-hour Studio restarts interrupt runs | Resumable scripts, incremental writes, frequent pushes |
| Triton / TRT-LLM version mismatch | Use the official combined container; pin versions |
| TRT engine not portable across GPUs | Rebuild via script per GPU type; record GPU in metadata |
| Unfair comparisons | Same workload files, dtypes, warm-up, repetitions (§6) |
| Instructor sees weak Big Data link | Keep trace analysis + 4V framing prominent (§1, §3) |

---

## 10. Reading list (for report and seminar)

- Orca: iteration-level scheduling / continuous batching (OSDI 2022)
- vLLM: PagedAttention (SOSP 2023)
- SGLang: RadixAttention and structured LM programs
- Sarathi-Serve: chunked prefill (OSDI 2024)
- DistServe (OSDI 2024) and Splitwise (ISCA 2024): prefill–decode disaggregation
- Mooncake: KV-cache-centric disaggregated serving
- StreamingLLM: attention sinks / sliding-window KV retention
- MagicPIG: LSH sampling for efficient LLM generation
- NVIDIA TensorRT-LLM and Triton Inference Server documentation

---

### Saved for later (not yet in scope)
- **verl (Xiaomi MiMo fork)** — https://github.com/XiaomiMiMo/verl — fork of `verl-project/verl` (RL post-training
  framework, a.k.a. HybridFlow), branch `mimo-oss`, based on verl 0.9.0.dev. Reproduction code for the
  *MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement* report: five agentic RL environments (software
  engineering, cybersecurity, rubric-graded knowledge, web design, music), each with its own verifier; submodules
  `mimoagent` (agent harness) and `uni-agent` (model gateway + trajectory capture).
  **Link to us:** RL rollout = generation on vLLM/SGLang (often most of an RL step's time) with multi-turn, shared-prefix
  agent traffic behind a model gateway — the workload our cache-aware gateway targets. Use as a motivating example in the
  report/slides; running RL is out of scope (credits). Checked 2026-09-27.
