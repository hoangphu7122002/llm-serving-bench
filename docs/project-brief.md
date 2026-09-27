# Project Brief — Modern Architectures for Large-Scale LLM Serving

The course context and the fixed parts of the scope: deliverables, data, metrics, experiment IDs, reading.
The system we build: [ADR-0003](adr/0003-build-an-inference-system-with-pluggable-gateway.md) + [architecture.md](architecture.md).
Phases, research questions, credits: [roadmap.md](roadmap.md).

## 1. Overview

**Title:** Modern Architectures for Large-Scale LLM Serving: A Prefill–Decode Perspective
**Course:** Big Data (HK1 2026–2027), HPC Lab, Faculty of CSE, HCMUT — topic #15, group-proposed; done **solo**.

We build an **LLM inference system** — our own gateway with pluggable admission / scheduling / routing policies in
front of SGLang and Triton + TensorRT-LLM backends — and evaluate it through the two inference phases:
**prefill** (whole prompt at once, builds the KV cache; compute-bound) and **decode** (one token at a time,
re-reads the KV cache; memory-bandwidth-bound), under traffic generated from large real-world traces.
Techniques in play: continuous batching, chunked prefill, prefix caching, KV cache precision/offloading,
cache-aware routing, SLO-aware scheduling, and (optionally) prefill–decode disaggregation.

**Why it fits Big Data + HPC** (keep this framing in the report and slides):
- **HPC:** GPU parallelism, compute- vs memory-bound (Roofline), throughput/latency/efficiency, scheduling and load
  balancing, distributed inference.
- **Big Data (4V):** *Volume* — KV cache grows with users × context and can exceed weight size; traces have millions of
  requests. *Velocity* — continuous request streams, real-time token generation (Data Streaming chapter).
  *Variety* — requests from tens to tens of thousands of tokens. Course links: LSH attention (MagicPIG, Finding Similar
  Items), sliding-window KV (StreamingLLM, Data Streaming).
- The **trace analysis** step (§3, Polars/DuckDB; no Spark/Kafka) makes the Big Data part concrete.

## 2. Deadlines and deliverables
| Date | Deliverable |
|---|---|
| 26/09/2026 | Registration (done) |
| 08/11/2026 | Project introduction: **3 slides** — topic, data source, problems |
| 12/12/2026 | Mini-project: slides, final report, source code, presentation video (30 %) |
| 12/12/2026 | Seminar: slides + documents + video (20 %) — *KV Cache Management Techniques for Efficient LLM Inference* (theory) |

## 3. Data: traces and workloads
- **Traces** (record exact source URL, version and license in `src/workloads/README.md`):
  Azure LLM Inference Traces (timestamps + token counts) · BurstGPT (bursty arrivals) · ShareGPT (real prompts).
- **Trace analysis:** length distributions (input, output, ratio: histograms, CDFs, percentiles), arrival patterns
  (rate over time, burstiness, inter-arrival times) → 3–4 workload classes; plots in `results/traces/`.
- **Synthetic sweeps:** input ∈ {128, 512, 2K, 4K, 8K, 16K}, output ∈ {64, 256, 1K}; closed-loop concurrency
  ∈ {1, 4, 16, 64, 128} and open-loop Poisson rates.
- **Trace replay:** time-compressed / rate-scaled real traces. Extra class: **rl-rollout** (see [note 02](notes/02-verl-and-rl-rollout.md)).

## 4. Metrics and fairness rules (`src/bench/metrics.py`)
- **TTFT**, **TPOT** = (E2E − TTFT) / (output_tokens − 1), **ITL** distribution, **E2E** — mean, p50, p90, p99.
- **Throughput** (req/s, output tok/s, total tok/s) · **goodput** (req/s meeting a configurable SLO, e.g. TTFT ≤ 1 s,
  TPOT ≤ 100 ms) · prefix hit rate · makespan (rl-rollout) · gateway overhead · GPU util/memory (NVML, 500 ms).
- **Fair runs:** same weights, dtype, max context and workload file everywhere; warm-up discarded; ≥ 3 repeats with
  spread; exact config + `git rev-parse HEAD` in `metadata.json`. Verify engine flags with `--help` of the installed version.

## 5. Experiments
| ID | Experiment | Shows |
|---|---|---|
| E1 | Prefill scaling: input length at output=1, concurrency=1 | prefill compute-bound; TTFT vs input |
| E2 | Decode scaling: short input, concurrency/batch sweep | decode memory-bound; TPOT, tok/s vs batch |
| E3 | Long prompts arriving during decodes | TPOT spikes, head-of-line blocking |
| E4 | Chunked prefill on/off, chunk size sweep | TTFT vs TPOT trade-off |
| E5 | Prefix caching + cache-aware routing, shared-prefix / multi-turn workloads | hit rate, TTFT |
| E6 | KV cache FP16 vs FP8, weight quantization | capacity vs latency/quality |
| E7 | Full system under trace replay: policies × engines | end-to-end goodput |
| E8 | (opt.) KV cache offloading to CPU | behaviour at memory exhaustion |
| E9 | (opt., 2 GPUs) prefill–decode disaggregation vs colocated | goodput under SLOs |

Analysis: Roofline (arithmetic intensity vs peak compute/bandwidth of the GPU); theoretical KV bytes/token
(layers × KV heads × head_dim × 2 × bytes) vs measured capacity.

## 6. Models and engines
- **Models:** lightest model (Qwen2.5-0.5B) for environment bring-up; family for real runs pending — proposed Qwen3 dense
  (0.6B → 1.7B → 4B-Instruct-2507 → 8B, official FP8). Download only `*.safetensors`, `*.json`, `tokenizer*`.
- **Engines:** SGLang (running) · TensorRT-LLM + Triton (P4, official container) · vLLM (backlog).
  NVIDIA Dynamo considered, not added.

## 7. Reading list (report + seminar)
Orca (continuous batching, OSDI'22) · vLLM PagedAttention (SOSP'23) · SGLang RadixAttention · Sarathi-Serve
(chunked prefill, OSDI'24) · DistServe (OSDI'24), Splitwise (ISCA'24) · Mooncake · StreamingLLM · MagicPIG ·
TensorRT-LLM and Triton docs.

**Related, out of scope:** verl / Xiaomi MiMo fork (https://github.com/XiaomiMiMo/verl) — RL post-training whose
rollout is a serving workload; a motivating example ([note 02](notes/02-verl-and-rl-rollout.md)).
