# Architecture — the system we build and how we measure it

Simple box diagrams of [ADR-0005](adr/0005-build-an-inference-system-with-pluggable-gateway.md). Phases refer to
[roadmap.md](roadmap.md). Keep these in sync when the design changes.

## 1. The system (what we build)

```
+--------------------+
|  Load generator    |   trace replay / synthetic / rl-rollout workloads
|  (src/bench)       |
+---------+----------+
          | HTTP, OpenAI API, streaming
          v
+-----------------------------------------------------------+
|                 GATEWAY  (src/gateway, ours)              |
|  +-------------+   +--------------+   +---------------+   |
|  |  Admission  |-->|  Scheduling  |-->|    Routing    |   |
|  |  (accept?)  |   |  (queue)     |   | (which one?)  |   |
|  +-------------+   +--------------+   +-------+-------+   |
|                    /metrics (Prometheus)      |           |
+-----------------------------------------------+-----------+
                                                |
             +----------------------+-----------+-----------+
             v                      v                       v
     +---------------+      +---------------+      +-------------------+
     | SGLang #1     |      | SGLang #2     |      | Triton + TRT-LLM  |
     | config A      |      | config B      |      | (ensemble,        |
     | (e.g. chunk   |      | (e.g. chunk   |      |  inflight batch)  |
     |  prefill 8K)  |      |  prefill 512) |      |  from P4          |
     +---------------+      +---------------+      +-------------------+

Baseline to compare against:  load generator --> sgl-router --> same backends
```

## 2. Deployment on one L4 (where it runs)

```
+------------------------ Lightning Studio, machine = L4 (24 GB) ------------------------+
|                                                                                        |
|  CPU side                                GPU memory (24 GB)                            |
|  +------------------+                    +--------------------------------------+     |
|  | load generator   |                    | SGLang #1 : weights + KV  (~35%)     |     |
|  | gateway          |                    +--------------------------------------+     |
|  | gpu_monitor(NVML)|                    | SGLang #2 : weights + KV  (~35%)     |     |
|  +------------------+                    +--------------------------------------+     |
|                                          | headroom / Triton (P4)               |     |
|                                          +--------------------------------------+     |
|  disk: /tmp/venvs (staged, fast)   ~/models (synced)   results/ (synced -> git)        |
+----------------------------------------------------------------------------------------+
Dev on free CPU machine: same layout, backends replaced by mockllm (fake LLM, no GPU).
```

## 3. One request through the gateway

```
client          gateway                                   backend
  |  POST /v1/chat/completions                              |
  |---------------->|                                       |
  |                 | admission: over limit? --yes--> 429   |
  |                 | scheduling: enqueue, pick next        |
  |                 | routing: choose backend (policy)      |
  |                 |-------------------------------------->|  prefill (builds KV)
  |  first token    |<--------------------------------------|  ← TTFT ends here
  |<----------------|                                       |
  |  token, token…  |<--------------------------------------|  decode steps  ← ITL / TPOT
  |<----------------|                                       |
  |  [DONE]         |  record: backend, queue time, tokens  |  ← E2E ends here
```

## 4. Measurement pipeline (how one experiment runs)

```
+-----------------+     +-----------------+     +------------------+     +-----------------+
| config/         |     | run_experiment  |     | results/<exp>/   |     | analysis/       |
| experiments/    |---->| for each combo: |---->|  <run>/          |---->| plots, tables,  |
| E*.yaml         |     |  start backends |     |  metadata.json   |     | roofline        |
| (policies ×     |     |  start gateway  |     |  requests.csv    |     +--------+--------+
|  knobs ×        |     |  warm-up        |     |  summary.csv     |              |
|  workloads)     |     |  replay workload|     |  gpu.csv         |              v
+-----------------+     |  x3 repeats     |     +------------------+     report + slides
         ^              |  stop, save     |
         |              +-----------------+
+-----------------+
| src/workloads/  |  traces (Azure, BurstGPT, ShareGPT) -> analysis -> workload JSONL
+-----------------+
```

## 5. What we vary (the experiment matrix)

```
+--------------------+----------------------------------------------------------+
| Axis               | Values                                                   |
+--------------------+----------------------------------------------------------+
| Routing policy     | round-robin | least-loaded | cache-aware | P/D-aware       |
| Scheduling policy  | FCFS | shortest-job-first | SLO priority                  |
| Admission policy   | unlimited | concurrency cap | SLO rejection                 |
| Backend knobs      | chunked prefill size | radix cache on/off | KV fp16/fp8    |
| Engine             | SGLang | Triton + TRT-LLM | (vLLM, backlog)               |
| Workload           | chat | long-context | shared-prefix | bursty | rl-rollout  |
| Model              | 0.5B / 1.5B (explore) | 7B (report)                       |
+--------------------+----------------------------------------------------------+
Metrics per run: TTFT, TPOT, ITL, E2E (p50/p90/p99) · throughput · goodput (SLO) ·
                 prefix hit rate · makespan (rl-rollout) · GPU util/mem · gateway overhead
```
