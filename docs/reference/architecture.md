# Architecture — how the study is set up and measured

Simple box diagrams for [ADR-0003](../ADR/0003-capacity-planning-first-then-build-the-system.md) and the
[roadmap](../plan/roadmap.md). Trace-analysis diagram: [notes/img/trace-analysis.svg](../notes/img/trace-analysis.svg).

## 1. The method (top-down)

```
+-------------+   +-------------+   +------------------+   +-------------+   +--------------+   +-------------+
| 1 Resources |-->| 2 Model     |-->| 3 Paper model    |-->| 4 Measure   |-->| 5 Optimize   |-->| 6 Extend    |
| 2–4 L4      |   | Qwen3-4B    |   | roofline, KV     |   | baseline on |   | 9 techniques |   | multi-LoRA, |
| 24 GB each  |   | (+30B-A3B)  |   | bytes/token,     |   | real GPUs   |   | 3 engines    |   | gateway,    |
|             |   |             |   | Little's law     |   | compare w/ 3|   | quality check|   | cost/energy |
+-------------+   +-------------+   +------------------+   +-------------+   +--------------+   +-------------+
                                     predicted users  ----->  measured users (explain the gap)
```

## 2. One capacity measurement

```
+----------------------+        OpenAI API, streaming         +---------------------------+
| User simulator       |------------------------------------->| Serving engine            |
| U users, each loops: |                                      | SGLang / vLLM / TRT-LLM   |
|  send -> wait R      |<-------------------------------------| Qwen3-4B on 1–4 L4        |
|  -> think Z -> send  |      tokens (timestamps recorded)    | /metrics (Prometheus)     |
| prompts sampled from |                                      +-------------+-------------+
| the workload spec    |                                                    |
+----------+-----------+                                      +-------------v-------------+
           |                                                  | NVML sampler: GPU util,   |
           v                                                  | memory, power every 500 ms|
+----------------------+                                      +---------------------------+
| per request: TTFT,   |
| TPOT, ITL, E2E       |---> share of requests meeting the SLO at this U
+----------------------+

Capacity search: U = 8, 16, 32, 64 … until < 90 % pass, then binary search → max U per SLO tier.
```

## 3. From concurrent requests (C) to users (U)

```
one user:  [ wait for answer R ≈ 10 s ][ read + think Z ≈ 30 s ][ wait R ][ read + think Z ] …
            ^ only here does the user occupy the GPU  → busy 10 of every 40 s

GPU holds C = 30 requests at SLO   →   U = C × (R + Z) / R = 30 × 40 / 10 = 120 users
```

## 4. Configurations on 2–4 L4

```
1×L4 baseline         2×L4 replicas            2×L4 tensor parallel      2×L4 disaggregated (PD)
+------+              +------+ +------+        +---------------+         +---------+  KV   +--------+
| 4B   |              | 4B   | | 4B   |        | 4B split TP=2 |         | prefill |------>| decode |
+------+              +------+ +------+        +---------------+         +---------+ PCIe  +--------+

4×L4: 4 replicas · 2×TP2 · PD 1P+3D / 2P+2D · 2 replicas of Qwen3-30B-A3B FP8 (TP2 each)
Engines: SGLang (all techniques) · vLLM · TensorRT-LLM · Dynamo (PD only)
```

## 5. Data and results pipeline

```
traces (Azure, BurstGPT, ShareGPT)
      |  Parquet + DuckDB / Polars (CPU)
      v
workload spec (classes, lengths, turns, think time, peak factor)
      |
      v
configs/experiments/*.yaml ──> run: start engine → warm-up → capacity search → stop
      |                                      |
      |                                      v
      |                       results/<exp>/<run>/  (metadata.json, requests.parquet,
      |                                              gpu.parquet, summary.parquet)
      v                                      |
quality checks (KL vs bf16, GSM8K)           v
                                     analysis (DuckDB) → Matplotlib figures → report, slides
```

## 6. Later: the minimal gateway (extension)

```
users ──> +-------------------------------------------+ ──> replica 1 (adapters A, B)
          | gateway                                   | ──> replica 2 (adapters C, D)
          |  admission: over measured capacity N?     |
          |      -> queue instead of breaking the SLO |
          |  routing: same LoRA / same chat session   |
          |      -> same replica (reuse KV, adapter)  |
          |  /metrics -> Prometheus -> Grafana        |
          +-------------------------------------------+
```

## 7. Result format

```
+-------------------------------+-----------+------------+-----------+----------+
| Configuration                 | Strict U  | Standard U | Relaxed U | Quality  |
+-------------------------------+-----------+------------+-----------+----------+
| baseline bf16, 1×L4           |    …      |     …      |    …      | ref      |
| + FP8 weights                 |    …      |     …      |    …      | KL …     |
| …                             |           |            |           |          |
| final config, 4×L4            |    …      |     …      |    …      | GSM8K …  |
+-------------------------------+-----------+------------+-----------+----------+
```
