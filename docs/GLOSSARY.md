# GLOSSARY — LLM Serving Bench

The vocabulary of this project. Code, docs, reports and conversation use these terms with these meanings.
When a doc or variable name contradicts a definition here, fix the doc/code.

Hand-maintained. Add a term the first time we need it, not before.

## The system in one paragraph

A **client** sends **requests** (built from a **workload**) to a **serving engine**. For each request the engine
runs one **prefill** over the whole prompt, producing the first token and filling the **KV cache**, then many
**decode** steps, each producing one token while re-reading the KV cache. A **scheduler** mixes the prefill and
decode work of many requests into **batches** every iteration (**continuous batching**). We measure each request
(**TTFT**, **TPOT**, **ITL**, **E2E**) and the system (**throughput**, **goodput**) and explain the results with
the **Roofline** model: prefill is compute-bound, decode is memory-bandwidth-bound.

## Inference phases

- **Prefill** — processing all prompt tokens in one forward pass; builds the KV cache and emits the first token.
  Many tokens per weight read → high arithmetic intensity → **compute-bound**.
- **Decode** — generating one token per forward pass per request, re-reading all weights and the request's KV cache.
  Few FLOPs per byte → **memory-bandwidth-bound**. Batching amortizes the weight reads.
- **KV cache** — per-layer attention Keys and Values of all previous tokens, kept on the GPU so decode doesn't
  recompute them. Size per token = `layers × kv_heads × head_dim × 2 (K,V) × bytes_per_elem`.

## Scheduling & memory techniques

- **Continuous batching** (iteration-level scheduling, Orca) — requests join/leave the batch every decode step
  instead of waiting for the whole batch to finish.
- **Chunked prefill** (Sarathi-Serve) — split a long prefill into chunks co-scheduled with decodes, trading a
  little TTFT for stable TPOT.
- **Prefix caching** — reuse the KV cache of a shared prompt prefix (system prompt, multi-turn history).
  SGLang's version is **RadixAttention** (radix tree of cached prefixes).
- **PagedAttention** (vLLM) — KV cache stored in fixed-size blocks, like OS virtual memory pages, to avoid fragmentation.
- **KV cache offloading** — moving cold KV blocks to CPU memory when GPU memory runs out.
- **P/D disaggregation** — prefill and decode on separate GPUs/instances, KV cache transferred between them
  (DistServe, Splitwise, Mooncake).

## Metrics

- **TTFT** — time to first token: queueing + prefill.
- **TPOT** — time per output token after the first: `(E2E − TTFT) / (output_tokens − 1)`.
- **ITL** — inter-token latency: the gap between consecutive streamed tokens (a distribution; TPOT is its mean).
- **E2E** — end-to-end latency of one request.
- **Throughput** — requests/s, output tokens/s, total tokens/s.
- **Goodput** — requests/s that meet the **SLO** (e.g. TTFT ≤ 1 s and TPOT ≤ 100 ms).
- **SLO** — service-level objective: the latency thresholds a request must meet to count as "good".

## Workloads

- **Trace** — a real log of requests (timestamps, input/output token counts): Azure LLM traces, BurstGPT, ShareGPT.
- **Workload** — the concrete JSONL request file we replay: **synthetic** (fixed lengths) or **trace replay** (scaled trace).
- **Closed-loop** — fixed **concurrency**: a new request is sent as soon as one finishes.
- **Open-loop** — requests arrive on their own schedule (e.g. Poisson at a **request rate**), regardless of completions.

## Infrastructure

- **Serving engine** — the program that hosts the model and schedules requests: SGLang, TensorRT-LLM (`trtllm-serve`), vLLM.
- **Triton** — NVIDIA Triton Inference Server: a production serving front-end; here with the TensorRT-LLM backend.
  *(Not the OpenAI Triton kernel language. The repo folder name refers to the server.)*
- **Engine (TRT)** — a compiled TensorRT-LLM model binary, tied to GPU type + TRT-LLM version. Rebuilt, never committed.
- **Studio** — a Lightning AI cloud dev machine (ours: `inference-devbox`), switchable between CPU and GPU (L4).
- **Teamspace** — Lightning project container that owns Studios and credits (ours: `inference-optimization-project`).
- **Roofline** — plot of attainable FLOP/s vs arithmetic intensity (FLOPs/byte); the knee separates memory-bound from compute-bound.

## Capacity planning

- **Capacity (U)** — the maximum number of concurrent chat users served while ≥ 90 % of all requests (failures included) meet both SLO limits (`configs/slo.yaml`).
  The project's headline number, reported per SLO tier.
- **C (concurrent requests)** — requests in flight inside the engine at once; what the GPU actually sees.
- **R / Z** — per turn: R = time waiting for the answer (TTFT + generation), Z = **think time** (reading + typing).
- **Little's law** — U = C × (R + Z) / R: converts engine concurrency into users.
- **SLO tiers** — strict (TTFT ≤ 0.5 s, TPOT ≤ 30 ms), standard (1 s, 50 ms), relaxed (2 s, 100 ms), a load level passes a tier when at least 90 % of all requests, failures included, meet both limits (rag and code requests get twice the TTFT limit); with 3 seeds the rule is mean - sd >= 0.90.
- **User simulator** — closed-loop load generator: each simulated user sends, waits, thinks Z, sends again.
- **Workload spec** — the file produced by the trace analysis (classes, length distributions, turns, think time,
  peak factor) that drives every capacity run.
- **Paper model** — roofline + KV bytes/token + Little's law, used to predict capacity before measuring it.
- **Quality guardrail** — logprob KL vs bf16 (and GSM8K for the final configuration) for options that change numerics.

## Parallelism and models

- **Replica** — an independent copy of the model on its own GPU(s); requests are spread across replicas.
- **Replica router** — the one URL in front of several replicas that picks a replica per request (`src/gateway`,
  `make route`): round robin, least loaded (fewest in flight), length aware (long prompts to their own replica),
  prefix hash (a conversation stays on one replica). Streams answers through unchanged.
- **Admission control** — the router refuses a request (503 + Retry-After) when its length-aware group already has
  its cap of requests in flight. A rejected request is a FAILED request in attainment; **reject rate** = its share
  of all requests, always reported next to attainment (note 16 §9.2).
- **Tensor parallel (TP)** — one model split across GPUs; every request uses all of them.
- **MoE (mixture of experts)** — only some expert sub-networks run per token (Qwen3-30B-A3B: 3.3B of 30.5B active),
  so decode is cheap but all weights must fit in memory.
- **LoRA adapter** — a small low-rank weight delta for one domain/department; many adapters share one base model.
- **Feasibility spike** — a short, cheap GPU session that checks whether risky features work at all before planning on them.

## Run organisation

- **Plan** — a named list of steps plus their parameters in `configs/plans/<family>/<plan>.yaml` (`backends`, `quant-cache`); run by
  `scripts/ops/run_plan.sh <plan>`. A plan answers one question; plans are named by what they test, not by run order.
- **Step** — one script in `scripts/ops/steps/` (`record · preflight · quality · probe · winner · capacity · validate · cache ·
  report · push`), written once and shared by every plan: runs alone, is resumable, runs on the fake engine with `DRY=1`.
- **Vendor** — where a plan runs: Lightning Studio or Modal (`src/ops/<vendor>/`).
- **Run** — one execution of a plan on a vendor, kept in `results/runs/<id>_session<N>_<plan>/` (N = the GPU-session number given at
  launch; `PLAN.txt` names the plan). "Plan backends was run as GPU session #3 on 2026-10-08."
