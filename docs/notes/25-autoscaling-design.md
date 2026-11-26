# 25 — Design: an auto-scaling serving endpoint (LLM + VLM + embedding) on Modal L4 (2026-10-15)

**Superseded by [note 30](30-system-design-v1.md) where they differ (fixed fleet of K GPUs, VLM borrows a GPU, container per service).** Decided with the owner (grilling, one question at a time). Inputs: edges of notes 15 / 16 / 18 (1 / 2 / 4 x L4), note 24 (Modal), note 08 (LoRA), note 22 (TRT-LLM).

## 1. Requirements
- SLO promised: **standard** (TTFT 1 s / TPOT 50 ms, pass >= 0.90). Strict never passes on any layout (ceiling ~0.71); relaxed is the fallback tier.
- Load: internal assistant, peak ~1200 users in the day, low (~50) at night and weekends, never zero: **at least 1 replica 24/7**.
- Models: one VLM (Qwen3-VL-4B-Instruct) serves text and image requests in one pool; 16 LoRA adapters (rank 16, Zipf; some departments use one, the others go to the base weights in the same batch); an embedding model (Qwen3-Embedding-0.6B) **co-located on the same GPU** (research direction: does sharing a GPU hurt the LLM?).
- Engine: SGLang with our best config (FP8 weights + FP8 KV, chunk 256, flashinfer, mixed chunk). TRT-LLM and vLLM are not used (note 22, §12 of the grilling).

## 2. Architecture
```
 client ──► gateway (CPU, >= 2 copies, OpenAI-style API, API key per department = log + cost only)
              │  picks the pool by model name; length-aware routing (>= 3000 tokens -> long)
              │  reports in-flight per group to the controller
              ▼
   ┌── pool "long"  (Modal class, SGLang, 1 GPU per container, LoRA + VLM + embedding) ──┐
   └── pool "short" (same image, same flags)                                               │
              ▲                                                                             │
 controller (in the gateway): in-flight ──► update_autoscaler(min_containers = n) ──► Modal starts / stops containers
```
- States: **1, 2 or 4 replicas only** (3 was never measured). 1: one pool serves both; 2: 1 long + 1 short; 4: 2 long + 2 short (threshold 3000, least-loaded in the group).
- A replica = a container with 1 GPU (easier to get than a multi-GPU container; a preemption costs one replica, not the cluster).

## 3. Scaling policy
| | rule |
|---|---|
| signal | in-flight requests (summed per group) from the router, not GPU utilisation |
| up | target = smallest state with U <= 70% of its edge (225 / 640 / 1200); jump straight to it (several replicas at once) |
| down | 4 -> 2 below 300 users, 2 -> 1 below 100 users, for 10 min; one state at a time; drain in-flight first |
| min | 1 replica, 24/7 |
| spike | scale up early + queue; **no rejection** (admission control made standard worse, 0.751 vs 0.838, note 16 §9.7) |
| overload at 4 | answer, do not reject; log and alert (tier fallback to relaxed is a later option) |
- Users are estimated from in-flight with Little's law (U ~ in-flight x (response time + think time) / response time); the in-flight values measured at the passing levels (U=1200: long p95 14 / 7, short p95 17 / 15) are the check.

## 4. Simulation (offline, `scripts/analysis/autoscale_sim.py`, [autoscale-sim.md](../results/autoscale-sim.md))
Assumptions: edges 225 / 640 / 1200, a replica takes 3 min to start (costs, serves nothing), $1.1 per L4-hour (estimate), a minute "violates" when U is above the edge of the ready replicas (no queue model).

| profile | policy | cost / day | minutes over the edge |
|---|---|---|---|
| weekday | autoscale 1/2/4 | $57 | 0 |
| weekday | static 4 x L4 | $106 | 0 |
| weekend | autoscale 1/2/4 | $26 | 0 |
| spike (100 -> 1200 in 5 min) | autoscale 1/2/4 | $29 | 4 |
- Weekday: **-46%** cost vs a static 4 x L4 with no violation; weekend: -75%. The spike shows what the 3 min start costs: 4 violating minutes (worst U about 3x the ready edge) until 4 replicas are ready.
- Not modelled: queueing during a violation (how bad the scores get), preemption, the real start time of a replica with LoRA and a VLM, the drain time when scaling down.

## 5. Not measured (assumptions to check)
1. The edges come from Qwen3-4B (text, no LoRA). Not measured: Qwen3-VL-4B on SGLang, image requests (~1000 image tokens), LoRA on a VLM, embedding sharing the GPU.
2. The real autoscaler: replica start time, behaviour on a spike, scale-down drain, cost.
3. 2 and 4 replicas with LoRA / VLM (the ratio to the 1 x L4 edge is assumed).

## 6. Next
- PR 2: harness work first (the workload has no image requests and no embedding client today), then a plan: Qwen3-VL-4B on 1 x L4 SGLang, text load at U=225 (3 seeds), 10% image requests, embedding on the same GPU (LLM drop <= 0.02, embedding p95 <= 100 ms). ~$2.5-3 estimate. Not run until the owner says so.
- Later: an autoscaler prototype on Modal if the simulation's saving is worth it.
