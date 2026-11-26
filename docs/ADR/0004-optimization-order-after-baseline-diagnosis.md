# ADR-0004: Optimization order after the baseline diagnosis

## Status

- Accepted 2026-10-08 (discussion after note 04). GPU session #3 is approved in principle, **not started yet**.
- Pictures and backlog: [note 05](../notes/05-techniques.md).

## Context

- Baseline (Qwen3-4B bf16, 1×L4): 0 / 16 / 30 users vs 25 / 140 / 203 on paper (note 04).
- Causes: **(a)** decode step grows ~1 ms per running request; **(b)** each new prefill pauses every running
  decode (dominant). Only 3.95 GB was left for KV.
- A full capacity search costs ~30 min per configuration; most techniques were only checked to start (spike).

## Decision

- **Probe before searching**
  - GPU session #3 = `make probe EXP=configs/experiments/g3-probe-backends.yaml`, 7 variants × C = 1/4/8/16:
    triton-pytorch · flashinfer · +mixed chunk · +chunked prefill 512 · +mem-fraction 0.85 ·
    +max-running-requests 8 · EAGLE3 (2507 draft)
  - Estimate ~45 min L4 ≈ 0.6 credits; run only after an explicit "go"
- **Order (single GPU, phase G2)**
  - probe winner → + FP8 weights / FP8 KV → full capacity search → quality KL vs bf16
  - Then backlog as time allows: torch.compile, INT4 AWQ, W8A8 check, schedule policy, prefix cache on multi-turn
- **Multi-GPU (phase G3)**: replica vs TP=2 vs PD disaggregation on 2×L4; cache-aware router with multi-turn
- **MoE (Qwen3-30B-A3B-Instruct-2507) stays in scope**
  - Main option FP8 TP=2 on 2×L4 (~15.5 GB weights per GPU, ~10 GB KV); also try EP=2 and INT4 AWQ on 1×L4
  - Spike in the same 2×L4 session as G3; full comparison vs 4B replicas in G5
  - `make predict` gets an MoE mode: weights read per step = experts touched by the batch,
    1 − (1 − 8/128)^B, not all parameters
- **Skipped:** pipeline parallel (model too small), MTP (no MTP head in Qwen3-4B)

## Consequences

- One ~0.6-credit session replaces ~3 h of capacity searches for choosing the engine configuration.
- MoE adds one 2×L4 spike (2.37 credits/h) and a paper-model change before G3.
- Experiment file names follow GPU session numbers (`g3-…`), roadmap phases are G1–G7 — not the same thing.
