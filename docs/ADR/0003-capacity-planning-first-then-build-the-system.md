# ADR-0003: Capacity planning first, then build the serving system

## Status

- Accepted 2026-09-27 (planning session). Replaces the earlier "gateway-first inference system" version of this ADR.
- Details and schedule: [roadmap.md](../plan/roadmap.md).

## Context

- The user wants to build an inference system, but the scenario behind it is:
  - a company gives us one model and 2–4 L4 GPUs;
  - we must self-host it for the company's workload and say **how many concurrent users** it can serve at an SLO;
  - later, one LoRA adapter per department on the same GPUs.
- A gateway designed before measuring would guess at what to optimize.
- Constraints: solo project, deadline 12/12, ~28 free Lightning credits (L4 on GCP 0.79/h), paid platforms afterwards.

## Decision

- **Order of work**
  - resources → model → prediction on paper → measurement → optimization → extension (LoRA, gateway)
- **Model**
  - Qwen3-4B-Instruct-2507 as the company model; Qwen3-0.6B for development
  - Qwen3-30B-A3B-Instruct-2507 FP8 as an end-of-study alternative on the same GPUs
- **Headline metric**
  - Maximum concurrent users U at three SLO tiers (strict / standard / relaxed), with ≥ 90 % of requests meeting both limits (SLO attainment)
  - Measured concurrent requests C are converted with Little's law, U = C × (R + Z) / R, and checked by a user simulator
- **Quality guardrail**
  - Only numerics-changing options (FP8 weights, FP8 KV, LoRA) are checked
  - Logprob KL vs bf16 for each; GSM8K for the final configuration
- **Scope**
  - Core: trace analysis, the optimization techniques (incl. prefill–decode disaggregation; nine at first, twelve since ADR-0004), three engines
    (SGLang, vLLM, TensorRT-LLM; Dynamo for disaggregation), multi-LoRA overhead with random-weight adapters
  - Extensions: minimal gateway (LoRA/session routing + admission at the measured capacity), hardware cost
    comparison, embedding model sharing the GPU, and a menu of further ideas
- **Platforms**
  - Lightning credits first → Vast.ai → RunPod as fallback

## Consequences

- The gateway becomes an extension whose policies come from measured numbers (capacity N, LoRA cost, prefix savings).
- Every result is reported as users at SLO, which a company can act on directly.
- The prefill/decode lens stays central: workload share of prefill vs decode, chunked prefill, disaggregation.
- Scripts must stay platform-agnostic so the same harness runs on Lightning, Vast.ai and RunPod.
