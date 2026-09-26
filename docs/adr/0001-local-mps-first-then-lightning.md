# ADR-0001: Learn and develop locally on MPS first; use Lightning GPUs only for real runs

## Status

Superseded by [ADR-0003](0003-develop-on-studio-cpu-switch-to-gpu.md) (2026-09-26) — the user already knows the
fundamentals, so the MPS learning lab was dropped; the free CPU Studio replaces the laptop as the dev box.

## Context

We have 30 free Lightning AI credits (≈ 40–60 L4 GPU hours) for the whole semester, and a Mac M1 Pro (16 GB,
Apple MPS) available for free. The user is learning the domain while building, so a lot of early time goes into
understanding and debugging rather than measuring.

The serving engines under study — SGLang, TensorRT-LLM, Triton + TRT-LLM backend — require NVIDIA CUDA and do
**not** run on MPS.

## Decision

Split work by what the hardware can do:

- **Local (MPS, free):** hand-written prefill/decode loop with HF transformers on small Qwen models to observe
  the two phases and the KV cache; develop the benchmark client and metrics against a local OpenAI-compatible
  server; all trace analysis (CPU-only).
- **Lightning L4 (credits):** anything that needs a real serving engine or report-quality numbers.
- **RunPod (cash, ~$10):** only if Lightning cannot run the Triton container.

## Consequences

- GPU credits go to measurements, not to debugging code.
- The client talks the OpenAI-compatible API, so switching from a local server to SGLang on Lightning is a URL change.
- MPS numbers are **not comparable** to CUDA numbers and never appear in the report — only in learning notes.
- The lab code (HF transformers loop) is a teaching tool, separate from `src/bench`, which targets real engines.
