# ADR-0004: Explore with the engine's built-in benchmark first; formalize only what's worth reporting

## Status

Accepted (2026-09-26).

## Context

The approach is trial-and-error: change a knob, observe, form intuition. Writing our own async client + metrics
before the first number would take several sessions and mix client bugs with server behavior.
GPU time is scarce (≈ 18 L4-hours total).

## Decision

1. **Measure first with `python -m sglang.bench_serving`** (random / ShareGPT datasets). Our own
   `src/bench` client is written later — needed for timestamp-accurate trace replay and for one identical client
   across SGLang / TRT-LLM / Triton — and validated against bench_serving numbers.
2. **Two layers of runs:**
   - **Explore** — quick, no repetition rules. Each run = one command via `scripts/explore.sh`, saving the exact
     command, bench JSONL and `nvidia-smi` to `results/explore/<date>_<tag>/`, plus one line in
     `docs/notes/NN-*.md`: hypothesis → change → observation.
   - **Report** — the fairness rules of [project-brief §6](../project-brief.md) (warm-up, ≥3 repeats,
     `metadata.json` with git commit), driven by `config/experiments/E*.yaml`. A finding is promoted from
     explore to report only when it's worth a figure.
3. **Model staging:** Qwen2.5-0.5B for smoke tests → 1.5B for exploration → 7B for report runs and memory
   pressure. (Credits are billed per machine-hour, not per model size; a tiny model leaves 24 GB almost empty
   and hides KV-cache pressure.)

## Consequences

- First real numbers in the first GPU session.
- Explore results are committed but clearly separated from report results.
- `src/bench` must later reproduce bench_serving's numbers within noise before it's trusted.
