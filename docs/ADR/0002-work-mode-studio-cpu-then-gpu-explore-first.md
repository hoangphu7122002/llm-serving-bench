# ADR-0002: Develop on the Studio's free CPU, run prepared batches on GPU, explore with built-in tools first

## Status

Accepted (2026-09-26). Merges the former "develop on Studio CPU" and "explore with built-in bench" decisions.

## Context

- The engines under study need CUDA; the laptop (M1 Pro, MPS) can't run them. The user already knows the
  fundamentals, so no local learning lab is needed.
- The Default CPU-4 Studio is free; GPU time is the scarce resource (30 credits; L4 on GCP 0.79/h).
- A Studio keeps its disk across machine switches and supports SSH / VS Code Remote-SSH.
- The approach is trial and error: change a knob, observe, form intuition. Writing our own client before the first
  number would take several sessions and mix client bugs with server behaviour.

## Decision

1. **Where:** code, installs and downloads happen on a Studio on **free CPU**; the machine is switched (or
   stop → start) to T4/L4 only to execute a **prepared batch script**, then stopped. GitHub
   (`hoangphu7122002/llm-serving-bench`, private) is the source of truth.
2. **How we measure first:** `python -m sglang.bench_serving` (random / ShareGPT). Our own `src/bench` client comes
   later (needed for timestamp-accurate trace replay and one client across engines) and is validated against it.
3. **Two layers of runs:**
   - **Explore** — quick, no repetition rules; `results/explore/<date>_<tag>_<gpu>/` + a line in `docs/notes/`.
   - **Report** — fairness rules of [project-brief](../reference/project-brief.md) §4 (warm-up, ≥ 3 repeats, `metadata.json`
     with git commit), driven by `configs/experiments/E*.yaml`. Only promoted findings get report runs.
4. **Model staging:** lightest model for environment bring-up and smoke tests → small model for exploration →
   larger model for report runs and memory pressure. Credits are billed per machine-hour, not per model size.

## Consequences

- First real numbers in the first GPU session; GPU minutes go to runs, not to thinking or debugging.
- Explore results are committed but kept apart from report results.
- `src/bench` must reproduce bench_serving's numbers within noise before it's trusted.
