# ADR-0003: Build an inference system (gateway + engines), not only a benchmark study

## Status

Accepted (2026-09-27). Refines the scope in [project-brief.md](../project-brief.md) §1; builds on
[ADR-0002](0002-work-mode-studio-cpu-then-gpu-explore-first.md) (benchmarking method stays the same).

## Context

The original brief framed the project as *benchmarking* existing engines (SGLang, TensorRT-LLM, Triton).
The user's goal is to **build an inference system** — a production-style serving stack — and use the benchmarks to
evaluate it. Constraints: solo, ~11 weeks to 12/12, ≈ 18 L4-hours of credits, one L4 most of the time.

Options: **(A)** production-style stack assembled from real engines plus our own gateway layer;
**(B)** our own mini engine (continuous batching + paged KV in PyTorch); **(C)** both.
B is code-heavy and teaches engine internals, but duplicates what engines do better and risks the deadline.

## Decision

**A.** The system is:

```
clients / trace replay
        │  OpenAI-compatible API
        ▼
  ┌─────────────── gateway (ours, Python asyncio) ───────────────┐
  │ admission policy → scheduling policy (queue) → routing policy │  + Prometheus metrics
  └───────┬──────────────────┬──────────────────┬────────────────┘
          ▼                  ▼                  ▼
   SGLang instance     SGLang instance    Triton + TRT-LLM
   (knob config X)     (knob config Y)    (ensemble, inflight batching)
```

- **Pluggable policies** behind one interface each, selected per experiment by YAML config — the user wants to try
  many cases, not bet on one:
  - routing: round-robin · least-loaded · cache-aware (prefix) · P/D-aware
  - scheduling: FCFS · shortest-job-first (predicted length) · SLO priority
  - admission: unlimited · concurrency cap · SLO-based rejection
- **Gateway in Python asyncio** (FastAPI + httpx streaming): readable, easy to extend. Its overhead is measured.
- **Baseline: `sgl-router`** (SGLang's official Rust router, has cache-aware routing) — answers "do our policies beat
  the official router?"
- **Mock backend** (simulated OpenAI-compatible server with configurable prefill/decode latency) so gateway and
  policies are developed and unit-tested on CPU for free; GPU time only for real measurements.
- Multiple backends share **one L4** (small models, split `--mem-fraction-static`); a 4×L4 run (~1 h) is optional.
- Mini engine (B) is out of scope; engine internals are covered in the seminar (theory).

## Consequences

- New code: `src/gateway/`, `src/mockllm/`, `deploy/` (multi-backend launch), plus the already planned
  `src/workloads/`, `src/bench/`, `serving/`, `analysis/`.
- Research questions gain a system angle: which policy combination maximizes goodput under which workload.
- The Triton + TRT-LLM model repository (ensemble, inflight batching) becomes a gateway backend, not a standalone test.
- The prefill/decode lens stays central: cache-aware routing removes prefill; scheduling/admission manage
  prefill–decode interference; P/D-aware routing separates them.
