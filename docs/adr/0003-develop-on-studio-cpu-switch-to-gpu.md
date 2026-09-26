# ADR-0003: Develop inside the Lightning Studio on free CPU; switch to GPU only to run

## Status

Accepted (2026-09-26). Supersedes [ADR-0001](0001-local-mps-first-then-lightning.md).

## Context

- The user already understands transformers, KV cache, roofline and serving — no local learning lab needed.
- The engines under study need CUDA; the laptop (M1 Pro, MPS) can't run them.
- Lightning pricing (2026-09-26): the Default **CPU-4 Studio is free**; T4 0.55, L4 1.68 credits/h.
  30 credits ≈ 18 L4-hours — GPU time is the scarce resource, not dev time.
- A Studio keeps its disk across machine switches (`lightning studio switch`) and supports SSH
  (`lightning ssh configure` → VS Code Remote-SSH).

Options considered: **(A)** Claude runs inside the Studio via Remote-SSH; **(B)** Claude stays on the laptop and
drives the Studio over `ssh`, syncing code via git/rsync. B means a sync step on every trial and code drift.

## Decision

**A.** Claude Code runs inside the Studio. The Studio sits on free CPU-4 while we write code, install packages
and download models, and is switched to T4/L4 only to execute a prepared batch, then switched back.
GitHub (`hoangphu7122002/llm-serving-bench`, private) stays the source of truth: push after every session.

## Consequences

- The trial-and-error loop has no sync step; edits and runs happen on the same machine.
- Every GPU minute should be spent running, not thinking → runs are batched into scripts (see ADR-0004).
- Installs that probe CUDA at build/import time may need a short T4 session.
- The laptop keeps `scripts/studio.py` (start/stop/status/switch) and CPU-only work like trace analysis.
