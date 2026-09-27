# Compute Log

One row per GPU session. Credits from the Lightning UI balance before/after.

| Date | Platform | GPU | Hours | Credits / cost | What was done |
|---|---|---|---|---|---|
| 2026-09-26 | Lightning | CPU-4 | ~1.5 | 0 (free) | S0: SSH, Docker test, SGLang install, model downloads |
| 2026-09-26 | Lightning | L4 ×4, T4 ×1 | ~0.6 | ~0.9 (est.) | S1 attempts: deep_ep, Python.h, disk-sync, archive-sync failures (note 01) |
| 2026-09-26 | Lightning | L4 | ~0.35 | ~0.55 (est.) | S1 passed: smoke test Triton backend + FlashInfer check |
| 2026-09-27 | Lightning GCP | CPU-4 | ~0.45 | 0–0.14 (check if free) | new Studio: setup SGLang + Qwen2.5-0.5B |
| 2026-09-27 | Lightning GCP | L4 | ~0.12 | ~0.09 (est.) | smoke test passed first try (note 01) |
| 2026-09-27 | Lightning GCP | CPU-4 | ~0.8 | ~0.26 (est., 0.33/h) | downloaded Qwen3-0.6B / 4B / 4B-FP8 + EAGLE3 draft, harness env, corpus v1, random LoRAs |
