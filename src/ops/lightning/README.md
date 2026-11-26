# vendor: lightning (Lightning AI Studio)

**What:** a persistent Studio (VM + disk, ssh) that is switched to an L4 only to run a plan, then stopped.
**Cost:** L4 0.79 credits/h on GCP (2×L4 2.37); the disk is billed daily even when stopped. Free credits first.
**When to use:** default for 1×L4 runs and all CPU prep (setup, models). Multi-GPU → modal.

```
python scripts/vendors/lightning/cli.py <verb>      (or make session|dry|score VENDOR=lightning, make studio-*)
  setup                               env + models on the Studio (once; Studio running, CPU is enough);
                                      vLLM venv instead: ENGINE=vllm SLIM=1 bash scripts/vendors/lightning/setup_studio.sh
  check                               GPU, versions, flags (needs the GPU machine)
  session --plan P --session N --id ID [--hours 5.5] [--dry-run]
                                      start L4 → run_plan.sh <plan> in tmux → poll DONE/FAILED
                                      → copy light files back → ALWAYS stop (deadman = --hours cap)
  status                              Studio state
  stop                                stop the Studio
  score --run NAME           CPU scoring from the HF runs repo (delegates to modal)
```

`-n` prints the commands only. `session --dry-run` runs the driver locally with `DRY=1` (fake engine): no Studio,
no cost. Internals: `watch.py` (the watcher, unit-tested with fakes) · `studio.py` (SDK wrapper, project key —
ADR-0001) · `setup_studio.sh` · `stage_env.sh` · `smoke_test.sh`. Runbook: `docs/ops/runbook-gpu-session.md`.
