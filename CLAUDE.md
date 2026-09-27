# CLAUDE.md — LLM Serving Bench (Prefill–Decode Perspective)

Big Data course project (HCMUT, HK1 2026–2027): self-host a company model (Qwen3-4B) on 2–4 L4 GPUs and find how many
concurrent users it can serve at an SLO — optimizing through the lens of **prefill** (compute-bound) vs **decode**
(memory-bandwidth-bound), with workloads derived from large real traces. Then multi-LoRA and a minimal gateway.

> Communicate with the user in **Vietnamese**; write code, comments, commit messages and docs in **English**.
> The user is **learning while building** — explain the *why* of each step briefly and record what was learned
> in `docs/notes/`. The repo must capture the whole approach, not just the code.

**Status:** plan agreed 2026-09-27 (docs/roadmap.md): capacity planning for Qwen3-4B on 2–4 L4 first, gateway later (ADR-0003). Environment works on GCP L4. Next: G1 — trace analysis, paper model, harness, feasibility spike.

## Source of truth — read before working an area
Full specs live in `docs/`. Read the relevant one before touching its area; don't duplicate them here.
- [GLOSSARY.md](GLOSSARY.md) — the vocabulary (prefill, decode, TTFT, TPOT, KV cache, …). Use these terms.
- [docs/project-brief.md](docs/project-brief.md) — research questions, deadlines, traces, models, frameworks, metrics, experiments E0–E9, timeline, risks, reading list
- [docs/architecture.md](docs/architecture.md) — diagrams: method, one measurement, C→U, GPU configurations, pipeline, gateway
- [docs/structure.md](docs/structure.md) — repo layout and what goes where
- [docs/roadmap.md](docs/roadmap.md) — **the plan**: scenario, decisions, techniques, trace analysis, schedule G1–G7, credits, extensions
- [docs/adr/](docs/adr/) — decisions and why (read the ones touching your area)
- [docs/runbooks/runbook-gpu-session.md](docs/runbooks/runbook-gpu-session.md) — GPU session procedure, prices per cloud, cost rules, what is stored where
- [docs/notes/](docs/notes/) — learning journal (01 environment setup, 02 verl/RL rollout)

## Where things run (one line)
Code + setup on a Studio's CPU → **L4 on GCP** (`inference-devbox-gcp`, 0.79/h) only to run prepared batches → stop (ADR-0002).
Lightning credits first, then Vast.ai, RunPod as fallback (runbook §1). AWS Studio `inference-devbox` = free-CPU fallback.

## Non-negotiable rules
- **Secrets:** only in `.env` (git-ignored) or platform secrets; read via `os.environ`. Never print, log or commit
  tokens. `.env.example` lists names only.
- **Lightning automation uses `LIGHTNING_PROJECT_KEY`** (teamspace-scoped, budget-capped) — see
  [ADR-0001](docs/adr/0001-project-key-for-automation.md). Never call Lightning's Model API (`/api/v1/chat/...`):
  it burns credits and is out of scope (we self-host models).
- **Cost:** stop the Studio at the end of every session (`make studio-stop`). Before any GPU run expected to take
  > 20 min, state the estimate and ask. Log every GPU session in [docs/compute-log.md](docs/compute-log.md).
  No interruptible/spot machines for benchmarks.
- **Ask before:** downloading models > ~5 GB, starting long GPU runs, changing pinned deps, deleting results,
  committing/pushing.
- **Never commit:** model weights, TRT engines, HF cache, large logs, secrets.
- **Explore vs report runs** are separate ([ADR-0002](docs/adr/0002-work-mode-studio-cpu-then-gpu-explore-first.md)); only report runs go in the report.

## Coding conventions
- Python 3.12 via `uv`; code under `src/` (imported via `PYTHONPATH=src`, not installed); type hints; `ruff`.
- Small focused modules; every script has `--help` and a docstring stating purpose and outputs.
- Scripts are **idempotent + resumable** (skip configs whose results exist) and write results **incrementally** —
  Free-tier Studios restart every 4 h.
- Config via YAML in `config/` + CLI overrides; no magic constants.
- Fair benchmarking rules: [project-brief §4](docs/project-brief.md).
- Verify framework flags with `--help` of the installed version; don't guess.
- Commits: small, `feat:` / `fix:` / `bench:` / `docs:` / `results:`.
- Keep `README.md` and `docs/structure.md` in sync when layout or script usage changes.

## Common commands
```bash
make setup            # uv sync (base + dev + cloud)
make lint / make fmt / make test
make studio-status    # Lightning Studio state
make studio-start     # start on L4 (costs credits!)
make studio-stop      # ALWAYS at end of session
```
