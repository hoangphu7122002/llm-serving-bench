# AGENTS.md — LLM Serving Bench

Big Data course project (HCMUT, HK1 2026–2027), solo. A company hands us **Qwen3-4B-Instruct-2507** and
**2–4 NVIDIA L4 GPUs**; we self-host it for an internal-assistant workload derived from large real traces and answer
**how many concurrent users it can serve at an SLO, with which configuration, without losing quality** — read
through **prefill** (compute-bound) vs **decode** (memory-bandwidth-bound). Then multi-LoRA, a 3-model platform
and a minimal gateway. **Slides due 08/11, report + seminar due 12/12.**

This file is the entry point for every coding agent. `CLAUDE.md` points here.

> Talk to the user in **Vietnamese**; write code, comments, commit messages and docs in **English**.
> The user is **learning while building** and codes alongside: explain the *why* briefly, keep the layout obvious,
> and record what was learned in `docs/notes/`.

**Status (2026-10-08):** harness, spike and baseline done (Qwen3-4B bf16, 1×L4: 0 / 16 / 30 users). Next: G2 probe
of engine variants (ADR-0004), trace analysis. Progress: [roadmap §0](docs/plan/roadmap.md) · story: [docs/CHANGELOG.md](docs/CHANGELOG.md).

---

## Read before doing anything

| Doing what | Read |
|---|---|
| **Anything** | this file |
| Naming anything | [`docs/GLOSSARY.md`](docs/GLOSSARY.md) — the vocabulary; if code contradicts it, the code is wrong |
| **Adding or moving code** | [`docs/reference/structure.md`](docs/reference/structure.md) — layout, layers, dependency rules, what goes where |
| Understanding the system and measurement | [`docs/reference/architecture.md`](docs/reference/architecture.md) — diagrams |
| Planning / "what's next" | [`docs/plan/roadmap.md`](docs/plan/roadmap.md) — scenario, decisions, techniques, schedule G1–G7, extensions |
| Asking *why* a choice was made | [`docs/ADR/`](docs/ADR) — 0001 project key · 0002 work mode · 0003 capacity planning first · 0004 optimization order |
| Course context, metrics, fairness rules | [`docs/reference/project-brief.md`](docs/reference/project-brief.md) |
| **Touching a GPU / spending credits** | [`docs/ops/runbook-gpu-session.md`](docs/ops/runbook-gpu-session.md) + log in [`docs/ops/compute-log.md`](docs/ops/compute-log.md) |
| Data sources and licenses | [`src/workload/README.md`](src/workload/README.md) |
| What went wrong before | [`docs/notes/01-environment-setup.md`](docs/notes/01-environment-setup.md) (Studio pitfalls) · [`03`](docs/notes/03-gpu-session-1-spike.md) (spike) · [`04`](docs/notes/04-gpu-session-2-baseline.md) (baseline) |

---

## Layout

```
src/                     PYTHONPATH=src, not installed — map: src/README.md
├─ cli/                  START HERE: one entrypoint per make command; the only place that wires parts
├─ workload/             ① what users send: traces/ · analysis/s1_…/ · corpus/ · spec/
├─ predict/              ② paper model          ├─ measure/   ③ real measurement
├─ quality/              ④ quality guardrail    └─ shared/    types (pure) · config · HF
├─ ops/                  GPU vendors (lightning · modal · dynamo) + serve/ (endpoint deploy: aws · modal), run as
│                        scripts; science never imports ops
├─ serve/                the serving endpoint: core · adapters · apps (own venv, make serve-*) — src/serve/README.md;
│                        the benchmark never imports serve; rules: docs/serve/AGENTS.md
   flat, one concept per module; pure (PURE) vs I/O (IO, twin of X.py = X_io.py): tests/test_architecture.py
tests/  unit/<area>/ (pure, fast) · integration/<area>/ (processes, git, network) · fakes/ · test_architecture.py ·
        serve/ (make serve-test, skipped by the root pytest)
configs/  WHAT TO RUN — base.yaml (experiment defaults) · experiments/ (diff-only) · plans/<family>/ · engines/ ·
          workloads/ (what users send) · hardware · models · slo · serve/ (endpoint operator configs)
docker/   Dockerfile.serve (+ .dockerignore) · compose.serve.yml · compose.serve-serverless.yml · serve.mk (make serve-*)
scripts/  data/ (HF data + runs) · analysis/ (CPU analyses) · ops/ (run_plan.sh · steps/ · plan_steps.py · spike) ·
          serve/ (endpoint smoke, chaos, Modal checks)
results/  run outputs (light files; heavy ones in the HF runs repo)
docs/     TO READ — GLOSSARY · CHANGELOG · MOVED · ADR/ · plan/ · reference/ · notes/ · ops/ · results/ (result tables) · serve/ ·
          notebooks/ (explore only) · report/ (LaTeX report) · slides/ (Marp) · lessons/
```

Moved something? Old → new paths of the 2026-11-26 reorganisation: [`docs/MOVED.md`](docs/MOVED.md).

The dependency rules are **enforced** by `tests/test_architecture.py` (it also proves it still rejects violations).

## Commands

```bash
make              # list everything
make test         # unit tests + architecture rules — seconds, no GPU, no network
make ci           # lint + every test (integration included) — ONLY before a GPU session (see below)
make predict      # paper-model users per SLO tier
make run EXP=configs/experiments/<x>.yaml   # one capacity experiment (ARGS="--run-dir …" resumes)
make data-pull    # the published prompt corpus (public HF dataset, tag v1)
make studio-start / studio-stop            # Lightning Studio (GPU costs credits — ALWAYS stop)
make serve-setup / serve-test / serve-lint # the serving endpoint (src/serve), own venv .venv-serve
```

**Which checks when** (human decision 2026-10-09):

| change | run |
|---|---|
| docs, roadmap, CHANGELOG, config comments | nothing (`make lint` if code moved) |
| any code PR | `make lint` + `make test` (unit + architecture, ~15 s) — enough to merge |
| right before a GPU session (a probe / a plan will run) | `make ci` (integration, ~8 min) + `make dry PLAN=<plan> SESSION_NO=<N>` once |

## Where things run

Code + setup on a Studio's CPU → **L4 on GCP** (`inference-devbox-gcp`, 0.79/h) only to run prepared batches → stop
([ADR-0002](docs/ADR/0002-work-mode-studio-cpu-then-gpu-explore-first.md)). Lightning credits first, then Vast.ai,
RunPod as fallback. AWS Studio `inference-devbox` = free-CPU fallback.

## Hard rules

1. **Secrets:** only in `.env` (git-ignored) or platform secrets; read via `os.environ`. Never print, log or commit
  tokens (`measure/record.py` filters them out of `env.txt`). `.env.example` lists names only.
2. **Lightning automation uses `LIGHTNING_PROJECT_KEY`** — [ADR-0001](docs/ADR/0001-project-key-for-automation.md).
  Never call Lightning's Model API (`/api/v1/chat/...`): it burns credits and is out of scope.
3. **Cost:** stop the Studio at the end of every session. Before any GPU run expected to take > 20 min, state the
  estimate and ask. Log every GPU session. No interruptible/spot machines for benchmarks.
4. **Ask before:** downloading models > ~5 GB, long GPU runs, changing pinned deps, deleting results or remote repos,
  committing/pushing.
5. **Never commit:** model weights, TRT engines, HF cache, large logs, `data/`, secrets.
6. **Explore vs report runs** are separate; only report runs (with `command.txt` + `metadata.json`) go in the report.
7. **During planning discussions, don't write docs until the decision is settled.**
8. Every merged change / result / decision adds a step to [`docs/CHANGELOG.md`](docs/CHANGELOG.md).
9. **Test first.** New code is built with the `tdd` skill: one failing test through the public interface, then the
   minimal code, repeat; fake only external boundaries (engine, HTTP, GPU, Hub). A new module without tests is not done.

## Coding conventions

- Python 3.12 via `uv`; type hints; `ruff` (line length 110). Tests first for domain logic (TDD).
- New pure logic → a module named for its concept, listed in `PURE`; anything touching HTTP, processes, files, git or the Hub → a module listed in `IO` (`X_io.py` beside pure `X.py`);
  a new command → `cli/<command>.py` + a make target.
- Every command has `--help` and a docstring stating purpose and outputs.
- Scripts are **idempotent + resumable** and write results **incrementally** — free-tier Studios restart every 4 h.
- Config via YAML in `configs/` + CLI overrides; no magic constants. New experiment knob with a default →
  `configs/base.yaml` with a comment; experiment files state only what they change.
- Verify engine flags with `--help` of the installed version; don't guess.
- Commits: small, `feat:` / `fix:` / `bench:` / `docs:` / `results:` / `refactor:`.
- Keep `docs/reference/structure.md` in sync when the layout or a command changes.
