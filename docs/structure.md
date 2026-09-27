# Codebase Structure — LLM Serving Bench

How the repo is organized. The top level groups by **kind of thing**, so code, config, ops, results and
documentation don't mix:

- **`src/`** — all first-party Python code, one package per concern: `workloads`, `predict`, `bench`, `quality`
  (and later `gateway`).
- **`config/`** — YAML the code reads (models, experiment sweeps). Changing an experiment = editing YAML, not code.
- **`serving/`** — shell scripts that launch each serving engine on a GPU machine (ops, not library code).
- **`scripts/`** — operator utilities run from the laptop (e.g. controlling the Lightning Studio).
- **`results/`** — small, committed experiment outputs (CSV/JSON/plots). Large artifacts live elsewhere.
- **`docs/`** — the *why* and *how*: brief, decisions, runbooks, learning notes, report, slides.

Folders appear **when their first real file does** — entries marked *(planned)* don't exist yet.

---

## 1. Directory tree

```
Triton/
├── README.md                   # what this is + how to reproduce
├── CLAUDE.md                   # how to work on this repo (rules + pointers into docs/)
├── GLOSSARY.md                 # the vocabulary — prefill, decode, TTFT, TPOT, KV cache, …
├── Makefile                    # dev tasks: setup · fmt · lint · test · studio-*
├── pyproject.toml              # deps (uv dependency groups) + ruff/pytest config
├── .python-version             # 3.12
├── .env.example                # secret NAMES only; real values in .env (git-ignored)
│
├── src/                        # ── ALL FIRST-PARTY CODE (PYTHONPATH=src) ──
│   ├── workloads/              #   (planned) trace download → Parquet → analysis (DuckDB/Polars) → workload spec + generator
│   ├── predict/                #   (planned) paper model: roofline, KV bytes/token, Little's law → predicted users
│   ├── bench/                  #   (planned) user simulator, metrics (TTFT/TPOT/ITL), capacity search, experiment runner, NVML sampler
│   ├── quality/                #   (planned) logprob KL vs bf16, GSM8K
│   ├── mockllm/                #   (planned, optional) fake OpenAI server for CPU-only development of the simulator
│   └── gateway/                #   (planned, extension) LoRA/session routing + admission at measured capacity
│
├── config/
│   ├── models.yaml             #   (planned) model ids, dtypes, max context
│   └── experiments/            #   one YAML per experiment: E0.yaml, E1.yaml, …
│
├── serving/                    # (planned) per-engine launch scripts, run on the GPU machine
│   ├── sglang/launch.sh
│   ├── trtllm/{build_engine,launch}.sh
│   └── triton/                 #   model repository + launch script
│
├── scripts/
│   ├── studio.py               # Lightning Studio control from the laptop: status · start · stop · exec
│   ├── setup_studio.sh         # on the Studio (CPU): SGLang venv + models + venv archive (~/cache); idempotent
│   ├── stage_env.sh            # on a GPU machine: extract the venv archive to local /tmp (fast imports)
│   └── smoke_test.sh           # on a GPU machine: preflight + docker GPU + server + bench_serving → results/explore/
│
├── tests/                      # unit tests (pytest), mirrors src/
│
├── results/
│   ├── explore/<date>_<tag>_<gpu>/  # quick trial runs (ADR-0002): command, logs, bench JSONL
│   └── <experiment_id>/<timestamp>_<framework>_<gpu>/
│       ├── metadata.json       #   env info + git commit + config snapshot
│       ├── requests.csv        #   one row per request
│       └── summary.csv
│
└── docs/
    ├── structure.md            # this file
    ├── architecture.md         # diagrams: method, one measurement, C→U, GPU configurations, pipeline, gateway
    ├── roadmap.md              # the plan: scenario, decisions, techniques, trace analysis, schedule G1–G7, extensions
    ├── project-brief.md        # course context: deliverables, data, metrics, experiment IDs, reading list
    ├── compute-log.md          # one row per GPU session
    ├── adr/                    # decisions: 0001 project key · 0002 work mode · 0003 capacity planning first
    ├── runbooks/               # runbook-gpu-session.md: procedure, prices, cost rules, storage
    ├── notes/                  # learning journal: 01 environment setup · 02 verl / RL rollout (+ img/: diagrams)
    ├── report/                 # (planned) final report drafts
    └── slides/                 # (planned) intro (08/11) + final (12/12) slides
```

## 2. What goes where — quick rules

| I have… | Put it in |
|---|---|
| A new term we keep using | `GLOSSARY.md` |
| A choice between alternatives, with a reason | `docs/adr/NNNN-*.md` (Status · Context · Decision · Consequences) |
| A procedure I'll repeat (start Studio, run E1) | `docs/runbooks/runbook-*.md` |
| Something I just understood / an experiment's takeaway | `docs/notes/NN-*.md` |
| Reusable Python | `src/<package>/` + test in `tests/` |
| A knob value for an experiment | `config/experiments/E*.yaml` |
| A command that starts a serving engine | `serving/<engine>/` |
| A laptop-side utility | `scripts/` |
| Output of a run | `results/<exp>/<run>/` (small files only) |
| Model weights, TRT engines, HF cache, big logs | **nowhere in git** — re-downloaded / rebuilt / HF private repo |

## 3. Dependencies (uv groups)

`pyproject.toml` splits deps so each machine installs only what it can run:

| Group | Contents | Where |
|---|---|---|
| *(base)* | pyyaml, python-dotenv | everywhere |
| `dev` | ruff, pytest | laptop |
| `cloud` | lightning-sdk | laptop (controls the Studio) |
| `traces` | *(planned)* polars, duckdb, matplotlib | laptop |
| GPU engines | SGLang / TRT-LLM — installed on the Studio by a setup script, versions pinned there | Lightning / RunPod |
