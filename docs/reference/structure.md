# Codebase Structure — LLM Serving Bench

How the repo is organized so that a person and an agent can code in it side by side. Two ideas carry it:

1. **The top level groups by kind of thing** — code, config, ops scripts, results and docs don't mix.
2. **Every code module is split by layer** — pure logic (`domain/`), the outside world (`adapters/`), and one
   entrypoint that wires them. Looking at a path tells you whether the file is safe to change without a GPU.

Folders appear **when their first real file does** — entries marked *(planned)* don't exist yet.

---

## 1. Directory tree

```
llm-serving-bench/
├── AGENTS.md                   # entry point for every agent: read-before table, layout, rules, commands
├── CLAUDE.md                   # points to AGENTS.md
├── README.md                   # what this is + how to reproduce
├── GLOSSARY.md                 # the vocabulary — prefill, decode, TTFT, TPOT, KV cache, capacity, …
├── CHANGELOG.md                # study journal: each step, result and why (storyline for the report)
├── Makefile                    # named commands — `make` lists them
├── pyproject.toml              # deps (uv groups) + ruff / pytest config
│
├── src/                        # ── ALL FIRST-PARTY CODE (PYTHONPATH=src) ──
│   ├── kernel/                 #   PURE shared types; imports nothing first-party
│   │   └── types.py            #     RequestRecord · SLO · Distribution · LoadSummary
│   ├── infra/                  #   shared I/O used by several modules
│   │   ├── config.py           #     read_yaml, load_slos (config/slo.yaml)
│   │   └── hf.py               #     fetch a model's config.json from the Hub, cached (no weights)
│   │
│   ├── predict/                #   paper model: predicted users before measuring
│   │   ├── domain/             #     hardware.py · model_spec.py (KV bytes/token) · capacity.py (roofline, max C, Little)
│   │   ├── adapters/           #     config.py: GPU + ModelSpec from hardware.yaml / models.yaml + HF config
│   │   └── __main__.py         #     make predict
│   │
│   ├── workloads/              #   what simulated users send
│   │   ├── domain/             #     spec.py (WorkloadSpec) · sampler.py (sessions) · prompts.py (token-exact messages) ·
│   │   │                       #     trace_schema.py (one schema for every request trace + sources)
│   │   ├── adapters/           #     tokenizer.py (HF tokenizer) · corpus.py (build data/corpus) ·
│   │   │                       #     traces.py (make traces: download + normalize → data/traces/requests.parquet)
│   │   └── README.md           #     data sources, versions, licenses
│   │
│   ├── bench/                  #   measurement
│   │   ├── domain/             #     metrics.py (TTFT/TPOT/SLO) · search.py (capacity search) · users.py (simulator)
│   │   ├── adapters/           #     client.py (HTTP streaming) · engine.py (processes) · record.py (files, git) ·
│   │   │                       #     gpu.py (NVML sampler; no-op without a GPU)
│   │   ├── run.py              #     make run — capacity search: engine + users + search + record
│   │   └── probe.py            #     make probe — engine variants × fixed concurrency (cheap comparison)
│   │
│   ├── quality/                #   quality guardrail for numerics-changing options
│   │   ├── domain/             #     compare.py (top-k KL, top-1 agreement, noise verdict) · gsm8k.py (scoring)
│   │   ├── adapters/           #     logprobs.py (OpenAI API top-k) · gsm8k_data.py (official test split)
│   │   └── __main__.py         #     make quality ARGS="kl …" | "gsm8k …"
│   ├── analysis/               #   trace analysis (F3) → results/traces/ tables + figures
│   │   ├── domain/             #     lengths.py (quantiles, log bins, reference workload)
│   │   ├── adapters/           #     lengths.py (polars tables, matplotlib figures)
│   │   └── __main__.py         #     make analysis STEP=lengths
│   └── gateway/                #   (planned, extension) routing by model / LoRA / session + admission
│
├── tests/
│   ├── unit/<module>/          # pure and fast (no processes, no network) — `make test`
│   ├── integration/<module>/   # real processes, git, tokenizer download — `make ci`
│   ├── fakes/                  # fake_llm.py (in-process OpenAI stream) · fake_engine.py (a real process)
│   └── test_architecture.py    # enforces §2 and proves the checker still rejects violations
│
├── config/
│   ├── hardware.yaml           #   L4 · L40S · A100 · H100 datasheet numbers
│   ├── models.yaml             #   qwen3-0.6b · qwen3-4b · qwen3-4b-fp8 (+ extension models as comments)
│   ├── slo.yaml                #   strict · standard · relaxed + pass_ratio 0.90
│   ├── engines/                #   sglang-default.yaml (+ vllm.yaml · trtllm.yaml later)
│   └── experiments/            #   g1-dev-qwen3-0.6b · g2-baseline-qwen3-4b · g3-probe-backends (probe)
│
├── workloads/specs/            # synthetic-1000x250.yaml (matches make predict) · assistant-mix.yaml (placeholder)
│
├── scripts/                    # ops, not library code
│   ├── studio.py               #   Lightning Studio: create · status · start · switch · stop · exec
│   ├── data_hub.py             #   push / pull data/corpus ↔ public HF dataset (tag = data version)
│   ├── setup_studio.sh         #   on a Studio (CPU): SGLang venv + models + venv archive; idempotent
│   ├── stage_env.sh            #   on a GPU machine: extract the venv archive to local /tmp
│   ├── smoke_test.sh           #   on a GPU machine: preflight + docker GPU + server + bench_serving
│   └── spike.sh                #   (planned) feasibility spike
│
├── results/
│   ├── runs.csv                # run index: one row per run
│   ├── traces/                 # trace-analysis tables + figures (make analysis)
│   ├── explore/…               # quick trial runs
│   └── <experiment>/<run_id>/  # one capacity run (see §4)
│
└── docs/
    ├── plan/roadmap.md         # the plan: scenario, decisions, techniques, trace analysis, schedule, extensions
    ├── plan/roadmap-features.md # the same plan as features F0–F22 + dependency graph + waves
    ├── ADR/                    # decisions: 0001 project key · 0002 work mode · 0003 capacity planning first · 0004 optimization order
    ├── reference/              # structure.md (this) · architecture.md (diagrams) · project-brief.md (course context)
    ├── ops/                    # runbook-gpu-session.md · compute-log.md
    ├── notes/                  # learning journal: 01 env · 02 verl · 03 spike · 04 baseline · 05 techniques (+ img/)
    └── course/                 # (planned) report ↔ course-criteria mapping, slides
```

## 2. Layers and dependency rules (enforced by `tests/test_architecture.py`)

```
kernel  ◄──  <module>/domain  ◄──  <module>/adapters  ◄──  entrypoint (__main__.py, bench/run.py)
                  ▲                       ▲
       other modules' domain         infra (shared I/O)
```

| Layer | May import | Must not import | Tested by |
|---|---|---|---|
| `kernel/` | stdlib | anything first-party | unit |
| `<module>/domain/` | stdlib, `kernel`, other modules' `domain`, `yaml` (parsing only) | `adapters`, `infra`, entrypoints, I/O libraries (httpx, subprocess, socket, urllib, polars, tokenizers, huggingface_hub, dotenv, pynvml, sglang, vllm) | unit — milliseconds, no GPU |
| `<module>/adapters/` | domain, `infra`, any library | entrypoints | unit with fakes, or integration |
| entrypoint | everything | — | integration |

In practice:
- Changing **logic** (a metric, the search, the paper model, a workload rule) → `domain/`, `make test` in seconds.
- Changing **how we talk to the outside world** (a new engine, an API, a file format) → `adapters/`.
- Understanding **what a command does** → read its entrypoint; it is the only place where the pieces are wired.
- Development runs use `qwen3-0.6b`; switching `model:` in the experiment YAML is the only change for real runs.

## 3. What goes where — quick rules

| I have… | Put it in |
|---|---|
| A new term we keep using | `GLOSSARY.md` |
| A choice between alternatives, with a reason | `docs/ADR/NNNN-*.md` (Status · Context · Decision · Consequences) |
| A procedure I'll repeat | `docs/ops/runbook-*.md` |
| A finished step (what, result, why) | one section in `CHANGELOG.md` |
| Something I just understood / an experiment's takeaway (with the command to re-run it) | `docs/notes/NN-*.md` |
| Pure logic | `src/<module>/domain/` + a test in `tests/unit/<module>/` |
| Code that touches HTTP, processes, files, git, the Hub | `src/<module>/adapters/` (+ integration test if it spawns something) |
| A new command | `src/<module>/__main__.py` or a named entrypoint + a `make` target |
| Engine flags for a preset | `config/engines/<name>.yaml` |
| One experiment (model, engine, GPUs, workload, SLO, search) | `config/experiments/<name>.yaml` |
| A workload | `workloads/specs/<name>.yaml` |
| An ops / setup utility | `scripts/` |
| Output of a run | `results/<exp>/<run_id>/` (small files only) |
| Model weights, TRT engines, HF cache, `data/`, big logs | **nowhere in git** — re-downloaded / rebuilt / HF dataset |

## 4. Recording runs (every run must be reproducible)

- **Written automatically by `bench/adapters/record.py` into `results/<exp>/<run_id>/`** before measuring starts
  - `command.txt` — the exact command typed
  - `engine_cmd.txt` — the full engine launch command after all overrides
  - `config.resolved.yaml` — the experiment config as run
  - `metadata.json` — git commit, dirty flag (+ `git.diff` if dirty), host, platform, GPU, data version, status,
    start and end time, users per SLO tier
  - `env.txt` — relevant env vars (`MODEL_DIR`, `CUDA_*`, …); **never secrets**
  - `server.log` — full engine log
- **Measurement data**
  - `levels/U=<n>.parquet` — one row per request at load level n (times, lengths, class, turn, user, status)
  - `levels/U=<n>.json` — attainment per SLO tier, counts, throughput (the capacity search resumes from these)
  - `summary.parquet` — one row per load level
  - `levels/gpu_U=<n>.parquet` — one row per NVML sample at that level: t, gpu_id, util, mem_used_gb, power_w
- **Run index `results/runs.csv`** — one row appended per run: run_id, experiment, date, platform, GPU, model,
  command, status, users per SLO tier
- **For humans:** `make` lists every command · `docs/ops/compute-log.md` has one row per GPU session ·
  `docs/notes/` records each finding with the command to reproduce it.
- **Rule:** a run without `command.txt` and `metadata.json` does not go into the report.
- Tests are run by hand (`make test`, `make ci`); there is no CI service.

## 5. Dependencies (uv groups)

| Group | Contents | Where |
|---|---|---|
| *(base)* | pyyaml, python-dotenv | everywhere |
| `dev` | ruff, pytest | laptop / Studio |
| `cloud` | lightning-sdk | laptop (controls the Studio) |
| `data` | polars, huggingface_hub, matplotlib (+ planned duckdb, scipy, scikit-learn) | laptop / Studio CPU |
| `bench` | tokenizers, httpx, nvidia-ml-py | laptop / GPU machine |
| GPU engines | SGLang / vLLM / TRT-LLM — installed on the GPU machine by setup scripts or a Docker image | Lightning / Vast.ai / RunPod |
