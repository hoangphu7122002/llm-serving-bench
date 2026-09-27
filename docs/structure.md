# Codebase Structure — LLM Serving Bench

How the repo is organized. The top level groups by **kind of thing**, so code, config, ops, results and
documentation don't mix:

- **`src/`** — all first-party Python code, one package per concern (see §2 for the dependency direction).
- **`config/`** — YAML the code reads: hardware, models, SLO tiers, engine presets, experiments.
  Changing an experiment = editing YAML, not code.
- **`workloads/specs/`** — exported workload specs (synthetic and trace-derived) that drive capacity runs.
- **`scripts/`** — ops utilities: Studio control, environment setup, smoke test, feasibility spike.
- **`results/`** — small, committed run outputs (Parquet/JSON/logs) + the run index. Large artifacts live elsewhere.
- **`docs/`** — the *why* and *how*: plan, decisions, runbooks, learning notes, report, slides.

Folders appear **when their first real file does** — entries marked *(planned)* don't exist yet.

---

## 1. Directory tree

```
Triton/
├── README.md                   # what this is + how to reproduce
├── CLAUDE.md                   # how to work on this repo (rules + pointers into docs/)
├── GLOSSARY.md                 # the vocabulary — prefill, decode, TTFT, TPOT, KV cache, capacity, …
├── Makefile                    # named commands: setup · fmt · lint · test · predict · studio-* (+ run · spike later)
├── pyproject.toml              # deps (uv dependency groups) + ruff/pytest config
├── .python-version             # 3.12
├── .env.example                # secret NAMES only; real values in .env (git-ignored)
│
├── src/                        # ── ALL FIRST-PARTY CODE (PYTHONPATH=src) ──
│   ├── common/                 #   shared; imports nothing else from src/
│   │   ├── types.py            #     RequestRecord, SLO, Distribution, LoadSummary
│   │   ├── config.py           #     read_yaml, load_slos (config/slo.yaml)
│   │   ├── hf.py               #     fetch a model's config.json from HF, cached (no weights)
│   │   ├── paths.py            #     MODEL_DIR, RESULTS_DIR … from env → same code on Lightning / Vast.ai / RunPod
│   │   └── io.py               #     Parquet read/write, results directory layout
│   ├── predict/                #   paper model — pure functions, no GPU
│   │   ├── hardware.py         #     GPU datasheet numbers
│   │   ├── model_spec.py       #     HF config.json → weight bytes, KV bytes/token
│   │   ├── capacity.py         #     KV budget, roofline prefill/decode step, max C at SLO (+ limit), Little's law → U
│   │   ├── config.py           #     load_gpu (hardware.yaml), load_model_spec (models.yaml + HF config)
│   │   └── __main__.py         #     make predict ARGS="--model qwen3-4b --gpu L4" → one row per SLO tier
│   ├── workloads/              #   synthetic + trace-derived workloads (one schema)
│   │   ├── spec.py             #     WorkloadSpec: classes (share, first/followup/out lengths), turns, think time
│   │   ├── sampler.py          #     sample multi-turn sessions: context growth, think time after each answer
│   │   ├── prompts.py          #     token-exact messages from real text, one template per class (chat / rag / code)
│   │   ├── corpus.py           #     build data/corpus/*.jsonl from ShareGPT, Wikipedia, codeparrot, CodeAlpaca
│   │   ├── README.md           #     data sources, versions, licenses
│   │   └── traces/             #     (planned) download.py · normalize.py (→ Parquet) · analyze.py (7 steps) · export_spec.py
│   ├── bench/                  #   measurement
│   │   ├── client.py           #     async OpenAI streaming client → per-token timestamps
│   │   ├── users.py            #     user simulator: send → wait → think Z → send again (multi-turn)
│   │   ├── metrics.py          #     TTFT / TPOT / ITL, percentiles, SLO pass ratio
│   │   ├── search.py           #     capacity search: double U, then binary search → max U at SLO
│   │   ├── engine.py           #     start / stop SGLang, vLLM, TRT-LLM from config/engines/, health wait, /metrics
│   │   ├── gpu.py              #     (planned) NVML sampler thread: util, memory, power every 500 ms
│   │   ├── record.py           #     writes command, resolved config, metadata, env, run index (see §4)
│   │   └── run.py              #     python -m bench.run config/experiments/<x>.yaml → results/ (resumable)
│   ├── quality/                #   (planned) quality guardrail
│   │   ├── kl.py               #     logprob KL + top-1 agreement vs a bf16 reference run
│   │   └── gsm8k.py            #     task eval through the OpenAI API
│   ├── analysis/               #   (planned) reads results only → figures and tables
│   │   ├── load.py             #     DuckDB over results/**/*.parquet
│   │   └── figures.py          #     SLO-pass vs U curves, roofline, users per technique
│   └── gateway/                #   (planned, extension) LoRA / session routing + admission at measured capacity
│
├── config/
│   ├── hardware.yaml           #   L4: 24 GB, 300 GB/s, 121 / 242 TFLOPS (bf16 / FP8), …
│   ├── models.yaml             #   qwen3-0.6b · qwen3-4b · qwen3-4b-fp8 · qwen3-30b-a3b-fp8
│   ├── slo.yaml                #   strict · standard · relaxed + pass_ratio 0.90
│   ├── engines/                #   sglang-default.yaml (+ vllm.yaml · trtllm.yaml later)
│   └── experiments/            #   (planned) one YAML per experiment: g2-baseline.yaml · g2-fp8.yaml · …
│
├── workloads/specs/            # synthetic-1000x250.yaml (matches make predict) · assistant-mix.yaml (placeholder)
│
├── scripts/
│   ├── studio.py               # Lightning Studio control: create · status · start · switch · stop · exec
│   ├── setup_studio.sh         # on a Studio (CPU): SGLang venv + models + venv archive; idempotent
│   ├── stage_env.sh            # on a GPU machine: extract the venv archive to local /tmp (fast imports)
│   ├── smoke_test.sh           # on a GPU machine: preflight + docker GPU + server + bench_serving → results/explore/
│   ├── data_hub.py             # push / pull data/corpus to the public HF dataset (tag = data version)
│   └── spike.sh                # (planned) feasibility spike: risky features → OK / FAIL list
│
├── tests/                      # unit tests (pytest), mirrors src/: test_metrics.py, test_predict.py, …
│
├── results/
│   ├── runs.csv                # (planned) run index: one row per run (see §4)
│   ├── explore/<date>_<tag>_<gpu>/   # quick trial runs (ADR-0002)
│   └── <experiment>/<run_id>/        # one capacity run: record files + levels/U=<n>.{parquet,json} + summary.parquet
│
└── docs/
    ├── structure.md            # this file
    ├── architecture.md         # diagrams: method, one measurement, C→U, GPU configurations, pipeline, gateway
    ├── roadmap.md              # the plan: scenario, decisions, techniques, trace analysis, schedule G1–G7, extensions
    ├── project-brief.md        # course context: deliverables, data, metrics, reading list
    ├── compute-log.md          # one row per GPU session
    ├── adr/                    # decisions: 0001 project key · 0002 work mode · 0003 capacity planning first
    ├── runbooks/               # runbook-gpu-session.md: procedure, prices, cost rules, storage
    ├── notes/                  # learning journal: 01 environment setup · 02 verl / RL rollout (+ img/: diagrams)
    ├── report/                 # (planned) final report drafts
    └── slides/                 # (planned) intro (08/11) + final (12/12) slides
```

## 2. Dependency direction (no cycles)

```
common  ◄── predict                    pure functions; tested on CPU
common  ◄── workloads
common, workloads  ◄── bench  ◄── quality
results/**/*.parquet  ◄── analysis     read-only; never talks to an engine
```

- `bench` is the only package that talks to a serving engine.
- `predict` and `bench/metrics.py` are pure → written test-first.
- Development runs use `qwen3-0.6b`; switching `model:` in the experiment YAML to `qwen3-4b` is the only change for real runs.

## 3. What goes where — quick rules

| I have… | Put it in |
|---|---|
| A new term we keep using | `GLOSSARY.md` |
| A choice between alternatives, with a reason | `docs/adr/NNNN-*.md` (Status · Context · Decision · Consequences) |
| A procedure I'll repeat | `docs/runbooks/runbook-*.md` |
| Something I just understood / an experiment's takeaway (with the command to re-run it) | `docs/notes/NN-*.md` |
| Reusable Python | `src/<package>/` + test in `tests/` |
| Engine flags for a preset | `config/engines/<name>.yaml` |
| One experiment (model, engine, GPUs, workload, SLO, search) | `config/experiments/<name>.yaml` |
| A workload | `workloads/specs/<name>.yaml` |
| An ops / setup utility | `scripts/` |
| Output of a run | `results/<exp>/<run_id>/` (small files only) |
| Model weights, TRT engines, HF cache, big logs | **nowhere in git** — re-downloaded / rebuilt / private HF repo |

## 4. Recording runs (every run must be reproducible)

- **Written automatically by `bench/record.py` into `results/<exp>/<run_id>/`** before measuring starts
  - `command.txt` — the exact command typed
  - `engine_cmd.txt` — the full engine launch command after all overrides
  - `config.resolved.yaml` — the final merged experiment config
  - `metadata.json` — git commit, dirty flag (+ `git diff` if dirty), engine / torch / CUDA / driver versions,
    GPU, host, platform, start and end time
  - `env.txt` — relevant env vars (`MODEL_DIR`, `CUDA_*`, …); **never secrets**
  - `server.log`, `run.log` — full engine and bench logs
- **Measurement data**, same schema everywhere
  - `requests.parquet` — one row per request: run_id, U, user_id, turn, class, in_tok, out_tok, t_send, ttft, tpot, e2e,
    pass per SLO tier
  - `gpu.parquet` — one row per NVML sample: t, gpu_id, util, mem_used, power_w
  - `summary.parquet` — one row per load level U: C mean, p90 TTFT, p90 TPOT, pass ratio per SLO tier
- **Run index `results/runs.csv`** — one row appended per run
  - run_id, experiment, date, platform, GPU, model, command, status (ok / fail / interrupted), U per SLO tier
- **For humans**
  - `Makefile` names the common commands (`make test`, `make predict`, `make run EXP=…`, later `make spike`)
  - `docs/compute-log.md` — one row per GPU session, with the main command
  - `docs/notes/` — each finding with the command to reproduce it
- **Rule:** a run without `command.txt` and `metadata.json` does not go into the report.
- Unit tests are run by hand with `make test` (no CI).

## 5. Dependencies (uv groups)

`pyproject.toml` splits deps so each machine installs only what it can run:

| Group | Contents | Where |
|---|---|---|
| *(base)* | pyyaml, python-dotenv | everywhere |
| `dev` | ruff, pytest | laptop / Studio |
| `cloud` | lightning-sdk | laptop (controls the Studio) |
| `data` | polars (+ planned duckdb, scipy, scikit-learn, matplotlib) | laptop / Studio CPU |
| `bench` | tokenizers (+ planned httpx, pynvml) | laptop / GPU machine |
| GPU engines | SGLang / vLLM / TRT-LLM — installed on the GPU machine by setup scripts or the Docker image | Lightning / Vast.ai / RunPod |
