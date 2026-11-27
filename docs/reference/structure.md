# Codebase Structure — LLM Serving Bench

How the repo is organized so that a person and an agent can code in it side by side. Two ideas carry it:

1. **The top level groups by kind of thing** — code, config, ops scripts, results and docs don't mix.
2. **Every code module is split by layer** — pure logic and the outside world, one concept per module (`PURE` / `IO` tables in `tests/test_architecture.py`; an I/O twin of a pure module ends in `_io`), and one
   entrypoint that wires them. Looking at a path tells you whether the file is safe to change without a GPU.

Folders appear **when their first real file does** — entries marked *(planned)* don't exist yet.

---

## 1. Directory tree

```
llm-serving-bench/
├── AGENTS.md                   # entry point for every agent: read-before table, layout, rules, commands
├── CLAUDE.md                   # points to AGENTS.md
├── README.md                   # what this is + how to reproduce
├── Makefile                    # named commands — `make` lists them
├── pyproject.toml              # deps (uv groups) + ruff / pytest config
│
├── docker/                     # the serving endpoint's containers (law-rag style): Dockerfile.serve (+ Dockerfile.serve.dockerignore;
│                               #   context = repo root) · compose.serve.yml (Redis + LocalStack; profile stack = whole endpoint) ·
│                               #   compose.serve-serverless.yml (DynamoDB Local + LocalStack) · serve.mk (make serve-*, included by Makefile)
├── src/                        # ── ALL FIRST-PARTY CODE (PYTHONPATH=src) — map: src/README.md ──
│   ├── cli/                    #   START HERE: one entrypoint per make command (predict · traces · corpus ·
│   │                           #   analysis · run · probe · winner · answers · quality · route · pd_debug · pd_vllm_matrix · kv_reuse · best_case · side_channel); the only place that
│   │                           #   wires the parts
│   ├── workload/               #   ① what simulated users send
│   │   ├── traces/             #     schema.py (sources, validity; pure) · download.py (download, normalize, polars)
│   │   ├── analysis/           #     two modules per trace-analysis step: s1_lengths.py (pure) · s1_lengths_io.py (run) …
│   │   ├── corpus/             #     split.py (held-out split; pure) · build.py (build data/corpus, load_corpus)
│   │   ├── spec/               #     spec.py · sampler.py · prompts.py (pure) · tokenizer.py (HF tokenizer)
│   │   └── README.md           #     data sources, versions, licenses
│   ├── predict/                #   ② paper model (dense + MoE, tp): {hardware,model_spec,capacity,calibration,engine_sim}.py · loaders.py
│   │                           #     + {kv_stream,kv_reuse}.py: KV-reuse simulation (GPU / host pools, routing, PD; note 20)
│   ├── measure/                #   ③ measurement, flat (pure / I/O side listed in tests/test_architecture.py): {metrics,search,users,little,pd_debug,best_case}.py ·
│   │                           #     {client,engine,replicas,gpu,record,closed_loop,pd_debug_io,best_case_io}.py (replicas: N engines,
│   │                           #     one per GPU, behind the replica router — G3; pd: prefill / decode roles, note 17;
│   │                           #     pd_debug: the PD debug matrix, one fresh prefill + decode pair per variant, note 18)
│   │                           #     + pd_vllm_matrix.py · pd_vllm_matrix_io.py (vLLM PD debug matrix, note 19)
│   │                           #     + box_guard.py · box_guard_io.py (shared box: idle gate before a run, foreign
│   │                           #       processes / busy sibling GPU / host load during it → clean | interference)
│   │                           #     + workers.py · workers_io.py: multi-process load generator (search.workers K,
│   │                           #     user i → process i % K, spawn; off by default; note 16 §9.4)
│   │                           #     + embed.py · sidecar.py: a sidecar model on the LLM's GPU and its
│   │                           #     open-loop embedding load (VALIDATE_SIDECAR, off by default; note 26)
│   │                           #     + vlm.py: the VLM sidecar's synthetic image request, TTFT/TPOT stats, SLO verdict
│   │                           #     + side_channel.py · side_channel_io.py: prefix-cache TTFT side channel (victim secret, hit /
│   │                           #       miss probes under background load, AUC / TPR / FPR, cache_salt defence; plan 43a)
│   │                           #     + {telemetry,noise}.py · telemetry_io.py: per-second nvidia-smi clocks /
│   │                           #     throttle reasons, engine + client CPU / RSS, noise gate (VALIDATE_TELEMETRY, off by default)
│   │                           #     + paired.py: ABBA order and bootstrap interval of paired A/B differences
│   │                           #     + prom.py · prom_io.py: each replica's /metrics during a level (replicas
│   │                           #     metrics_every_s, off by default; plan l40s-box-routing)
│   │                           #     + embedding capacity probe alone on a GPU (PROBE_MODE embedding, note 29): embed.py ladder stats
│   ├── quality/                #   ④ guardrail, flat: {compare,gsm8k,tasks,score,load_checks}.py (pure) ·
│   │                           #     {logprobs,gsm8k_data,pack}.py (I/O) — quality pack: docs/ops/quality-pack.md
│   ├── report/                 #   ⑤ one page per GPU session: tables.py (tables, verdicts; pure) · page.py (figure, md)
│   ├── shared/                 #   types.py (PURE: RequestRecord · SLO · …) · config.py · hf.py
│   ├── serve/                  #   the serving endpoint (note 33; was endpoint/): core/ (rules, ports; stdlib only) · adapters/ (vendors) ·
│   │                           #     apps/ (gateway, scaler, Batch API, worker, serverless); imports `serve.core…`; own venv .venv-serve
│   │                           #     (make serve-setup / serve-test); layers: tests/serve/test_architecture.py; map: src/serve/README.md;
│   │                           #     the benchmark never imports serve, serve never imports cli / ops; rules + layout: docs/serve/
│   ├── gateway/                #   replica router (G3, note 16): policies.py (policies round_robin · least_loaded ·
│   │                           #     length_aware · prefix_hash · pd = prefill/decode disaggregation, note 17) ·
│   │                           #     proxy.py (asyncio HTTP proxy, streams SSE; pd: SGLang bootstrap protocol);
│   │                           #     vllm_pd.py (PURE: vLLM PD spec, --kv-transfer-config, bodies) · vllm_pd_proxy.py
│   │                           #     (vLLM's PD flows: NIXL prefill-then-decode, Mooncake concurrent; note 19);
│   │                           #     admission control (length_aware `admit`: per-group in-flight cap → 503 +
│   │                           #     Retry-After, note 16 §9.2); later (F21c) routing by model / LoRA / session
│   └── ops/                    #   GPU-vendor code (was scripts/vendors/): everything that only makes sense on one GPU provider; SAME verbs in each cli.py:
│       │                       #   run as scripts (not a package); science never imports ops (test_architecture)
│       │                       #   setup · check · session --plan P --session N --id ID · status · stop · score
│       ├── lightning/          #     Lightning AI Studio (VM + SSH, credits)
│       │   ├── README.md       #       what · cost · when to use · commands
│       │   ├── cli.py          #       the six verbs (`make session|dry|score VENDOR=lightning`)
│       │   ├── watch.py        #       laptop: start Studio → `scripts/ops/run_plan.sh <plan>` in tmux → always stop
│       │   ├── studio.py       #       create · status · start · switch · stop · exec
│       │   ├── setup_studio.sh #       on a Studio (CPU): SGLang venv + models + venv archive; idempotent
│       │   ├── stage_env.sh    #       on a GPU machine: extract the venv archive to local /tmp
│       │   └── smoke_test.sh   #       on a GPU machine: preflight + docker GPU + server + bench_serving
│       ├── box/                #     the shared 2x L40S lab box (ssh + rsync + tmux, no cost, shared with other projects):
│       │                       #       cli.py (`make box ARGS=…`: setup · check · push · session · status · stop · pull · score);
│       │                       #       a session waits for an idle box, is watched (cli/box_guard.py, measure/box_guard*.py)
│       │                       #       and ends with RUN/box_guard.json clean | interference; runbook docs/ops/l40s-box.md;
│       │                       #       allreduce_bench.py (torchrun NCCL all_reduce latency + bus bandwidth, step allreduce)
│       ├── dynamo/             #     NVIDIA Dynamo, any vendor (plan dynamo-a100): launch.sh (frontend + 2 vLLM workers =
│       │                       #       one engine, kind dynamo) · scrape.py (/metrics → jsonl) · link_probe.py (GPU0↔GPU1, NIXL)
│       ├── serve/              #     deploy of the serving endpoint: modal/ (pool.py: one SGLang L4 pool · down.py) ·
│       │                       #       aws/ (build.py: Lambda zips → build/aws · lambda/ run scripts · terraform/)
│       └── modal/              #     Modal (serverless containers, per-second billing, $30/month credit)
│           ├── README.md · cli.py   # the six verbs (`make session|score VENDOR=modal`)
│           ├── app.py          #       image (pinned SGLang + vLLM venvs; gated trtllm / dynamo images) · volumes · setup / check / session
│           │                   #       (same driver) · score (CPU: pull from the HF runs repo, score, push reports)
│           ├── sglang-requirements.txt  # exact package versions of the Studio SGLang venv
│           └── vllm-requirements.txt    # vllm 0.30.0 venv (uv pip compile; pins torch 2.13.0 like SGLang)
│
├── tests/
│   ├── unit/<area>/            # pure and fast (no processes, no network) — `make test`
│   ├── integration/<area>/     # real processes, git, tokenizer download — `make ci`
│   ├── fakes/                  # fake_llm.py (in-process OpenAI stream) · fake_engine.py (a real process) ·
│   │                           #   fake_corpus.py (synthetic data/corpus) · fake_load.py (load functions for spawned
│   │                           #   load workers: no server)
│   ├── serve/                  # the endpoint's tests (unit/ · contract/ · fakes/ · own test_architecture.py): `make serve-test`;
│   │                           #   the root pytest skips it unless SERVE_TESTS=1 (tests/conftest.py)
│   └── test_architecture.py    # enforces §2 and proves the checker still rejects violations
│
├── configs/                    # WHAT TO RUN (law-rag style)
│   ├── base.yaml               #   defaults of every experiment; an experiment file states only what it changes
│   │                           #   (shared.config.load_experiment merges it on top, nested keys key by key)
│   ├── hardware.yaml           #   L4 · L40S · A100 · H100 datasheet numbers
│   ├── models.yaml             #   qwen3-0.6b · qwen3-4b · qwen3-4b-fp8 (+ extension models as comments)
│   ├── slo.yaml                #   strict · standard · relaxed + pass_ratio 0.90
│   ├── kv_reuse.yaml           #   KV-reuse simulation: pool sizes (from server logs), costs, users, topologies (note 20)
│   ├── backends/               #   machines we drive over ssh: l40s-box.yaml (root, gpus, env, idle / interference guard)
│   ├── serve/                  #   the endpoint's operator configs: example · scaler.example · batch.example · compose/ · modal/ ·
│   │                           #     serverless/ · prometheus/ (alert rules + tests)
│   ├── engines/                #   sglang-default.yaml · vllm-default.yaml · trtllm-default.yaml (TensorRT-LLM trial, note 22)
│   ├── workloads/              #   what users send: synthetic-1000x250.yaml (matches make predict) · assistant-mix*.yaml ·
│   │                           #     vlm-images.yaml (was workloads/specs/; old run configs still load, shared.config)
│   ├── experiments/            #   diff-only on base.yaml: g1-dev-qwen3-0.6b · g2-baseline-qwen3-4b · g3-probe-backends (probe)
│   └── plans/                  #   one folder per family, a plan is found by name (shared.config.plan_path):
│                               #   early/ (backends · quant-cache · int4 · best-case-l4 · quality-vllm · dynamo-a100) ·
│                               #   one-l4/ · two-l4/ · four-l4/ (2xL4 / 4xL4 layouts, note 16 §9) · lora/ · validate/ ·
│                               #   pd-debug/ (note 18) · trtllm/ (TRT-LLM on L4 / L40S) · moe/ · l40s/ · l40s-box/ (2x L40S lab box, E1-E4) · final/;
│                               #   a plan = steps, params, time cap, the question; optional `memory_gb:` = Modal container
│                               #   RAM (host-KV-pool plans; runbooks in docs/ops/plans/)
│
├── scripts/                    # ops, not library code; grouped by purpose like law-rag (docs/MOVED.md: old → new)
│   ├── data/                   #   data_hub.py: push / pull data/corpus ↔ public HF dataset (tag = data version);
│   │                           #     push-run / pull-run: session outputs ↔ HF runs repo (+ HF.txt pointer) · make_random_lora.py
│   ├── analysis/               #   CPU analyses of results (slo_table, levels, engine_compare, …)
│   ├── ops/                    #   what runs a plan on a GPU machine:
│   │   ├── run_plan.sh         #     run_plan.sh <plan>: runs configs/plans/<family>/<plan>.yaml — steps in order, deadline margin,
│   │   │                       #     a failed step is logged in steps.txt and the next runs, DONE / FAILED markers;
│   │   │                       #     BENCH_RESUME=1 (Modal): a preemption restart resumes (resume.json, cap from 1st start)
│   │   ├── steps/              #     one file per step, shared by every plan: record · preflight · quality · probe · winner ·
│   │   │                       #     capacity · validate · cache · loras · lora-preflight · pd-debug · best-case · side-channel · pd-vllm-matrix ·
│   │   │                       #     smoke · report · push (+ _lib.sh); each runs alone, resumable, DRY=1;
│   │   │                       #     plan dynamo-a100: topo (NVLink gate) · dynamo-matrix · dynamo-report
│   │   │                       #     (any validate-per-variant plan, e.g. l40s-box-tp2-pcie) · allreduce (NCCL bench) ·
│   │   │                       #     arm-report (engine-args arms: attainment, prefix hit, KV pool, TPOT tail; box 41*) ·
│   │   │                       #     routing-report (plan l40s-box-routing: scripts/analysis/routing_compare.py)
│   │   ├── plan_steps.py       #     python helpers of the steps (configs from winner.json, quality f7 / pack + gate, preflight,
│   │   │                       #     cache configs, LoRA flags + FP8/bf16 LoRA preflight, time guards, dry-run configs,
│   │   │                       #     resume-init after a preemption)
│   │   └── spike.py · spike/   #     GPU session 1 spike · Modal probes (notes 34–38)
│   ├── serve/                  #   the endpoint's checks: smoke · chaos · serverless_smoke / _chaos · modal_stack · modal_check · slo_check · local_bench
│   └── lessons_check.py        #   checks blog drafts in docs/lessons/
│
├── results/
│   ├── runs.csv                # run index: one row per run
│   ├── traces/                 # trace-analysis tables + figures (make analysis)
│   ├── analysis/               # CPU analyses: predict/ (note 12) · kv_reuse/ (make kv-reuse, note 20) · model-selection/ (note 27)
│   ├── explore/…               # quick trial runs
│   ├── <experiment>/<run_id>/  # one capacity run (see §4)
│   └── runs/<id>_session<N>_<plan>/ # one run of a plan as GPU session N (PLAN.txt names the plan): light files
│                               #   + HF.txt; heavy files in the HF runs repo under the same path (runs/<name>/…)
│
└── docs/                       # ── EVERYTHING TO READ ──
    ├── GLOSSARY.md             # the vocabulary — prefill, decode, TTFT, TPOT, KV cache, capacity, …
    ├── CHANGELOG.md            # study journal: each step, result and why (storyline for the report)
    ├── MOVED.md                # old path → new path of the 2026-11-26 reorganisation
    ├── notebooks/              # one folder per GPU session: results.ipynb (CPU, measured numbers + plots) ·
    │                           #   experiment.ipynb (Studio L4, small replay via nblib.mini_probe) — README.md
    ├── report/                 # the LaTeX report (make -C docs/report pdf): chapters/ · figures/{src,data}/ · qa/
    ├── slides/                 # Marp decks (make slides) · legacy-html/ (first HTML intro deck)
    ├── lessons/                # blog drafts (scripts/lessons_check.py)
    ├── plan/roadmap.md         # the plan: scenario, decisions, techniques, trace analysis, schedule, extensions
    ├── plan/roadmap-features.md # the same plan as features F0–F22 + dependency graph + waves
    ├── ADR/                    # decisions: 0001 project key · 0002 work mode · 0003 capacity planning first · 0004 optimization order
    ├── serve/                  # the serving endpoint: AGENTS.md (rules) · GLOSSARY.md · structure.md · adr/ (0001–0005)
    ├── reference/              # structure.md (this) · architecture.md (diagrams) · project-brief.md (course context)
    ├── results/                # (was reports/) generated result tables: results-slo-table.md (scripts/analysis/slo_table.py) · session3-overview.md
    ├── ops/                    # runbook-gpu-session.md · plans/<plan>.md · compute-log.md
    └── notes/                  # learning journal: 01 env · 02 verl · 03 spike · 04 baseline · 05 techniques · 06 GPU #3 · 07 GPU #4/#4c ·
                                #   … · 15 final 1xL4 · 16 two-L4 design (+ img/) · … · 27 model selection method · 28 VLM pool capacity · 29 embedding capacity · 30 system design v1 · 31 system design diagrams · 32 free log analysis · 33 system design v2 (proxy + queue) · 34 Modal spike plan · 35 Modal spike results · 36 spike in region · 37 S7 plan · 38 S7 results
```

## 2. Layers and dependency rules (enforced by `tests/test_architecture.py`)

```
shared/types  ◄──  pure (PURE)  ◄──  I/O (IO)  ◄──  cli/
                         ▲                                  ▲
               other features' domain             shared/config · shared/hf (I/O)
```

| Layer | May import | Must not import | Tested by |
|---|---|---|---|
| `shared/types.py` | stdlib | anything first-party | unit |
| domain | stdlib, `shared.types`, other features' domain, `yaml` (parsing only) | adapters, `shared.config` / `shared.hf`, `cli`, I/O libraries (httpx, subprocess, socket, urllib, polars, duckdb, matplotlib, tokenizers, huggingface_hub, dotenv, pynvml, sglang, vllm) | unit — milliseconds, no GPU |
| adapters | domain, `shared`, any library | `cli` | unit with fakes, or integration |
| `cli/` | everything | — | integration |
| `serve/` (the endpoint) | itself (own layers: `tests/serve/test_architecture.py`), any library | `cli`, `ops`; and no science package or `cli` imports `serve` | `make serve-test` |
| `ops/` | anything (incl. `serve`) | — (nothing imports `ops`) | unit via `load_ops` |

In practice:
- Changing **logic** (a metric, the search, the paper model, a workload rule) → `domain`, `make test` in seconds.
- Changing **how we talk to the outside world** (a new engine, an API, a file format) → `adapters`.
- Understanding **what a command does** → read `cli/<command>.py`; it is the only place where the pieces are wired.
- Development runs use `qwen3-0.6b`; switching `model:` in the experiment YAML is the only change for real runs.

## 3. What goes where — quick rules

| I have… | Put it in |
|---|---|
| A new term we keep using | `docs/GLOSSARY.md` |
| A choice between alternatives, with a reason | `docs/ADR/NNNN-*.md` (Status · Context · Decision · Consequences) |
| A procedure I'll repeat | `docs/ops/runbook-*.md` |
| A finished step (what, result, why) | one section in `docs/CHANGELOG.md` |
| Something I just understood / an experiment's takeaway (with the command to re-run it) | `docs/notes/NN-*.md` |
| Pure logic | a module named for its concept, listed in `PURE` + a test in `tests/unit/<area>/` |
| Code that touches HTTP, processes, files, git, the Hub | a module listed in `IO` (`X_io.py` if it is the twin of pure `X.py`) (+ integration test if it spawns something) |
| A new command | `src/cli/<command>.py` + a `make` target |
| Engine flags for a preset | `configs/engines/<name>.yaml` |
| One experiment (model, engine, GPUs, workload, SLO, search) | `configs/experiments/<name>.yaml` |
| A workload | `configs/workloads/<name>.yaml` |
| An ops / setup utility | `scripts/` |
| Output of a run | `results/<exp>/<run_id>/` (small files only; heavy ones → HF runs repo, `make runs-push`) |
| Model weights, TRT engines, HF cache, `data/`, big logs | **nowhere in git** — re-downloaded / rebuilt / HF dataset |

## 4. Recording runs (every run must be reproducible)

- **Written automatically by `measure/record.py` into `results/<exp>/<run_id>/`** before measuring starts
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
  - only with experiment key `telemetry` (VALIDATE_TELEMETRY): `levels/smi_U=<n>.parquet` (per second per GPU: util
    gpu / memory, SM / memory clock, power, throttle mask), `levels/host_U=<n>.parquet` (per second: engine and client
    CPU % / RSS, worst client lag), level json `telemetry`, `noise.jsonl` + metadata `noise` (clean | noisy | unchecked)
  - `levels/<level>.answers.parquet` (answers, prompt_sha) · `levels/<level>.canary.jsonl` (greedy canary)
    → `make answers` (`report/answers.md`)
- **Heavy files are not in git** (from session #4, `.gitignore`): `*.answers.parquet`, `*.canary.jsonl`,
  `*.server.log`, `levels/*.parquet`, `gpu_U=*.parquet`, `quality/raw/` live in the public HF dataset
  `hoangphu7122002ai/llm-serving-bench-runs` under the same path (`scripts/data/data_hub.py push-run` / `pull-run`);
  `<session>/HF.txt` records `hf://datasets/<repo>/<path> @ <commit>`. `results/traces/` and `report/` stay in git.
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
| *(apart)* `.venv-serve` | the serving endpoint: fastapi, uvicorn, httpx, pyyaml, redis, boto3, prometheus-client, modal 1.6.1, fakeredis, moto — not in `pyproject.toml` / `uv.lock` | laptop (`make serve-setup`), the Docker image (`docker/Dockerfile.serve`) |
