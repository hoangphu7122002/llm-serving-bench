# Runbook — GPU session on Modal

Same plans, steps and CLIs as on the Lightning Studio ([runbook-gpu-session.md](runbook-gpu-session.md)),
run in a Modal container. Commands: [`scripts/vendors/modal/cli.py`](../../scripts/vendors/modal/cli.py) · internals:
[`app.py`](../../scripts/vendors/modal/app.py) · [README](../../scripts/vendors/modal/README.md).

```
 laptop                                   Modal (container, billed per second while it runs)
 ───────────────────────────────────────  ──────────────────────────────────────────────────────────
 cli.py session --gpu L4:2 ───────────▶ image: SGLang venv /opt/sglang (= Studio freeze) + vLLM venv /opt/vllm + bench venv /opt/bench
   checkout (+ .git) mounted at /root/bench   /models  ← Volume bench-models  (setup once)
                                              /results ← Volume bench-results (commit every 5 min + at the end)
                                              /cache   ← Volume bench-cache   (FlashInfer JIT, Triton, vLLM torch.compile)
                                              bash scripts/run_plan.sh <plan>   (engine + client in one container)
                                              timeout = --hours → container ends → billing stops
 modal volume get bench-results … ◀──────── results
```

## Once

```bash
uv tool install modal                                  # CLI outside the project venv (not a project dependency)
modal token set --token-id … --token-secret … --profile=<workspace> && modal profile activate <workspace>
modal secret create hf HF_TOKEN="$HF_TOKEN"            # from .env, never printed
python scripts/vendors/modal/cli.py setup --models qwen3-4b,qwen3-4b-fp8   # CPU, models → Volume
python scripts/vendors/modal/cli.py check              # L4 ~1 min: GPU, versions, models, SGLang flags
```

Billing guard (Modal dashboard → Usage & billing): **spend limit $0** = workloads stop when the monthly
$30 credit is used; the card is never charged (Volumes ≤ 1 TiB are free).

## A session

```bash
python scripts/vendors/modal/cli.py session --plan quant-cache --session 4 --id $(date +%Y%m%d-%H%M) --gpu L4 --hours 3
python scripts/vendors/modal/cli.py status                # running apps · `stop` ends them
modal run scripts/vendors/modal/app.py::bench --args "probe config/experiments/modal-parity.yaml"
modal volume get bench-results runs/<name> results/runs/
```

- `--gpu`: `L4`, `L4:2`, `L4:4`, `L40S`, … any Modal GPU name (workspace limit: 10 GPUs at once).
- `--env KEY=VALUE` (repeatable): plan params for this run, e.g. `--env VALIDATE_USERS=300,450,600`.
  An env value beats the plan's default, as on the Studio. One plan per call (the Studio's `PLAN=a,b` chain does not exist here).
- Resume: same `--id` (one step alone: run it on the Studio) → finished steps are skipped, measured levels are reused (as on the Studio).
- The laptop may sleep only with `modal run --detach …` (otherwise closing the terminal stops the app).

## Both engines on an L40S (SGLang + vLLM)

The image holds both engines in separate venvs (`/opt/sglang`: SGLang 0.5.20 · `/opt/vllm`: vLLM 0.30.0, torch 2.13.0,
[`vllm-requirements.txt`](../../scripts/vendors/modal/vllm-requirements.txt)). A plan step picks its venv the same way as
on the Studio — `engine_python <kind>` in `scripts/steps/_lib.sh`, kind from the plan's `VALIDATE_ENGINE` preset
(`config/engines/vllm-default.yaml` → `vllm`). On Modal the venvs are ready, so `ENGINE_PYTHON_SGLANG` / `ENGINE_PYTHON_VLLM`
(set in the image) replace the Studio's `stage_env.sh` archive. No `setup_studio.sh` step, no archive.

```bash
python scripts/vendors/modal/cli.py setup --models qwen3-4b-fp8          # once; models on the Volume (the FP8 one is enough)
python scripts/vendors/modal/cli.py check --gpu L40S --engine all        # ~1 min: GPU, sglang + vllm versions, vllm flags
ID=$(date +%Y%m%d-%H%M)
python scripts/vendors/modal/cli.py session --plan validate-chunk --session 4k --id $ID --gpu L40S --hours 1.5 \
  --env VALIDATE_USERS=300,450,600                                       # SGLang, chunked-prefill 256
python scripts/vendors/modal/cli.py session --plan validate-vllm-triton --session 7b --id $ID --gpu L40S --hours 1.5 \
  --env VALIDATE_USERS=300,450,600                                       # vLLM 0.30.0, --linear-backend triton (real FP8 on sm89)
modal volume get bench-results runs/ results/runs/                       # or: pulled from the HF runs repo (plans push)
```

- L40S = sm89 like the L4 (48 GB, ~$2.3/h with 4 CPU + 16 GiB): vLLM 0.30's sm90+ block-FP8 kernels are still missing, so
  `--linear-backend triton` (in the plan) is what gives real FP8 GEMMs. `BENCH_GPU=L40S` is recorded in each run's metadata.
- `validate-*` plans read an earlier run (`VALIDATE_FROM`, light files only): `results/runs/` is mounted into the container
  without the heavy files (answers, server logs, per-level parquet). Commit / pull those light files before launching.
- Caches: `bench-cache` keeps FlashInfer JIT, Triton and `torch.compile` artefacts between containers, so the first vLLM
  start (compile ≈ 7 min on the Studio) is shorter from the second container on. Wipe it with `modal volume rm -r bench-cache /`
  if an engine upgrade makes a stale entry misbehave.
- Image: the first build adds the vLLM venv (~6–10 min on CPU, ~10 GB; the SGLang layers stay cached), cents.
- Not on Modal: the SGLang pdmux patch of `stage_env.sh` (step 42) — a Modal run does not stage, so `validate-pdmux` would still crash.

### Find the maximum U (plans `capacity-l40s-sglang` 10a / `capacity-l40s-vllm` 10b)

When the limits are above every fixed level (L40S: standard 0.98 / relaxed 1.0 at U = 1350), a plan sets `VALIDATE_SEARCH`
instead of `VALIDATE_USERS`: the run ramps U from `start` (x2 up to `max_users`), then bisects until the gap is within
`rel_tol` of the passing U, for the `tiers` listed (skip `strict` when it already fails at `start`: a failing start would
probe U = 1). `known` pre-fills levels from an earlier run (same config + hardware): never measured again, marked
`reused_levels` in `metadata.json` and the report. No new level starts when it would not end `margin_s` before the session
deadline: the run ends `ok-partial` with the bracket `{pass, fail}` per tier, and summary + report are still written.
`confirm` measures each final passing U once more (other seed) and reports whether it agrees (the result does not change).
Every level records `client_lag_p99_ms` (event-loop lag of the load generator); the report warns above 50 ms. One plan per
call, both in parallel (the container ends with the plan; `--hours` is a ceiling, ~1.3-2.7 h of L40S per engine):

```bash
ID=$(date +%Y%m%d-%H%M)
modal run --detach scripts/vendors/modal/app.py::session --plan capacity-l40s-sglang --session-no 10a --session-id $ID --gpu L40S --hours 3 --env-json '{}'
modal run --detach scripts/vendors/modal/app.py::session --plan capacity-l40s-vllm   --session-no 10b --session-id $ID --gpu L40S --hours 3 --env-json '{}'
```

## Where outputs live (from session #4)

```
 GPU run (Volume bench-results)  ──push-run──▶  HF dataset hoangphu7122002ai/llm-serving-bench-runs
                                                 runs/<id>_session4_<plan>/…  (same path as results/runs/<id>_session4_<plan>)
                                                 README.md = index: one line per session (path · date · commit)
 git (laptop)                    ◀── light files only: report/*.md, figures, small JSON, HF.txt pointer
```

- Heavy files (`*.answers.parquet`, `*.canary.jsonl`, `*.server.log`, `levels/*.parquet`, `gpu_U=*.parquet`,
  `quality/raw/`) are git-ignored under `results/` (`results/traces/` and `report/` stay tracked).
- Push a session (needs `HF_TOKEN` with write, never printed); this also writes `<session>/HF.txt` =
  `hf://datasets/<repo>/runs/<id>_session4_<plan> @ <commit sha>`, which git keeps:

  ```bash
  make runs-push SESSION=results/runs/<id>_session4_<plan>          # = scripts/data_hub.py push-run --session …
  make runs-pull SESSION=runs/<id>_session4_<plan> ARGS="--include 'report/*' '*.json'"   # only what you need
  ```

  Input data (corpus + traces) stays in `llm-serving-bench-data` (`make data-pull`).

## Scoring on CPU (no GPU, cents)

```bash
python scripts/vendors/modal/cli.py score --run <name> [--reference base]   # name = <id>_session4_<plan>
```

A CPU container (2 vCPU, 4 GiB) pulls the session's `metadata.json`, answers, canary and `quality/raw/` files
from the runs repo, runs `cli.quality score` (when `quality/raw/` exists → `report/quality.md`) and
`cli.answers` (→ `report/answers.md`), pushes the reports back and prints them. Locally the same:
`make answers RUN=results/runs/<id>_session4_<plan> ARGS="--reference base"`. Metrics: [quality-pack.md](quality-pack.md).

## Cost (2026-10, per second)

| | GPU | + 4 CPU, 16 GiB | per hour | Lightning |
|---|---|---|---|---|
| 1 × L4 | 0.80 | 0.32 | ≈ $1.1 | 0.79 |
| 1 × L40S | 1.95 | 0.32 | ≈ $2.3 | — |
| 2 × L4 | 1.60 | 0.32 | ≈ $1.9 | 2.37 |
| 4 × L4 | 3.20 | 0.32 | ≈ $3.5 | 4.78 |

Image build and model download run on CPU (cents). Rule of thumb: 1 × L4 on Lightning, multi-GPU on Modal.

## Parity

Before Modal numbers go next to Studio numbers: `modal-parity.yaml` (baseline, C = 1 and 4) must match the
Studio run #3b (TPOT p50 ≈ 34 ms at C = 1) within ±5 %.
