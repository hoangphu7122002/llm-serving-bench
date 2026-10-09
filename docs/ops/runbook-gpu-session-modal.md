# Runbook — GPU session on Modal

Same plans, steps and CLIs as on the Lightning Studio ([runbook-gpu-session.md](runbook-gpu-session.md)),
run in a Modal container. Commands: [`scripts/vendors/modal/cli.py`](../../scripts/vendors/modal/cli.py) · internals:
[`app.py`](../../scripts/vendors/modal/app.py) · [README](../../scripts/vendors/modal/README.md).

```
 laptop                                   Modal (container, billed per second while it runs)
 ───────────────────────────────────────  ──────────────────────────────────────────────────────────
 cli.py session --gpu L4:2 ───────────▶ image: SGLang venv /opt/sglang (= Studio freeze) + bench venv /opt/bench
   checkout (+ .git) mounted at /root/bench   /models  ← Volume bench-models  (setup once)
                                              /results ← Volume bench-results (commit every 5 min + at the end)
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

- `--gpu`: `L4`, `L4:2`, `L4:4` (workspace limit: 10 GPUs at once).
- Resume: same `--id` (one step alone: run it on the Studio) → finished steps are skipped, measured levels are reused (as on the Studio).
- The laptop may sleep only with `modal run --detach …` (otherwise closing the terminal stops the app).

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
| 2 × L4 | 1.60 | 0.32 | ≈ $1.9 | 2.37 |
| 4 × L4 | 3.20 | 0.32 | ≈ $3.5 | 4.78 |

Image build and model download run on CPU (cents). Rule of thumb: 1 × L4 on Lightning, multi-GPU on Modal.

## Parity

Before Modal numbers go next to Studio numbers: `modal-parity.yaml` (baseline, C = 1 and 4) must match the
Studio run #3b (TPOT p50 ≈ 34 ms at C = 1) within ±5 %.
