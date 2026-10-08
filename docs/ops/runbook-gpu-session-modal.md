# Runbook — GPU session on Modal

Same session3 steps and CLIs as on the Lightning Studio ([runbook-gpu-session-3.md](runbook-gpu-session-3.md)),
run in a Modal container. Code: [`scripts/vendors/modal/app.py`](../../scripts/vendors/modal/app.py).

```
 laptop                                   Modal (container, billed per second while it runs)
 ───────────────────────────────────────  ──────────────────────────────────────────────────────────
 modal run …app.py::session --gpu L4:2 ─▶ image: SGLang venv /opt/sglang (= Studio freeze) + bench venv /opt/bench
   checkout (+ .git) mounted at /root/bench   /models  ← Volume bench-models  (setup once)
                                              /results ← Volume bench-results (commit every 5 min + at the end)
                                              bash scripts/session3/run_all.sh   (engine + client in one container)
                                              timeout = --hours → container ends → billing stops
 modal volume get bench-results … ◀──────── results
```

## Once

```bash
uv tool install modal                                  # CLI outside the project venv (not a project dependency)
modal token set --token-id … --token-secret … --profile=<workspace> && modal profile activate <workspace>
modal secret create hf HF_TOKEN="$HF_TOKEN"            # from .env, never printed
modal run scripts/vendors/modal/app.py::setup --models qwen3-4b,qwen3-4b-fp8   # CPU, models → Volume
modal run scripts/vendors/modal/app.py::check          # L4 ~1 min: GPU, versions, models, SGLang flags
```

Billing guard (Modal dashboard → Usage & billing): **spend limit $0** = workloads stop when the monthly
$30 credit is used; the card is never charged (Volumes ≤ 1 TiB are free).

## A session

```bash
modal run scripts/vendors/modal/app.py::session --session-id $(date +%Y%m%d-%H%M) --gpu L4 --hours 3
modal run scripts/vendors/modal/app.py::session --session-id <id> --steps 05_capacity    # one step / resume
modal run scripts/vendors/modal/app.py::bench --args "probe config/experiments/modal-parity.yaml"
modal volume get bench-results session3/<id> results/session3/
```

- `--gpu`: `L4`, `L4:2`, `L4:4` (workspace limit: 10 GPUs at once).
- Resume: same `--session-id` → finished steps are skipped, measured levels are reused (as on the Studio).
- The laptop may sleep only with `modal run --detach …` (otherwise closing the terminal stops the app).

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
