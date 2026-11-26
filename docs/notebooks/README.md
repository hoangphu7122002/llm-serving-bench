# Session notebooks — one folder per GPU session, results apart from experiments

```
 docs/notebooks/
 ├─ nblib.py                       shared helpers: read a run, tables, plots, mini_probe (= cli.probe, small)
 ├─ session1_spike/                 #1 2026-09-27  does the stack work on an L4?
 ├─ session2_baseline/              #2 2026-09-27  steady-state measurement, first baseline
 ├─ session3_backends/              #3 2026-10-08  backends on the real request mix
 └─ session4_quant_cache/           #4 2026-10-09  FP8 / INT4 and KV reuse
      ├─ results.ipynb     CPU · the measured numbers → tables + plots + conclusions (committed with outputs)
      └─ experiment.ipynb  GPU · one cell = one case (one engine, 20 s windows, ~2–4 min) · last cell: all vs session
```

| notebook | runs on | time | reads / writes |
|---|---|---|---|
| `results.ipynb` | laptop or Studio CPU | seconds | `results/…` (heavy files: `make runs-pull SESSION=runs/<run>`) |
| `experiment.ipynb` | Studio **L4** | ~2–4 min per case, 3–5 cases (~0.05 credits per case) | writes `results/notebooks/<name>/` (git-ignored) |

- Open from the repo root: `uv run --with jupyterlab jupyter lab` (kernel Python 3 = the repo venv, no extra install).
- A case = `nblib.run_case(session, case, variant, concurrency=…)` → `mini_probe`: the real `cli.probe` (same engine, workload,
  SLOs, metrics) with fewer levels and 30 s windows; it starts the staged SGLang venv (`stage_env.sh`).
  `collect(session)` gathers the cases run so far; `compare(mini, session_probe)` sets them next to the session's numbers.
  A measured case is not re-run (delete its `results/notebooks/<session>-<case>/` or pass `fresh=True`).
- GPU cells are guarded by `RUN_GPU = False`; stop the Studio afterwards (`make studio-stop`).
- A new session = a new folder with the same two notebooks.
