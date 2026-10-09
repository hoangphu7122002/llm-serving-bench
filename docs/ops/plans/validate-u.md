# Plan `validate-u` — how many users does FP8 really hold in the standard tier?

`config/plans/validate-u.yaml` · steps `validate · report · push` · run: `make session VENDOR=lightning PLAN=validate-u
SESSION_NO=4d ID=<id>` (dry: `make dry PLAN=validate-u SESSION_NO=4d`). GPU session **#4d** (`results/runs/…_session4d_validate-u`).

Why: session #4's capacity search gave standard C = 5 → Little's U = 498, but the validation at U = 498 (real think
time, steady state) reached only **0.76** standard (note 07): heavy-tailed think times make arrivals bursty, so the
number of requests in flight often exceeds C = 5. The real capacity lies between ~214 (bf16, #3) and 498.

```
 reused from #4:  capacity search, winner config (FP8 w + KV, flashinfer-mixed), best.env   (VALIDATE_FROM)
 measured new:    ONE engine start → U = 300 → 375 → 450, each 10 min, real think time, users start mid-think
 → largest U with standard ≥ 0.90 = the number to quote (and how far Little's law over-predicts)
```

| step | time (1×L4) | output |
|---|---|---|
| validate | ~40 min (3 × (10 min + warmup) + engine start) | `validate/levels/U=<U>.json`, `summary.parquet` |
| report · push | ~5 min | `report/`, HF runs repo |

Cap 1 h (~0.8 credits). Params: `VALIDATE_FROM` (earlier run dir), `VALIDATE_USERS` (levels), `VALIDATION_MEASURE_S`
(600). If 450 passes, the next bracket is 450–498; if 300 fails, 214–300.

Result (#4d, note 07 §7): standard 0.85 / 0.84 / 0.82 at U = 300 / 375 / 450 — flat in load: prefill stalls hitting
short answers, not capacity. Follow-up: plan `validate-chunk` (#4e) — same levels with `VALIDATE_ENGINE_ARGS=
'{"chunked-prefill-size": 256}'` (flags merged over the reused config).
