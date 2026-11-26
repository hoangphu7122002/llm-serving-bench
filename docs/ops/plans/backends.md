# Plan `backends` — which engine variant holds the most users, and is FP8 safe?

`configs/plans/early/backends.yaml` · steps `record · probe · winner · quality · capacity · validate` · run:
`bash scripts/ops/run_plan.sh backends` (dry: `DRY=1 bash scripts/ops/run_plan.sh backends`).
History: **this plan was run as GPU session #3 on 2026-10-08** (`results/runs/…_session3_backends`, [note 06](../../notes/06-gpu-session-3-assistant-mix.md),
[overview](../../reports/session3-overview.md)). The generic loop (vendors, start → copy back → stop) is in
[runbook-gpu-session.md](../runbook-gpu-session.md); the long original runbook with every check is
[runbook-gpu-session-3.md](../history/runbook-gpu-session-3.md).

```
 record ─► probe ─► winner ─► quality ─► capacity ─► validate
 flags     9 variants  rule     FP8 vs     baseline    closed loop
 git GPU   × C, Z=0    → configs bf16+noise best (+FP8) at predicted U
```

| step | question | time (1×L4) | main output | read it |
|---|---|---|---|---|
| record | which code / SGLang, flags known? | ~3 min | `sglang-help.txt` | fails in seconds if a flag is missing |
| probe | which variant serves most C inside the SLO? | ~40–85 min | `probe/probe.parquet` | one row per variant × C; TTFT/TPOT p50+p90 |
| winner | which variant wins? (CPU) | seconds | `probe/winner.json`, `configs/*` | `reason`: largest C with p90 TTFT ≤ 1 s, TPOT ≤ 50 ms |
| quality | does FP8 change answers more than noise? | ~15 min | `quality.json` | `within_noise` true → capacity also runs best + FP8 |
| capacity | C and users U per tier, baseline vs best | 20–30 min each | `capacity-*/capacity.json`, `best.txt` | `users_mean_z = C·(R+Z̄)/R` |
| validate | does U hold with real think time? | ~15 min | `validate/levels/U=<U>.json` | standard `attainment` ≥ 0.90 |

Plan params (`configs/plans/early/backends.yaml`): `PROBE_EXP` g3-probe-v2 · `BASE_EXP` g3-capacity-baseline · `BEST_TEMPLATE` g3-capacity-best;
modes `PROBE_MODE=plain · WINNER_MODE=plain · QUALITY_MODE=f7 · CAPACITY_MODE=baseline-fp8 · VALIDATE_FROM=best-txt`.
Time cap 2 h 15 (the vendor's watcher). A failed step is logged in `steps.txt` and the next one runs; capacity / validate
skip themselves when `SESSION_DEADLINE` leaves too little time (not marked done: a resume runs them).
