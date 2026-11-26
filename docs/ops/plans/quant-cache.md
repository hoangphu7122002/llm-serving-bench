# Plan `quant-cache` — what do quantization and KV reuse add on one L4?

`configs/plans/early/quant-cache.yaml` · steps `preflight · quality · probe · winner · capacity · validate · cache · report · push` ·
run: `bash scripts/ops/run_plan.sh quant-cache` (dry: `DRY=1 bash scripts/ops/run_plan.sh quant-cache`).
History: this plan was **GPU session #4** (`results/runs/…_session4_quant-cache`). Baseline to beat: bf16 flashinfer-mixed, standard tier
C 3 → ~214 users ([note 06](../../notes/06-gpu-session-3-assistant-mix.md)). The generic loop is in
[runbook-gpu-session.md](../runbook-gpu-session.md); the long original runbook is [runbook-gpu-session-4.md](../history/runbook-gpu-session-4.md).

```
 preflight ─► quality ─► probe ─► winner ─► capacity ─► validate ─► cache ─► report ─► push
 INT4+HiCache 5 labels   8 var.   only gate   winner     U users    radix on  one page   heavy files
 start?       → gate     × C      passers     only       900 s      off/HiCache answers   → HF runs repo
```

| step | question | time (1×L4) | main output |
|---|---|---|---|
| preflight | do INT4 weights / HiCache start; `/generate` logprobs? | ~6 min | `preflight.json` |
| quality | do FP8 / INT4 answer like bf16 (vs noise)? | 30–40 min | `quality_gate.json`, `report/quality.md` |
| probe | which variant holds most requests in flight? | 75–80 min | `probe/probe.parquet`, `configs/probe.yaml` |
| winner | best variant whose quality passed (CPU) | < 1 min | `probe/winner.json`, `configs/capacity-best.yaml` |
| capacity | C and users per tier for the winner | 35–45 min | `capacity-best/capacity.json` |
| validate | does U hold, real think time, steady state? | ~18 min | `validate/levels/U=<U>.json` |
| cache | radix on / off / HiCache at the same U | ~51 min | `cache-{on,off,hicache}/` |
| report | one page + answer checks | seconds | `report/{report.md,answers.md}` |
| push | heavy files → HF runs repo | 2–5 min | `HF.txt` |

Plan params: `SESSION_EXP` g4-session · `PROBE_EXP` g4-probe · `BEST_TEMPLATE` g4-capacity-best · `CACHE_ON/OFF_TEMPLATE` ·
`QUALITY_REFERENCE / ANSWERS_REFERENCE / FALLBACK_VARIANT` = bf16; modes `PROBE_MODE=filtered · WINNER_MODE=gated ·
QUALITY_MODE=pack · CAPACITY_MODE=best-only · VALIDATE_FROM=capacity-best`. Time cap 5 h 30.

A failed step **never** ends the run: logged in `steps.txt`, next step runs with a fallback (no INT4 → INT4 dropped ·
no gate → only bf16 weights win · no probe → bf16 · no capacity → cache at U = 214). With `SESSION_DEADLINE` every non-final
step is `timeout`-bound to end 10 min before it, so `report` and `push` always run. Sacrifice order when short: HiCache run →
cache off → validate.
