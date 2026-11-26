# Plans `one-l4-hicache-radix` (29a) and `one-l4-hicache-64` (29b) — does a 64 GB host KV pool pay on one L4?

`configs/plans/one-l4-hicache-radix.yaml` · `configs/plans/one-l4-hicache-64.yaml` · steps `record · validate · report · push` ·
experiments `configs/experiments/hicache-radix-l4.yaml`, `hicache-64-l4.yaml` · prepared 2026-10-23, **not run** (CPU checks only).
Modal, 1 x L4 per plan, **a container with 128 GiB RAM for the HiCache plan**. Why and the prediction: [note 20](../../notes/20-kv-reuse-offload.md) §3e, §5 item 3.
Rules: [runbook-gpu-session.md](../runbook-gpu-session.md) (cost, ask first, log) · [runbook-gpu-session-modal.md](../runbook-gpu-session-modal.md) (commands, preemption).

```
 same load, same seeds, same flags                      radix only (29a)            + HiCache 64 GB (29b)
 ───────────────────────────────────────────────────────────────────────────────────────────────────────
 engine flags (both):  FP8 weights + FP8 KV, flashinfer, mixed chunk, chunked-prefill-size 256, enable-cache-report
 only in 29b:          --enable-hierarchical-cache --hicache-size 64 --hicache-write-policy write_through
 container (Modal):    4 CPU + 16 GiB             4 CPU + 128 GiB   (plan key memory_gb: 128)
 load:                 U = 260 then 520, ONE engine start, each U x seeds 1, 2, 3 -> 6 cells
 cell:                 20 min warm-up (VALIDATE_WARMUP_S=1200) + 10 min window (600 s) + ~1 min tail
 prediction (note 20): U 260 hit 22.9 -> 35.8 %, prefill busy -16 %;  U 520: 15 -> 25 % (5 min) .. 18 -> 37 % (60 min)
```

## What is new in the harness (everything else is the existing `validate` step, reused like `final-l4-sglang`)

- `VALIDATE_WARMUP_S` (validate.sh, `plan_steps.py validate --warmup-s`): warm-up seconds of **every** level. Before: the reused capacity config's 30 s.
  The deadline guard already counts it (`level_estimate_s` = 1200 + 600 + 150 s per level). Dry run: 0.2 s.
- Plan key `memory_gb` (Modal only): `scripts/vendors/modal/cli.py session` reads it (or `--memory-gb`, which wins) and passes it to
  `app.py::session --memory-gb`; `_remote(gpu, image, memory_gb)` then sets the container's RAM in MiB (default `MEMORY_MB x GPUs` = 16 GiB, unchanged for every other plan).
  `check` and `probe` take `--memory-gb` too. The account chooser counts the extra RAM (`accounts.run_cost`).
- `scripts/vendors/modal/hostmem_check.py`: pre-paid check, 64 GB of **pinned** memory really allocated in the container.
- `record.sh` checks the HiCache flags (`enable-hierarchical-cache hicache-size hicache-write-policy`, `enable-cache-report`) against the machine's own SGLang `--help`.
- Report: the "Every repeat" table gets a `prefix hit` column when a level reports it. `scripts/analysis/hicache_compare.py` = the two variants side by side + verdict.

## Where `prefix_hit` comes from (nothing new)

`enable-cache-report` makes SGLang return `usage.prompt_tokens_details.cached_tokens`; the client stores it per request (`cached_tok`, -1 = not reported)
and every level writes `prefix_hit` = sum(cached) / sum(prompt tokens) of the requests **in the 10-min window** (`measure/domain/metrics.py`) into
`validate/levels/rep<seed>_U=<n>.json` (also in the level parquet and the report table). Session 4's capacity config has no cache report, so the
`final-l4-*` levels show `prefix_hit: null`; both plans here switch it on. SLO attainment is in the same json (`attainment` per tier).
Server side, for a cross-check: `validate/server.log` (the engine's log; prefill lines carry `#cached-token`) and `validate/engine_cmd.txt` (the exact command line).
**Open point:** whether SGLang 0.5.20 counts tokens loaded back from the host tier in `cached_tokens`. If the HiCache plan shows hit ~ baseline while its log shows host loads,
the report undercounts: then read the new-token sums from `server.log` instead.

## Cost (Modal, per second: L4 0.000222 · CPU core 0.0000131 · RAM 0.00000222 per GiB)

Per cell 30 min (20 + 10); overhead per run 8 min (engine start ~5 min — 64 GB of pinned memory may take longer — plus report / push ~3 min).
Rate: radix 0.000222 + 4 x 0.0000131 + 16 x 0.00000222 = 0.00030992 USD/s = 1.116 USD/h; HiCache 0.000222 + 0.0000524 + 128 x 0.00000222 = 0.00055856 USD/s = 2.011 USD/h.

| variant | container | cells | GPU | CPU | RAM | **total** | hard cap 3.6 h |
|---|---|---|---|---|---|---|---|
| 29a radix, 3 seeds | 4 CPU, 16 GiB | 6 + overhead = 188 min | 2.50 | 0.59 | 0.40 | **3.50** | 4.02 |
| 29b HiCache, 3 seeds | 4 CPU, 128 GiB | 6 + overhead = 188 min | 2.50 | 0.59 | 3.21 | **6.30** | 7.24 |
| both, 3 seeds | | | 5.01 | 1.18 | 3.61 | **9.80** | 11.26 |
| 29a radix, 1 seed | 4 CPU, 16 GiB | 2 + overhead = 68 min | 0.91 | 0.21 | 0.14 | **1.26** | |
| 29b HiCache, 1 seed | 4 CPU, 128 GiB | 2 + overhead = 68 min | 0.91 | 0.21 | 1.16 | **2.28** | |
| both, 1 seed | | | 1.81 | 0.43 | 1.30 | **3.54** | |

- **3 seeds if the budget allows** (about a third of the $30 monthly credit; error bars: the seed spread of a hit share is +-2-3 points, note 20 §3 — one seed cannot tell a +6 point gain from noise). Check the Modal usage page first: needed credit = 9.80 + 1 reserve.
  One seed ($3.54) is a screening: a clear **falsification** (gain < +3 points with the host pool confirmed in the log) needs no more.
- 128 GiB is a safe size: ~75 GiB used (64 GB pinned pool + engine ~10 + load generator ~3). 96 GiB would do and save 0.26 USD/h (0.9 USD per run); a container killed for RAM costs more than that.
- Not counted: image pull / build (CPU, cents), the pre-paid checks below (~0.5 USD together), storage (Volumes free below 1 TiB).

## Before paying (order matters; stop at the first failure — fix on CPU, not on the GPU clock)

1. Laptop, free: `make lint` · `make test` · `make dry PLAN=one-l4-hicache-radix SESSION_NO=29a` · `make dry PLAN=one-l4-hicache-64 SESSION_NO=29b` (the PR did these; repeat after any edit).
   The resolved experiment must show the flags: `grep -E "hicache|cache-report|warmup_s" results/runs/dry-*_session29b_*/configs/validation.yaml`.
2. Credit: Modal dashboard shows >= 11 USD left (9.80 + reserve); `python scripts/vendors/modal/cli.py status` shows nothing running.
3. **Image pull + SGLang version + flags** (~5 min of L4 + 128 GiB, ~0.2 USD; first call pulls / builds the image — a rebuilt image changes the pinned versions, read them):
   `python scripts/vendors/modal/cli.py check --gpu L4 --memory-gb 128` — expect `sglang 0.5.20`, `flag --enable-hierarchical-cache ok`, `flag --hicache-size ok`, `flag --hicache-write-policy ok`, `flag --enable-cache-report ok`
   (any `MISSING` = stop: the installed SGLang is not the one of session 4; `record` would fail the session too).
4. **Host memory really visible** — the same output ends with `--- container memory ---`: `MemTotal` / `MemAvailable` must be >= ~120 GB (a requested 128 GiB can come back smaller under gVisor; `memory.max` is the cgroup limit).
5. **A 64 GB pinned pool can be allocated here** (page-locked memory is what HiCache takes; ~3 min, <= 0.3 USD):
   `modal run scripts/vendors/modal/app.py::probe --engine "" --memory-gb 128 --minutes 8 --cmd "/opt/sglang/bin/python scripts/vendors/modal/hostmem_check.py --pin-gb 64"` —
   expect `pinned 64 GB in <s> s ... OK`. A failure, or a time of many minutes (engine ready timeout is 900 s), means the 64 GB pool will not start: do not run 29b; ask before trying 32 GB.
6. Models are on the Volume (`setup` ran for `qwen3-4b-fp8`: `check` lists `/models`), session 4's light files are in the checkout (`results/runs/20261009-1254_session4_quant-cache/configs/capacity-best.yaml`), `git status` clean (the run records commit + dirty).
7. Ask the owner: estimate above, > 20 min run (AGENTS.md cost rule). Not parallel by default; running 29a and 29b at the same time halves the wall time at the same cost (workspace limit 10 GPUs).

## Run (baseline first, it is the cheap one and the reference for the early stop)

```bash
ID=$(date +%Y%m%d-%H%M)
python scripts/vendors/modal/cli.py session --plan one-l4-hicache-radix --session 29a --id $ID --gpu L4 --hours 3.6
python scripts/vendors/modal/cli.py session --plan one-l4-hicache-64    --session 29b --id $ID --gpu L4 --hours 3.6   # RAM 128 GiB from the plan; the printed estimate includes it
# one seed (screening): add  --env 'VALIDATE_REPEATS={"levels": [260, 520], "seeds": [1]}' --hours 1.4  to both
python scripts/vendors/modal/cli.py status        # `stop` ends everything
modal volume get bench-results runs/${ID}_session29a_one-l4-hicache-radix results/runs/    # or: make runs-pull (the plan pushes to the HF runs repo after every step)
```

First 10 min of 29b, in the Modal log / `session.log`: `record ok`; `validate/engine_cmd.txt` has `--enable-hierarchical-cache --hicache-size 64 --hicache-write-policy write_through --enable-cache-report --chunked-prefill-size 256`;
the engine reaches ready; `server.log` shows the host pool (grep -i "host\|hicache"): about 0.9 M tokens (64 GB / 72 KiB), not a smaller pool. Cell order: `rep1_U=260`, `rep2_U=260`, `rep3_U=260`, then 520.

## Stop rules (any one = `python scripts/vendors/modal/cli.py stop` now, then diagnose; never re-run the same id blindly)

- **Crash loop:** the engine dies or the container restarts more than once — `session.log` shows `RESUMED after preemption` twice or more, the log ends with no traceback (a container killed for RAM looks like that), or `steps.txt`
  shows `validate failed` on the first start. One restart is a preemption (the run resumes, the cap does not move); two is a loop: stop. A 29b that fails at engine start is not retried at 32 GB without asking.
- **Hard time cap:** `--hours 3.6` (1.4 for one seed) is the container timeout, billing stops there whatever happens; never raise it on the day. The plan's deadline guard ends the run `ok-partial` before a cell that would not fit (the 520 seeds go first).
- **Config problem:** after the first cell (~35 min in) `prefix_hit` is `null` (no cache report) or the HiCache host pool in `server.log` is not ~64 GB or `prefix_hit` of 29b < baseline: stop, fix on CPU.
- **Early falsification (owner's call):** both seed-1 U=260 cells are done and the gain is < +3 points with the pool confirmed: the prediction is falsified, the other 5 cells will not change that (saves ~2/3 of the cost).
- **No orphan:** at the end `status` shows no app; the Volume copy of the run is pulled or pushed (`HF.txt`); log the run in [compute-log.md](../compute-log.md) (GPU, minutes, USD of the Modal usage page vs the table above).

## Read the result (CPU)

```bash
make runs-pull SESSION=runs/${ID}_session29a_one-l4-hicache-radix ARGS="--include 'validate/levels/*' 'report/*' '*.json' '*.txt'"
make runs-pull SESSION=runs/${ID}_session29b_one-l4-hicache-64    ARGS="--include 'validate/levels/*' 'report/*' '*.json' '*.txt'"
python scripts/analysis/hicache_compare.py results/runs/${ID}_session29a_one-l4-hicache-radix results/runs/${ID}_session29b_one-l4-hicache-64
```

Per U: prefix hit and prefill busy (uncached prompt tokens x 0.2 ms / window, as note 20) as mean ± sd over the seeds, standard / relaxed attainment, and a verdict:
**supported** (gain >= +6.5 points and busy <= -8 %, half of the prediction), **falsified** (gain < +3 points, the seed noise), else **inconclusive**.
The attainment columns answer the question the prefix hit only implies: does it move the standard tier at U = 260 / 520 (the radix cache's 15 % fewer tokens bought +9 points, note 07)?

## What this run cannot show

- The warm-up of 20 min is the simulation's middle row; the steady state (60 min) would show more (note 20 §3e: 41 % vs 36 %). A longer warm-up is `--env VALIDATE_WARMUP_S=3600` (cost x ~1.6).
- Levels run on one engine start: what the previous cell left in the GPU / host pool belongs to other users' sessions (no hits for the next cell) and is evicted first, so it does not inflate the hit, but it makes a pool "full" earlier than in a fresh start.
- Reload cost over PCIe is real here (the simulation's 3 us / token is an estimate): read it in TTFT / attainment, not in the busy column, which counts only the uncached tokens.
- One GPU, one workload (the synthetic generator: no shared system prompt or documents, note 20 §6).
