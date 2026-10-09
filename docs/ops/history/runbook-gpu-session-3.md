# Runbook — GPU session #3 (F6 probe · F7 FP8 quality · F8 capacity · validation)

> **Historical** (GPU session #3, 2026-10-08). The `scripts/session3/` steps named here were replaced on 2026-10-09 by
> `scripts/steps/` + `scripts/run_plan.sh` + `config/plans/backends.yaml` (CHANGELOG step 14). Current page:
> [`docs/ops/plans/backends.md`](../plans/backends.md). Kept for the timings, decisions and what-to-look-at notes.


You start the GPU yourself and run every command below. After each step there is a **check**: what file must exist,
which numbers are plausible, and what means "stop and look". Background: [note 05](../notes/05-techniques.md) ·
ADR-0004 · the `L4 Scheduler Lab` artifact · scripts: `scripts/session3/0N_*.sh` (each header says inputs / outputs).

```
 laptop                                   Studio inference-devbox-gcp (1 × L4)                      cost
 ──────                                   ───────────────────────────────────────────────────        ──────────
 0 pre-flight (free)                                                                                  0
 1 start L4  ───────────────────────────► boot (~3–5 min)                                             0.79 / h
 2 pull + tmux                            01 record   flags · git · GPU               ~3 min
                                          02 probe    5 variants × C 1/4/8/16          ~85 min (≥ 100 req/level)
                                          03 winner   rule → configs (CPU, seconds)
                                          04 quality  bf16 vs FP8 winner + noise floor ~15 min
                                          05 capacity baseline · best (· best+FP8)     ~20–30 min each
                                          06 validate closed loop at predicted U       ~15 min
 3 copy results back ◄────────────────────
 4 STOP  ────────────────────────────────► Stopped                                     total ≈ 2 h 50–3 h 15 ≈ 2.3–2.6 credits
```

---

## 0. Pre-flight on the laptop (free, ~10 min)

```bash
cd ~/Triton && git pull --ff-only && git log -1 --oneline     # main, after the session-fix PR (task #5) is merged
make ci                                                       # lint + all tests green
python scripts/vendors/lightning/gpu_session_watch.py --dry-run --session-id dry # whole chain on the fake engine, no Studio, no cost
make studio-status STUDIO=inference-devbox-gcp                # must say Stopped
```

Check:
- [ ] dry run ends with `session dry: DONE` and `results/session3/dry/` has `probe/winner.json` and `capacity-*/capacity.json`
- [ ] Lightning UI → Activity: balance noted here: `____` credits (needs ≥ 3)
- [ ] `ssh inference-devbox-gcp` alias exists (`~/.ssh/config`, set up in note 01)

Delete the dry-run output afterwards: `rm -rf results/session3/dry`.

---

## Way A — step by step (recommended the first time: you see every output)

### A1. Start the GPU (billing starts here)

```bash
make studio-start MACHINE=L4 STUDIO=inference-devbox-gcp
date                                                          # write down the start time: ______
# safety net: stops the Studio after 2 h 30 even if you forget (cancel with: kill %1)
(sleep 9000 && make studio-stop STUDIO=inference-devbox-gcp) &
```

### A2. Update the code on the Studio and open tmux

```bash
ssh -A inference-devbox-gcp 'cd ~/llm-serving-bench && git pull --ff-only && git log -1 --oneline'
# the commit must be the same as on your laptop (git log -1 above). Then:
ssh inference-devbox-gcp
tmux new -s s3                          # if the ssh drops, reattach with: ssh inference-devbox-gcp; tmux attach -t s3
cd ~/llm-serving-bench
export SESSION_ID=$(date +%Y%m%d-%H%M) && echo $SESSION_ID       # write it down: ______
export SESSION_DIR=results/session3/$SESSION_ID
```

From here on, every command runs **inside tmux on the Studio** unless marked *laptop*.

A helper to look at outputs (paste once per shell):

```bash
show() { PYTHONPATH=src uv run python -c "import polars as pl,sys; pl.Config.set_tbl_rows(100); pl.Config.set_tbl_cols(20); print(pl.read_parquet(sys.argv[1]).drop('engine_cmd', strict=False))" "$1"; }
```

### A3. Step 01 — record (≈ 3 min)

```bash
bash scripts/session3/01_record.sh
```

Check:
- [ ] ends with `done 01_record` (it fails in seconds if a flag we use is missing — then stop, nothing was wasted)
- [ ] `grep -c "NVIDIA L4" $SESSION_DIR/nvidia-smi.txt` ≥ 1 and the memory column says ~23 GB
- [ ] `grep -o -- "--attention-backend {[^}]*}" $SESSION_DIR/sglang-help.txt` lists `flashinfer` and `triton`
      (note any other backend that runs on Ada — candidates for a later probe)

### A4. Step 02 — probe (≈ 45–55 min, the long one)

```bash
bash scripts/session3/02_probe.sh
show $SESSION_DIR/probe/probe.parquet
```

Check (plausible values come from GPU session #2 and the paper model):

| What | Plausible | Stop and look if |
|---|---|---|
| rows | 5 variants × 4 C = 20 (config `g3-probe-v2.yaml`) | a row with `status = failed` → read its `error` and `$SESSION_DIR/probe/<variant>.server.log`; the probe goes on with the next variant (memfrac / EAGLE3 are the likely ones) |
| `n_failed` | 0 | > 0 anywhere |
| `triton-pytorch`, C = 1, `tpot_p50_ms` | 30–36 (G2: 33.8 · run #3a: 33.5) | outside 25–45 → GPU or engine not as in G2 |
| `n` per level | ≥ 100 (run #3a had 5–90) | < 100 → the level hit `max_measure_s`; p90 is noisy |
| `att_standard` | the winner rule uses it (≥ 0.90); RAG may take 2 s TTFT (`config/slo.yaml`) | — |
| `ttft_p90_ms` at C = 1 | ~0.8–1.3 s (run #3a; rag prompts are 3–6k tokens) | > 2 s at C = 1 |
| `tpot_p90_ms` rises with C | yes, for every variant | falls with C (measurement problem) |
| `flashinfer-chunk512-mixed` at C = 16 | lowest `itl_p99_ms` (run #3a: 151 vs ~800 ms) | — result either way |

Write down: the 3 best variants and their TPOT p90 at C = 8: `______`.

### A5. Step 03 — winner (seconds, CPU)

```bash
bash scripts/session3/03_winner.sh
cat $SESSION_DIR/probe/winner.json | head -20
ls $SESSION_DIR/configs
```

Check:
- [ ] `winner.json` → `variant`, `score` (one of 1 / 4 / 8 / 16), `reason`
- [ ] `configs/` has `capacity-best.yaml`, `capacity-best-fp8.yaml`, `f7.json`, `best.env`
- [ ] `capacity-best.yaml` → `engine_args` = the winner's flags (compare with the winner's row in the probe)
- Red flag: winner = `triton-pytorch` (the baseline) — possible, but then every technique lost; look at the probe again
  before spending ~1 h more.

### A6. Step 04 — FP8 quality (≈ 15 min)

```bash
bash scripts/session3/04_quality.sh
cat $SESSION_DIR/quality.json
```

Check:
- [ ] `noise` (bf16 vs bf16 re-run): mean KL close to 0 (≤ ~0.005), top-1 agreement ≥ ~0.95
- [ ] `kl` (bf16 vs FP8): mean KL and top-1 agreement are reported
- [ ] `within_noise` = true → step 05 also measures best + FP8 · false → FP8 is reported as "changes answers", not used
- Red flag: noise KL large (> 0.05) → sampling is not deterministic in the check; the verdict is not trustworthy.

### A7. Step 05 — capacity (≈ 20–30 min per config, 2–3 configs)

Check the time first: started at `______` + 2 h 30 safety stop. Each config needs ~25 min.

```bash
bash scripts/session3/05_capacity.sh
for d in $SESSION_DIR/capacity-*; do echo "== $d"; cat $d/capacity.json; done
cat $SESSION_DIR/best.txt
```

How to read `capacity.json` (one block per SLO tier):

```
 c_max          largest C that keeps ≥ 90 % of requests inside the tier
 r_mean_s       mean response time at c_max (seconds)
 users_mean_z   U = C·(R + 351 s)/R   ← the headline number (Little's law needs the MEAN think time)
 users_median_z same with 103 s       ← sensitivity only
```

| What | Plausible | Stop and look if |
|---|---|---|
| strict tier, baseline bf16 | `c_max` 0 (TPOT ≥ 30 ms at batch 1 in G2) | — expected; FP8 is the only way in |
| standard, baseline `c_max` | ~3–10 (G2: C ≈ 4.5 on the synthetic mix) | > 30 → suspicious |
| best vs baseline `c_max` | best ≥ baseline | best < baseline → winner rule or probe noise |
| `r_mean_s` | ~1–4 s (short outputs, long prompts) | > 15 s |
| `users_mean_z` / `c_max` | ≈ (R + 351)/R ≈ 90–350× | — it is large because users think for minutes between questions |

### A8. Step 06 — validation (≈ 15 min)

```bash
bash scripts/session3/06_validate.sh
ls $SESSION_DIR/validate/levels/
cat $SESSION_DIR/validate/levels/U=*.json | head -30
```

Check:
- [ ] standard-tier `attainment` ≥ 0.90 → Little's-law prediction holds with real think time
- [ ] clearly lower (e.g. < 0.8) → not a failure of the session: it is a finding for the report (think-time model, warm
      prefix cache at Z = 0, or Little's assumptions). Keep the files.

### A9. Copy back and STOP (do not skip)

*laptop*:
```bash
mkdir -p results/session3
scp -r inference-devbox-gcp:~/llm-serving-bench/results/session3/<SESSION_ID> results/session3/
scp inference-devbox-gcp:~/session3.log results/session3/<SESSION_ID>/ 2>/dev/null || true
make studio-stop STUDIO=inference-devbox-gcp
make studio-status STUDIO=inference-devbox-gcp      # must say Stopped
kill %1 2>/dev/null                                 # cancel the safety-net timer
date                                                # end time: ______
```

---

## Way B — one command (after you have done Way A once)

```bash
python scripts/vendors/lightning/gpu_session_watch.py --studio inference-devbox-gcp --session-id $(date +%Y%m%d-%H%M)
```

It starts the L4, pulls, runs `scripts/session3/run_all.sh` in tmux, polls for `DONE` / `FAILED` every minute, copies
`results/session3/<id>` + the log to `results/session3-back/`, and **always** stops the Studio (also on the 2 h 15 cap,
Ctrl-C or an error). Always pass `--studio inference-devbox-gcp` explicitly. Watch it live:
`ssh inference-devbox-gcp 'tail -f ~/session3.log'`. Then do the checks of A3–A8 on the copied files.

---

## If something goes wrong

| Situation | Do |
|---|---|
| A step fails | Read the last lines of its output / `<variant>.server.log`. Stop the Studio if the fix needs code; fix on the laptop (PR), re-run later. |
| ssh / tmux dropped | `ssh inference-devbox-gcp`, `tmux attach -t s3` — the step keeps running in tmux |
| Re-run after an interruption | same `SESSION_ID` / `SESSION_DIR`: finished steps are skipped (`.done/`), probe and capacity resume their levels; `FORCE=1` redoes a step |
| Running out of time | skip 06 (validation) first, then best + FP8; never skip A9 |
| Not sure the Studio stopped | `make studio-status STUDIO=inference-devbox-gcp`, or Lightning UI → Studios → Stop |
| Emergency | `make studio-stop STUDIO=inference-devbox-gcp` (works from any laptop shell) |

---

## After the session

1. **Log the cost** — Lightning UI → Activity: balance after `____`; add one row to [compute-log.md](compute-log.md)
   (date · Lightning GCP · L4 · hours · credits · "GPU #3: probe + quality + capacity + validation").
2. **Results into git** (small files only — the run dirs are already the right size):
   `git switch -c results/session3 && git add results/session3/<SESSION_ID> && git commit -m "results: GPU session #3"`,
   push, open a PR.
3. **Report:** `make report SESSION=results/session3/<SESSION_ID>` → `report/report.md` + `fig_probe.png`
   (every table above in one page; steps that did not run say "not run").
4. **Tell Claude the `SESSION_ID`** — we read the probe table, the quality verdict and the capacity table together,
   compare with the predictions (note 05, L4 Scheduler Lab), write note 06 + CHANGELOG step 12.

**Ready for the next step when:**
- [ ] `DONE` marker (or every step's check above passed)
- [ ] `capacity-baseline` and `capacity-best` both have a `capacity.json` with 3 tiers
- [ ] the winner and the FP8 verdict are explained (why it won / why FP8 passed or not)
- [ ] the Studio is Stopped and the cost is logged

Then: F9 (prefix cache on multi-turn chat) on 1 × L4, or F12 (2 × L4: replicas vs TP vs PD + MoE spike).
