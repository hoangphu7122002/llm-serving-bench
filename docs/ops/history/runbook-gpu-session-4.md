# Runbook — GPU session #4 (quantization + KV reuse on 1×L4)

> **Historical** (GPU session #4, 2026-10-09). The `scripts/session4/` steps named here were replaced on 2026-10-09 by
> `scripts/steps/` + `scripts/run_plan.sh` + `config/plans/quant-cache.yaml` (CHANGELOG step 14). Current page:
> [`docs/ops/plans/quant-cache.md`](../plans/quant-cache.md). Kept for the timings, decisions and what-to-look-at notes.


**Question:** how many users do quantization (FP8, INT4 weights; FP8 KV) and KV reuse (radix prefix cache,
HiCache) add on one L4? Session 3 answered the baseline: bf16 flashinfer-mixed, standard tier **C 3 → ~214 users**
([note 06](../notes/06-gpu-session-3-assistant-mix.md)). Session 4 is **one Studio start that stops itself**:
`scripts/session4/run_all.sh` runs every step on the Studio, the laptop watcher copies back and always stops.

```
 laptop                                Studio inference-devbox-gcp (1 × L4, 0.79 credits/h)
 ──────                                ─────────────────────────────────────────────────────────────────────
 0 CPU prep (free CPU Studio)          setup_studio.sh: + INT4 weights (3.4 GB)
 1 watcher in tmux + deadman ────────► start L4 · git pull · run_all.sh in tmux "session4"
                                        01 preflight   record · INT4 + HiCache smoke · /generate logprobs
                                        02 quality     5 engines one by one → quality pack → gate
                                        03 probe       8 variants × C 4/8/16/32 (+ bf16-t07 at C 8)
                                        04 winner      best variant whose quality passed (CPU)
                                        05 capacity    winner only → C_max, R, users per tier
                                        06 validation  U users, real think time, steady state, 900 s
                                        07 cache       radix on · off · HiCache at the same U, 600 s each
                                        08 report      report.md · answers.md · push heavy files → HF runs repo
 2 copy back (light files) ◄──────────  DONE
 3 STOP (always, also on error / cap) ► Stopped
```

A failed step **never** ends the session: it is logged in `steps.txt` and the next step runs with a fallback
(no INT4 → INT4 labels / variants dropped · no gate → only bf16 weights can win · no probe → bf16 · no capacity →
cache runs at session 3's U = 214). With the deadline every GPU step is bounded so step 08 always runs ≥ 10 min
before the cap.

---

## Time and credits (1×L4, 0.79 credits/h)

| step | what runs | estimate | credits |
|---|---|---|---|
| boot | L4 start, `git pull`, stage the venv archive | ~8 min | 0.11 |
| 01 preflight | git / nvidia-smi / `--help` + 2 smoke engines (INT4, HiCache) | ~6 min | 0.08 |
| 02 quality | 5 labels × (engine start ~2–3 min + pack ~3–4 min) | 30–40 min | 0.40–0.53 |
| 03 probe | 8 variants × (start ~2 + 4 levels ≥ 100 req, ~7 min) + bf16-t07 C 8 | 75–80 min | 0.99–1.05 |
| 04 winner | CPU | < 1 min | 0 |
| 05 capacity | winner only (doubling + bisection, ≥ 300 req/level) | 35–45 min | 0.46–0.59 |
| 06 validation | start + 30 s warm-up + 900 s window | ~18 min | 0.24 |
| 07 cache | 3 × (start 2 + warm-up 5 + window 10 min) | ~51 min | 0.67 |
| 08 report + push | report, answers, HF upload | 3–5 min | 0.05 |
| copy back + stop | rsync light files, Studio stop | ~5 min | 0.07 |
| **total** | | **≈ 3 h 50 – 4 h 30** (target ≤ 4 h 45) | **≈ 3.1–3.6** |

Watcher cap **5 h 30** (≤ 4.35 credits worst case); deadman on the laptop at **5 h 45**. Time guards
(`scripts/session4_steps.py STEP_ESTIMATE_MIN`): a step that no longer fits before the deadline is skipped and **not**
marked done, so a resume runs it. Order of sacrifice when time is short: cache HiCache run → cache off → validation.

---

## Before (laptop + CPU Studio, free)

```bash
cd ~/Triton && git pull --ff-only && git log -1 --oneline        # main with this PR merged
make ci                                                          # lint + all tests green
uv run python scripts/vendors/lightning/gpu_session_watch.py --session 4 --dry-run --session-id dry
#   → "session dry: DONE"; results/session4/dry/report/report.md has every section. Then: rm -rf results/session4/dry
make studio-status STUDIO=inference-devbox-gcp                   # must say Stopped
```

INT4 weights on the Studio (CPU machine, before the GPU session; ~5 min, 3.4 GB on the billed disk):

```bash
make studio-start MACHINE=CPU STUDIO=inference-devbox-gcp
ssh inference-devbox-gcp 'cd ~/llm-serving-bench && git pull --ff-only && \
  MODELS="RedHatAI/Qwen3-4B-Instruct-2507-quantized.w4a16" bash scripts/vendors/lightning/setup_studio.sh'
ssh inference-devbox-gcp 'ls ~/models/; du -sh ~/models/*; ls ~/llm-serving-bench/data/corpus | head'
make studio-stop STUDIO=inference-devbox-gcp
```

Check:
- [ ] `~/models/` has `qwen3-4b-instruct-2507`, `qwen3-4b-instruct-2507-fp8`, `qwen3-4b-instruct-2507-quantized.w4a16`
- [ ] `data/corpus/` on the Studio (the quality pack uses its held-out part; `make data-pull` if missing)
- [ ] `HF_TOKEN` (write) in the Studio's `~/llm-serving-bench/.env` (step 08 pushes to the HF runs repo)
- [ ] Lightning balance noted: `____` credits (needs ≥ 5)

---

## During — the exact commands (laptop)

```bash
cd ~/Triton
export SID=$(date +%Y%m%d-%H%M) && echo $SID                     # write it down: ______
# 1. deadman: stops the Studio after 5 h 45 even if the watcher (or the laptop shell) dies
tmux new -d -s deadman4 "sleep $((5*3600 + 45*60)); cd ~/Triton && make studio-stop STUDIO=inference-devbox-gcp"
# 2. the self-stopping watcher: start L4 → run_all.sh in tmux on the Studio → poll → copy back → ALWAYS stop
tmux new -d -s watch4 "cd ~/Triton && uv run python scripts/vendors/lightning/gpu_session_watch.py \
  --session 4 --studio inference-devbox-gcp --session-id $SID 2>&1 | tee -a ~/watch4-$SID.log"
```

Watch (any time, read only):

```bash
tmux attach -t watch4                                            # detach: Ctrl-b d (never Ctrl-c: it stops the session)
ssh inference-devbox-gcp 'tail -f ~/session4.log'                # the driver's log
ssh inference-devbox-gcp "cat ~/llm-serving-bench/results/session4/$SID/steps.txt"   # one line per finished step
```

After the watcher printed `session <SID>: DONE` (or FAILED / CAP):

```bash
tmux kill-session -t deadman4                                    # cancel the deadman
make studio-status STUDIO=inference-devbox-gcp                   # must say Stopped
ls results/session4-back/$SID                                    # the light files (report, JSONs, configs, summaries)
```

---

## Output files (`results/session4/<id>/`) — what each means

| file | step | meaning |
|---|---|---|
| `steps.txt` | all | one line per step: `ok` · `failed (exit N)` · `skipped (time)` · `killed at its time bound`, seconds |
| `git-log.txt`, `nvidia-smi.txt`, `sglang-help.txt` | 01 | code commit, GPU, the engine's own flag list |
| `preflight.json` | 01 | `int4_ok`, `hicache_ok`, `generate_ok`, `errors`, `missing_flags`, per-engine details |
| `quality/raw/<label>.jsonl` *(HF)* | 02 | raw answers of the quality pack, one engine per label |
| `quality/labels.json` | 02 | per label: ok / skipped (preflight, time) / error + why |
| `report/quality.md` + `.json` | 02 | one row per label (acc, PPL, agreement, needle, quote, code), deltas vs bf16 |
| `quality_gate.json` | 02 | per label `pass` + reasons (thresholds of [quality-pack.md](quality-pack.md), widened by `bf16-noise`) |
| `configs/probe.yaml` | 03 | the probe actually run (variants on failed weights dropped) |
| `probe/probe.parquet`, `probe.json` | 03 | one row per variant × C: TTFT/TPOT p50/p90, ITL, stalls, attainment, n |
| `probe/levels/*.answers.parquet`, `*.canary.jsonl` *(HF)* | 03 | every answer of every level (`in_window` column) + greedy canary |
| `probe/winner.json` | 04 | winner, score C, reason, ranking, `only` = variants allowed by the gate |
| `configs/capacity-best.yaml`, `best.env` | 04 | the winner's capacity experiment (weights + flags, greedy, canary) and env |
| `capacity-best/capacity.json` | 05 | per tier: `c_max`, `r_mean_s`, `users_mean_z` (Little, Z̄ = 351.5 s) |
| `validate/levels/U=<U>.json` | 06 | attainment per tier at the predicted standard U, real think time |
| `configs/cache-{on,off,hicache}.yaml` | 07 | the three cache runs (winner + template flags, same U) |
| `cache-*/levels/U=<U>.json` | 07 | attainment, `prefix_hit` (share of prompt tokens served from cache) |
| `report/report.md`, `fig_probe.png` | 08 | everything above on one page |
| `report/answers.md` + `.json` | 08 | load-test answers: valid %, repetitive %, agreement with the bf16 probe variant, canary % |
| `HF.txt` | 08 | pointer to `hoangphu7122002ai/llm-serving-bench-runs:session4/<id>` (the heavy files, *(HF)*) |
| `DONE` / `FAILED` | driver | end reached / the driver itself died (`step=… exit=…`) |

---

## What to look at first

1. `steps.txt` — every step `ok`? Anything else: its log lines in `~/session4.log` (copied back).
2. `preflight.json` — did INT4 and HiCache start? `missing_flags` empty?
3. `report/report.md` → **Quality pack + Gate**: which quantizations pass, and how far `bf16-noise` is from bf16
   (if the noise row itself fails the thresholds, the thresholds are too tight for greedy batching noise).
4. **Probe**: TPOT p50 at C = 4 per weight format (bf16 ~34–41 ms in session 3; FP8 / INT4 should be lower:
   fewer bytes per decode step). `bf16-t07` TPOT ≈ `bf16` at C = 8 → greedy did not change the speed.
5. **Winner** and **Capacity**: standard `c_max` and users vs session 3's C 3 / ~214 users. Is strict (TPOT ≤ 30 ms)
   reachable now?
6. **Validation**: standard attainment ≥ 0.90 at the predicted U?
7. **Prefix cache / HiCache**: `prefix_hit` (on should be large, off ≈ 0), TTFT p50/p90 and follow-up TTFT,
   attainment at the same U. HiCache helps only if the radix cache was evicting (long think times).
8. `report/answers.md` — canary identical % = 100 everywhere? valid % ≈ 100?

---

## If something goes wrong / resume

| Situation | Do |
|---|---|
| A step failed | Nothing during the session (the next step runs). After: read `~/session4.log` around `WARNING: <step>`; fix on the laptop (PR); resume later. |
| Resume (more steps to run) | Same `--session-id`: `uv run python scripts/vendors/lightning/gpu_session_watch.py --session 4 --studio inference-devbox-gcp --session-id <SID>` (+ deadman). Done steps are skipped (`.done/`), probe / capacity / cache resume their levels, the quality step only re-runs labels without a raw file. `FORCE=1` redoes a step (on the Studio). |
| Run one step by hand (Studio, tmux) | `SESSION_DIR=results/session4/<SID> bash scripts/session4/0N_x.sh` |
| Watcher died | The deadman stops the Studio at 5 h 45. Or: `make studio-stop STUDIO=inference-devbox-gcp`. Copy by hand: `rsync -a --exclude='*.answers.parquet' --exclude='*.canary.jsonl' --exclude='*.server.log' --exclude='levels/*.parquet' --exclude='quality/raw/' inference-devbox-gcp:~/llm-serving-bench/results/session4/<SID> results/session4-back/` (start the Studio on CPU first if it is stopped). |
| Push failed (no `HF.txt`) | the watcher copies EVERYTHING back (scp). Push from the laptop: `make runs-push SESSION=results/session4-back/<SID>` after moving it to `results/session4/<SID>`. |
| Emergency | `make studio-stop STUDIO=inference-devbox-gcp` |

---

## After

1. **Cost:** Lightning UI → Activity; one row in [compute-log.md](compute-log.md)
   (date · Lightning GCP · L4 · hours · credits · "GPU #4: quality pack + probe + capacity + validation + cache").
2. **Score on CPU (Modal, no GPU)** — the quality pack and the answers from the HF runs repo:
   ```bash
   modal run scripts/vendors/modal/app.py::score --session session4/<SID> --reference bf16 --quality-reference bf16
   uv run python scripts/data_hub.py pull-run --session session4/<SID> --include 'report/*'
   ```
   (or on the laptop: `make runs-pull SESSION=session4/<SID> ARGS="--include 'quality/raw/*' '*.answers.parquet'"`,
   then `make quality ARGS="score --raw-dir …"` / `make answers RUN=results/session4/<SID> ARGS="--reference bf16"`).
3. **Results into git:** move `results/session4-back/<SID>` → `results/session4/<SID>` (light files only; the heavy
   ones are git-ignored and in the HF runs repo), branch `results/session4`, commit, PR.
4. **Report:** `make report SESSION=results/session4/<SID>`; tell Claude the `SID` → note 07 + CHANGELOG.

## SGLang assumptions the preflight confirms (0.5.20)

- `--kv-cache-dtype fp8_e4m3` works with `--attention-backend flashinfer` on the L4 (Ada, sm_89), for FP8 and
  W4A16 (compressed-tensors) weights.
- `RedHatAI/Qwen3-4B-Instruct-2507-quantized.w4a16` loads with no extra flag (quantization read from its
  `config.json`, compressed-tensors W4A16 kernels available on sm_89).
- `--enable-hierarchical-cache --hicache-size 8` (GB of host memory) starts on the Studio and serves requests;
  `--disable-radix-cache` and `--enable-cache-report` exist (prompt `cached_tokens` in the streamed usage).
- `--chunked-prefill-size 256`, `--max-running-requests 16`, `--schedule-policy fcfs` exist.
- `POST /generate` with `return_logprob / logprob_start_len 0 / top_logprobs_num 1` returns
  `meta_info.input_token_logprobs` and `input_top_logprobs` (the quality pack's lm tasks).
