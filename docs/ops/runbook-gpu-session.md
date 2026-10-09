# Runbook — GPU sessions: where, how much, how

How a GPU session runs, what it costs, and where things are stored. Why: [ADR-0002](../ADR/0002-work-mode-studio-cpu-then-gpu-explore-first.md);
lessons behind each step: [note 01](../notes/01-environment-setup.md).

## 1. Machines and prices
Budget: **30 free credits** (org pool). A Studio is bound to one cloud; scripts are cloud-agnostic.

| Studio | Cloud | Use |
|---|---|---|
| `inference-devbox-gcp` | GCP | **default**: L4 0.79/h, 2×L4 2.37/h |
| `inference-devbox` | AWS | fallback; CPU-4 is free (L4 1.68/h) |

- **Order of use**
  - Lightning free credits first — GCP Studio for everything, including 2×L4 and 4×L4
  - Then **Vast.ai** as the main paid platform (cheapest multi-L4 and L40S; verified hosts only)
  - **RunPod** as fallback when Vast has no machine (especially 4×L4)
  - Switch when Lightning credits drop below ~5; re-run the baseline once on the new platform
- **Prices** (on-demand; Lightning in credits/h from its API, others in $/h from their sites, 2026-09-27)

| GPU | Lightning AWS | Lightning GCP | Vast.ai (verified) | RunPod (secure / community) |
|---|---|---|---|---|
| CPU-4 | free | 0.33 | — | — |
| **L4 24 GB** | 1.68 | **0.79** | 0.32–0.34 | 0.49 / 0.44 |
| **2×L4** | — | **2.37** | 0.64–0.67 | ~1.0 / ~0.9 |
| 4×L4 | 5.31 | 4.78 | 1.01–1.07 (unverified only) | ~2.0 / ~1.8 |
| L40S 48 GB | 3.54 (Vultr 1.67) | — | 0.60–0.80 | 1.09 / 0.79 |
| H100 80 GB | (VoltagePark 1.99) | 12.34 | 1.98–3.14 | 3.49 / 2.69 |

- **On Vast.ai / RunPod** (no persistent Studio disk)
  - Start from our Docker image (built in G4), pull models from Hugging Face at start
  - Push results to git before destroying the instance
  - Record the host, GPU, CPU and PCIe bandwidth in `metadata.json`

## 2. Cost rules
- **Stop the Studio at the end of every session.** No interruptible/spot machines for benchmarks.
- GPU run expected > 20 min → state the estimate and ask first.
- Log every session in [compute-log.md](compute-log.md) (credits from Lightning UI → Activity).
- Free-tier Studios restart every 4 h → scripts resumable, results written incrementally.
- **Storage is billed every day, even while the Studio is stopped** (~65 GB cost 0.18 credits/day, 2026-10-08).
  Keep one Studio only; keep the disk lean (§6); check `du -sh ~/* ~/.cache/*` once a week.

## 3. The session
```bash
# laptop — S = --studio inference-devbox-gcp (or omit for the AWS default)
python scripts/vendors/lightning/studio.py --studio inference-devbox-gcp start --machine CPU     # prepare: free/cheap
ssh -A inference-devbox-gcp                                                     # git pull, edit, setup_studio.sh
python scripts/vendors/lightning/studio.py --studio inference-devbox-gcp stop                     # flush disk (~8 min) if big files changed
python scripts/vendors/lightning/studio.py --studio inference-devbox-gcp start --machine L4       # GPU billing starts
ssh inference-devbox-gcp 'cd ~/llm-serving-bench && tmux new -d -s run "bash scripts/vendors/lightning/smoke_test.sh 2>&1 | tee ~/run.log"'
# …wait for the batch; copy results/ back (scp) or commit from the Studio (ssh -A for GitHub)
python scripts/vendors/lightning/studio.py --studio inference-devbox-gcp stop                     # ALWAYS
```
- The GPU-side scripts stage the venv (`stage_env.sh`) and run a **preflight** that aborts in seconds if the env is broken.
- If something fails: fix on CPU, not on the GPU clock.
- Every run records its command, resolved config, metadata and logs automatically — see [structure §4](../reference/structure.md).

### One-shot session 4 (preflight → quality pack → probe → winner → capacity → validation → cache)

Same watcher with `--session 4` (cap 5 h 30, log `~/session4.log`, driver `scripts/session4/run_all.sh`, a failed
step never ends the session, heavy files pushed to the HF runs repo before the stop): exact commands, time / credit
table and outputs in [runbook-gpu-session-4.md](runbook-gpu-session-4.md).

### One-shot session 3 (probe → winner → quality → capacity → validation)

Step-by-step instructions with checks after every step: [runbook-gpu-session-3.md](runbook-gpu-session-3.md).
```bash
python scripts/vendors/lightning/gpu_session_watch.py --dry-run        # rehearse on the laptop: fake engine, no Studio, no cost
python scripts/vendors/lightning/gpu_session_watch.py --studio inference-devbox-gcp   # real: starts L4, runs, ALWAYS stops
```
- Watcher (laptop): start L4 → `ssh -A` `git pull` → driver in tmux `session3` → poll `DONE` / `FAILED` in
  `results/session3/<id>/` → copy `results/session3/<id>` + `~/session3.log` back to `results/session3-back/`
  **before** stopping (a stopped Studio can't be copied; one shared deadline for both `scp`, none once the cap is
  reached) → stop. Stop also runs on the 2 h 15 cap, Ctrl-C and errors;
  if the stop itself fails 3 times it says so loudly: run `make studio-stop`.
- Driver: `scripts/session3/run_all.sh` on the Studio runs the six steps below in order (log `~/session3.log`,
  marker `DONE` / `FAILED`). Each step also runs alone: `SESSION_DIR=results/session3/<id> bash scripts/session3/0N_x.sh`
  (header of each file: purpose · inputs · outputs · how to read). A finished step is skipped on re-run
  (`.done/` markers; `FORCE=1` redoes it); step 04 fails soft (`quality.json` `ok: false`, FP8 off, session continues); an interrupted probe / capacity run resumes its levels. 
  `DRY=1` skips only 01 (fake engine; 04 uses a fixture prompt list, 06 a tiny window; watcher polls every 2 s).

| Step | File | Output (in `results/session3/<id>/`) | Question it answers |
|---|---|---|---|
| 01 | `01_record.sh` | `git-log.txt`, `sglang-help.txt`, `nvidia-smi.txt` | which code / SGLang version, and does it have the flags we use? |
| 02 | `02_probe.sh` | `probe/probe.parquet` | which engine variant keeps TTFT / TPOT lowest at fixed concurrency? |
| 03 | `03_winner.sh` | `probe/winner.json`, `configs/*` | which variant wins the standard SLO, and what are the F7 / F8 configs? |
| 04 | `04_quality.sh` | `quality.json` (`within_noise`) | does FP8 change answers more than run-to-run noise? |
| 05 | `05_capacity.sh` | `capacity-*/capacity.json`, `best.txt` | C_max, R and users U per SLO tier: baseline vs best (± FP8)? |
| 06 | `06_validate.sh` | `validate/levels/U=<U>.json` | does the predicted U hold the SLO with real think time? |

- Time budget: the watcher passes `SESSION_DEADLINE` (epoch s = start + 2 h 15). Before `capacity-best-fp8` (~25 min) and
  `06_validate` (~15 min) the driver checks the time left against the estimate + 5 min (copy + stop); too little →
  `skipped: N min left, needs ~M` in the log, the step is not marked done. `--studio` defaults to `inference-devbox-gcp`.
- Order of work: prepare on CPU, run the dry run, then the real start. If the driver fails, read the log, fix on
  CPU, and re-launch with the same `SESSION_ID`.

## 4. New Studio from scratch
```bash
python scripts/vendors/lightning/studio.py --studio <name> create --cloud GCP
python scripts/vendors/lightning/studio.py --studio <name> start --machine CPU
set -a; source <(grep -E '^LIGHTNING_(USER_ID|API_KEY)=' .env); set +a       # personal key for ssh-gen
.venv/bin/lightning ssh configure --name <name> --teamspace hoangphu7122002ai/inference-optimization-project
ssh -A <name> 'ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts; git clone git@github.com:hoangphu7122002/llm-serving-bench.git'
ssh <name> 'cd llm-serving-bench && SLIM=1 bash scripts/vendors/lightning/setup_studio.sh'    # venv + archive + study models
```

## 5. What is stored where
| Item | Where |
|---|---|
| Code, scripts, configs, docs, small results | GitHub (`results/`) |
| Secrets | `.env` (git-ignored) / platform secrets; read via `os.environ`, never printed |
| SGLang venv | **archive only**: `~/cache/sglang-venv.tar.zst` (3.5 GB); staged to `/tmp` on GPU; `~/venvs/sglang` restored from it by `setup_studio.sh` when needed |
| Model weights | Studio disk `~/models/` — re-downloadable, never committed |
| TRT-LLM engines | rebuilt by script (tied to GPU + TRT-LLM version), never committed |
| Large logs / profiles | private HF dataset repo or Drive, never committed |

## 6. Lean disk (storage costs credits every day)

```
 kept on the Studio (~19 GB)                         deleted, restored on demand
 ~/models  qwen3-0.6b · 4b · 4b-fp8 · eagle3-2507    ~/.cache/uv      (pip wheels, never needed again)
 ~/cache/sglang-venv.tar.zst  (3.5 GB)               ~/venvs/sglang   (8.7 GB) ← unpacked from the archive
 ~/loras · ~/llm-serving-bench · ~/.uv (python)      unused models    ← hf download again
```

| Need | Command | Time |
|---|---|---|
| Run on GPU | `bash scripts/vendors/lightning/stage_env.sh` (archive → `/tmp`, as always) | ~1 min |
| venv on the Studio (to change deps) | `bash scripts/vendors/lightning/setup_studio.sh` (restores from the archive, then repacks if changed) | ~1 min |
| Missing model | `bash scripts/vendors/lightning/setup_studio.sh` (default `MODELS` = the study models) or `MODELS="org/repo=dir"` | ~1–3 min / model |
| Missing random LoRAs | `scripts/make_random_lora.py` | seconds |
| Studio lost entirely | §4 (fresh install ~15 min on free CPU) | ~20 min |

Rules: after installs → `uv cache clean` (setup does it) · delete a model as soon as it is out of the plan ·
`SLIM=1` when re-running setup · one Studio only.
