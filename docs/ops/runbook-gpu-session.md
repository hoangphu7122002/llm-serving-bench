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

### The loop: a plan on a vendor

A **plan** (`configs/plans/<plan>.yaml`) is a list of steps; a **vendor** (`scripts/vendors/<vendor>/`) is where it runs.
Every vendor has the same verbs (`cli.py`, README per vendor):

| Verb | What | lightning | modal |
|---|---|---|---|
| `setup` | env + models, once | `setup_studio.sh` on the Studio | models → Volume |
| `check` | GPU, versions, flags | `smoke_test.sh` preflight | `::check` |
| `session --plan P --session N --id ID` | run a plan, always stop, results back | watcher: start L4 → tmux → poll → copy → stop | container, timeout = `--hours` |
| `status` | what runs, what it costs | Studio state | `modal app list` |
| `stop` | stop everything | Studio stop | `modal app stop` |
| `score --run NAME` | CPU scoring from the HF runs repo | (via Modal CPU) | `::score` |

```bash
make dry PLAN=quant-cache SESSION_NO=4                                   # rehearse: fake engine, no Studio, no cost
make session VENDOR=lightning PLAN=quant-cache SESSION_NO=4 ID=<id>      # real: starts L4, runs, ALWAYS stops
make session VENDOR=lightning PLAN=quant-cache,int4 SESSION_NO=4,4c      # several plans, ONE GPU start (lightning)
make session VENDOR=lightning PLAN=… SESSION_NO=… ID=<same id>           # resume an interrupted session
make session VENDOR=modal PLAN=quant-cache SESSION_NO=4 ID=<id> HOURS=3 ARGS="--gpu L4:2"
make score VENDOR=modal SESSION_NO=4 PLAN=quant-cache ID=<id>                             # CPU scoring of a pushed run
```
- Both vendors call the same driver, `bash scripts/ops/run_plan.sh <plan>` from the repo root, with env `SESSION_ID`,
  `SESSION_NO`, `SESSION_DIR` (`results/runs/<id>_session<N>_<plan>`), `SESSION_LOG`, `SESSION_DEADLINE` (epoch s = start + cap),
  `DRY`. It writes `$SESSION_DIR/DONE` or `FAILED` and `HF.txt` after pushing the heavy files to the HF runs repo.
- Lightning watcher (laptop): start L4 → `ssh -A` `git pull` (a `results/runs.csv` row is stashed first) → a chain
  script in tmux `session<first N>`: each plan in order under `timeout`, its own `SESSION_DEADLINE` = its start + the
  plan's `time_cap_h`; then a 5-min grace and **`Studio().stop()` on the Studio itself**, plus a separate deadman
  tmux — the Studio stops even if the laptop sleeps → the laptop polls the last plan's `DONE` / `FAILED` and the
  Studio state (stopped before that → `STUDIO_STOPPED` + an ALERT with the resume command) → copies every run dir +
  `~/session<N>.log` back to `results/runs-back/` **before** stopping (one shared deadline for the copy, none once the
  cap is reached; only light files once `HF.txt` exists) → stop. Stop also runs on the cap (`--hours`, default = sum
  of the plans' caps), Ctrl-C and errors; if the stop itself fails 3 times it says so loudly: run `make studio-stop`.
  `DRY=1` makes the watcher poll every 2 s.
- Never hand-chain plans with ad-hoc stop scripts on the Studio, and never kill a running script that holds a
  `Studio().stop()` (its EXIT trap or next line fires a real stop): use `PLAN=a,b` and the same-id resume.
- Plans and what each step answers: [plans/backends.md](plans/backends.md) (was GPU session #3, run 2026-10-08),
  [plans/quant-cache.md](plans/quant-cache.md) (GPU session #4), [plans/int4.md](plans/int4.md) (GPU session #4c), [plans/validate-u.md](plans/validate-u.md) (GPU sessions #4d, #4e = plan validate-chunk; #7a = plan validate-vllm, another engine, own venv: §5), multi-LoRA `lora-preflight` + `lora-r*-n*-*` (GPU session #6a–#6f:
  the preflight writes `lora-base.json`, FP8 or a bf16 fallback, that the later LoRA plans of the same ID read; see
  the plan headers; vLLM: `lora-vllm-preflight` + `lora-cap-vllm` (#14a / #14b), adapters by model name, note 08 §6). Time budget: the driver checks
  `SESSION_DEADLINE` before long steps and skips one that no longer fits.
- **Final configuration, 1×L4 (plans `final-l4-sglang` 12a + `final-l4-vllm` 12b):** each engine's best config at its own two capacity
  edges (SGLang U 260 / 560, vLLM U 320 / 615), every level run 3 times with other request streams (`VALIDATE_REPEATS`
  `{"levels": [...], "seeds": [1, 2, 3]}`, files `levels/rep<seed>_U=<n>.*`, one engine start, levels ascending, deadline-aware:
  no repeat starts that would not fit, status `ok-partial`). The report ("Final configuration") gives mean ± sd, min / max per level and
  tier, mean ± sd per class (chat / rag / code), and the verdict per tier: the capacity edge **holds** when mean − sd >= 0.90 (a single
  repeat is judged on its mean and marked). ~1.4 h ≈ 1.1 credits per plan; both in ONE start (~2.9 h ≈ 2.3 credits, run it only after the
  owner says so): `make session VENDOR=lightning PLAN=final-l4-sglang,final-l4-vllm SESSION_NO=12a,12b`. Rehearse: `make dry PLAN=final-l4-sglang SESSION_NO=12a ID=fa`.
- Order of work: prepare on CPU, `make dry`, then the real start. If the driver fails, read the log, fix on
  CPU, and re-launch with the same `--id` (finished steps are skipped).
- Old command → new verb: `gpu_session_watch.py --session 4` → `cli.py session --plan quant-cache --session 4`;
  `studio.py status|stop` → `cli.py status|stop` (`make studio-*` stay); `app.py::session|score` → `cli.py session|score`.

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
| vLLM venv (plan `validate-vllm`, #7a) | **archive only**: `~/cache/vllm-venv.tar.zst`, built once on the Studio CPU (~15 min): `ssh inference-devbox-gcp 'cd llm-serving-bench && git pull --ff-only && ENGINE=vllm SLIM=1 bash scripts/vendors/lightning/setup_studio.sh'` (vllm 0.30.0, torch 2.13.0; staged to `/tmp/venvs/vllm`; without it that plan's validate step stops at once, the rest of the chain is not affected) |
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
| Missing random LoRAs | `scripts/data/make_random_lora.py` | seconds |
| Studio lost entirely | §4 (fresh install ~15 min on free CPU) | ~20 min |

Rules: after installs → `uv cache clean` (setup does it) · delete a model as soon as it is out of the plan ·
`SLIM=1` when re-running setup · one Studio only.
