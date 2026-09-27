# Runbook — GPU sessions on Lightning: where, how much, how

How a GPU session runs, what it costs, and where things are stored. Why: [ADR-0002](../adr/0002-work-mode-studio-cpu-then-gpu-explore-first.md);
lessons behind each step: [note 01](../notes/01-environment-setup.md).

## 1. Machines and prices
Budget: **30 free credits** (org pool). A Studio is bound to one cloud; scripts are cloud-agnostic.

| Studio | Cloud | Use |
|---|---|---|
| `inference-devbox-gcp` | GCP | **default**: L4 0.79/h, 2×L4 2.37/h |
| `inference-devbox` | AWS | fallback; CPU-4 is free (L4 1.68/h) |

Prices (credits/h, on-demand, API 2026-09-27):

| GPU | AWS | GCP | Other clusters (Studios untested) |
|---|---|---|---|
| CPU-4 | 0.44 → free | 0.33 (check Activity) | — |
| T4 | 0.55 | 0.69 | — |
| **L4 24 GB** | 1.68 | **0.79** | — |
| **2×L4** | — | **2.37** | — |
| 4×L4 | 5.31 | 4.78 | — |
| L40S 48 GB | 3.54 | — | Vultr 1.67 · Nebius 2.14 |
| A100 80 GB | — | 5.68 | Lambda 2.19 · Vultr 2.40 |
| H100 80 GB | — | 12.34 | **VoltagePark 1.99** · Lambda 4.68 |

Value per credit (datasheet): decode ∝ bandwidth/price → L4-GCP 380, L40S-Vultr 517, H100-VP 1683 GB/s per credit·h.
Plan: L4-GCP for dev/explore/most runs · 2×L4-GCP for multi-backend and P/D · H100-VoltagePark for report runs +
hardware comparison, *if* Studios work there.

## 2. Cost rules
- **Stop the Studio at the end of every session.** No interruptible/spot machines for benchmarks.
- GPU run expected > 20 min → state the estimate and ask first.
- Log every session in [compute-log.md](../compute-log.md) (credits from Lightning UI → Activity).
- Free-tier Studios restart every 4 h → scripts resumable, results written incrementally.

## 3. The session
```bash
# laptop — S = --studio inference-devbox-gcp (or omit for the AWS default)
python scripts/studio.py --studio inference-devbox-gcp start --machine CPU     # prepare: free/cheap
ssh -A inference-devbox-gcp                                                     # git pull, edit, setup_studio.sh
python scripts/studio.py --studio inference-devbox-gcp stop                     # flush disk (~8 min) if big files changed
python scripts/studio.py --studio inference-devbox-gcp start --machine L4       # GPU billing starts
ssh inference-devbox-gcp 'cd ~/llm-serving-bench && tmux new -d -s run "bash scripts/smoke_test.sh 2>&1 | tee ~/run.log"'
# …wait for the batch; copy results/ back (scp) or commit from the Studio (ssh -A for GitHub)
python scripts/studio.py --studio inference-devbox-gcp stop                     # ALWAYS
```
- The GPU-side scripts stage the venv (`stage_env.sh`) and run a **preflight** that aborts in seconds if the env is broken.
- If something fails: fix on CPU, not on the GPU clock.

## 4. New Studio from scratch
```bash
python scripts/studio.py --studio <name> create --cloud GCP
python scripts/studio.py --studio <name> start --machine CPU
set -a; source <(grep -E '^LIGHTNING_(USER_ID|API_KEY)=' .env); set +a       # personal key for ssh-gen
.venv/bin/lightning ssh configure --name <name> --teamspace hoangphu7122002ai/inference-optimization-project
ssh -A <name> 'ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts; git clone git@github.com:hoangphu7122002/llm-serving-bench.git'
ssh <name> 'cd llm-serving-bench && MODELS=Qwen/Qwen2.5-0.5B-Instruct bash scripts/setup_studio.sh'
```

## 5. What is stored where
| Item | Where |
|---|---|
| Code, scripts, configs, docs, small results | GitHub (`results/`) |
| Secrets | `.env` (git-ignored) / platform secrets; read via `os.environ`, never printed |
| SGLang venv + archive | Studio disk `~/venvs/sglang`, `~/cache/sglang-venv.tar.zst`; staged to `/tmp` on GPU |
| Model weights | Studio disk `~/models/` — re-downloadable, never committed |
| TRT-LLM engines | rebuilt by script (tied to GPU + TRT-LLM version), never committed |
| Large logs / profiles | private HF dataset repo or Drive, never committed |
