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
- Every run records its command, resolved config, metadata and logs automatically — see [structure §4](../reference/structure.md).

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
