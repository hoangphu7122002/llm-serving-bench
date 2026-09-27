# Compute Strategy — Lightning Studio (CPU ⇄ GPU), RunPod

> Where things run and how code/results move between machines. See [ADR-0003](adr/0003-develop-on-studio-cpu-switch-to-gpu.md).

---

## 0. Where Claude and the code live
Claude Code runs **inside the Lightning Studio** (VS Code Remote-SSH), so edits and runs happen on the target
machine — see [ADR-0003](adr/0003-develop-on-studio-cpu-switch-to-gpu.md). The laptop keeps `scripts/studio.py`
for start/stop/status and CPU-only work (trace analysis).

**Machine rule:** code, install, download on **CPU-4 (free)** → `switch` to T4/L4 only to run a prepared batch → switch back.

## 1. Phase A — Lightning AI (free credits, primary for now)
- Budget: **30 free credits** (confirmed 2026-09-26; monthly credits may not roll over). Automation uses a budget-capped project key — see [ADR-0002](adr/0002-project-key-for-automation.md).
- Prices (credits/h, on-demand, queried via API 2026-09-26): **CPU-4 free** (Default Studio) · CPU-2 0.29 ·
  **T4 0.55** · **L4 1.68** · 4×L4 5.31 (no 2×L4 option). → 30 credits ≈ **18 L4-hours**. Budget split: [roadmap.md](roadmap.md).
- Credits sit in the org pool ("Unallocated"); whether the teamspace draws from it is confirmed by the first T4 start.
- GPU: **L4 24 GB** (Ada architecture, supports FP8).
  L4 memory bandwidth is much lower than an RTX 4090, so decode will be slower; this is acceptable and makes
  memory-bound behavior easy to observe. Always record the hardware in results.
- **Do not use interruptible/spot machines for benchmarks.** Use them only for downloads or light dev work.
- Free-tier Studios **restart every 4 hours** → keep runs short, write results incrementally, commit and push often.
- **Open question to verify in the first session:** can a Lightning Studio run Docker / NVIDIA NGC containers?
  - If yes: Triton + TensorRT-LLM can also run on Lightning.
  - If no: use pip-installable stacks on Lightning (SGLang, TensorRT-LLM via pip) and move Triton to Phase B.

## 1b. Multi-cloud prices (queried via API 2026-09-27, credits/h, on-demand)
A Studio is bound to one cloud; each cloud needs its own Studio + setup (scripts are cloud-agnostic).

| GPU | AWS (`inference-devbox`) | **GCP** (`inference-devbox-gcp`) | Other clusters |
|---|---|---|---|
| CPU-4 | 0.44 → **free** | 0.33 (free? check Activity) | — |
| T4 | 0.55 | 0.69 | — |
| **L4** | 1.68 | **0.79** | — |
| **2×L4** | — | **2.37** | — |
| 4×L4 | 5.31 | 4.78 | — |
| L40S 48 GB | 3.54 | — | Vultr 1.67 · Nebius 2.14 |
| A100 80 GB | — | 5.68 | Lambda 2.19 · Vultr 2.40 |
| H100 80 GB | — | 12.34 | **VoltagePark 1.99** (2× 3.98) · Lambda 4.68 · Nebius 5.68 |

Value per credit (datasheet): decode ∝ bandwidth/price → L4-GCP 380, L40S-Vultr 517, H100-VP 1683 GB/s per credit·h;
prefill ∝ TFLOPS/price → 153 / 217 / 497. Plan: **L4-GCP** for dev/explore/most runs, **2×L4-GCP** for multi-backend
and P/D, **H100-VoltagePark** for 7B report + hardware comparison — *if* Studios work there (untested).
Model for environment bring-up: the lightest one (Qwen2.5-0.5B); model family decision (Qwen3 dense) pending.

## 2. Phase B — RunPod (only if needed, small budget ~$10)
- RTX 4090 24 GB on Community Cloud (~$0.34/h). Pods run a chosen Docker image directly
  (e.g. the Triton image bundled with TensorRT-LLM, tag pattern `xx.xx-trtllm-python-py3`, or `lmsysorg/sglang`).
- Use for: Triton experiments if Lightning cannot run containers; a few reference runs on a faster GPU.
- Optional later: 2×GPU or 1×H100 on Vast.ai (verified hosts) for a disaggregation or comparison run.

### Cost rules (Claude Code must follow)
- Remind the user to **stop the Studio/Pod** at the end of each session.
- Before starting any run expected to take > 20 minutes of GPU time, state the estimated duration and ask for confirmation.
- Keep a simple log in [`docs/compute-log.md`](compute-log.md): date, platform, GPU, hours, credits/cost, what was done.

---

## 3. Workflow: local repo ⇄ GitHub ⇄ GPU machine

```
Local machine (VS Code + Claude Code) ──push──▶ GitHub ◀──pull/push── Lightning Studio / RunPod pod
        write code & scripts                    source of truth          run experiments
```

- GitHub is the single source of truth. GPU machines are disposable.
- On a new machine: `git clone` → `make gpu-setup` (planned) → run experiments → commit `results/` → push.
- **Never commit** model weights, TensorRT engines, HF cache, large logs, or secrets.
- Secrets (`HF_TOKEN`, `GITHUB_TOKEN`) go in platform environment variables/secrets or a local `.env` (git-ignored).
  Read them with `os.environ`. Never hardcode or print tokens.
- Use `tmux` for long runs on remote machines.

### What is stored where
| Item | Where |
|---|---|
| Code, scripts, configs, docs | GitHub |
| Small results (CSV/JSON, plots) | GitHub, `results/` |
| Model weights | Not stored — re-download from Hugging Face (only `*.safetensors`, `*.json`, tokenizer files) |
| TensorRT(-LLM) engines | Not stored — rebuilt by script (engines are tied to GPU type and TRT-LLM version). If a build becomes slow, optionally push to a **private** HF repo named by GPU + version |
| Large logs / profiles | Private HF dataset repo or Google Drive via `rclone` |

---
