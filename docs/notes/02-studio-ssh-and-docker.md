# 02 — Studio over SSH, and Docker works (on CPU)

*2026-09-26 · Studio `inference-devbox` on free CPU-4*

## SSH setup (one-time, laptop)
```bash
# personal key needed: the ssh-gen endpoint returns 401 for the project key
set -a; source <(grep -E '^LIGHTNING_(USER_ID|API_KEY)=' .env); set +a
.venv/bin/lightning ssh configure --name inference-devbox \
  --teamspace hoangphu7122002ai/inference-optimization-project
ssh inference-devbox            # adds Host entry + ~/.ssh/lightning_rsa
```
Gotcha: on failure the CLI prints the key inside the error URL — redact output when scripting it.

## What the Studio has (CPU-4)
- 4 vCPU, 15 GiB RAM, 387 GB persistent disk at `/teamspace/studios/this_studio` (~ home).
- Python 3.12.3 (`python3`, no `python`), `uv` preinstalled, no conda.
- **Docker 28.0.1 works** — `docker run hello-world` OK.
- Runtimes on CPU: only `runc` (no `nvidia`) — expected without a GPU.

## Still open → S1 on T4
- Does `docker run --gpus all nvidia/cuda:… nvidia-smi` work on a GPU machine? If yes, Triton + TRT-LLM
  containers run on Lightning and RunPod is not needed.

## SGLang install (`scripts/setup_studio.sh`, on CPU-4 — no GPU needed)
- Result: **sglang 0.5.20, torch 2.13.0+cu130 (CUDA 13.0)**, models in `~/models/` (0.5B 952 MB, 1.5B 2.9 GB).
- Cost: ~19 min on CPU-4 → billed 0.12, waived to **0.00** (free tier; shown as "Studio credits saved").
- Gotcha 1: sglang 0.5.20 pins `cuda-tile==1.6.0rc5`, a pre-release published as sdist only →
  `uv pip install` needs `--prerelease=allow` (`if-necessary` is not enough).
- Gotcha 2: `hf download REPO --include a b c` treats `b c` as FILENAMES and silently ignores `--include`
  → only tiny files download. Repeat the flag: `--include a --include b`.

## Risks to check first thing in S1
- torch **cu130** wheels need a recent NVIDIA driver (CUDA 13 → driver ≥ 580). Check `nvidia-smi` on the GPU
  machine before anything else; if too old, pin an older sglang/torch build.
- T4 is sm75 (Turing): recent SGLang kernels may not support it. If the T4 smoke test fails on kernels,
  do the smoke test on L4 instead (~0.3 credit for 10 min).
