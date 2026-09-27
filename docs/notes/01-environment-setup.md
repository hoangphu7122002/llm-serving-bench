# 01 — Environment setup: Lightning Studios, SGLang, and what went wrong

*2026-09-26 → 27 · merged from the first four session notes. Procedure: [runbook-gpu-session.md](../runbooks/runbook-gpu-session.md).*

## 1. Lightning account and keys
- Teamspace `inference-optimization-project` owns the Studios and spends the org's **30 free credits**
  (org pool; the teamspace draws from it without allocating).
- **Studio** = persistent disk + a switchable machine (CPU ⇄ GPU). Pay only while running.
  We have two: `inference-devbox` (AWS, free CPU) and **`inference-devbox-gcp`** (GCP, default GPU: L4 at 0.79/h).
- **Personal key** (`LIGHTNING_USER_ID` + `LIGHTNING_API_KEY`) = the user, full account access.
  **Project key** (`sk-…`, org → API keys) = teamspace-scoped robot with optional budget; works **alone** (adding the
  user id makes auth fail). It also opens Lightning's paid Model API — we never use that. See [ADR-0001](../adr/0001-project-key-for-automation.md).
- SSH setup needs the **personal** key (`lightning ssh configure` returns 401 with the project key, and prints the key
  in the error URL — redact output).

## 2. What a Studio machine has
- CPU-4: 4 vCPU, 15 GiB RAM, ~380 GB disk. Python 3.12.3 (`python3`), `uv`, Docker 28 (runc only). No CUDA toolkit.
- GPU machines additionally have the NVIDIA driver (580, CUDA 13) and `/usr/local/cuda-13.0/bin/nvcc`.
- **`docker run --gpus all` works** on GPU machines (AWS and GCP) → Triton + TRT-LLM containers run on Lightning.
- Docker images do **not** survive a machine switch.

## 3. The Studio disk (the root cause of most trouble)
`/teamspace/studios/this_studio` (= `$HOME`) is a `lightning` FUSE filesystem, synced between machines and fetched lazily:
- Files written just before a switch can be missing on the new machine (a venv made 3 min before a switch lacked `re`).
  **Stop → start** is the reliable flush (stop takes ~8 min on GCP); otherwise wait ≥ 15–20 min.
- First read of many small files on a fresh machine is slow: importing the 70k-file venv took ~4.5 min on T4.
- `/` and `/tmp` are local overlay disk: fast, lost on switch.

→ Fix: `setup_studio.sh` packs the venv into `~/cache/sglang-venv.tar.zst` (3.5 GB); `stage_env.sh` extracts it to
`/tmp/venvs/sglang` on the GPU machine (27–59 s). Preflight then takes 25–50 s.

## 4. Failures hit and their fixes
| # | Symptom | Cause | Fix (in the scripts now) |
|---|---|---|---|
| 1 | `uv pip install sglang==0.5.20` unsatisfiable | pins `cuda-tile==1.6.0rc5` (sdist-only pre-release) | `--prerelease=allow` |
| 2 | model dirs only 9.5 MB | `hf download --include a b c` treats `b c` as FILENAMES | repeat `--include` per pattern |
| 3 | server dies in `deep_ep … check_nccl_so … '(deleted)'` | `sgl-deep-ep` NCCL self-check misreads `/proc/self/maps` on the FUSE disk | uninstall `sgl-deep-ep` (SGLang catches the `ImportError`) |
| 4 | Triton `gcc … cuda_utils.c` fails | system python has no `Python.h` | venv on uv-managed CPython in `~/.uv/python` |
| 5 | `uv venv` "already exists"; torch "No such file" | `rm -rf` leaves empty dir; hardlinks from uv cache fail | `--clear`, `UV_LINK_MODE=copy` |
| 6 | stdlib / archive missing on the GPU machine | disk sync lag after switch | stop → start; preflight aborts early |
| 7 | FlashInfer JIT: no `ninja` | venv `bin/` not on PATH (python called directly) | prepend venv `bin/` to PATH |
| 8 | `SERVER_ARGS=""` ignored | bash `${VAR:-x}` treats empty as unset | `${VAR-x}` |

Lesson: validate on the cheapest GPU with a fail-fast preflight; spend L4 time only on runs.

## 5. First numbers (explore — Qwen2.5-0.5B, random-ids 512 in / 128 out, 50 prompts, Triton attention backend)
| | AWS L4 c=1 | AWS L4 c=16 | GCP L4 c=1 | GCP L4 c=16 |
|---|---|---|---|---|
| median TTFT | 18 ms | 55 ms (p90 1079) | 25 ms | 96 ms |
| median TPOT | 4.6 ms | 5.3 ms | 4.7 ms | 5.4 ms |
| output tok/s | 211 | 1661 (rerun 2003) | 207 | 1376 |

- **Decode is memory-bound:** 16× batch → ~×7–8 throughput for +15 % TPOT (one weight read serves the whole batch).
- **TTFT tail at c=16:** 16 prefills arrive together and queue → prefill/decode interference (E3), chunked prefill (E4).
- Same GPU behaviour on both clouds; c=16 throughput varies run to run → report runs need warm-up + repeats.
- Results: `results/explore/20260926-*` (AWS); `…/20260927-0345_smoke_NVIDIA-L4/` still on the GCP Studio disk.

## 6. Attention backends
- `--attention-backend triton --sampling-backend pytorch`: no compilation, current smoke default.
- **FlashInfer** (SGLang default): works; first start JIT-compiles (~2.5 min), cached in `~/.cache/sglang`.
  Which one for report runs — decide in P2.
