# 03 — S1 smoke test: six failures, and what the Studio disk really is

*2026-09-26 · afternoon: L4 ×4 + T4 ×1 (~0.9 credit) failing; evening: L4 ~20 min (~0.55 credit) → **passed***

## Confirmed
- NVIDIA driver on L4/T4 is new enough for torch **cu130** (CUDA 13).
- **`docker run --gpus all` works** on the GPU Studio → Triton + TRT-LLM containers can run on Lightning; RunPod
  is not needed for them.
- Docker images do **not** survive a machine switch (pulled on CPU, gone on L4) → pull on the GPU machine, or accept it.

## The failures, in order
| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | server dies: `deep_ep … check_nccl_so … FileNotFoundError: '(deleted)'` | `sgl-deep-ep` (MoE expert-parallel) NCCL self-check parses `/proc/self/maps`; the Studio filesystem shows the mmapped libnccl as `(deleted)` | uninstall `sgl-deep-ep` — SGLang catches its `ImportError` |
| 2 | Triton `gcc … cuda_utils.c` fails at server start | system `/usr/bin/python3.12` has no `Python.h` | venv on **uv-managed CPython** (ships headers) |
| 3 | `uv venv` "directory already exists"; torch install "No such file" | `rm -rf` leaves an empty dir on the synced FS; hardlinks from uv cache fail | `uv venv --clear`, `UV_LINK_MODE=copy`, python in `~/.uv/python` (persistent) |
| 4 | on L4: `No module named 're'` (stdlib!); later the venv archive missing | venv created ~3 min before the switch — not yet synced to the new machine | wait before switching; **preflight** check aborts early |
| 5 | FlashInfer JIT: `FileNotFoundError: 'ninja'` | we call the venv's python directly, so its `bin/` (ninja) isn't on PATH | prepend venv `bin/` to PATH. GPU machines ship `/usr/local/cuda-13.0/bin/nvcc` (CPU machines don't) |
| 6 | `SERVER_ARGS=""` still used the default args | bash `${VAR:-x}` treats empty as unset | use `${VAR-x}` |

## What the Studio disk is
`/teamspace/studios/this_studio` is a `lightning` FUSE filesystem, synced between machines and fetched lazily:
- Files written just before a switch may be missing on the new machine for a while.
- On a fresh machine, the first read of many small files is slow: preflight imports of the 70k-file venv took
  **~4.5 min on T4**.
- `/` and `/tmp` are local overlay disk (354 GB free), fast but lost on switch.

## Resulting setup (fast GPU start)
1. On CPU (free): `scripts/setup_studio.sh` builds the venv and packs it into `~/cache/sglang-venv.tar.zst` (3.5 GB).
2. On GPU: `scripts/stage_env.sh` extracts it to `/tmp/venvs/sglang` — **27 s on a fresh L4**; preflight then takes
   25 s (vs 4.5 min importing straight from the synced disk).
3. `scripts/smoke_test.sh` stages automatically, then runs **preflight** (stdlib, Python.h, CUDA matmul, Triton JIT,
   sglang scheduler import) before launching anything. `PREFLIGHT_ONLY=1` = cheap env check.
4. After writing big files on CPU, wait **≥ 15–20 min** before switching (archive written 2 min before a switch was
   missing on L4; after a stop/start hours later it was there).

## Lesson
Validate the environment on the **cheapest GPU** (T4, 0.55/h) with a fail-fast check; spend L4 time only on runs.

## First numbers (explore, Qwen2.5-0.5B, L4, random-ids 512 in / 128 out, 50 prompts)
Results: `results/explore/20260926-1436_smoke_NVIDIA-L4/` (Triton attention backend).

| | concurrency 1 | concurrency 16 |
|---|---|---|
| median TTFT | 18 ms | 55 ms (p90 1079 ms) |
| median TPOT | 4.6 ms | 5.3 ms |
| output tok/s | 211 | 1661 (×7.9) |

- **Decode is memory-bound:** 16× the batch → ×7.9 throughput for only +15 % TPOT; one weight read serves 16 requests.
- **TTFT tail at c=16** (~1 s p90): the 16 prefills arrive together and queue — first hint of prefill/decode
  interference (E3) and what chunked prefill (E4) targets.
- A second Triton run (`…-1440…`, c=16) gave 2003 tok/s — run-to-run variance is large on 50 prompts; report runs
  need warm-up + repeats (ADR-0004).

## Attention backends on the Studio
- `--attention-backend triton --sampling-backend pytorch` — works, no compilation step. Current smoke default.
- **FlashInfer** (SGLang's default) — works too (`…-1442…`), but the first start JIT-compiles kernels: server ready
  after ~67 s, first requests ~80 s more. Throughput in that run (607 tok/s) is polluted by compilation. Compiled
  kernels are cached under `~/.cache/sglang` (persistent) — verify the cache is reused on the next machine.
- Decision pending: which backend for report runs (FlashInfer is the "real" default; needs a warm cache).
