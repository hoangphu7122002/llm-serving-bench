# Runbook: the shared 2× L40S lab box

2× L40S 46 GB, PCIe only (`nvidia-smi topo -m`: PHB, no NVLink), reached as `ssh l40s` (Tailscale). **Shared** with
other projects (law-rag, datamate) that log in as the same Unix user. No cost, but runs only when the box is idle.
Why and what to measure: [docs/research/l40s-box/research_report.md](../research/l40s-box/research_report.md).
Settings: [configs/backends/l40s-box.yaml](../../configs/backends/l40s-box.yaml). Code: `src/ops/box/cli.py`,
`src/cli/box_guard.py`, `src/measure/box_guard*.py`.

## Rules

- Write only inside `root` (`/home/app/phunguyen/triton`); create or kill only tmux sessions named `triton-*`.
- Engine venvs, uv python and caches live in `root/home` (HOME is overridden in every session); models go to the
  shared HF cache (`HF_HOME`, same as law-rag).
- Every GPU session needs the owner's word first (AGENTS.md) and a row in `docs/ops/compute-log.md`.
- **Resources first** (law-rag rule 2026-11-18: the box hung once on RAM; no swap, no earlyoom): `setup` and every
  session stop with exit 4 (`RUN/LOW_RESOURCES`) when available RAM < 24 GB or free disk < 25 GB, and run under
  `systemd-run --user --scope -p MemoryMax=32G` so an overrun kills our run, not the box. One heavy job at a time:
  one `setup` at a time, never next to another heavy law-rag job.
- A session never starts on a busy GPU: it waits up to `wait_timeout_s` for 30 s of idle on **the run's GPUs**
  (`--gpus`; each ≤ 5 %, ≤ 1 GiB, no compute app, no hidden memory) and host load < 50 % of cores, else exits 3 and
  leaves `RUN/NOT_IDLE`. The other GPU may hold a light neighbour (law-rag keeps embed + rerank on GPU 1, always).
- While it runs, a watcher samples the box every second (`RUN/box_guard.jsonl`); at the end `RUN/box_guard.json`
  says `clean` or `interference` (a process outside our tree on one of our GPUs, the other GPU > 50 % for 10 s,
  host load ≥ 80 % of cores for 10 s). **An `interference` run gives no number for the report**; rerun it.
- **Who says go:** the law-rag Claude session that runs the box messages `L40S_FREE gpus=<0|1|0,1> hours=<h>`;
  Triton answers `L40S_DONE` after each block. Two-GPU plans need GPU 1 empty, i.e. law-rag stopping embed +
  rerank: the owner's call, not a peer's.

## Order (each step only if the one before passed)

```bash
make box ARGS="setup"                     # once, CPU only: rsync code, uv sync, SGLang venv + models in root
make box ARGS="setup --engine vllm"       # vLLM venv (CPU, ~10 min)
make box ARGS="setup --engine trtllm"     # TRT-LLM pip wheel; OpenMPI unpacked from Ubuntu debs by a throwaway
                                          # docker container into root/home/sysroot (src/ops/box/mpi_sysroot.sh; no sudo)
make box ARGS="setup --engine lmcache"    # OPTIONAL, only for 42e: LMCache into the vLLM venv, every installed version
                                          # pinned, wheels only, fails soft (home/venvs/vllm/lmcache-setup.txt)
make box ARGS="check"                     # E0: driver, PCIe link, topology, P2P (topo -p2p r), one guard sample, versions
make box ARGS="session --plan l40s-box-parity --session 40a --gpus 0 --hours 1.2"   # E1 gate vs Modal run 10a
make box ARGS="pull --run <id>_session40a_l40s-box-parity"                          # back to results/runs/
make box ARGS="session --plan l40s-box-length --session 40b --gpus 0,1 --hours 3"   # E2 (after E1 passed)
make box ARGS="session --plan l40s-box-tp2 --session 40c --gpus 0,1 --hours 2"      # E3
make box ARGS="session --plan l40s-box-tp2-pcie --session 40i --gpus 0,1 --hours 1.5"  # E3b: all-reduce cost
                                          # (torchrun NCCL bench) + tp2 at U 1434 / 1702, custom all-reduce on vs off
make box ARGS="session --plan l40s-box-routing --session 43b --gpus 0,1 --hours 2.5"  # routing arms at U 2700 / 3223:
                                          # rr · sticky · length · sglang-ca (skipped without sglang_router);
                                          # per replica share / prefix hit / queue wait → balance vs reuse
make box ARGS="session --plan l40s-box-pd --session 40d --gpus 0,1 --hours 1.6"     # E4, only with time left
make box ARGS="session --plan l40s-box-side-channel --session 43a --gpus 0 --hours 1.75"  # seminar: prefix-cache TTFT
                                          # side channel (hit vs miss probes, U 0 / 700 / 1300) + vLLM cache_salt defence;
                                          # our own engine + synthetic token ids only
# other engines (Modal L40S: vLLM 10b and TRT-LLM 2048 30e hold U 1518, SGLang does not)
make box ARGS="session --plan l40s-box-parity-vllm --session 40e --gpus 0 --hours 1.2"     # E1v vs 9b / 10b
make box ARGS="session --plan l40s-box-parity-trtllm --session 40g --gpus 0 --hours 1.2"   # E1t vs 30e (smoke first)
make box ARGS="session --plan l40s-box-length-vllm --session 40f --gpus 0,1 --hours 3"     # E2v, after E1v
make box ARGS="session --plan l40s-box-length-trtllm --session 40h --gpus 0,1 --hours 3"   # E2t, after E1t
# slide claims, one GPU each, engine-args arms through dynamo-matrix → report/arm-compare.md (step arm-report)
make box ARGS="session --plan l40s-box-trtllm-tail-a --session 41a --gpus 0 --hours 2.2"  # TRT max_num_tokens 2048/1024/512
make box ARGS="session --plan l40s-box-trtllm-tail-b --session 41b --gpus 0 --hours 2.2"  # 2048/4096/2048 no chunking
make box ARGS="session --plan l40s-box-prefix-sglang-a --session 41c --gpus 0 --hours 1.7"  # radix on/off, U 1350, 3 seeds
make box ARGS="session --plan l40s-box-prefix-sglang-b --session 41d --gpus 0 --hours 1.7"  # same at U 1434
make box ARGS="session --plan l40s-box-prefix-vllm-a --session 41e --gpus 0 --hours 1.9"    # vLLM prefix on/off, U 1350
make box ARGS="session --plan l40s-box-prefix-vllm-b --session 41f --gpus 0 --hours 1.9"    # same at U 1434
make box ARGS="setup --model Qwen/Qwen3-4B-Instruct-2507"   # once, CPU: the bf16 checkpoint (~8 GB) for 41g; ASK first
make box ARGS="session --plan l40s-box-kv-dtype --session 41g --gpus 0 --hours 2.4"         # weights x KV dtype, 4 arms
# KV offload, scaled to the box RAM (GPU pool capped at 40k tokens, host 4x it; one at a time, never in parallel)
make box ARGS="session --plan l40s-box-hicache-radix --session 42a --gpus 0 --hours 2"   # SGLang radix only, U 520, 3 seeds
make box ARGS="session --plan l40s-box-hicache-12 --session 42b --gpus 0 --hours 2"      # + HiCache 12 GB (memory_gb 24)
# vLLM: same 40k-token GPU pool, 11 GiB CPU tier, U 520, 3 seeds, ~1.8 h each
make box ARGS="session --plan l40s-box-vllm-offload-base --session 42c --gpus 0 --hours 2"      # GPU prefix cache only
make box ARGS="session --plan l40s-box-vllm-offload-native --session 42d --gpus 0 --hours 2"    # + native CPU tier
make box ARGS="session --plan l40s-box-vllm-offload-nopc --session 42f --gpus 0 --hours 2"      # vendor baseline
make box ARGS="session --plan l40s-box-vllm-offload-lmcache --session 42e --gpus 0 --hours 2"   # optional, after setup
make box ARGS="status"                    # GPU use + our tmux sessions
make box ARGS="stop --name triton-<plan>-<id>"
make box ARGS="-n session --plan … --session …"   # print the commands, run nothing
make box ARGS="session --plan … --session … --dry-run"   # fake engine ON the box: no GPU, no gate
```

Rehearse on the laptop first: `make dry PLAN=l40s-box-parity SESSION_NO=40a`.

## Reading a box run

1. `RUN/box_guard.json` → `clean`? Otherwise stop here.
2. `RUN/noise.jsonl` / report noise label → `clean`? (throttling, busy at start; measure/noise.py)
3. E1: standard attainment at U = 1350 and 1434 within ±0.02 of Modal (0.982 at 1350; 1434 = 10a's edge), idle TPOT
   and prefill speed within 10 %. Pass → E2-E4 may enter the report as "2× L40S, lab box, PCIe".
4. Push the run to the HF runs repo from the laptop (`make runs-push SESSION=…`); the box has no HF token.

## Known limits

- PCIe only, no NVLink, and **no P2P** (`nvidia-smi topo -p2p r` = NS, checked 2026-11-27): TP all-reduce and the PD
  KV hop go through host memory, so E3 / E4 are expected to lose more than the research report assumed.
- 62 GB host RAM, 84 GB free disk (shared): one venv per engine, no venv archives. A host KV tier only scaled down
  (≤ 12 GB, plans 42*): a plan that pins host RAM states `memory_gb:` (its whole budget, GiB); `make box` then needs that
  much available before the gate and runs the session under `MemoryMax=<memory_gb>G`. Never two of them at once.
- `utilization.gpu` is a coarse time fraction (nvidia-smi samples 1/6–1 s); the gate needs 30 s of it.
- A neighbour can start between the gate and our engine start: the watcher catches it, the run is marked.
