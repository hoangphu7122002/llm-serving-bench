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
- A session never starts on a busy box: it waits up to `wait_timeout_s` for 30 s of idle (every GPU ≤ 5 %, ≤ 1 GiB,
  no compute app, no hidden memory, host load < 50 % of cores), else exits 3 and leaves `RUN/NOT_IDLE`.
- While it runs, a watcher samples the box every second (`RUN/box_guard.jsonl`); at the end `RUN/box_guard.json`
  says `clean` or `interference` (a process outside our tree on any GPU, the other GPU > 50 % for 10 s, host load ≥
  80 % of cores for 10 s). **An `interference` run gives no number for the report**; rerun it.

## Order (each step only if the one before passed)

```bash
make box ARGS="setup"                     # once, CPU only: rsync code, uv sync, SGLang venv + models in root
make box ARGS="setup --engine vllm"       # only if a vLLM plan is added
make box ARGS="check"                     # E0: driver, PCIe link, topology, P2P (topo -p2p r), one guard sample, versions
make box ARGS="session --plan l40s-box-parity --session 40a --gpus 0 --hours 1.2"   # E1 gate vs Modal run 10a
make box ARGS="pull --run <id>_session40a_l40s-box-parity"                          # back to results/runs/
make box ARGS="session --plan l40s-box-length --session 40b --gpus 0,1 --hours 3"   # E2 (after E1 passed)
make box ARGS="session --plan l40s-box-tp2 --session 40c --gpus 0,1 --hours 2"      # E3
make box ARGS="session --plan l40s-box-pd --session 40d --gpus 0,1 --hours 1.6"     # E4, only with time left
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

- PCIe only, no NVLink: TP and PD pay for it; results are not those of an NVLink server.
- `utilization.gpu` is a coarse time fraction (nvidia-smi samples 1/6–1 s); the gate needs 30 s of it.
- A neighbour can start between the gate and our engine start: the watcher catches it, the run is marked.
