"""Box vendor CLI — the shared 2× L40S lab box (ssh + rsync + tmux), same verbs as the Lightning / Modal CLIs.

    python src/ops/box/cli.py setup [--engine sglang|vllm|trtllm]  uv env, engine venv, model in `root` (CPU)
                              [--model REPO …]                also fetch REPO (bf16 checkpoint; > 5 GB: ask)
    python src/ops/box/cli.py setup --engine lmcache          optional LMCache into the vLLM venv (fails soft)
    python src/ops/box/cli.py check                           GPUs, topology + P2P, driver, guard sample
    python src/ops/box/cli.py push                            rsync the code into `root` (no data, runs, .env)
    python src/ops/box/cli.py session --plan P --session N [--id ID] [--hours H] [--gpus 0|0,1] [--dry-run]
    python src/ops/box/cli.py status                          GPU memory / use + our tmux sessions
    python src/ops/box/cli.py stop --name triton-…            kill ONE of our tmux sessions
    python src/ops/box/cli.py pull --run <run name>           copy results/runs/<run name>/ back
    python src/ops/box/cli.py score …                         CPU scoring, as Modal does it (delegates)

Settings: configs/backends/<backend>.yaml (default l40s-box). Shared-box rules: only `root` and tmux
sessions named `tmux_prefix*` are created or killed; a session waits for an idle box (cli.box_guard wait,
exit 3 = not idle in time, nothing run), is watched while it runs, and ends with RUN/box_guard.json
(clean / interference). A plan that pins host RAM (KV offload) states `memory_gb: N`: the session then
needs N GiB available before the gate and runs under MemoryMax=NG (never looser than the backend's floor
and cap). `-n` prints
the commands instead of running them. A real session uses the box's GPUs: ask the owner first (AGENTS.md).
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
BACKENDS = ROOT / "configs" / "backends"
NEVER_PUSH = (".env", ".modal.toml")  # secrets never leave the laptop, even if one were tracked by mistake


def load_backend(name: str) -> dict:
    path = BACKENDS / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no backend file {path}")
    return yaml.safe_load(path.read_text())


def run_name(plan: str, session_no: str, run_id: str) -> str:
    return f"{run_id}_session{session_no}_{plan}"


def pick_gpus(spec: str, allowed: tuple[int, ...] = (0, 1)) -> list[int]:
    gpus = [int(g) for g in spec.split(",") if g.strip()]
    bad = [g for g in gpus if g not in allowed]
    if bad or not gpus:
        raise ValueError(f"gpus {spec!r}: allowed {list(allowed)}")
    return gpus


def ssh(cfg: dict, remote: str) -> list[str]:
    return ["ssh", cfg["ssh"], remote]


def push_files(tracked: list[str]) -> str:
    """The files `push` sends (rsync --files-from=-): exactly what git tracks — code, configs, the light run
    folders a plan reads (VALIDATE_FROM) — never data/, venvs, untracked heavy run files or a secret."""
    keep = [f for f in tracked if not any(Path(f).name.startswith(s) for s in NEVER_PUSH)]
    return "".join(f + "\n" for f in keep)


def tracked_files() -> list[str]:
    """Tracked files plus new not-ignored code (not yet committed); untracked run outputs and data stay
    home."""

    def ls(*flags: str) -> list[str]:
        cmd = ["git", "-C", str(ROOT), "ls-files", *flags]
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()

    new = [
        f for f in ls("--others", "--exclude-standard") if not f.startswith(("results/", "data/", ".venv"))
    ]
    return [f for f in ls() + new if (ROOT / f).exists()]  # a file deleted but not yet committed is skipped


def push_cmd(cfg: dict) -> list[str]:
    """rsync of the tracked files (stdin: push_files) into root; never deletes on the box."""
    return ["rsync", "-az", "--files-from=-", f"{ROOT}/", f"{cfg['ssh']}:{cfg['root']}/"]


def push_step(cfg: dict) -> tuple[list[str], str]:
    return push_cmd(cfg), push_files(tracked_files())


def corpus_dir() -> Path:
    """data/corpus (git-ignored; prompts of every load test): this checkout's, else the main worktree's."""
    own = ROOT / "data" / "corpus"
    if own.is_dir():
        return own
    common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    return (ROOT / common).resolve().parent / "data" / "corpus"


def corpus_cmd(cfg: dict) -> list[str]:
    """rsync of the prompt corpus (Modal mounts it; 2026-11-27 40a died on KeyError 'rag' without it)."""
    dst = f"{cfg['root']}/data/corpus/"
    mk = f"--rsync-path=mkdir -p {shlex.quote(dst)} && rsync"  # macOS openrsync has no --mkpath
    return ["rsync", "-az", mk, f"{corpus_dir()}/", f"{cfg['ssh']}:{dst}"]


def push_steps(cfg: dict) -> list[tuple[list[str], str | None]]:
    return [push_step(cfg), (corpus_cmd(cfg), None)]


def pull_cmd(cfg: dict, run: str) -> list[str]:
    local = ROOT / "results" / "runs" / run
    return ["rsync", "-az", f"{cfg['ssh']}:{cfg['root']}/results/runs/{run}/", f"{local}/"]


def _env_lines(cfg: dict) -> list[str]:
    root = cfg["root"]
    env = {
        "HOME": f"{root}/home",  # engine venvs (~/venvs/<engine>), uv python, caches: all inside our folder
        "UV_CACHE_DIR": f"{root}/.cache/uv",
        "PYTHONPATH": "src",
        "PYTHON_CMD": cfg["python"],
        "ENGINE_PYTHON_SGLANG": f"{root}/home/venvs/sglang/bin/python",
        "ENGINE_PYTHON_VLLM": f"{root}/home/venvs/vllm/bin/python",
        "ENGINE_PYTHON_TRTLLM": f"{root}/home/venvs/trtllm/bin/python",
        "BENCH_GPU": "L40S",
        "PUSH_EVERY_STEP": "0",  # results come back with `pull`; the box has no HF token
        **{k: str(v) for k, v in (cfg.get("env") or {}).items()},
    }
    return [*_path_line(cfg), *(f"export {k}={shlex.quote(v)}" for k, v in env.items())]


def _mpi_lines(cfg: dict) -> list[str]:
    """OpenMPI from the sysroot, TRT-LLM plans only (Debian UCX / hwloc must not shadow other wheels).
    Debian's layout relocates only with every OPAL_* dir set (box, 2026-11-27: mpi4py COMM_WORLD size 1)."""
    return [f"export {k}" for k in _mpi_env(sysroot(cfg))]


def _mpi_env(root: str) -> list[str]:
    lib = f"{root}/usr/lib/x86_64-linux-gnu"
    return [
        f'LD_LIBRARY_PATH="{lib}:${{LD_LIBRARY_PATH:-}}"',
        f'PATH="{root}/usr/bin:$PATH"',  # orted for the singleton MPI_Init
        f"OPAL_PREFIX={root}/usr",
        f"OPAL_SYSCONFDIR={root}/etc/openmpi",
        f"OPAL_PKGDATADIR={root}/usr/share/openmpi",
        f"OPAL_PKGLIBDIR={lib}/openmpi/lib/openmpi3",
        "OMPI_MCA_mtl=^psm",  # no InfiniPath library on the box
        # MPI_Comm_spawn (TRT-LLM's worker) hangs over the box's docker / tailscale NICs; one host -> loopback
        "OMPI_MCA_btl=self,vader,tcp",
        "OMPI_MCA_btl_tcp_if_include=lo",
        "OMPI_MCA_oob_tcp_if_include=lo",
    ]


def plan_needs_mpi(plan: str) -> bool:
    """True for a plan whose engine preset is TRT-LLM (plans live in configs/plans/<family>/<plan>.yaml)."""
    paths = sorted((ROOT / "configs" / "plans").glob(f"*/{plan}.yaml"))
    if not paths:
        raise FileNotFoundError(f"no plan {plan} under configs/plans/")
    params = (yaml.safe_load(paths[0].read_text()) or {}).get("params") or {}
    return str(params.get("VALIDATE_ENGINE", "")).startswith("trtllm")


def plan_memory_gb(plan: str) -> int | None:
    """The plan's top-level `memory_gb:` (GiB of host RAM its run may use; plans that pin a host KV pool),
    None = the backend's defaults. Same key as the Modal container RAM (src/ops/modal/cli.py)."""
    paths = sorted((ROOT / "configs" / "plans").glob(f"*/{plan}.yaml"))
    if not paths:
        raise FileNotFoundError(f"no plan {plan} under configs/plans/")
    value = (yaml.safe_load(paths[0].read_text()) or {}).get("memory_gb")
    return None if value is None else int(value)


def resource_check(cfg: dict, memory_gb: int | None = None) -> str:
    """Shell block: exit 4 (LOW_RESOURCES) when available RAM or free disk is under the backend's floor.
    A plan's `memory_gb` raises the RAM floor to its whole budget (never lowers it)."""
    r, disk_path = cfg["resources"], cfg["root"].rsplit("/", 1)[0]
    ram = max(int(r["min_ram_gb"]), memory_gb or 0)
    return (
        "{ avail=$(free -g | awk '/^Mem:/{print $7}'); "
        f"disk=$(df -BG --output=avail {disk_path} | tail -1 | tr -dc 0-9); "
        f'if [ "$avail" -ge {ram} ] && [ "$disk" -ge {r["min_disk_gb"]} ]; '
        'then echo "resources ok: ram ${avail}G disk ${disk}G"; '
        f'else echo "LOW_RESOURCES: ram ${{avail}}G disk ${{disk}}G '
        f'(need {ram} / {r["min_disk_gb"]})"; '
        "exit 4; fi; }"
    )


def _capped(cfg: dict, memory_gb: int | None = None) -> str:
    """systemd scope with the backend's MemoryMax, or the plan's `memory_gb` when that is tighter."""
    cap = cfg["resources"]["memory_max"]
    if memory_gb and memory_gb < int(str(cap).rstrip("G")):
        cap = f"{memory_gb}G"
    return f"systemd-run --user --scope -p MemoryMax={cap}"


def _path_line(cfg: dict) -> list[str]:
    """`export PATH=<cfg path>:$PATH` (uv of the box user), or nothing."""
    dirs = cfg.get("path") or []
    return [f"export PATH={':'.join(dirs)}:$PATH"] if dirs else []


def session_script(
    cfg: dict,
    plan: str,
    session_no: str,
    run_id: str,
    gpus: list[int],
    hours: float,
    commit: str,
    dirty: bool,
    dry: bool = False,
    backend: str = "l40s-box",
    mpi: bool = False,
    memory_gb: int | None = None,
) -> str:
    """The bash script one session runs on the box: gate → watch → plan driver → verdict."""
    run = run_name(plan, session_no, run_id)
    py = cfg["python"]
    g = ",".join(map(str, gpus))
    lines = [
        "#!/usr/bin/env bash",
        "set -u",
        f"cd {shlex.quote(cfg['root'])}",
        *_env_lines(cfg),
        *(_mpi_lines(cfg) if mpi else []),
        f'mkdir -p "$HOME" "$TMPDIR" 2>/dev/null; export SESSION_ID={run_id} SESSION_NO={session_no}',
        f"export SESSION_DIR=results/runs/{run} SESSION_LOG=results/runs/{run}/session.log",
        f"export CUDA_VISIBLE_DEVICES={g} BENCH_GIT_COMMIT={commit} BENCH_GIT_DIRTY={int(dirty)}",
        f"export SESSION_DEADLINE=$(( $(date +%s) + {int(hours * 3600)} ))",
        'mkdir -p "$SESSION_DIR"',
    ]
    if not dry:
        check = resource_check(cfg, memory_gb)
        lines.append(check.replace("exit 4", 'touch "$SESSION_DIR/LOW_RESOURCES"; exit 4'))
    if dry:
        lines += ["export DRY=1", f"bash scripts/ops/run_plan.sh {plan}; rc=$?"]
    else:
        lines += [
            f"{py} -m cli.box_guard wait --backend {backend} --gpus {g} 2>&1"
            ' | tee "$SESSION_DIR/box_wait.log"',  # the gate looks only at the run's GPUs
            'if [ "${PIPESTATUS[0]}" != 0 ]; then echo "box not idle in time" > "$SESSION_DIR/NOT_IDLE"; '
            "exit 3; fi",
            f'{py} -m cli.box_guard watch --root-pid $$ --out "$SESSION_DIR/box_guard.jsonl" & WATCH=$!',
            f"bash scripts/ops/run_plan.sh {plan}; rc=$?",
            'kill "$WATCH" 2>/dev/null; wait "$WATCH" 2>/dev/null',
            f'{py} -m cli.box_guard verdict --backend {backend} --samples "$SESSION_DIR/box_guard.jsonl"'
            f' --out "$SESSION_DIR/box_guard.json" --gpus {g}',
        ]
    lines.append("exit $rc")
    return "\n".join(lines) + "\n"


def script_path(cfg: dict, run_id: str) -> str:
    return f"{cfg['root']}/.box/session-{run_id}.sh"


def upload_cmd(cfg: dict, run_id: str) -> list[str]:
    """ssh that writes stdin (the session script) to script_path."""
    p = script_path(cfg, run_id)
    return ssh(cfg, f"mkdir -p {shlex.quote(str(Path(p).parent))} && cat > {shlex.quote(p)}")


def launch_cmd(cfg: dict, plan: str, run_id: str, memory_gb: int | None = None) -> list[str]:
    name = f"{cfg['tmux_prefix']}{plan}-{run_id}"
    script = script_path(cfg, run_id)
    log = f"{cfg['root']}/.box/session-{run_id}.log"
    run = f"{_capped(cfg, memory_gb)} bash {script} > {log} 2>&1"  # an overrun kills our run, not the box
    return ssh(cfg, f"tmux new-session -d -s {name} {shlex.quote(run)}")


def stop_cmd(cfg: dict, name: str) -> list[str]:
    if not name.startswith(cfg["tmux_prefix"]):
        raise ValueError(f"{name!r} is not ours (prefix {cfg['tmux_prefix']!r}): never touched")
    return ssh(cfg, f"tmux kill-session -t {shlex.quote(name)}")


def status_cmd(cfg: dict) -> list[str]:
    return ssh(cfg, "nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv; "
                    f"tmux ls 2>/dev/null | grep '^{cfg['tmux_prefix']}' "
                    f"|| echo 'no {cfg['tmux_prefix']}* sessions'")  # fmt: skip


def check_cmd(cfg: dict, backend: str) -> list[str]:
    root = cfg["root"]
    return ssh(cfg, " ; ".join([
        "nvidia-smi --query-gpu=index,name,driver_version,memory.total,"
        "pcie.link.gen.current,pcie.link.width.current"
        " --format=csv",
        "nvidia-smi topo -m",
        "nvidia-smi topo -p2p r",
        f"cd {root} && PYTHONPATH=src {cfg['python']} -m cli.box_guard check --backend {backend}",
        f"for e in sglang vllm trtllm; do p={root}/home/venvs/$e/bin/python; [ -x $p ] && $p -c "
        "\"import importlib.metadata as m, sys; k={'trtllm': 'tensorrt_llm'}.get(sys.argv[1], sys.argv[1]); "
        "print(k, m.version(k))\" $e; done",
        "docker --version",  # TRT-LLM fallback: the NGC image, if the pip wheel does not install
        "ldconfig -p | grep -c libmpi.so || echo 'no libmpi (trtllm pip wheel needs libopenmpi-dev)'",
        f"df -h {root.rsplit('/', 1)[0]} | tail -1",  # venvs ~8 GB each + model ~5 GB on a shared disk
        "free -g | head -2",
    ]))  # fmt: skip


BOX_MODEL = "Qwen/Qwen3-4B-Instruct-2507-FP8"  # the one model every box plan serves (~5 GB; shared disk)


def sysroot(cfg: dict) -> str:
    """OpenMPI unpacked from Ubuntu debs (src/ops/box/mpi_sysroot.sh), for the TRT-LLM wheel."""
    return f"{cfg['root']}/home/sysroot"


def lmcache_setup_cmd(cfg: dict) -> list[str]:
    """Optional LMCache in the EXISTING vLLM venv (plan l40s-box-vllm-offload-lmcache): every installed
    version pinned, binary wheels only, fails soft (src/ops/box/lmcache_setup.sh); no uv sync, no rebuild."""
    root = cfg["root"]
    venv = f"{root}/home/venvs/vllm"
    return ssh(cfg, " && ".join([
        *_path_line(cfg),
        f"cd {root}",
        resource_check(cfg),
        f"UV_CACHE_DIR={root}/.cache/uv {_capped(cfg)} bash src/ops/box/lmcache_setup.sh {venv}",
    ]))  # fmt: skip


def setup_cmd(cfg: dict, engine: str, extra_models: list[str] | None = None) -> list[str]:
    """setup_studio.sh on the box. `extra_models` (setup --model): HF repos fetched next to BOX_MODEL into
    root/home/models (a model already there is skipped), e.g. the bf16 checkpoint for plan
    l40s-box-kv-dtype. `--engine lmcache`: only LMCache into the existing vLLM venv (no model fetch)."""
    if engine == "lmcache":
        return lmcache_setup_cmd(cfg)
    root = cfg["root"]
    models = shlex.quote(" ".join(dict.fromkeys([BOX_MODEL, *(extra_models or [])])))
    mpi = [f"bash src/ops/box/mpi_sysroot.sh {sysroot(cfg)}"] if engine == "trtllm" else []
    # FlashInfer JIT needs nvcc + a linkable libcudart: an overlay of the SGLang venv's pip CUDA
    cuda_sh = f"bash src/ops/box/cuda_home.sh {root}/home/venvs/sglang {root}/home/cuda"
    cuda = [cuda_sh] if engine == "sglang" else []
    extra = "".join(f"{k}={v} " for k, v in ((cfg.get("setup_env") or {}).get(engine) or {}).items())
    hf = (cfg.get("env") or {}).get("HF_HOME", f"{root}/hf")
    return ssh(cfg, " && ".join([
        *_path_line(cfg),
        f"cd {root}",
        resource_check(cfg),
        "mkdir -p home .cache/uv .cache/tmp",
        f"UV_CACHE_DIR={root}/.cache/uv UV_PYTHON_INSTALL_DIR={root}/home/.uv/python uv sync --frozen",
        *mpi,
        f"HOME={root}/home UV_CACHE_DIR={root}/.cache/uv HF_HOME={hf} ENGINE={engine} "
        f"MODELS={models} NO_SUDO=1 NO_ARCHIVE=1 MPI_SYSROOT={sysroot(cfg)} {extra}"
        f"{_capped(cfg)} bash src/ops/lightning/setup_studio.sh",
        *cuda,
    ]))  # fmt: skip


def git_state() -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout  # fmt: skip
    return commit.strip(), bool(dirty.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="l40s-box")
    ap.add_argument(
        "-n", "--print", dest="dry_print", action="store_true", help="print the commands, run nothing"
    )
    sub = ap.add_subparsers(dest="verb", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--engine", default="sglang", choices=["sglang", "vllm", "trtllm", "lmcache"])
    s.add_argument("--model", action="append", default=[], help="also fetch this HF repo (repeatable)")
    sub.add_parser("check")
    sub.add_parser("push")
    se = sub.add_parser("session")
    se.add_argument("--plan", required=True)
    se.add_argument("--session", required=True)
    se.add_argument("--id", default=None)
    se.add_argument("--hours", type=float, default=3.0)
    se.add_argument("--gpus", default="0,1", help="CUDA_VISIBLE_DEVICES for the plan: 0, 1 or 0,1")
    se.add_argument("--dry-run", action="store_true", help="fake engine on the box (DRY=1): no GPU, no gate")
    sub.add_parser("status")
    st = sub.add_parser("stop")
    st.add_argument("--name", required=True)
    pu = sub.add_parser("pull")
    pu.add_argument("--run", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("rest", nargs=argparse.REMAINDER)
    return ap.parse_args(argv)


def _do(cmds: list[tuple[list[str], str | None]], dry_print: bool) -> int:
    for cmd, stdin in cmds:
        if dry_print:
            shown = stdin if stdin is None or len(stdin) < 4000 else f"<{stdin.count(chr(10))} lines>\n"
            print(shlex.join(cmd) + (f"   <<'EOF'\n{shown}EOF" if stdin else ""))
            continue
        rc = subprocess.run(cmd, input=stdin, text=True).returncode
        if rc != 0:
            return rc
    return 0


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    cfg = load_backend(a.backend)
    if a.verb == "setup":
        return _do([*push_steps(cfg), (setup_cmd(cfg, a.engine, a.model), None)], a.dry_print)
    if a.verb == "check":
        return _do([*push_steps(cfg), (check_cmd(cfg, a.backend), None)], a.dry_print)
    if a.verb == "push":
        return _do(push_steps(cfg), a.dry_print)
    if a.verb == "status":
        return _do([(status_cmd(cfg), None)], a.dry_print)
    if a.verb == "stop":
        return _do([(stop_cmd(cfg, a.name), None)], a.dry_print)
    if a.verb == "pull":
        return _do([(pull_cmd(cfg, a.run), None)], a.dry_print)
    if a.verb == "score":
        return subprocess.run(
            [sys.executable, str(ROOT / "src/ops/modal/cli.py"), "score", *a.rest]
        ).returncode
    import time

    run_id = a.id or time.strftime("%Y%m%d-%H%M")
    commit, dirty = git_state()
    gpus = pick_gpus(a.gpus, tuple(cfg["gpus"]))
    mem = plan_memory_gb(a.plan)
    script = session_script(cfg, a.plan, a.session, run_id, gpus, a.hours, commit, dirty, dry=a.dry_run,
                            backend=a.backend, mpi=plan_needs_mpi(a.plan), memory_gb=mem)  # fmt: skip
    rc = _do([*push_steps(cfg), (upload_cmd(cfg, run_id), script),
              (launch_cmd(cfg, a.plan, run_id, memory_gb=mem), None)], a.dry_print)  # fmt: skip
    if rc == 0 and not a.dry_print:
        run = run_name(a.plan, a.session, run_id)
        print(f"started {cfg['tmux_prefix']}{a.plan}-{run_id} on {cfg['ssh']}; follow: "
              f"ssh {cfg['ssh']} tail -f {cfg['root']}/.box/session-{run_id}.log ; "
              f"back: make box ARGS='pull --run {run}'")  # fmt: skip
    return rc


if __name__ == "__main__":
    sys.exit(main())
