"""Modal vendor CLI — the same six verbs as src/ops/lightning/cli.py.

    python src/ops/modal/cli.py setup [--models qwen3-4b,qwen3-4b-fp8]   models → Volume (CPU, once)
    python src/ops/modal/cli.py check [--gpu L4] [--engine sglang|vllm|all|trtllm|dynamo]
                                             [--memory-gb N]
    python src/ops/modal/cli.py session --plan P --session N [--id ID] [--gpu L4:2] [--hours H]
                                             [--env KEY=VALUE …] [--image trtllm|dynamo] [--memory-gb N]
    python src/ops/modal/cli.py status                                   running Modal apps
    python src/ops/modal/cli.py stop                                     stop the app (ends billing)
    python src/ops/modal/cli.py score --run NAME [--reference base]   CPU scoring

Accounts: several Modal accounts in .env (MODAL_ACCOUNTS=main,backup; src/ops/modal/accounts.py) are
used in order — the next one takes over when this month's credit would not cover the run; `--account NAME`
forces one.
status / stop act on every account.

Outputs: command output; `session` leaves results in Volume bench-results under runs/<id>_session<N>_<plan>
and prints the `modal volume get` line. `-n` prints the commands instead of running them. `session` runs
`bash scripts/ops/run_plan.sh <plan>` in the container (function timeout = hard stop of billing).
The image holds both engine venvs; a plan with VALIDATE_ENGINE=vllm-default uses /opt/vllm
(scripts/ops/steps/_lib.sh engine_python).
TensorRT-LLM (note 22) has its own NGC image: `check --engine trtllm`
and `session --image trtllm` run `modal` with BENCH_TRTLLM=1, the only way app.py defines that image.
NVIDIA Dynamo (plan dynamo-a100): the same with `--engine dynamo` / `--image dynamo` and BENCH_DYNAMO=1.
--gpu takes any Modal GPU name (L4, L40S, A10G, …; ":N" = N of them).
Container RAM: 16 GiB per GPU unless the plan has a top-level `memory_gb: N` key (configs/plans/<plan>.yaml,
e.g. one-l4-hicache-64: a 64 GB host KV pool) or `--memory-gb N` (beats the plan's): N GiB is then the RAM.
GPU runs cost money: ask the human first (docs/ops/runbook-gpu-session-modal.md).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import accounts  # noqa: E402  (src/ops/modal/accounts.py)

ROOT = HERE.parents[2]
APP = str(HERE / "app.py")
APP_NAME = "llm-serving-bench"


def modal_run(entry: str, *args: str, detach: bool = False) -> list[str]:
    """`modal run`; detach=True: the app outlives the laptop connection (queued or running)."""
    return ["modal", "run", *(["--detach"] if detach else []), f"{APP}::{entry}", *args]


def run_path(a: argparse.Namespace) -> str:
    """HF runs repo path of a run: runs/<id>_session<N>_<plan>."""
    return f"runs/{a.run or f'{a.id}_session{a.session}_{a.plan}'}"


TRTLLM_ENV = [
    "env",
    "BENCH_TRTLLM=1",
]  # app.py defines the TensorRT-LLM image + function only with it (note 22)
DYNAMO_ENV = ["env", "BENCH_DYNAMO=1"]  # the same for the Dynamo image (plan dynamo-a100)
IMAGE_ENV = {"trtllm": TRTLLM_ENV, "dynamo": DYNAMO_ENV}


def plan_memory_gb(plan: str) -> float:
    """The plan's top-level `memory_gb:` (container RAM in GiB), 0.0 = none / no such plan (the default RAM).
    Read with a regex: this CLI runs outside the project venv (no PyYAML guaranteed)."""
    found = sorted((ROOT / "configs" / "plans").rglob(f"{plan}.yaml"))
    path = found[0] if found else ROOT / "configs" / "plans" / f"{plan}.yaml"
    if not path.is_file():
        return 0.0
    m = re.search(r"^memory_gb:\s*([0-9]+(?:\.[0-9]+)?)", path.read_text(), re.MULTILINE)
    return float(m.group(1)) if m else 0.0


def memory_gb_of(a: argparse.Namespace) -> float:
    """--memory-gb beats the plan's `memory_gb:`; 0.0 = the default container RAM."""
    return a.memory_gb or (plan_memory_gb(a.plan) if a.verb == "session" else 0.0)


def commands(a: argparse.Namespace) -> list[list[str]]:
    """The processes a verb runs, in order (pure: the tests read these, nothing is started)."""
    if a.verb == "setup":
        return [modal_run("setup", "--models", a.models)]
    if a.verb == "check":
        cmd = modal_run(
            "check",
            "--gpu",
            a.gpu,
            *(["--engine", a.engine] if a.engine != "sglang" else []),
            *(["--memory-gb", str(a.memory_gb)] if a.memory_gb else []),
        )
        return [IMAGE_ENV.get(a.engine, []) + cmd]
    if a.verb == "session":
        args = ["--plan", a.plan, "--session-no", a.session, "--session-id", a.id]
        args += ["--gpu", a.gpu, "--hours", str(a.hours)]
        if memory_gb_of(a):
            args += ["--memory-gb", str(memory_gb_of(a))]
        if a.driver:
            args += ["--driver", a.driver]
        if a.env:
            args += ["--env-json", json.dumps(dict(kv.split("=", 1) for kv in a.env))]
        if a.image:
            args += ["--image", a.image]
            return [IMAGE_ENV[a.image] + modal_run("session", *args, detach=True)]
        return [modal_run("session", *args, detach=True)]  # long: must not depend on the laptop
    if a.verb == "status":
        return [["modal", "app", "list"]]
    if a.verb == "stop":
        return [["modal", "app", "stop", APP_NAME]]
    if a.verb == "score":
        ref = ["--reference", a.reference] if a.reference else []
        return [modal_run("score", "--session", run_path(a), *ref)]
    raise ValueError(a.verb)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--print-only", action="store_true", help="print the commands, run nothing")
    ap.add_argument(
        "--account", help="force one account of MODAL_ACCOUNTS (default: first with enough credit)"
    )
    sub = ap.add_subparsers(dest="verb", required=True)
    s = sub.add_parser("setup", help="models → Volume (CPU, once)")
    s.add_argument("--models", default="qwen3-4b,qwen3-4b-fp8")
    c = sub.add_parser("check", help="GPU, versions, flags")
    c.add_argument("--gpu", default="L4", help="e.g. L4, L40S (default: %(default)s)")
    c.add_argument(
        "--engine",
        default="sglang",
        choices=["sglang", "vllm", "all", "trtllm", "dynamo"],
        help="venv(s) to report; dynamo: + the NVLink verdict and a NIXL WRITE (plan dynamo-a100)",
    )
    c.add_argument(
        "--memory-gb",
        type=float,
        default=0.0,
        help="container RAM in GiB (default: 16 per GPU); prints what it sees",
    )
    r = sub.add_parser("session", help="run a plan in a container, billing stops at the timeout")
    r.add_argument("--plan", required=True, help="configs/plans/<plan>.yaml")
    r.add_argument("--session", required=True, help="GPU-session number N → session<N>/<id>")
    r.add_argument("--id", default=time.strftime("%Y%m%d-%H%M"), help="run id (default: now)")
    r.add_argument("--gpu", default="L4", help="e.g. L4, L4:2, L40S (default: %(default)s)")
    r.add_argument("--hours", type=float, default=3.0, help="hard cap (default: %(default)s)")
    r.add_argument("--driver", help="plan driver (default: scripts/ops/run_plan.sh)")
    r.add_argument(
        "--image",
        choices=["trtllm", "dynamo"],
        help="another image: trtllm = TensorRT-LLM NGC image (note 22); dynamo = NVIDIA Dynamo (dynamo-a100)",
    )
    r.add_argument(
        "--memory-gb",
        type=float,
        default=0.0,
        help="container RAM in GiB; default: the plan's `memory_gb:` key, else 16 per GPU",
    )
    r.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="plan param for this run, repeatable (e.g. VALIDATE_USERS=300,450)",
    )
    sub.add_parser("status", help="running Modal apps")
    sub.add_parser("stop", help="stop the app")
    k = sub.add_parser("score", help="CPU scoring of a pushed run, reports back to the HF runs repo")
    k.add_argument("--run", help="run name <id>_session<N>_<plan> (or give --session, --id, --plan)")
    k.add_argument("--session")
    k.add_argument("--id")
    k.add_argument("--plan")
    k.add_argument("--reference", default="")
    a = ap.parse_args(argv)
    bad = [kv for kv in getattr(a, "env", []) if "=" not in kv or kv.startswith("=")]
    if bad:
        ap.error(f"--env needs KEY=VALUE, got {bad}")
    if a.verb == "score" and not (a.run or (a.session and a.id and a.plan)):
        ap.error("score needs --run NAME or --session N --id ID --plan P")
    return a


def _stream(cmd: list[str], env: dict[str, str]) -> tuple[int, str]:
    """Run, echo every line, keep the tail (to recognise an out-of-credit refusal)."""
    proc = subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    tail: list[str] = []
    for line in proc.stdout:
        print(line, end="")
        tail = (tail + [line])[-200:]
    return proc.wait(), "".join(tail)


def need_usd(a: argparse.Namespace):
    """Estimated cost of the verb (session: GPU × hours; check: ~5 min of its GPU; others: CPU)."""
    if a.verb == "session":
        return accounts.run_cost(a.gpu, a.hours, memory_gb_of(a) or None)
    if a.verb == "check":
        return accounts.run_cost(a.gpu, 5 / 60, a.memory_gb or None)
    return accounts.CPU_RUN_USD


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    cmds = commands(a)
    if a.print_only:
        for cmd in cmds:
            print("+", shlex.join(cmd))
        return 0
    env = accounts.load_env()
    accs = accounts.accounts(env)
    if not accs:  # no account in .env: whatever profile ~/.modal.toml has active
        return max((subprocess.run(c, cwd=ROOT).returncode for c in cmds), default=0)
    if a.verb in ("status", "stop"):  # every account
        rc = 0
        for acc in accs:
            print(f"[accounts] {acc.name}")
            for cmd in cmds:
                rc = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **acc.env()}).returncode or rc
        return rc
    tried: set[str] = set()
    while True:
        if a.account:
            acc = next((x for x in accs if x.name == a.account), None)
            if acc is None:
                sys.exit(f"--account {a.account}: not in MODAL_ACCOUNTS")
        else:
            env_left = {**env, "MODAL_ACCOUNTS": ",".join(x.name for x in accs if x.name not in tried)}
            acc = accounts.choose(env_left, need_usd(a)) if env_left["MODAL_ACCOUNTS"] else None
        if acc is None:
            print("[accounts] every account is out of credit this month — nothing started", file=sys.stderr)
            return 3
        if acc.name != accs[0].name and a.verb != "setup":
            made = accounts.ensure_ready(acc, env, getattr(a, "models", None) or "qwen3-4b,qwen3-4b-fp8")
            if made:
                print(f"[accounts] {acc.name}: first use, made ready: {', '.join(made)}")
        rc, out = 0, ""
        for cmd in cmds:
            print("+", shlex.join(cmd), f"  (account {acc.name})")
            rc, out = _stream(cmd, {**os.environ, **acc.env()})
            if rc:
                break
        if rc and not a.account and accounts.is_credit_error(out):
            print(f"[accounts] {acc.name} refused the run (out of credit) → next account")
            tried.add(acc.name)
            continue
        return rc


if __name__ == "__main__":
    sys.exit(main())
