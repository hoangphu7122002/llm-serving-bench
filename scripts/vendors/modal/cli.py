"""Modal vendor CLI — the same six verbs as scripts/vendors/lightning/cli.py.

    python scripts/vendors/modal/cli.py setup [--models qwen3-4b,qwen3-4b-fp8]   models → Volume (CPU, once)
    python scripts/vendors/modal/cli.py check [--gpu L4]                         GPU, versions, flags (~1 min)
    python scripts/vendors/modal/cli.py session --plan P --session N [--id ID] [--gpu L4:2] [--hours H]
    python scripts/vendors/modal/cli.py status                                   running Modal apps
    python scripts/vendors/modal/cli.py stop                                     stop the app (ends billing)
    python scripts/vendors/modal/cli.py score --run NAME [--reference base]   CPU scoring

Outputs: command output; `session` leaves results in Volume bench-results under runs/<id>_session<N>_<plan>
and prints the `modal volume get` line. `-n` prints the commands instead of running them. `session` runs
`bash scripts/run_plan.sh <plan>` in the container (function timeout = hard stop of billing).
GPU runs cost money: ask the human first (docs/ops/runbook-gpu-session-modal.md).
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
APP = str(HERE / "app.py")
APP_NAME = "llm-serving-bench"


def modal_run(entry: str, *args: str) -> list[str]:
    return ["modal", "run", f"{APP}::{entry}", *args]


def run_path(a: argparse.Namespace) -> str:
    """HF runs repo path of a run: runs/<id>_session<N>_<plan>."""
    return f"runs/{a.run or f'{a.id}_session{a.session}_{a.plan}'}"


def commands(a: argparse.Namespace) -> list[list[str]]:
    """The processes a verb runs, in order (pure: the tests read these, nothing is started)."""
    if a.verb == "setup":
        return [modal_run("setup", "--models", a.models)]
    if a.verb == "check":
        return [modal_run("check", "--gpu", a.gpu)]
    if a.verb == "session":
        args = ["--plan", a.plan, "--session-no", a.session, "--session-id", a.id]
        args += ["--gpu", a.gpu, "--hours", str(a.hours)]
        return [modal_run("session", *args, *(["--driver", a.driver] if a.driver else []))]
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
    sub = ap.add_subparsers(dest="verb", required=True)
    s = sub.add_parser("setup", help="models → Volume (CPU, once)")
    s.add_argument("--models", default="qwen3-4b,qwen3-4b-fp8")
    c = sub.add_parser("check", help="GPU, versions, flags")
    c.add_argument("--gpu", default="L4")
    r = sub.add_parser("session", help="run a plan in a container, billing stops at the timeout")
    r.add_argument("--plan", required=True, help="config/plans/<plan>.yaml")
    r.add_argument("--session", required=True, help="GPU-session number N → session<N>/<id>")
    r.add_argument("--id", default=time.strftime("%Y%m%d-%H%M"), help="run id (default: now)")
    r.add_argument("--gpu", default="L4", help="e.g. L4, L4:2 (default: %(default)s)")
    r.add_argument("--hours", type=float, default=3.0, help="hard cap (default: %(default)s)")
    r.add_argument("--driver", help="plan driver (default: scripts/run_plan.sh)")
    sub.add_parser("status", help="running Modal apps")
    sub.add_parser("stop", help="stop the app")
    k = sub.add_parser("score", help="CPU scoring of a pushed run, reports back to the HF runs repo")
    k.add_argument("--run", help="run name <id>_session<N>_<plan> (or give --session, --id, --plan)")
    k.add_argument("--session")
    k.add_argument("--id")
    k.add_argument("--plan")
    k.add_argument("--reference", default="")
    a = ap.parse_args(argv)
    if a.verb == "score" and not (a.run or (a.session and a.id and a.plan)):
        ap.error("score needs --run NAME or --session N --id ID --plan P")
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    rc = 0
    for cmd in commands(a):
        print("+", shlex.join(cmd))
        if not a.print_only:
            rc = subprocess.run(cmd, cwd=ROOT).returncode or rc
    return rc


if __name__ == "__main__":
    sys.exit(main())
