"""Lightning vendor CLI — the same six verbs as scripts/vendors/modal/cli.py.

    python scripts/vendors/lightning/cli.py setup                         env + models on the Studio (once)
    python scripts/vendors/lightning/cli.py check                         GPU, versions, flags
    python scripts/vendors/lightning/cli.py session --plan P[,P2] --session N[,N2] [--id ID] [--hours H]
        [--dry-run]                                   several plans = one GPU start; same --id = resume
    python scripts/vendors/lightning/cli.py status                        Studio state
    python scripts/vendors/lightning/cli.py stop                          stop the Studio
    python scripts/vendors/lightning/cli.py score --run NAME            CPU scoring (HF runs repo, on Modal)

Outputs: command output on stdout; `session` copies the run to results/runs-back/. `-n` prints the
commands instead of running them. `session` needs scripts/ops/run_plan.sh (the plan driver); real runs start a
GPU Studio — costs credits, ask the human first (docs/ops/runbook-gpu-session.md).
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
DEFAULT_STUDIO = "inference-devbox-gcp"
REPO_DIR = "~/llm-serving-bench"


def studio_py(studio: str, *args: str) -> list[str]:
    return [sys.executable, str(HERE / "studio.py"), "--studio", studio, *args]


def on_studio(host: str, cmd: str) -> list[str]:
    return ["ssh", "-A", host, f"cd {REPO_DIR} && git pull --ff-only && {cmd}"]


def score_args(a: argparse.Namespace) -> list[str]:
    args = ["--run", a.run] if a.run else ["--session", a.session, "--id", a.id, "--plan", a.plan]
    return args + (["--reference", a.reference] if a.reference else [])


def commands(a: argparse.Namespace) -> list[list[str]]:
    """The processes a verb runs, in order (pure: the tests read these, nothing is started)."""
    if a.verb == "setup":
        return [on_studio(a.host, "bash scripts/vendors/lightning/setup_studio.sh")]
    if a.verb == "check":
        return [on_studio(a.host, "PREFLIGHT_ONLY=1 bash scripts/vendors/lightning/smoke_test.sh")]
    if a.verb == "status":
        return [studio_py(a.studio, "status")]
    if a.verb == "stop":
        return [studio_py(a.studio, "stop")]
    if a.verb == "score":
        modal = str(ROOT / "scripts/vendors/modal/cli.py")
        return [[sys.executable, modal, "score", *score_args(a)]]
    raise ValueError(a.verb)


def session_argv(a: argparse.Namespace) -> list[str]:
    argv = ["--plan", a.plan, "--session", a.session, "--id", a.id]
    argv += ["--hours", str(a.hours)] if a.hours else []
    argv += ["--studio", a.studio, "--host", a.host]
    return argv + (["--dry-run"] if a.dry_run else []) + (["--driver", a.driver] if a.driver else [])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--print-only", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--studio", default=DEFAULT_STUDIO, help="Studio name (default: %(default)s)")
    ap.add_argument("--host", default=DEFAULT_STUDIO, help="ssh host alias (default: %(default)s)")
    sub = ap.add_subparsers(dest="verb", required=True)
    sub.add_parser("setup", help="env + models on the Studio (once; the Studio must be running)")
    sub.add_parser("check", help="GPU, versions, flags (needs a GPU machine)")
    s = sub.add_parser("session", help="run plan(s) on an L4, always stop, copy light files back")
    s.add_argument("--plan", required=True, help="configs/plans/<plan>.yaml; several: a,b (one GPU start)")
    s.add_argument(
        "--session",
        required=True,
        help="GPU-session number(s), one per plan → results/runs/<id>_session<N>_<plan>",
    )
    s.add_argument(
        "--id", default=time.strftime("%Y%m%d-%H%M"), help="run id (default: now; same id = resume)"
    )
    s.add_argument("--gpu", default="L4", help="machine (only L4 is wired; default: %(default)s)")
    s.add_argument("--hours", type=float, help="wall-clock cap (default: sum of the plans' time_cap_h)")
    s.add_argument("--driver", help="plan driver (default: scripts/ops/run_plan.sh; tests pass a stub)")
    s.add_argument("--dry-run", action="store_true", help="driver locally with DRY=1, no Studio, no cost")
    sub.add_parser("status", help="Studio state")
    sub.add_parser("stop", help="stop the Studio (ALWAYS at the end)")
    c = sub.add_parser("score", help="CPU scoring of a pushed run (runs on Modal CPU)")
    c.add_argument("--run", help="run name <id>_session<N>_<plan> (or give --session, --id, --plan)")
    c.add_argument("--session")
    c.add_argument("--id")
    c.add_argument("--plan")
    c.add_argument("--reference", default="", help="e.g. base")
    a = ap.parse_args(argv)
    if a.verb == "score" and not (a.run or (a.session and a.id and a.plan)):
        ap.error("score needs --run NAME or --session N --id ID --plan P")
    if a.verb == "session" and a.gpu != "L4":
        ap.error("lightning session runs on L4 only (watch.py MACHINE)")
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if a.verb == "session":
        sys.path.insert(0, str(HERE))
        import watch

        if a.print_only:
            print("python scripts/vendors/lightning/watch.py", shlex.join(session_argv(a)))
            return 0
        return watch.main(session_argv(a))
    rc = 0
    for cmd in commands(a):
        print("+", shlex.join(cmd))
        if not a.print_only:
            rc = subprocess.run(cmd, cwd=ROOT).returncode or rc
    return rc


if __name__ == "__main__":
    sys.exit(main())
