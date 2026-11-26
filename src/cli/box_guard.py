"""Shared-box guard on the box itself (started by src/ops/box/cli.py; rules: measure/box_guard.py).

    python -m cli.box_guard wait    [--backend B] [--timeout-s S] [--gpus 0]   exit 0 idle, 3 not idle in time
    python -m cli.box_guard watch   --root-pid PID --out RUN/box_guard.jsonl   until PID exits
    python -m cli.box_guard verdict --samples RUN/box_guard.jsonl --out RUN/box_guard.json --gpus 0,1
    python -m cli.box_guard check   [--backend l40s-box]                    one sample + why it is not idle

The rule (thresholds) is the `guard:` block of configs/backends/<backend>.yaml.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from measure.box_guard import GuardRule, idle_failures
from measure.box_guard_io import BoxReader, pid_alive, wait_idle, watch, write_verdict
from shared.config import CONFIG_DIR, read_yaml

NOT_IDLE = 3


def backend(name: str) -> dict:
    path = CONFIG_DIR / "backends" / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no backend file {path}")
    return read_yaml(path) or {}


def load_rule(name: str) -> GuardRule:
    return GuardRule.from_mapping(backend(name).get("guard") or {})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wait")
    w.add_argument("--timeout-s", type=float, default=None)
    w.add_argument("--backend", default=None)
    w.add_argument("--gpus", default=None, help="only these GPUs must be idle, e.g. 0 (default: every GPU)")
    wa = sub.add_parser("watch")
    wa.add_argument("--root-pid", type=int, required=True)
    wa.add_argument("--out", type=Path, required=True)
    wa.add_argument("--interval-s", type=float, default=1.0)
    v = sub.add_parser("verdict")
    v.add_argument("--samples", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--gpus", default="0,1", help="the GPUs the run used, e.g. 0 or 0,1")
    v.add_argument("--backend", default=None)
    c = sub.add_parser("check")
    c.add_argument("--backend", default=None)
    a = ap.parse_args(argv)
    name = getattr(a, "backend", None) or "l40s-box"

    if a.cmd == "wait":
        b = backend(name)
        timeout = a.timeout_s if a.timeout_s is not None else float(b.get("wait_timeout_s", 3600))
        gpus = {int(g) for g in a.gpus.split(",") if g.strip()} if a.gpus else None
        rule = GuardRule.from_mapping(b.get("guard") or {})
        ok, _ = wait_idle(BoxReader(), rule, timeout_s=timeout, gpus=gpus)
        return 0 if ok else NOT_IDLE
    if a.cmd == "watch":
        read = BoxReader(root_pid=a.root_pid, session_id=os.environ.get("SESSION_ID"))  # + reparented
        n = watch(read, a.out, running=lambda: pid_alive(a.root_pid), interval_s=a.interval_s)
        print(f"box_guard watch: {n} samples → {a.out}")
        return 0
    if a.cmd == "verdict":
        gpus = {int(g) for g in a.gpus.split(",") if g.strip()}
        res = write_verdict(a.samples, a.out, our_gpus=gpus, rule=load_rule(name))
        print(f"box_guard verdict: {res['verdict']} ({res['samples']} samples, {len(res['events'])} events)")
        return 0
    s = BoxReader()()
    print(json.dumps(s | {"not_idle": idle_failures(s, load_rule(name))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
