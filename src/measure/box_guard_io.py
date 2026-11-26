"""Shared-box guard, the I/O side: read the whole box once per second, wait until it is idle, watch a run.

    # one sample: nvidia-smi (gpus + compute apps), /proc tree + load
    read = BoxReader(root_pid=os.getpid())
    ok, why = wait_idle(read, rule, timeout_s=3600)
    watch(read, run_dir / "box_guard.jsonl", running=lambda: pid_alive(root))   # until the plan driver ends
    write_verdict(run_dir / "box_guard.jsonl", run_dir / "box_guard.json", our_gpus={0, 1}, rule=rule)

Rules and verdict: measure/box_guard.py. Entry point: cli/box_guard.py (run on the box by src/ops/box/cli.py).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable, Collection
from pathlib import Path

from measure.box_guard import (
    APP_QUERY,
    GPU_QUERY,
    GuardRule,
    idle_window,
    interference_events,
    parse_apps,
    parse_gpus,
    verdict,
)
from measure.telemetry import parse_stat, split_tree

Run = Callable[..., subprocess.CompletedProcess]
Read = Callable[[], dict]


class BoxReader:
    """One call = one sample of the box (measure/box_guard.py). `ours` = root_pid and every descendant, plus
    any process whose environment carries our session_id (MPI worker reparented to init, 40g 2026-11-27)."""

    def __init__(
        self,
        root_pid: int | None = None,
        cmd: str = "nvidia-smi",
        run: Run = subprocess.run,
        proc: Path = Path("/proc"),
        clock: Callable[[], float] = time.time,
        cores: int | None = None,
        timeout_s: float = 5.0,
        session_id: str | None = None,
    ):
        self.session_id = session_id
        self.root_pid, self.cmd, self._run, self.proc = root_pid, cmd, run, Path(proc)
        self._clock, self.cores, self.timeout_s = clock, cores or os.cpu_count() or 1, timeout_s

    def _smi(self, query: str) -> str:
        p = self._run([self.cmd, query, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                      timeout=self.timeout_s, check=False)  # fmt: skip
        if p.returncode != 0:
            raise RuntimeError(f"nvidia-smi exit {p.returncode}: {(p.stderr or p.stdout).strip()[:200]}")
        return p.stdout

    def _ours(self) -> list[int]:
        if self.root_pid is None or not self.proc.is_dir():
            return []
        procs = {}
        for d in self.proc.iterdir():
            if d.name.isdigit():
                try:
                    s = parse_stat((d / "stat").read_text())
                except (OSError, ValueError, IndexError):  # ended between listdir and read
                    continue
                procs[s["pid"]] = s
        client, server = split_tree(procs, self.root_pid)
        return sorted(client | server | self._same_session(procs))

    def _same_session(self, pids) -> set[int]:
        if not self.session_id:
            return set()
        tag = f"SESSION_ID={self.session_id}".encode()
        found = set()
        for pid in pids:
            try:
                env = (self.proc / str(pid) / "environ").read_bytes()
            except OSError:  # another user's process, or ended
                continue
            if tag in env.split(b"\0"):
                found.add(pid)
        return found

    def _load1(self) -> float | None:
        try:
            return float((self.proc / "loadavg").read_text().split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def __call__(self) -> dict:
        return {
            "t": self._clock(),
            "gpus": parse_gpus(self._smi(f"--query-gpu={','.join(GPU_QUERY)}")),
            "apps": parse_apps(self._smi(f"--query-compute-apps={','.join(APP_QUERY)}")),
            "ours": self._ours(),
            "load1": self._load1(),
            "cores": self.cores,
        }


def wait_idle(
    read: Read,
    rule: GuardRule,
    timeout_s: float,
    interval_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[..., None] = print,
    log_every_s: float = 60.0,
    gpus: Collection[int] | None = None,
) -> tuple[bool, list[str]]:
    """Sample until the box has been idle for rule.idle_s (True, []) or timeout_s passed (False, why)."""
    samples: list[dict] = []
    start = last_log = None
    while True:
        s = read()
        start = s["t"] if start is None else start
        samples.append(s)
        ok, why = idle_window(samples, rule, gpus)
        if ok:
            log(f"box idle for {rule.idle_s:g} s")
            return True, []
        if s["t"] - start >= timeout_s:
            log(f"box not idle after {timeout_s:g} s: {'; '.join(why)}")
            return False, why
        if last_log is None or s["t"] - last_log >= log_every_s:
            log(f"waiting for an idle box: {'; '.join(why)}")
            last_log = s["t"]
        samples = samples[-int(rule.idle_s / interval_s + 5) :]  # one window is enough (conservative if cut)
        sleep(interval_s)


def watch(
    read: Read,
    out: Path,
    running: Callable[[], bool],
    interval_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Append one JSON line per sample to `out` while running() is true; a failed read is skipped. Returns
    the number of samples written."""
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("a") as f:
        while running():
            try:
                f.write(json.dumps(read()) + "\n")
                f.flush()
                n += 1
            except (RuntimeError, OSError, subprocess.SubprocessError):
                pass
            sleep(interval_s)
    return n


def read_samples(path: Path) -> list[dict]:
    """The samples of a watch file; a torn line (the watcher was killed mid-write) is skipped."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def write_verdict(samples_path: Path, out: Path, our_gpus: set[int], rule: GuardRule) -> dict:
    samples = read_samples(samples_path)
    v = verdict(interference_events(samples, our_gpus, rule), samples=len(samples)) | {
        "our_gpus": sorted(our_gpus)
    }
    out.write_text(json.dumps(v, indent=2) + "\n")
    return v


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
