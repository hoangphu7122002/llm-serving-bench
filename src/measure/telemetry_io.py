"""Per-second telemetry and the noise gate, the I/O side: run `nvidia-smi`, read /proc, find the container.

    with GpuSampler(..., telemetry=TelemetrySampler(interval_s=1.0, lag=window)) as gpu: ...
    gpu.telemetry.smi_rows / host_rows                 # per-second rows (plan gpu-optimization 0.5, 0.10)
    append_noise(run_dir, noise_snapshot("before"))    # before the engine starts, again "after" (0.9)

Nothing here ever fails a run: without nvidia-smi (laptop, CI) or /proc (macOS) the reader records why and
stops; the run goes on exactly as without telemetry. Parsing and summaries: measure/domain/telemetry.py,
measure/domain/noise.py.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from measure.domain.noise import IDLE_S, summarize_reads
from measure.domain.telemetry import SMI_EVENT_FIELD, SMI_FIELDS, parse_smi, parse_stat, proc_row

Run = Callable[..., subprocess.CompletedProcess]
NOISE_FILE = "noise.jsonl"
# container identity: only these names (never a blanket MODAL_* dump: tokens live there too)
CONTAINER_ENV = ("MODAL_TASK_ID", "MODAL_REGION", "MODAL_CLOUD_PROVIDER", "MODAL_IMAGE_ID", "BENCH_PLATFORM")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class SmiReader:
    """One `nvidia-smi --query-gpu` call → parse_smi rows. Drivers that dropped the deprecated
    clocks_throttle_reasons name are asked again with clocks_event_reasons (same bits), once."""

    def __init__(self, cmd: str = "nvidia-smi", run: Run = subprocess.run, timeout_s: float = 5.0):
        self.cmd, self._run, self.timeout_s = cmd, run, timeout_s
        self.fields = list(SMI_FIELDS)

    def _query(self) -> subprocess.CompletedProcess:
        q = f"--query-gpu={','.join(self.fields)}"
        return self._run(
            [self.cmd, q, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )

    def __call__(self) -> list[dict]:
        p = self._query()
        if (
            p.returncode != 0
            and self.fields[-1] != SMI_EVENT_FIELD
            and "valid field" in (p.stdout + p.stderr)
        ):
            self.fields[-1] = SMI_EVENT_FIELD
            p = self._query()
        if p.returncode != 0:
            raise RuntimeError(f"nvidia-smi exit {p.returncode}: {(p.stderr or p.stdout).strip()[:200]}")
        return parse_smi(p.stdout)


class ProcReader:
    """Per-call CPU % / RSS row of this load generator (`root`, default this process) and of every server it
    started (other sessions below it), from /proc (Linux). The first call only primes (returns None)."""

    def __init__(self, root: int | None = None, proc: Path = Path("/proc"), clock=time.perf_counter):
        self.root, self.proc, self._clock = root or os.getpid(), Path(proc), clock
        self.clk_tck = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
        self.page = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
        self._prev: dict[int, dict] | None = None
        self._t = 0.0

    def _snapshot(self) -> dict[int, dict]:
        if not (self.proc / "self" / "stat").exists():
            raise RuntimeError(f"no {self.proc} (not Linux): process CPU / RSS not sampled")
        out = {}
        for d in self.proc.iterdir():
            if not d.name.isdigit():
                continue
            try:
                s = parse_stat((d / "stat").read_text())
            except (OSError, ValueError, IndexError):  # the process ended between listdir and read
                continue
            out[s["pid"]] = s
        return out

    def __call__(self) -> dict | None:
        now, cur = self._clock(), self._snapshot()
        prev, dt = self._prev, now - self._t
        self._prev, self._t = cur, now
        if prev is None:
            return None
        return proc_row(prev, cur, dt, self.clk_tck, self.page, self.root)


class TelemetrySampler:
    """Background thread: every `interval_s` one nvidia-smi read (smi_rows, one row per GPU) and one process
    row (host_rows, plus the worst client event-loop lag of that second when `lag` — the level's stats dict
    holding client_lag / client_lag_t — is given). Each source stops alone on its first error (reason in
    smi_unavailable / procs_unavailable); rows carry "t" = perf_counter seconds."""

    def __init__(
        self,
        interval_s: float = 1.0,
        smi: Callable[[], list[dict]] | None = None,
        procs: Callable[[], dict | None] | None = None,
        lag: Mapping | None = None,
    ):
        self.interval_s = interval_s
        self._smi = smi or SmiReader()
        self._procs = procs or ProcReader()
        self._lag = lag
        self.smi_rows: list[dict] = []
        self.host_rows: list[dict] = []
        self.smi_unavailable = self.procs_unavailable = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _recent_lag(self, since: float) -> float | None:
        if self._lag is None:
            return None
        lags, times = self._lag.get("client_lag") or [], self._lag.get("client_lag_t") or []
        worst = None
        for i in range(min(len(lags), len(times)) - 1, -1, -1):  # newest first, stop at the last second
            if times[i] < since:
                break
            worst = lags[i] if worst is None else max(worst, lags[i])
        return None if worst is None else round(worst, 2)

    def tick(self) -> None:
        now = time.perf_counter()
        if not self.smi_unavailable:
            try:
                self.smi_rows += [{"t": now, **r} for r in self._smi()]
            except Exception as e:  # no nvidia-smi / no GPU: say why, stop asking
                self.smi_unavailable = f"{type(e).__name__}: {e}"
        if not self.procs_unavailable:
            try:
                row = self._procs()
                if row is not None:
                    lag = self._recent_lag(now - self.interval_s)
                    self.host_rows.append({"t": now, **row, "client_lag_max_ms": lag})
            except Exception as e:
                self.procs_unavailable = f"{type(e).__name__}: {e}"

    def _loop(self) -> None:
        while not self._stop.is_set() and not (self.smi_unavailable and self.procs_unavailable):
            t0 = time.perf_counter()
            self.tick()
            self._stop.wait(max(0.0, self.interval_s - (time.perf_counter() - t0)))  # keep the cadence

    def __enter__(self) -> TelemetrySampler:
        self._thread = threading.Thread(target=self._loop, daemon=True, name="telemetry")
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def status(self) -> dict:
        return {
            "smi": self.smi_unavailable or "sampled",
            "procs": self.procs_unavailable or "sampled",
        }


# --- where the run and its client live -----------------------------------------------------------------


def container_info(env: Mapping[str, str], proc: Path = Path("/proc")) -> dict:
    """Host name, a container id when one is visible (64-hex id in /proc/self/cgroup or mountinfo, Docker
    style; gVisor / cgroup v2 often hide it → None), and the platform's own ids (CONTAINER_ENV only)."""
    cid = None
    for name in ("cgroup", "mountinfo"):
        try:
            m = _HEX64.search((proc / "self" / name).read_text())
        except OSError:
            continue
        if m:
            cid = m.group(0)
            break
    return {
        "host": platform.node(),
        "container_id": cid,
        **{k.lower(): env[k] for k in CONTAINER_ENV if env.get(k)},
    }


def client_location(env: Mapping[str, str], proc: Path = Path("/proc")) -> str:
    """Where this load generator runs: `modal-container` (same container as the engine, Modal), `container`
    (another container runtime), else `host-<os>` (laptop, Studio VM)."""
    if env.get("MODAL_TASK_ID"):
        return "modal-container"
    if Path("/.dockerenv").exists() or container_info(env, proc)["container_id"]:
        return "container"
    return f"host-{platform.system().lower() or 'unknown'}"


# --- noise gate snapshots ------------------------------------------------------------------------------


def noise_snapshot(
    phase: str,
    read: Callable[[], list[dict]] | None = None,
    idle_s: float = IDLE_S,
    interval_s: float = 0.5,
    env: Mapping[str, str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """One noise-gate record: `before` reads the GPUs every `interval_s` for `idle_s` (idle at start?),
    `after` reads them once. Never raises: no GPU → {"gpus": [], "unavailable": reason}."""
    env = os.environ if env is None else env
    read = read or SmiReader()
    reads, why = [], ""
    n = max(1, int(round(idle_s / interval_s))) if phase == "before" else 1
    for i in range(n):
        try:
            reads.append(read())
        except Exception as e:
            why = f"{type(e).__name__}: {e}"
            break
        if i < n - 1:
            sleep(interval_s)
    snap = {
        "phase": phase,
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "idle_s": idle_s if phase == "before" else 0.0,
        "reads": len(reads),
        "gpus": summarize_reads(reads) if reads else [],
        "container": container_info(env),
        "restarts": int(env.get("BENCH_RESTARTS") or 0),
    }
    if why:
        snap["unavailable"] = why
    return snap


def append_noise(run_dir: Path, snap: dict) -> None:
    """<run>/noise.jsonl gets one line per snapshot (appended: a resumed run keeps every start's record)."""
    with (Path(run_dir) / NOISE_FILE).open("a") as f:
        f.write(json.dumps(snap) + "\n")


def read_noise(run_dir: Path) -> list[dict]:
    p = Path(run_dir) / NOISE_FILE
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
