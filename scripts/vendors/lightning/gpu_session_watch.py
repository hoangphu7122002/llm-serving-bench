"""Laptop side of GPU session 3: start the L4 Studio, run the driver, and ALWAYS stop the Studio.

    python scripts/vendors/lightning/gpu_session_watch.py [--studio NAME] [--session-id ID] [--dest results/]
        (--studio defaults to inference-devbox-gcp)
    python scripts/vendors/lightning/gpu_session_watch.py --dry-run  # fake engine, no Studio

Flow: start L4 → `ssh -A` git pull → driver in tmux (scripts/session3/run_all.sh) → poll the DONE / FAILED
marker → copy the session's results + log back → stop the Studio. The stop sits in a `finally`: it runs on
DONE, FAILED, the 2 h 15 cap, Ctrl-C, or any error (also a failed or hung copy). Copy comes BEFORE stop
(a stopped Studio can't be copied from) and has its own timeout, bounded by the time left under the cap.

The real Studio / ssh adapters are created only in main(); the Watcher takes any objects with the same methods
(see FakeStudio in tests/unit/scripts). Never run this against a real Studio without the human's go-ahead.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

CAP_S = 2 * 3600 + 15 * 60
POLL_S = 60
DRY_POLL_S = 2
COPY_TIMEOUT_S = 600
REPO_DIR = "~/llm-serving-bench"
TMUX_SESSION = "session3"
MACHINE = "L4"
DEFAULT_STUDIO = (
    "inference-devbox-gcp"  # same as the Makefile's STUDIO ?=; studio.py's own default is deleted
)
HERE = Path(__file__).resolve().parent  # scripts/vendors/lightning
SCRIPTS = HERE.parents[1]
ROOT = SCRIPTS.parent


@dataclass
class Clock:
    now: callable = time.monotonic
    sleep: callable = time.sleep
    wall: callable = time.time  # epoch seconds, for SESSION_DEADLINE (the driver runs on another machine)


@dataclass
class Watcher:
    studio: object  # start(machine), stop()
    remote: object  # run(cmd, timeout), launch(session_id), copy_back(session_id, dest, timeout)
    session_id: str
    dest: Path
    clock: Clock = field(default_factory=Clock)
    cap_s: float = CAP_S
    poll_s: float = POLL_S
    copy_timeout_s: float = COPY_TIMEOUT_S
    marker_dir: str = ""
    studio_name: str = DEFAULT_STUDIO
    log: callable = print
    stop_retries: int = 3

    def __post_init__(self):
        self.marker_dir = self.marker_dir or f"{REPO_DIR}/results/session3/{self.session_id}"

    def marker(self) -> str | None:
        """'DONE' / 'FAILED' once the driver wrote one; None while it runs (or ssh hiccups)."""
        try:
            code, out = self.remote.run(
                f"for m in DONE FAILED; do [ -e {self.marker_dir}/$m ] && echo $m && exit 0; done; exit 1", 60
            )
        except Exception as e:  # a flaky ssh must not end the session early
            self.log(f"[watch] marker poll failed: {e}")
            return None
        return out.strip() if code == 0 and out.strip() in ("DONE", "FAILED") else None

    def run(self) -> str:
        """Returns DONE, FAILED, CAP, INTERRUPTED or ERROR. The Studio is stopped on every path."""
        start = self.clock.now()
        deadline = self.clock.wall() + self.cap_s  # the driver skips steps that no longer fit before this
        status = "ERROR"
        try:
            self.log(f"[watch] Studio: {self.studio_name} — starting on {MACHINE} (GPU billing starts)")
            self.studio.start(MACHINE)
            self.remote.run(f"cd {REPO_DIR} && git pull --ff-only", 300)
            self.remote.launch(self.session_id, deadline)
            status = "CAP"
            while self.clock.now() - start < self.cap_s:
                m = self.marker()
                if m:
                    status = m
                    break
                self.clock.sleep(self.poll_s)
        except KeyboardInterrupt:
            status = "INTERRUPTED"
        except Exception as e:
            self.log(f"[watch] error: {e!r}")
            status = "ERROR"
        finally:
            self.log(f"[watch] status={status}; copy back, then stop the Studio")
            try:
                left = self.cap_s - (self.clock.now() - start)  # no floor: past the cap we stop, not copy
                if left > 0:
                    self.remote.copy_back(self.session_id, self.dest, min(self.copy_timeout_s, left))
                else:
                    self.log("[watch] cap reached: skipping the copy, stopping now (copy by hand if needed)")
            except BaseException as e:  # incl. Ctrl-C and timeouts: never skip the stop
                self.log(f"[watch] copy back failed: {e!r}")
            finally:
                self._stop()
        return status

    def _stop(self) -> None:
        for i in range(self.stop_retries):
            try:
                self.studio.stop()
                self.log("[watch] Studio stopped")
                return
            except BaseException as e:
                self.log(f"[watch] STOP FAILED ({i + 1}/{self.stop_retries}): {e!r}")
                if isinstance(e, KeyboardInterrupt) and i == self.stop_retries - 1:
                    raise
        self.log("[watch] !!! COULD NOT STOP THE STUDIO — run: make studio-stop (credits are burning)")
        raise RuntimeError("studio still running")


# ---- real adapters (created in main only) -------------------------------------------------------------


class LightningStudio:
    def __init__(self, name: str | None):
        self.base = [sys.executable, str(HERE / "studio.py"), *(["--studio", name] if name else [])]

    def start(self, machine: str) -> None:
        subprocess.run([*self.base, "start", "--machine", machine], check=True)

    def stop(self) -> None:
        subprocess.run([*self.base, "stop"], check=True, timeout=900)


class SshRemote:
    def __init__(self, host: str):
        self.host = host

    def run(self, cmd: str, timeout: float) -> tuple[int, str]:
        p = subprocess.run(["ssh", "-A", self.host, cmd], capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout

    def launch(self, session_id: str, deadline: float) -> None:
        inner = f"SESSION_ID={session_id} SESSION_DEADLINE={int(deadline)} bash scripts/session3/run_all.sh"
        cmd = f"cd {REPO_DIR} && tmux new -d -s {TMUX_SESSION} {shlex.quote(inner)}"
        code, out = self.run(cmd, 120)
        if code != 0:
            raise RuntimeError(f"could not start the driver in tmux: {out}")

    def copy_back(self, session_id: str, dest: Path, timeout: float) -> None:
        """Both scp calls share ONE deadline of `timeout` seconds."""
        dest.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout
        for src in (f"{REPO_DIR}/results/session3/{session_id}", "~/session3.log"):
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("copy deadline reached")
            subprocess.run(["scp", "-r", f"{self.host}:{src}", str(dest)], timeout=left, check=False)


class LocalDryRun:
    """Runs the driver on this machine (DRY=1, fake engine) and stands in for the Studio."""

    def __init__(self, env: dict[str, str]):
        self.env, self.proc = {**os.environ, **env, "DRY": "1"}, None

    def start(self, machine: str) -> None:
        print(f"[dry-run] (no Studio) would start {machine}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        print("[dry-run] (no Studio) stopped")

    def run(self, cmd: str, timeout: float) -> tuple[int, str]:
        if "git pull" in cmd:
            return 0, ""
        p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout, cwd=ROOT)
        return p.returncode, p.stdout

    def launch(self, session_id: str, deadline: float) -> None:
        self.proc = subprocess.Popen(
            ["bash", str(SCRIPTS / "session3" / "run_all.sh")],
            env={**self.env, "SESSION_ID": session_id, "SESSION_DEADLINE": str(int(deadline))},
            cwd=ROOT,
        )

    def copy_back(self, session_id: str, dest: Path, timeout: float) -> None:
        print("[dry-run] results stay in results/session3/" + session_id)


def write_dry_run_configs(out: Path) -> dict[str, str]:
    """Probe / baseline / best-template experiments on the fake engine; returns the driver's env overrides."""
    import yaml

    out.mkdir(parents=True, exist_ok=True)
    spec = out / "spec.yaml"
    spec.write_text(  # short think time: the dry validation window is ~1 s
        "name: s\nclasses:\n  chat: {share: 1.0, first_tok: 20, out_tok: 8}\n"
        "turns: 1\nthink: {fixed_s: 0.2}\n"
    )
    fake = str(ROOT / "tests" / "fakes" / "fake_engine.py")
    engine = {
        "kind": "custom",
        "health": "/health",
        "command": [sys.executable, fake, "--port", "{port}", "--slowdown-at", "4"],
    }
    common = {
        "model_path": "-",
        "engine": engine,
        "workload": str(spec),
        "prompts": "words",
        "slo_tiers": {"standard": {"ttft_s": 1.0, "tpot_s": 0.050}},
        "pass_ratio": 0.9,
        "results_dir": str(out / "results"),
    }
    search = {"start": 2, "max_users": 16, "warmup_s": 0.2, "measure_s": 0.8, "rel_tol": 0}
    probe = {
        **common,
        "name": "dry-probe",
        "probe": {
            "concurrency": [1, 4],
            "warmup_s": 0.2,
            "measure_s": 0.8,
            "start_spread_s": 0.05,
            "ready_timeout_s": 3,
        },
        "variants": {
            "slow": {"decode-s": "0.008"},
            "broken": {"delay": "60"},  # never ready, like an OOM at start-up: the probe must go on
            "fast": {"decode-s": "0.002", "_env": {"SESSION3_DRY_MARK": "1"}},
        },
    }
    files = {
        "PROBE_EXP": probe,
        "BASE_EXP": {
            **common,
            "name": "dry-baseline",
            "search": search,
            "engine_args": {"decode-s": "0.008"},
        },
        "BEST_TEMPLATE": {**common, "name": "dry-best", "search": search},
    }
    prompts = out / "quality_prompts.txt"
    prompts.write_text(
        "Explain what a KV cache is.\nSummarise the plot of Hamlet in two lines.\nWrite a haiku about GPUs.\n"
    )
    env = {  # dry-run sizes for steps 04 / 06 (real values: 200 corpus prompts, 900 s at the predicted U)
        "QUALITY_PROMPTS_FILE": str(prompts),
        "QUALITY_N_PROMPTS": "3",
        "VALIDATION_MEASURE_S": "1",
        "VALIDATION_MAX_U": "8",
    }
    for key, exp in files.items():
        path = out / f"{key.lower()}.yaml"
        path.write_text(yaml.safe_dump(exp))
        env[key] = str(path)
    return env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--studio", default=DEFAULT_STUDIO, help="Studio name (default: %(default)s)")
    ap.add_argument("--host", default="inference-devbox-gcp", help="ssh host alias of the Studio")
    ap.add_argument("--session-id", default=time.strftime("%Y%m%d-%H%M"))
    ap.add_argument("--dest", type=Path, default=ROOT / "results" / "session3-back")
    ap.add_argument("--dry-run", action="store_true", help="run the driver locally against the fake engine")
    ap.add_argument("--cap-s", type=float, default=CAP_S)
    ap.add_argument("--poll-s", type=float, help=f"marker poll interval (default {POLL_S}, 2 with --dry-run)")
    return ap.parse_args(argv)


def main() -> None:
    a = parse_args()
    if a.dry_run:
        mk = ROOT / "results" / "session3" / a.session_id
        import tempfile

        studio = remote = LocalDryRun(write_dry_run_configs(Path(tempfile.mkdtemp(prefix="session3-dry-"))))
        marker_dir = str(mk)
    else:
        studio, remote, marker_dir = LightningStudio(a.studio), SshRemote(a.host), ""
    status = Watcher(
        studio,
        remote,
        a.session_id,
        a.dest,
        cap_s=a.cap_s,
        poll_s=a.poll_s or (DRY_POLL_S if a.dry_run else POLL_S),
        marker_dir=marker_dir,
        studio_name="(dry run: none)" if a.dry_run else a.studio,
    ).run()
    print(f"session {a.session_id}: {status}")
    sys.exit(0 if status == "DONE" else 1)


if __name__ == "__main__":
    main()
