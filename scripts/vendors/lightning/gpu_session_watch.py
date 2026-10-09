"""Laptop side of a GPU session: start the L4 Studio, run the driver, and ALWAYS stop the Studio.

    python scripts/vendors/lightning/gpu_session_watch.py [--session 3|4] [--studio NAME] [--session-id ID]
        [--dest DIR] [--cap-s S]          (--session 3 by default; --studio defaults to inference-devbox-gcp)
    python scripts/vendors/lightning/gpu_session_watch.py --session 4 --dry-run  # fake engine, no Studio

Flow: start L4 → `ssh -A` git pull → driver in tmux (scripts/session<N>/run_all.sh) → poll the DONE / FAILED
marker → copy the session's results + log back → stop the Studio. The stop sits in a `finally`: it runs on
DONE, FAILED, the cap, Ctrl-C, or any error (also a failed or hung copy). Copy comes BEFORE stop
(a stopped Studio can't be copied from) and has its own timeout, bounded by the time left under the cap.
Per session (SESSIONS): driver, cap (3: 2 h 15 · 4: 5 h 30), log ~/session<N>.log, results/session<N>/<id>,
tmux name. Session 4 pushes its heavy files to the HF runs repo itself (step 08), so once <id>/HF.txt exists
only the light files are copied back (rsync, the .gitignore patterns excluded); without HF.txt everything is
copied.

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

CAP_S = 2 * 3600 + 15 * 60  # session 3
POLL_S = 60
DRY_POLL_S = 2
COPY_TIMEOUT_S = 600
REPO_DIR = "~/llm-serving-bench"
MACHINE = "L4"
DEFAULT_STUDIO = (
    "inference-devbox-gcp"  # same as the Makefile's STUDIO ?=; studio.py's own default is deleted
)
HERE = Path(__file__).resolve().parent  # scripts/vendors/lightning
SCRIPTS = HERE.parents[1]
ROOT = SCRIPTS.parent
HEAVY = [  # = the heavy-output patterns of .gitignore: they live in the HF runs repo (scripts/data_hub.py)
    "*.answers.parquet",
    "*.canary.jsonl",
    "*.server.log",
    "levels/*.parquet",
    "gpu_U=*.parquet",
    "quality/raw/",
]


@dataclass(frozen=True)
class Session:
    """What differs between GPU sessions: driver script, wall-clock cap, where results and the log go."""

    number: str
    cap_s: float
    light_copy: bool = False  # copy back only light files when the driver pushed the heavy ones (HF.txt)

    @property
    def driver(self) -> str:
        return f"scripts/session{self.number}/run_all.sh"

    @property
    def results(self) -> str:
        return f"results/session{self.number}"

    @property
    def log(self) -> str:
        return f"~/session{self.number}.log"

    @property
    def tmux(self) -> str:
        return f"session{self.number}"


SESSIONS = {
    "3": Session("3", CAP_S),
    "4": Session("4", 5 * 3600 + 30 * 60, light_copy=True),
}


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
    session: Session = SESSIONS["3"]

    def __post_init__(self):
        self.marker_dir = self.marker_dir or f"{REPO_DIR}/{self.session.results}/{self.session_id}"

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
    def __init__(self, host: str, session: Session = SESSIONS["3"]):
        self.host, self.session = host, session

    def run(self, cmd: str, timeout: float) -> tuple[int, str]:
        p = subprocess.run(["ssh", "-A", self.host, cmd], capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout

    def launch(self, session_id: str, deadline: float) -> None:
        inner = f"SESSION_ID={session_id} SESSION_DEADLINE={int(deadline)} bash {self.session.driver}"
        cmd = f"cd {REPO_DIR} && tmux new -d -s {self.session.tmux} {shlex.quote(inner)}"
        code, out = self.run(cmd, 120)
        if code != 0:
            raise RuntimeError(f"could not start the driver in tmux: {out}")

    def copy_back(self, session_id: str, dest: Path, timeout: float) -> None:
        """All copy calls share ONE deadline of `timeout` seconds."""
        dest.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout
        src_dir = f"{REPO_DIR}/{self.session.results}/{session_id}"
        light = self.session.light_copy and self.run(f"test -e {src_dir}/HF.txt", 60)[0] == 0
        for src in (src_dir, self.session.log):
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("copy deadline reached")
            subprocess.run(copy_command(self.host, src, dest, light), timeout=left, check=False)


def copy_command(host: str, src: str, dest: Path, light: bool) -> list[str]:
    """scp -r everything, or rsync without the heavy files (already in the HF runs repo)."""
    if not light:
        return ["scp", "-r", f"{host}:{src}", str(dest)]
    return ["rsync", "-a", *[f"--exclude={p}" for p in HEAVY], f"{host}:{src}", str(dest)]


class LocalDryRun:
    """Runs the driver on this machine (DRY=1, fake engine) and stands in for the Studio."""

    def __init__(self, env: dict[str, str], session: Session = SESSIONS["3"]):
        self.env, self.proc, self.session = {**os.environ, **env, "DRY": "1"}, None, session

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
            ["bash", str(ROOT / self.session.driver)],
            env={**self.env, "SESSION_ID": session_id, "SESSION_DEADLINE": str(int(deadline))},
            cwd=ROOT,
        )

    def copy_back(self, session_id: str, dest: Path, timeout: float) -> None:
        print(f"[dry-run] results stay in {self.session.results}/{session_id}")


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
    ap.add_argument("--session", choices=sorted(SESSIONS), default="3", help="GPU session (default: 3)")
    ap.add_argument("--studio", default=DEFAULT_STUDIO, help="Studio name (default: %(default)s)")
    ap.add_argument("--host", default="inference-devbox-gcp", help="ssh host alias of the Studio")
    ap.add_argument("--session-id", default=time.strftime("%Y%m%d-%H%M"))
    ap.add_argument("--dest", type=Path, help="default: results/session<N>-back")
    ap.add_argument("--dry-run", action="store_true", help="run the driver locally against the fake engine")
    ap.add_argument(
        "--cap-s", type=float, help="wall-clock cap (default: 2 h 15 for session 3, 5 h 30 for 4)"
    )
    ap.add_argument("--poll-s", type=float, help=f"marker poll interval (default {POLL_S}, 2 with --dry-run)")
    return ap.parse_args(argv)


def dry_run_configs(session: Session, out: Path) -> dict[str, str]:
    if session.number == "3":
        return write_dry_run_configs(out)
    sys.path.insert(0, str(SCRIPTS))
    import session4_steps

    return session4_steps.write_dry_configs(out)


def main() -> None:
    a = parse_args()
    session = SESSIONS[a.session]
    if a.dry_run:
        mk = ROOT / session.results / a.session_id
        import tempfile

        cfg = dry_run_configs(session, Path(tempfile.mkdtemp(prefix=f"session{session.number}-dry-")))
        studio = remote = LocalDryRun(cfg, session)
        marker_dir = str(mk)
    else:
        studio, remote, marker_dir = LightningStudio(a.studio), SshRemote(a.host, session), ""
    status = Watcher(
        studio,
        remote,
        a.session_id,
        a.dest or ROOT / "results" / f"session{session.number}-back",
        cap_s=a.cap_s or session.cap_s,
        poll_s=a.poll_s or (DRY_POLL_S if a.dry_run else POLL_S),
        marker_dir=marker_dir,
        studio_name="(dry run: none)" if a.dry_run else a.studio,
        session=session,
    ).run()
    print(f"session {a.session_id}: {status}")
    sys.exit(0 if status == "DONE" else 1)


if __name__ == "__main__":
    main()
