"""Laptop side of a lightning GPU session: start the L4 Studio, run plan(s), and ALWAYS stop the Studio.

    python src/ops/lightning/watch.py --plan quant-cache --session 4 --id 20261010-0900
        [--hours H] [--studio NAME] [--host ALIAS] [--dest DIR] [--driver PATH]
    python src/ops/lightning/watch.py --plan quant-cache,int4 --session 4,4c   # ONE GPU start
    python src/ops/lightning/watch.py --plan quant-cache --session 4 --dry-run  # no Studio

Resume an interrupted session: run it again with the SAME --id (and plans / numbers). The run dirs are the
same, so every plan driver skips its finished steps (.done/<step>) and resumable steps go on.

Normally called through `python src/ops/lightning/cli.py session …` (or `make session`).

Flow: start L4 → `ssh -A` sync to origin/main (fail → stop) → the chain script in tmux: each plan in order,
`bash scripts/ops/run_plan.sh <plan>` with env SESSION_ID / SESSION_NO / SESSION_DIR / SESSION_LOG /
SESSION_DEADLINE (= its own start + the plan's time_cap_h) under `timeout`; then a short grace for the
laptop's copy and Studio().stop() ON the Studio (+ a separate deadman tmux), so the Studio stops itself even
when the laptop is gone. The laptop polls the LAST plan's DONE / FAILED marker and the Studio state (stopped
early → ALERT), copies every run's results + logs back, then stops the Studio. That stop sits in a `finally`:
it runs on DONE, FAILED, the cap, Ctrl-C, or any error (also a failed or hung copy). Copy comes BEFORE stop (a
stopped Studio can't be copied from) and has its own timeout, bounded by the time left under the cap. Results:
results/runs/<id>_session<N>_<plan>, log ~/session<N>.log, tmux session<first N>. Once <run>/HF.txt exists
(the driver pushed the heavy files to the HF runs repo) the heavy files are never copied back (laptop: `make
runs-pull SESSION=runs/<dir>`); copy-back is ALWAYS light-only: tar over ssh, .gitignore patterns excluded.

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

HOURS = 5.5  # default wall-clock cap of a session (--hours)
CAP_S = int(HOURS * 3600)
POLL_S = 60
DRY_POLL_S = 2
COPY_TIMEOUT_S = 180  # light files only (tar over ssh): seconds, not minutes
LAUNCH_RETRY_WAIT_S = 10
SSH_CONNECTION_ERROR = 255  # ssh's own exit code (e.g. "Connection reset"), not the remote command's
REPO_DIR = "~/llm-serving-bench"
MACHINE = "L4"
DEFAULT_STUDIO = (
    "inference-devbox-gcp"  # same as the Makefile's STUDIO ?=; studio.py's own default is deleted
)
HERE = Path(__file__).resolve().parent  # src/ops/lightning
ROOT = HERE.parents[2]
# = the heavy-output patterns of .gitignore: they live in the HF runs repo (scripts/data/data_hub.py)
HEAVY = [
    "*.answers.parquet",
    "*.canary.jsonl",
    "*.server.log",
    "levels/*.parquet",
    "gpu_U=*.parquet",
    "quality/raw/",
    "*.router.jsonl",
]


STUDIO_PYTHON = "/home/zeus/miniconda3/envs/cloudspace/bin/python"  # has lightning_sdk on the Studio
STOP_ON_STUDIO = f"cd ~ && {STUDIO_PYTHON} -c 'from lightning_sdk import Studio; Studio().stop()'"
GRACE_S = 300  # after the chain: time for the laptop to copy back before the Studio stops itself
DEADMAN_EXTRA_S = 900  # the deadman fires this long after the last plan's cap + grace
# Sync the Studio checkout to origin/main. Not `git pull`: a run's light files later committed to main
# (e.g. PR #58) sit untracked on the Studio and make a pull refuse (2026-10-09, #4d ran on old code).
# reset --hard rewrites tracked paths only; ignored heavy files stay. A runs.csv row is stashed first.
# Prints the new HEAD.
PULL = (
    "git stash push -q -- results/runs.csv 2>/dev/null; git fetch -q origin && git checkout -q -f main"
    " && git reset -q --hard origin/main && git rev-parse --short HEAD"
)

DRIVER = (
    # run from the repo root as `bash <driver> <plan>`; DRIVER env / --driver override
    "scripts/ops/run_plan.sh"
)


@dataclass(frozen=True)
class Session:
    """One run of a plan: which plan, under which GPU-session number, with which driver."""

    number: str = "0"
    plan: str = "-"
    driver: str = DRIVER
    log_path: str = ""  # default ~/session<N>.log

    @property
    def results(self) -> str:
        return "results/runs"

    def run_name(self, session_id: str) -> str:
        """results/runs/<id>_session<N>_<plan> (the HF runs repo mirrors it: runs/<same name>)."""
        return f"{session_id}_session{self.number}_{self.plan}"

    @property
    def log(self) -> str:
        return self.log_path or f"~/session{self.number}.log"

    @property
    def tmux(self) -> str:
        return f"session{self.number}"

    def env(self, session_id: str, deadline: float, root: str = "") -> dict[str, str]:
        """The driver contract; `root` prefixes SESSION_DIR (the repo dir where the driver runs)."""
        d = f"{self.results}/{self.run_name(session_id)}"
        return {
            "SESSION_ID": session_id,
            "SESSION_NO": self.number,
            "SESSION_DIR": f"{root}/{d}" if root else d,
            "SESSION_LOG": f"{root}/{d}/session.log" if root else f"{d}/session.log",
            "SESSION_DEADLINE": str(int(deadline)),
        }


def plan_cap_s(plan: str, root: Path = ROOT) -> float:
    """configs/plans/<family>/<plan>.yaml time_cap_h in seconds (5.5 h: the plan has none or is unknown)."""
    import yaml

    found = sorted((root / "configs" / "plans").rglob(f"{plan}.yaml"))
    path = found[0] if found else root / "configs" / "plans" / f"{plan}.yaml"
    cfg = yaml.safe_load(path.read_text()) if path.exists() else {}
    return float((cfg or {}).get("time_cap_h", HOURS)) * 3600


def chain_script(
    sessions: list[Session],
    session_id: str,
    caps_s: list[float],
    *,
    repo: str = REPO_DIR,
    timeout: bool = True,
    stop_cmd: str | None = None,
    grace_s: float = GRACE_S,
) -> str:
    """The bash run on the Studio (one tmux): each plan in order with its own env, deadline and `timeout`,
    then (stop_cmd) a grace for the laptop's copy and the Studio's own stop. A plan that fails or hits its cap
    never blocks the next one (each driver writes DONE / FAILED and resumes from .done/ when re-run)."""
    lines = [f"cd {repo} || exit 1"]
    for s, cap in zip(sessions, caps_s, strict=True):
        env = s.env(session_id, 0)
        env.pop("SESSION_DEADLINE")
        assign = " ".join(f"{k}={v}" for k, v in env.items())
        bound = f"timeout --signal=INT -k 60 {int(cap) + 300} " if timeout else ""
        lines.append(f'echo "[chain $(date +%H:%M:%S)] start {s.plan} (session {s.number})" >> {s.log}')
        lines.append(
            f"{assign} SESSION_DEADLINE=$(( $(date +%s) + {int(cap)} )) "
            f"{bound}bash {s.driver} {s.plan} 2>&1 | tee -a {s.log}"
        )
    if stop_cmd:
        last = sessions[-1].log
        lines += [
            f'echo "[chain $(date +%H:%M:%S)] all plans ended; Studio stops in {int(grace_s)} s" >> {last}',
            f"sleep {int(grace_s)}",
            stop_cmd,
        ]
    return "\n".join(lines) + "\n"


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
    session: Session = field(default_factory=Session)

    def __post_init__(self):
        self.marker_dir = (
            self.marker_dir or f"{REPO_DIR}/{self.session.results}/{self.session.run_name(self.session_id)}"
        )

    def marker(self) -> str | None:
        """'DONE' / 'FAILED' once the driver wrote one; None while it runs (or ssh hiccups)."""
        try:
            code, out = self.remote.run(
                f"for m in DONE FAILED; do [ -e {self.marker_dir}/$m ] && echo $m && exit 0; done; exit 1", 60
            )
        except Exception as e:  # a flaky ssh must not end the session early
            self.log(f"[watch] marker poll failed: {e}")
            return None
        found = [ln.strip() for ln in out.splitlines() if ln.strip() in ("DONE", "FAILED")]
        if code == 0 and not found and out.strip():  # a login banner / profile echo around the marker
            self.log(f"[watch] marker poll: unexpected output {out.strip()[-200:]!r}")
        return found[-1] if code == 0 and found else None

    def run(self) -> str:
        """Returns DONE, FAILED, CAP, INTERRUPTED or ERROR. The Studio is stopped on every path."""
        start = self.clock.now()
        deadline = self.clock.wall() + self.cap_s  # the driver skips steps that no longer fit before this
        status = "ERROR"
        try:
            self.log(f"[watch] Studio: {self.studio_name} — starting on {MACHINE} (GPU billing starts)")
            self.studio.start(MACHINE)
            code, out = self.remote.run(f"cd {REPO_DIR} && {PULL}", 300)
            if code != 0:  # never run a plan on a stale checkout
                raise RuntimeError(f"could not sync the Studio checkout to origin/main: {out.strip()[-300:]}")
            self.log(f"[watch] Studio checkout at {out.strip().splitlines()[-1] if out.strip() else '?'}")
            self.remote.launch(self.session_id, deadline)
            status = "CAP"
            while self.clock.now() - start < self.cap_s:
                m = self.marker()
                if m:
                    status = m
                    break
                if not self._studio_running():
                    status = "STUDIO_STOPPED"
                    self.log(
                        "[watch] !!! ALERT: the Studio stopped before the last plan wrote DONE / FAILED —"
                    )
                    self.log(f"[watch] !!! resume: same --id {self.session_id} (finished steps are skipped)")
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

    def _studio_running(self) -> bool:
        """False only when the Studio says it is stopped / stopping; unknown (no method, API error) → True."""
        try:
            return getattr(self.studio, "running", lambda: True)()
        except Exception as e:
            self.log(f"[watch] studio status failed: {e}")
            return True

    def _stop(self) -> None:
        for i in range(self.stop_retries):
            if i and not self._studio_running():  # the Studio stopped itself (chain self-stop / deadman)
                self.log("[watch] Studio already stopped")
                return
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

    def running(self) -> bool:
        out = subprocess.run([*self.base, "status"], capture_output=True, text=True, timeout=120).stdout
        return not any(f"status={s}" in out for s in ("Stopped", "Stopping"))


class SshRemote:
    def __init__(
        self,
        host: str,
        session: Session,
        sessions: list[Session] | None = None,
        caps_s: list[float] | None = None,
    ):
        self.host, self.session = host, session
        self.sessions = sessions or [session]
        self.caps_s = caps_s or [CAP_S] * len(self.sessions)

    def run_full(self, cmd: str, timeout: float) -> tuple[int, str, str]:
        p = subprocess.run(["ssh", "-A", self.host, cmd], capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr

    def run(self, cmd: str, timeout: float) -> tuple[int, str]:
        code, out, _ = self.run_full(cmd, timeout)
        return code, out

    def launch(self, session_id: str, deadline: float) -> None:
        """The chain in tmux <first plan's tmux name>, plus a deadman tmux that stops the Studio at the end
        (+ grace + DEADMAN_EXTRA_S) whatever happens to the chain or the laptop."""
        script = chain_script(self.sessions, session_id, self.caps_s, stop_cmd=STOP_ON_STUDIO)
        path = f"~/chain_{session_id}.sh"
        dead_s = int(sum(self.caps_s)) + len(self.caps_s) * 300 + GRACE_S + DEADMAN_EXTRA_S
        deadman = f"sleep {dead_s}; echo deadman-stop >> {self.session.log}; {STOP_ON_STUDIO}"
        chain, dm = self.sessions[0].tmux, f"deadman_{session_id}"
        # idempotent: an existing tmux session is left alone, so a retry never starts the chain twice
        chain_cmd = shlex.quote(f"bash {path}")
        cmd = (
            f"cat > {path} <<'CHAIN_EOF'\n{script}CHAIN_EOF\n"
            f"(tmux has-session -t {chain} 2>/dev/null || tmux new -d -s {chain} {chain_cmd}) && "
            f"(tmux has-session -t {dm} 2>/dev/null || tmux new -d -s {dm} {shlex.quote(deadman)})"
        )
        for attempt in (1, 2):
            code, out, err = self.run_full(cmd, 120)
            if code == 0:
                return
            if code == SSH_CONNECTION_ERROR and attempt == 1:  # safe: the command above is idempotent
                time.sleep(LAUNCH_RETRY_WAIT_S)
                continue
            break
        raise RuntimeError(
            f"could not start the chain in tmux (exit {code}, attempt {attempt}): "
            f"stdout={out.strip()[-300:]!r} stderr={err.strip()[-500:]!r}"
        )

    def copy_back(self, session_id: str, dest: Path, timeout: float) -> None:
        """Every plan's run dir + log, LIGHT files only; all calls share ONE deadline of `timeout` seconds."""
        dest.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout
        for s in self.sessions:
            src_dir = f"{REPO_DIR}/{s.results}/{s.run_name(session_id)}"
            for src in (src_dir, s.log):
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("copy deadline reached")
                p = subprocess.run(["ssh", self.host, tar_command(src)], capture_output=True, timeout=left)
                if p.returncode != 0:
                    print(f"[watch] copy of {src} failed (exit {p.returncode}): {p.stderr.decode()[-300:]}")
                    continue
                x = subprocess.run(["tar", "-xzf", "-", "-C", str(dest)], input=p.stdout, capture_output=True)
                if x.returncode != 0:
                    print(f"[watch] untar of {src} failed: {x.stderr.decode()[-300:]}")


def tar_command(src: str) -> str:
    """Remote command: tar.gz of `src` (relative to its parent) on stdout, without the heavy files
    (they are in the HF runs repo). Light files are KBs, so this takes seconds."""
    ex = " ".join(f"--exclude={shlex.quote(p)}" for p in HEAVY)
    return f"cd $(dirname {src}) && tar -czf - {ex} $(basename {src})"


class LocalDryRun:
    """Runs the driver on this machine (DRY=1, fake engine) and stands in for the Studio."""

    def __init__(
        self,
        session: Session,
        root: Path = ROOT,
        sessions: list[Session] | None = None,
        caps_s: list[float] | None = None,
    ):
        self.env, self.proc, self.session, self.root = {**os.environ, "DRY": "1"}, None, session, root
        self.sessions = sessions or [session]
        self.caps_s = caps_s or [CAP_S] * len(self.sessions)

    def start(self, machine: str) -> None:
        print(f"[dry-run] (no Studio) would start {machine}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        print("[dry-run] (no Studio) stopped")

    def run(self, cmd: str, timeout: float) -> tuple[int, str]:
        if "git fetch" in cmd or "git stash" in cmd:
            return 0, ""
        p = subprocess.run(
            ["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout, cwd=self.root
        )
        return p.returncode, p.stdout

    def launch(self, session_id: str, deadline: float) -> None:
        """The same chain as on the Studio, locally: no `timeout` (absent on macOS), no self-stop."""
        sessions = [
            Session(
                s.number, s.plan, s.driver, str(self.root / s.results / s.run_name(session_id) / "chain.log")
            )
            for s in self.sessions
        ]
        for s in sessions:
            (self.root / s.results / s.run_name(session_id)).mkdir(parents=True, exist_ok=True)
        script = chain_script(sessions, session_id, self.caps_s, repo=str(self.root), timeout=False)
        self.proc = subprocess.Popen(["bash", "-c", script], env=self.env, cwd=self.root)

    def copy_back(self, session_id: str, dest: Path, timeout: float) -> None:
        print(f"[dry-run] results stay in {self.session.results}/{self.session.run_name(session_id)}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True, help="plan name(s), comma-separated: configs/plans/*/<plan>.yaml")
    ap.add_argument(
        "--session",
        required=True,
        help="GPU-session number(s) N, one per plan (→ results/runs/<id>_session<N>_<plan>)",
    )
    ap.add_argument("--id", default=time.strftime("%Y%m%d-%H%M"), help="run id (default: now)")
    ap.add_argument("--studio", default=DEFAULT_STUDIO, help="Studio name (default: %(default)s)")
    ap.add_argument("--host", default="inference-devbox-gcp", help="ssh host alias of the Studio")
    ap.add_argument(
        "--hours", type=float, help="wall-clock cap (default: sum of the plans' time_cap_h + grace)"
    )
    ap.add_argument("--dest", type=Path, help="default: results/runs-back")
    ap.add_argument("--driver", default=os.environ.get("DRIVER", DRIVER), help="default: %(default)s")
    ap.add_argument("--dry-run", action="store_true", help="run the driver locally with DRY=1 (fake engine)")
    ap.add_argument("--poll-s", type=float, help=f"marker poll interval (default {POLL_S}, 2 with --dry-run)")
    a = ap.parse_args(argv)
    a.plans, a.numbers = a.plan.split(","), a.session.split(",")
    if len(a.plans) != len(a.numbers):
        ap.error(f"{len(a.plans)} plans but {len(a.numbers)} session numbers (one per plan)")
    return a


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    root = root or ROOT
    a = parse_args(argv)
    sessions = [Session(n, p, a.driver) for p, n in zip(a.plans, a.numbers, strict=True)]
    caps = [plan_cap_s(p, root) for p in a.plans]
    session = sessions[-1]  # the watcher waits for the LAST plan's marker
    hours = a.hours or (sum(caps) + len(caps) * 300 + GRACE_S) / 3600
    if a.dry_run:
        studio = remote = LocalDryRun(session, root, sessions, caps)
        marker_dir = str(root / session.results / session.run_name(a.id))
    else:
        studio, remote, marker_dir = LightningStudio(a.studio), SshRemote(a.host, session, sessions, caps), ""
    status = Watcher(
        studio,
        remote,
        a.id,
        a.dest or root / "results" / "runs-back",
        cap_s=hours * 3600,
        poll_s=a.poll_s or (DRY_POLL_S if a.dry_run else POLL_S),
        marker_dir=marker_dir,
        studio_name="(dry run: none)" if a.dry_run else a.studio,
        session=session,
    ).run()
    print(f"session {a.id}: {status}")
    return 0 if status == "DONE" else 1


if __name__ == "__main__":
    sys.exit(main())
