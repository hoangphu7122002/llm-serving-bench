"""The watcher must stop the Studio on EVERY exit path, and copy results back before stopping."""

import pytest
from script_loader import load_script

watch = load_script("vendors/lightning/watch")


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeStudio:
    def __init__(self, events, start_error=None, stop_failures=0):
        self.events, self.start_error, self.stop_failures = events, start_error, stop_failures

    def start(self, machine):
        self.events.append(f"start {machine}")
        if self.start_error:
            raise self.start_error

    def stop(self):
        self.events.append("stop")
        if self.stop_failures:
            self.stop_failures -= 1
            raise RuntimeError("api down")


class FakeRemote:
    def __init__(self, events, marker_after=None, marker="DONE", copy_error=None, launch_error=None):
        self.events, self.marker_after, self.marker = events, marker_after, marker
        self.copy_error, self.launch_error, self.polls, self.copy_timeout = copy_error, launch_error, 0, None

    def run(self, cmd, timeout):
        if "DONE FAILED" in cmd:
            self.polls += 1
            if self.marker_after is not None and self.polls > self.marker_after:
                return 0, self.marker + "\n"
            return 1, ""
        self.events.append("pull")
        return 0, ""

    def launch(self, session_id, deadline):
        self.events.append("launch")
        self.deadline = deadline
        if self.launch_error:
            raise self.launch_error

    def copy_back(self, session_id, dest, timeout):
        self.events.append("copy")
        self.copy_timeout = timeout
        if self.copy_error:
            raise self.copy_error


def make(tmp_path, studio_kw=None, remote_kw=None, **kw):
    events: list[str] = []
    clock = FakeClock()
    w = watch.Watcher(
        FakeStudio(events, **(studio_kw or {})),
        FakeRemote(events, **(remote_kw or {})),
        "s1",
        tmp_path,
        clock=watch.Clock(now=clock.now, sleep=clock.sleep, wall=lambda: 1_000_000.0 + clock.t),
        log=lambda *_: None,
        **kw,
    )
    return w, events, clock


@pytest.mark.parametrize("marker", ["DONE", "FAILED"])
def test_marker_ends_the_session_copy_then_stop(tmp_path, marker):
    w, events, _ = make(tmp_path, remote_kw={"marker_after": 2, "marker": marker})
    assert w.run() == marker
    assert events == ["start L4", "pull", "launch", "copy", "stop"]


def test_cap_stops_the_studio_without_copying(tmp_path):
    w, events, clock = make(tmp_path, cap_s=1000, poll_s=100, copy_timeout_s=600)
    assert w.run() == "CAP"
    assert events[-1] == "stop" and "copy" not in events  # nothing left under the cap: stop first
    assert clock.t >= 1000


def test_slow_copy_near_the_cap_never_delays_the_stop_past_the_cap(tmp_path):
    """DONE ~100 s before the cap while scp would take 1000 s: the copy gets only the time that is left."""
    w, events, clock = make(
        tmp_path, cap_s=1000, poll_s=100, copy_timeout_s=600, remote_kw={"marker_after": 8}
    )
    real_copy = w.remote.copy_back

    def slow_copy(session_id, dest, timeout):
        real_copy(session_id, dest, timeout)
        clock.t += min(timeout, 1000)  # scp runs until its timeout fires

    w.remote.copy_back = slow_copy
    stopped_at = []
    w.studio.stop = lambda: stopped_at.append(clock.t)
    assert w.run() == "DONE"
    assert w.remote.copy_timeout <= 200 and stopped_at[0] <= 1000 + 100  # cap + one poll interval


def test_ctrl_c_while_polling_still_stops(tmp_path):
    w, events, _ = make(tmp_path)

    def boom(*_):
        raise KeyboardInterrupt

    w.clock = watch.Clock(now=lambda: 0.0, sleep=boom)
    assert w.run() == "INTERRUPTED"
    assert events[-2:] == ["copy", "stop"]


def test_failed_copy_never_skips_the_stop(tmp_path):
    for err in (RuntimeError("scp failed"), KeyboardInterrupt(), TimeoutError()):
        w, events, _ = make(tmp_path, remote_kw={"marker_after": 0, "copy_error": err})
        assert w.run() == "DONE"
        assert events[-2:] == ["copy", "stop"]


def test_start_or_launch_error_still_stops(tmp_path):
    w, events, _ = make(tmp_path, studio_kw={"start_error": RuntimeError("no capacity")})
    assert w.run() == "ERROR"
    assert events[-1] == "stop"
    w, events, _ = make(tmp_path, remote_kw={"launch_error": RuntimeError("tmux")})
    assert w.run() == "ERROR"
    assert events[-1] == "stop"


def test_stop_is_retried_then_reported_loudly(tmp_path):
    w, events, _ = make(tmp_path, studio_kw={"stop_failures": 2}, remote_kw={"marker_after": 0})
    assert w.run() == "DONE"
    assert events.count("stop") == 3
    w, events, _ = make(tmp_path, studio_kw={"stop_failures": 99}, remote_kw={"marker_after": 0})
    with pytest.raises(RuntimeError, match="still running"):
        w.run()
    assert events.count("stop") == 3


def test_flaky_marker_poll_does_not_end_the_session(tmp_path):
    w, events, _ = make(tmp_path, remote_kw={"marker_after": 3})
    real = w.remote.run
    calls = {"n": 0}

    def flaky(cmd, timeout):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("ssh dropped")
        return real(cmd, timeout)

    w.remote.run = flaky
    assert w.run() == "DONE"


def test_importing_the_module_touches_no_studio():
    assert not hasattr(watch, "Studio")  # real adapters exist but are only built by main()
    assert watch.CAP_S == 5.5 * 3600


def test_default_studio_is_the_gcp_one_and_its_name_is_printed_before_start(tmp_path):
    base = ["--plan", "p", "--session", "4"]
    assert watch.parse_args(base).studio == "inference-devbox-gcp"
    assert watch.parse_args([*base, "--studio", "x"]).studio == "x"
    w, events, _ = make(tmp_path, remote_kw={"marker_after": 0})
    lines = []
    w.log = lines.append
    w.run()
    assert "inference-devbox-gcp" in lines[0] and "starting" in lines[0]


def test_deadline_is_start_plus_cap_in_epoch_seconds(tmp_path):
    w, _, _ = make(tmp_path, remote_kw={"marker_after": 0}, cap_s=8100)
    w.run()
    assert w.remote.deadline == 1_000_000.0 + 8100


S4 = watch.Session("4", "quant-cache")


def test_session_names_driver_env_log_and_results_from_plan_and_number(tmp_path):
    assert S4.driver == "scripts/run_plan.sh" and S4.log == "~/session4.log" and S4.results == "results/runs"
    env = S4.env("s1", 1234.5)
    assert env == {
        "SESSION_ID": "s1",
        "SESSION_NO": "4",
        "SESSION_DIR": "results/runs/s1_session4_quant-cache",
        "SESSION_LOG": "results/runs/s1_session4_quant-cache/session.log",
        "SESSION_DEADLINE": "1234",
    }
    w, _, _ = make(tmp_path, session=S4)
    assert w.marker_dir.endswith("results/runs/s1_session4_quant-cache")
    a = watch.parse_args(["--plan", "quant-cache", "--session", "4"])
    assert a.hours == 5.5 and a.driver == "scripts/run_plan.sh" and not a.dry_run


def test_ssh_launch_runs_the_plan_driver_in_its_tmux(monkeypatch):
    remote = watch.SshRemote("host", S4)
    sent = []
    monkeypatch.setattr(remote, "run", lambda cmd, timeout: (sent.append(cmd), (0, ""))[1])
    remote.launch("abc", 1234.0)
    assert "tmux new -d -s session4" in sent[0] and "bash scripts/run_plan.sh quant-cache" in sent[0]
    assert "SESSION_DEADLINE=1234" in sent[0] and "SESSION_NO=4" in sent[0]


def test_light_copy_leaves_the_heavy_files_in_the_hf_runs_repo(tmp_path):
    full = watch.copy_command("h", "~/x", tmp_path, light=False)
    assert full[:2] == ["scp", "-r"]
    light = watch.copy_command("h", "~/x", tmp_path, light=True)
    assert (
        light[0] == "rsync" and "--exclude=*.answers.parquet" in light and "--exclude=quality/raw/" in light
    )


def _stub_driver(tmp_path, body):
    d = tmp_path / "driver.sh"
    d.write_text(body)
    return str(d)


def test_dry_run_reaches_done_with_a_stub_driver(tmp_path):
    driver = _stub_driver(
        tmp_path,
        'test "$DRY" = 1 && test "$1" = demo || exit 1\n'
        'mkdir -p "$SESSION_DIR" && echo "$SESSION_NO" > "$SESSION_DIR/DONE"\n',
    )
    argv = [
        "--plan",
        "demo",
        "--session",
        "9",
        "--id",
        "t1",
        "--driver",
        driver,
        "--dry-run",
        "--poll-s",
        "0.05",
    ]
    assert watch.main(argv, root=tmp_path) == 0
    assert (tmp_path / "results/runs/t1_session9_demo/DONE").read_text().strip() == "9"


def test_dry_run_reports_a_failed_driver(tmp_path):
    driver = _stub_driver(tmp_path, 'mkdir -p "$SESSION_DIR" && touch "$SESSION_DIR/FAILED"\n')
    argv = [
        "--plan",
        "demo",
        "--session",
        "9",
        "--id",
        "t2",
        "--driver",
        driver,
        "--dry-run",
        "--poll-s",
        "0.05",
    ]
    assert watch.main(argv, root=tmp_path) == 1
