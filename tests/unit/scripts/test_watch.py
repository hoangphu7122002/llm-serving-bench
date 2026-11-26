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
    def __init__(
        self, events, marker_after=None, marker="DONE", copy_error=None, launch_error=None, pull_code=0
    ):
        self.events, self.marker_after, self.marker, self.pull_code = events, marker_after, marker, pull_code
        self.copy_error, self.launch_error, self.polls, self.copy_timeout = copy_error, launch_error, 0, None

    def run(self, cmd, timeout):
        if "DONE FAILED" in cmd:
            self.polls += 1
            if self.marker_after is not None and self.polls > self.marker_after:
                return 0, self.marker + "\n"
            return 1, ""
        self.events.append("pull")
        return (
            self.pull_code,
            "297e01f\n" if self.pull_code == 0 else "error: untracked files would be overwritten",
        )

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
    assert S4.driver == "scripts/ops/run_plan.sh" and S4.log == "~/session4.log"
    assert S4.results == "results/runs"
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
    # None → the plans' caps
    assert a.hours is None and a.driver == "scripts/ops/run_plan.sh" and not a.dry_run


def test_ssh_launch_runs_the_chain_in_tmux_with_a_self_stop_and_a_deadman(monkeypatch):
    remote = watch.SshRemote("host", S4, caps_s=[3600])
    sent = []
    monkeypatch.setattr(remote, "run_full", lambda cmd, timeout: (sent.append(cmd), (0, "", ""))[1])
    remote.launch("abc", 1234.0)
    assert "cat > ~/chain_abc.sh" in sent[0] and "tmux new -d -s session4 'bash ~/chain_abc.sh'" in sent[0]
    assert "bash scripts/ops/run_plan.sh quant-cache" in sent[0] and "SESSION_NO=4" in sent[0]
    assert "SESSION_DEADLINE=$(( $(date +%s) + 3600 ))" in sent[0]  # each plan: its own start + its cap
    assert sent[0].count("Studio().stop()") == 2  # the chain's own stop + the deadman's
    assert "tmux new -d -s deadman_abc" in sent[0] and "sleep 5100" in sent[0]  # 3600 + 300 + grace 300 + 900


S4C = watch.Session("4c", "int4")


def test_chain_runs_each_plan_in_order_with_its_own_env_cap_and_timeout_then_stops():
    script = watch.chain_script([S4, S4C], "id1", [7200, 3600], stop_cmd="STOP", grace_s=300)
    lines = script.splitlines()
    runs = [ln for ln in lines if "bash scripts/ops/run_plan.sh" in ln]
    assert len(runs) == 2 and "quant-cache" in runs[0] and "int4" in runs[1]
    assert "SESSION_DIR=results/runs/id1_session4_quant-cache" in runs[0] and "+ 7200 ))" in runs[0]
    assert (
        "SESSION_DIR=results/runs/id1_session4c_int4" in runs[1]
        and "timeout --signal=INT -k 60 3900" in runs[1]
    )
    assert "tee -a ~/session4c.log" in runs[1]
    assert lines[-2:] == ["sleep 300", "STOP"]  # grace for the laptop's copy, then the Studio stops itself
    local = watch.chain_script([S4], "id1", [60], repo="/tmp/r", timeout=False)
    assert "timeout" not in local and "STOP" not in local and local.startswith("cd /tmp/r")


def test_plans_and_session_numbers_must_pair_up(capsys):
    a = watch.parse_args(["--plan", "quant-cache,int4", "--session", "4,4c"])
    assert a.plans == ["quant-cache", "int4"] and a.numbers == ["4", "4c"]
    with pytest.raises(SystemExit):
        watch.parse_args(["--plan", "quant-cache,int4", "--session", "4"])


def test_plan_cap_comes_from_the_plan_yaml(tmp_path):
    (tmp_path / "configs/plans").mkdir(parents=True)
    (tmp_path / "configs/plans/p.yaml").write_text("name: p\ntime_cap_h: 1.5\n")
    assert watch.plan_cap_s("p", tmp_path) == 5400
    assert watch.plan_cap_s("missing", tmp_path) == 5.5 * 3600


def test_studio_stopped_early_raises_an_alert_and_still_copies_and_stops(tmp_path):
    w, events, _ = make(tmp_path)  # no marker ever
    w.studio.running = lambda: False
    lines = []
    w.log = lines.append
    assert w.run() == "STUDIO_STOPPED"
    assert events[-2:] == ["copy", "stop"] and any("ALERT" in ln for ln in lines)
    assert any("--id s1" in ln for ln in lines)  # tells how to resume


def test_unknown_studio_state_never_ends_the_session(tmp_path):
    w, events, _ = make(tmp_path, remote_kw={"marker_after": 2})

    def broken():
        raise RuntimeError("api down")

    w.studio.running = broken
    assert w.run() == "DONE"


def test_copy_back_is_light_only_tar_over_ssh():
    cmd = watch.tar_command("~/r/results/runs/x")
    assert cmd.startswith("cd $(dirname ~/r/results/runs/x) && tar -czf -")
    assert "--exclude='*.answers.parquet'" in cmd and "--exclude=quality/raw/" in cmd
    assert "rsync" not in cmd and watch.COPY_TIMEOUT_S <= 180


def _ssh(monkeypatch, results):
    remote = watch.SshRemote("host", S4, caps_s=[3600])
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv[-1])
        code, out, err = results.pop(0)
        return watch.subprocess.CompletedProcess(argv, code, out, err)

    monkeypatch.setattr(watch.subprocess, "run", fake_run)
    monkeypatch.setattr(watch.time, "sleep", lambda s: None)
    return remote, calls


def test_launch_error_carries_exit_code_and_stderr(monkeypatch):
    remote, _ = _ssh(monkeypatch, [(1, "", "tmux: duplicate session")])
    with pytest.raises(RuntimeError, match=r"exit 1.*duplicate session"):
        remote.launch("abc", 0.0)


def test_launch_retries_once_on_ssh_connection_error_and_is_idempotent(monkeypatch):
    remote, calls = _ssh(monkeypatch, [(255, "", "Connection reset"), (0, "", "")])
    remote.launch("abc", 0.0)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert "tmux has-session -t session4 2>/dev/null ||" in calls[0]  # a retry never starts the chain twice
    assert "tmux has-session -t deadman_abc 2>/dev/null ||" in calls[0]


def test_launch_gives_up_after_one_retry_and_never_retries_other_errors(monkeypatch):
    remote, calls = _ssh(monkeypatch, [(255, "", "reset"), (255, "", "reset again")])
    with pytest.raises(RuntimeError, match=r"attempt 2.*reset again"):
        remote.launch("abc", 0.0)
    assert len(calls) == 2
    remote, calls = _ssh(monkeypatch, [(2, "", "boom")])
    with pytest.raises(RuntimeError):
        remote.launch("abc", 0.0)
    assert len(calls) == 1


def test_copy_back_timeout_still_stops_and_a_failed_tar_does_not_raise(tmp_path, monkeypatch):
    w, events, _ = make(tmp_path, remote_kw={"marker_after": 0, "copy_error": TimeoutError()})
    assert w.run() == "DONE" and events[-2:] == ["copy", "stop"]
    remote, calls = _ssh(monkeypatch, [(1, b"", b"no such dir")] * 2)
    remote.copy_back("s1", tmp_path, 60)  # logs, continues
    assert len(calls) == 2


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


def test_dry_run_chains_two_plans_with_one_start_and_one_stop(tmp_path, capsys):
    driver = _stub_driver(
        tmp_path, 'mkdir -p "$SESSION_DIR" && echo "$1 $SESSION_NO" > "$SESSION_DIR/DONE"\n'
    )
    argv = [
        "--plan",
        "a,b",
        "--session",
        "9,9b",
        "--id",
        "t3",
        "--driver",
        driver,
        "--dry-run",
        "--poll-s",
        "0.05",
    ]
    assert watch.main(argv, root=tmp_path) == 0
    assert (tmp_path / "results/runs/t3_session9_a/DONE").read_text().strip() == "a 9"
    assert (tmp_path / "results/runs/t3_session9b_b/DONE").read_text().strip() == "b 9b"
    out = capsys.readouterr().out
    assert out.count("would start") == 1 and out.count("(no Studio) stopped") == 1


def test_a_failed_sync_never_launches_a_plan_and_still_stops(tmp_path):
    """#4d, 2026-10-09: the pull refused (untracked run files later committed); the plan ran on old code."""
    w, events, _ = make(tmp_path, remote_kw={"pull_code": 1})
    lines = []
    w.log = lines.append
    assert w.run() == "ERROR"
    assert "launch" not in events and events[-1] == "stop"
    assert any("could not sync" in ln for ln in lines)


def test_the_sync_resets_to_origin_main_and_keeps_ignored_files():
    assert "git reset -q --hard origin/main" in watch.PULL and "git pull" not in watch.PULL
    assert "git clean" not in watch.PULL  # heavy run files (ignored) must survive


def test_marker_is_found_among_other_output_lines(tmp_path):
    w, _, _ = make(tmp_path)
    w.remote.run = lambda cmd, timeout: (0, "Last login: today\nDONE\n")
    assert w.marker() == "DONE"
    w.remote.run = lambda cmd, timeout: (1, "")
    assert w.marker() is None


def test_a_studio_that_already_stopped_itself_is_not_a_stop_failure(tmp_path):
    """#4e: the chain stopped the Studio itself; `stop` raised "not running" and the watcher cried wolf."""
    w, events, _ = make(tmp_path, studio_kw={"stop_failures": 99}, remote_kw={"marker_after": 0})
    w.studio.running = lambda: False
    lines = []
    w.log = lines.append
    assert w.run() == "DONE"  # no "COULD NOT STOP" RuntimeError
    assert events.count("stop") == 1 and any("already stopped" in ln for ln in lines)
