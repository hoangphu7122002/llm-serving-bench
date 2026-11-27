"""Multi-process load generator with real spawned processes (measure/workers_io.py), no network:
the load functions of fakes/fake_load.py answer at once. cli.run end to end with workers: see test_run.py."""

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fake_load import dying_load, instant_load, raising_load

from measure.workers_io import WorkerFailed, run_workers
from workload.spec.spec import WorkloadSpec

ROOT = Path(__file__).parents[3]
SPEC_YAML = (
    "name: t\nclasses:\n  chat: {share: 1.0, first_tok: 5, followup_tok: 3, out_tok: 4}\n"
    "turns: 3\nthink: {fixed_s: 0.05}\n"
)
SPEC = WorkloadSpec.from_yaml(SPEC_YAML)


def job(n_users=6, **kw):
    users_kwargs = {"warmup_s": 0.3, "measure_s": 0.6, "seed": 5, "start_spread_s": 0.05} | kw
    return {"n_users": n_users, "spec": SPEC, "answer_s": 0.002, "users_kwargs": users_kwargs}


def test_k_processes_run_every_user_in_one_window_and_merge():
    t_call = time.perf_counter()
    records, stats = asyncio.run(run_workers(3, job(), load_fn=instant_load))
    assert {r.user for r in stats["all_records"]} == set(range(6))
    assert stats["window_start"] > t_call  # the shared start comes after every worker is ready
    assert stats["window_s"] == pytest.approx(0.6, abs=0.15)
    assert records and all(stats["window_start"] <= r.t_send < stats["window_end"] for r in records)
    assert len(stats["all_records"]) > len(records)  # warm-up requests are kept for the answers file
    assert stats["client_lag"]  # every worker sampled its event loop
    # turns of one user stay in order: one user lives in one process
    for u in range(6):
        turns = [r.turn for r in stats["all_records"] if r.user == u]
        assert turns[:3] == [0, 1, 2][: len(turns[:3])]


def test_min_requests_extends_the_window_over_all_workers():
    _, stats = asyncio.run(
        run_workers(2, job(n_users=2, measure_s=0.2, min_requests=10**6, max_measure_s=0.8), instant_load)
    )
    assert stats["window_s"] == pytest.approx(0.8, abs=0.2)  # never reached: the cap ends it


def test_a_background_load_reports_its_start_and_ends_when_told():
    # plan l40s-box-side-channel: the probes wait for the shared start, then stop the load when they are done
    async def go():
        stop, starts = asyncio.Event(), []
        task = asyncio.create_task(
            run_workers(2, job(measure_s=600), instant_load, on_start=starts.append, stop=stop)
        )
        while not starts:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.5)
        t_stop = time.perf_counter()
        stop.set()
        records, stats = await task
        return starts, t_stop, stats

    t_call = time.perf_counter()
    starts, t_stop, stats = asyncio.run(go())
    assert len(starts) == 1 and starts[0] > t_call
    assert stats["window_start"] == pytest.approx(starts[0] + 0.3)  # t0 + warmup_s
    assert stats["window_end"] == pytest.approx(t_stop, abs=0.2)  # not after 600 s


def test_a_raising_worker_fails_the_level():
    with pytest.raises(WorkerFailed, match="(?s)worker 1 failed.*boom in the worker of user 1"):
        asyncio.run(run_workers(3, job(), load_fn=raising_load))


def test_a_killed_worker_fails_the_level():
    with pytest.raises(WorkerFailed, match="worker 1 exited \\(code 3\\)"):
        asyncio.run(run_workers(2, job(measure_s=3.0), load_fn=dying_load))


INTERRUPTED = """
import asyncio, sys
sys.path[:0] = ["src", "tests/fakes"]
from fake_load import instant_load
from measure.workers_io import run_workers
from workload.spec.spec import WorkloadSpec
spec = WorkloadSpec.from_yaml(sys.argv[2])
job = {"n_users": 4, "spec": spec, "answer_s": 0.002, "pid_dir": sys.argv[1],
       "users_kwargs": {"warmup_s": 0.1, "measure_s": 600, "seed": 1, "start_spread_s": 0.05}}
asyncio.run(run_workers(2, job, load_fn=instant_load))
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_to_the_session_stops_every_worker(tmp_path, sig):
    """`timeout --signal=INT` signals the whole process group; SIGTERM reaches only the parent."""
    proc = subprocess.Popen(
        [sys.executable, "-c", INTERRUPTED, str(tmp_path), SPEC_YAML],
        cwd=ROOT,
        start_new_session=True,
    )
    until = time.monotonic() + 60
    while len(list(tmp_path.iterdir())) < 2 and time.monotonic() < until:
        time.sleep(0.1)
    pids = [int(p.name) for p in tmp_path.iterdir()]
    assert len(pids) == 2, "workers never started"
    if sig == signal.SIGINT:
        os.killpg(proc.pid, sig)
    else:
        proc.send_signal(sig)
    assert proc.wait(timeout=40) != 0
    until = time.monotonic() + 10
    while any(_alive(p) for p in pids) and time.monotonic() < until:
        time.sleep(0.1)
    assert not any(_alive(p) for p in pids)
