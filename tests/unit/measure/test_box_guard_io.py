"""Shared-box guard, I/O side: read the box (fake nvidia-smi, fake /proc), wait for idle, watch a run."""

import json
import subprocess

from measure.box_guard import GuardRule
from measure.box_guard_io import BoxReader, read_samples, wait_idle, watch, write_verdict


def _stat(pid: int, ppid: int, comm: str = "python") -> str:
    # pid (comm) state ppid pgrp sid ... (utime at field 14, rss at 24)
    rest = ["S", str(ppid), str(pid), str(pid)] + ["0"] * 9 + ["1", "1"] + ["0"] * 8 + ["100"]
    return f"{pid} ({comm}) " + " ".join(rest)


def _proc(tmp_path, tree: dict[int, int], load: str = "1.00 1.00 1.00 1/100 1") -> object:
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "stat").write_text(_stat(1, 0))
    (proc / "loadavg").write_text(load)
    for pid, ppid in tree.items():
        (proc / str(pid)).mkdir()
        (proc / str(pid) / "stat").write_text(_stat(pid, ppid))
    return proc


def _fake_smi(gpus: str, apps: str = ""):
    def run(cmd, **kw):
        out = apps if any(a.startswith("--query-compute-apps") for a in cmd) else gpus
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    return run


def test_box_reader_marks_our_tree_and_reads_load(tmp_path):
    proc = _proc(tmp_path, {10: 1, 11: 10, 12: 11, 99: 1}, load="40.50 1 1 1/1 1")
    read = BoxReader(root_pid=10, run=_fake_smi("0, GPU-a, 90, 30000\n", "GPU-a, 12, 29000\n"), proc=proc,
                     clock=lambda: 5.0, cores=64)  # fmt: skip
    s = read()
    assert s["t"] == 5.0 and s["cores"] == 64 and s["load1"] == 40.5
    assert set(s["ours"]) == {10, 11, 12}  # 99 is a sibling of 10, not ours
    assert s["gpus"][0]["util_gpu"] == 90.0
    assert s["apps"] == [{"uuid": "GPU-a", "pid": 12, "mem_mib": 29000.0}]


def test_box_reader_counts_a_reparented_worker_of_our_session_as_ours(tmp_path):
    # 40g: TRT-LLM's MPI worker is re-parented to init (orted), left the tree, and was flagged foreign_pid
    proc = _proc(tmp_path, {10: 1, 11: 10, 50: 1, 60: 1})
    (proc / "50" / "environ").write_bytes(b"HOME=/x\0SESSION_ID=run-ours\0")
    (proc / "60" / "environ").write_bytes(b"SESSION_ID=run-other\0")
    read = BoxReader(root_pid=10, session_id="run-ours", run=_fake_smi("0, GPU-a, 0, 10\n"), proc=proc,
                     clock=lambda: 0.0, cores=8)  # fmt: skip
    assert set(read()["ours"]) == {10, 11, 50}


def test_box_reader_without_root_has_no_ours(tmp_path):
    proc = _proc(tmp_path, {})
    s = BoxReader(run=_fake_smi("0, GPU-a, 0, 10\n"), proc=proc, clock=lambda: 0.0, cores=8)()
    assert s["ours"] == []


def test_box_reader_without_proc_still_reads_gpus(tmp_path):
    s = BoxReader(run=_fake_smi("0, GPU-a, 0, 10\n"), proc=tmp_path / "none", clock=lambda: 0.0, cores=8)()
    assert s["gpus"] and s["load1"] is None and s["ours"] == []


def _seq_reader(busy_until: float):
    """A fake reader on a fake clock: the box is busy until `busy_until`, then idle."""
    t = {"now": 0.0}

    def read():
        util = 90.0 if t["now"] < busy_until else 0.0
        return {"t": t["now"],
                "gpus": [{"gpu_id": 0, "uuid": "GPU-0", "util_gpu": util, "mem_used_mib": 10.0}],
                "apps": [], "ours": [], "load1": 0.0, "cores": 8}  # fmt: skip

    def sleep(s):
        t["now"] += s

    return read, sleep, t


def test_wait_idle_returns_once_the_window_is_clean():
    read, sleep, t = _seq_reader(busy_until=20)
    ok, why = wait_idle(read, GuardRule(idle_s=30), timeout_s=600, interval_s=1.0,
                        sleep=sleep, log=lambda *_: None)
    assert ok and why == [] and t["now"] == 49  # last busy sample at 19, clean 30 s later


def test_wait_idle_gives_up_at_the_timeout_with_the_reason():
    read, sleep, t = _seq_reader(busy_until=10_000)
    ok, why = wait_idle(read, GuardRule(idle_s=30), timeout_s=60, interval_s=1.0,
                        sleep=sleep, log=lambda *_: None)
    assert not ok and any("util 90" in w for w in why) and t["now"] <= 62


def test_watch_appends_one_line_per_sample_until_stopped(tmp_path):
    read, sleep, _ = _seq_reader(busy_until=0)
    out = tmp_path / "box_guard.jsonl"
    n = {"i": 0}

    def running():
        n["i"] += 1
        return n["i"] <= 5

    watch(read, out, running=running, interval_s=1.0, sleep=sleep)
    assert len(read_samples(out)) == 5


def test_write_verdict_reads_the_samples_and_writes_json(tmp_path):
    samples = tmp_path / "box_guard.jsonl"
    rows = [{"t": t, "gpus": [{"gpu_id": 0, "uuid": "GPU-0", "util_gpu": 90.0, "mem_used_mib": 1.0}],
             "apps": [{"uuid": "GPU-0", "pid": 7, "mem_mib": 1.0}] if t == 3 else [], "ours": [1],
             "load1": 0.0, "cores": 8} for t in range(5)]  # fmt: skip
    samples.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"t": 9, "broken')  # a torn last line
    v = write_verdict(samples, tmp_path / "box_guard.json", our_gpus={0}, rule=GuardRule())
    assert v["verdict"] == "interference" and v["samples"] == 5 and v["events"][0]["pid"] == 7
    assert json.loads((tmp_path / "box_guard.json").read_text())["verdict"] == "interference"
