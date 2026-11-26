"""PD debug matrix runner (src/measure/pd_debug_io.py, note 18) with fakes: no process, no network.
Variant order, per-variant failure isolation, deadline skip, module gate, resume, cleanup after each variant,
decode restart only after a failure, the summary files; one request against an in-memory HTTP transport."""

import asyncio
import json

import httpx
import pytest

import measure.pd_debug_io as run
from measure.pd_debug import probe_settings, variants

SPEC = {
    "variants": [
        {"name": "fake", "fake_transfer": True},
        {"name": "tcp-base", "restart_decode": True},
        {"name": "crash"},
        {"name": "nixl", "transfer_backend": "nixl", "needs_module": "nixl._api"},
    ]
}


class FakeSet:
    """Stands in for ReplicaSet: logs what happened; 'crash' fails to become ready."""

    events: list[str] = []

    def __init__(self, v, log_dir):
        self.name, self.log_dir = v["name"], log_dir
        self.spec = v["replicas"]
        self.command = [["engine", "prefill"], ["engine", "decode"], ["router"]]
        self.base_url = "http://router"

    def __enter__(self):
        self.events.append(f"start {self.name}")
        (self.log_dir / "replica0-prefill.server.log").write_text(
            "W1012 tcp_transport_lane_impl.h:1330] TCP lane queue-full rejection count: 1\n"
            if self.name == "tcp-base"
            else "ok\n"
        )
        return self

    def wait_ready(self, timeout_s, smoke=True):
        assert smoke is False  # the matrix times the first request itself
        if self.name == "crash":
            raise RuntimeError("engine exited with code 1")

    def restart(self, i, timeout_s):
        self.events.append(f"restart {self.name} replica {i}")

    def __exit__(self, *exc):
        self.events.append(f"stop {self.name}")


def ph(ok, n):
    return {"n": n, "ok": ok, "errors": n - ok, "ttft_p50_s": 0.1, "first_error": None if ok == n else "dead"}


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    FakeSet.events = []

    async def all_phases(self, phases, deadline):  # tcp-base fails at c64, the others are clean
        phases["sequential"] = ph(3, 3)
        phases["c64"] = ph(10, 192) if "tcp-base" in str(self.log_path) else ph(192, 192)
        return None

    async def restart_check(self, phases):
        phases["restart"] = ph(3, 3)

    monkeypatch.setattr(run.Prober, "all_phases", all_phases)
    monkeypatch.setattr(run.Prober, "restart_check", restart_check)


def matrix(tmp_path, **kw):
    cleaned = []
    kw.setdefault("cleanup", lambda: cleaned.append(1) or {"killed": [], "left": []})
    kw.setdefault("check_module", lambda m: "No module named 'nixl'")
    recs = run.run_matrix(variants(SPEC), probe_settings({}), tmp_path, FakeSet, net=False, **kw)
    return recs, cleaned


def test_every_variant_runs_in_order_and_one_crash_never_stops_the_matrix(tmp_path):
    recs, cleaned = matrix(tmp_path)
    assert [r["name"] for r in recs] == ["fake", "tcp-base", "crash", "nixl"]
    assert [r["verdict"] for r in recs] == [
        "OK",
        "FAILS at c64 (recovers)",  # the decode restart cleared it
        "NO START",
        "SKIPPED (nixl._api: No module named 'nixl')",
    ]
    assert "engine exited with code 1" in recs[2]["error"]
    assert FakeSet.events == [
        "start fake", "stop fake",
        "start tcp-base", "restart tcp-base replica 1", "stop tcp-base",  # restart only after a failure
        "start crash", "stop crash",
    ]  # fmt: skip
    assert len(cleaned) == 3  # after every variant that started (not the skipped one)
    assert recs[1]["logs"]["replica0-prefill.server.log"]["counts"]["queue_full"] == 1


def test_summary_files_are_written_and_each_variant_keeps_its_result(tmp_path):
    matrix(tmp_path)
    s = json.loads((tmp_path / "summary.json").read_text())
    assert [v["name"] for v in s["variants"]] == ["fake", "tcp-base", "crash", "nixl"]
    md = (tmp_path / "summary.md").read_text()
    assert "| tcp-base | FAILS at c64 (recovers) |" in md and "TCP lane queue-full" in md
    assert (tmp_path / "fake" / "result.json").exists() and not (tmp_path / "nixl" / "result.json").exists()


def test_a_rerun_resumes_finished_variants_without_starting_them(tmp_path):
    matrix(tmp_path)
    FakeSet.events = []
    recs, _ = matrix(tmp_path, check_module=lambda m: None)  # nixl now imports
    assert FakeSet.events == ["start nixl", "stop nixl"]
    assert recs[3]["verdict"] == "OK" and recs[0]["verdict"] == "OK"


def test_the_deadline_skips_the_variants_that_no_longer_fit(tmp_path):
    import time

    recs, cleaned = matrix(tmp_path, deadline=time.time() + 100, min_variant_s=240)
    assert all(r["verdict"] == "SKIPPED (deadline)" for r in recs) and FakeSet.events == [] and cleaned == []


def test_an_exception_outside_the_engine_context_is_caught_too(tmp_path):
    def broken_set(v, log_dir):
        raise ValueError("bad flags")

    recs = run.run_matrix(variants(SPEC)[:2], probe_settings({}), tmp_path, broken_set, net=False)
    assert [r["verdict"] for r in recs] == ["NO START", "NO START"]
    assert "bad flags" in recs[0]["error"]


def test_a_failing_cleanup_is_recorded_not_raised(tmp_path):
    def cleanup():
        raise OSError("pkill missing")

    recs, _ = matrix(tmp_path, cleanup=cleanup)
    assert recs[0]["cleanup"] == {"error": "OSError: pkill missing"}


# ---- one request ------------------------------------------------------------------------------------------


def sse_response(body: str, status=200):
    return httpx.MockTransport(lambda req: httpx.Response(status, text=body))


def test_send_measures_ttft_and_classifies_an_in_stream_error():
    good = 'data: {"choices": [{"delta": {"content": "hi"}}]}\n\ndata: [DONE]\n\n'
    bad = 'data: {"error": {"message": "Failed to get kvcache from prefill instance, it might be dead"}}\n\n'

    async def go(text, status=200):
        async with httpx.AsyncClient(transport=sse_response(text, status)) as http:
            return await run.send(http, "http://router", {"x": 1}, 5, 0.0)

    ok = asyncio.run(go(good))
    assert ok["ok"] and ok["ttft_s"] is not None and ok["chunks"] == 1
    err = asyncio.run(go(bad))
    assert not err["ok"] and "might be dead" in err["error"]
    assert "HTTP 502" in asyncio.run(go("upstream down", 502))["error"]


def test_send_turns_a_connection_error_into_a_failed_record():
    def refuse(req):
        raise httpx.ConnectError("refused")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as http:
            return await run.send(http, "http://router", {}, 5, 0.0)

    r = asyncio.run(go())
    assert not r["ok"] and r["error"].startswith("ConnectError")


def test_sysctl_and_net_read_report_errors_instead_of_raising(tmp_path):
    (tmp_path / "net").mkdir()
    (tmp_path / "net" / "tcp").write_text("hdr\n 0: 0100007F:2328 00000000:0000 06 0:0\n")
    (tmp_path / "sys" / "net" / "ipv4").mkdir(parents=True)
    (tmp_path / "sys" / "net" / "ipv4" / "ip_local_port_range").write_text("32768\t60999\n")
    n = run.read_net(tmp_path)
    assert (
        n["tcp"]["time_wait"] == 1
        and n["ip_local_port_range"] == "32768\t60999"
        and n["tcp_tw_reuse"] is None
    )
    out = run.try_sysctl({"net/ipv4/ip_local_port_range": "1024 65535", "net/nope/x": "1"}, tmp_path)
    assert out["net/ipv4/ip_local_port_range"] == "ok" and out["net/nope/x"].startswith("FileNotFoundError")


def test_kill_leftovers_kills_by_pid_and_waits_for_free_gpu_memory(monkeypatch):
    found = iter([["4242 /opt/sglang/bin/python -m sglang.launch_server", "4243 sglang::scheduler"], []])
    killed = []
    monkeypatch.setattr(run, "leftovers", lambda pattern=run.LEFTOVER_PATTERN: next(found))
    monkeypatch.setattr(run.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(run.time, "sleep", lambda s: None)
    mem = iter([[{"mem_used_gb": 9.0}, {"mem_used_gb": 0.3}], [{"mem_used_gb": 0.4}, {"mem_used_gb": 0.3}]])
    out = run.kill_leftovers(lambda: next(mem), timeout_s=60)
    assert killed == [(4242, run.signal.SIGKILL), (4243, run.signal.SIGKILL)]
    assert out["left"] == [] and out["gpu_mem_gb"] == [0.4, 0.3] and len(out["killed"]) == 2


def _pgrep(monkeypatch, lines):
    out = type("R", (), {"stdout": "\n".join(lines) + "\n"})()
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **k: out)


def test_leftovers_only_lists_this_sessions_processes(monkeypatch):
    # 2026-11-27 shared L40S box: a pattern kill took out another team's vLLM. Only our SESSION_ID counts.
    lines = ["10 python -m vllm.entrypoints ours", "11 python -m vllm.entrypoints theirs", "12 VLLM::x"]
    _pgrep(monkeypatch, lines)
    env = {10: b"A=1\0SESSION_ID=run-ours\0", 11: b"SESSION_ID=run-other\0", 12: b""}
    monkeypatch.setattr(run, "_environ", lambda pid: env[pid])
    monkeypatch.setenv("SESSION_ID", "run-ours")
    assert run.leftovers("vllm.entrypoints|VLLM::") == ["10 python -m vllm.entrypoints ours"]


def test_leftovers_without_a_session_id_lists_nothing(monkeypatch):
    _pgrep(monkeypatch, ["10 python -m sglang.launch_server"])
    monkeypatch.setattr(run, "_environ", lambda pid: b"")
    monkeypatch.delenv("SESSION_ID", raising=False)
    assert run.leftovers() == []
