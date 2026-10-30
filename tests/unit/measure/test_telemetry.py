"""Per-second telemetry: nvidia-smi / /proc parsing, CPU %, summaries (pure), and the samplers with fakes.

No GPU, no nvidia-smi, no Linux needed: every reader gets fake command output or a fake /proc tree."""

import subprocess
import time

import pytest

from measure.adapters.gpu import GpuSampler
from measure.adapters.lag import sample_loop_lag
from measure.adapters.telemetry import (
    ProcReader,
    SmiReader,
    TelemetrySampler,
    append_noise,
    client_location,
    container_info,
    noise_snapshot,
    read_noise,
)
from measure.domain.telemetry import (
    SMI_EVENT_FIELD,
    host_summary,
    in_window,
    lag_edge,
    lag_per_second,
    lag_seconds,
    parse_smi,
    parse_stat,
    proc_row,
    smi_summary,
    split_tree,
    telemetry_settings,
    throttle_names,
)
from measure.domain.workers import merge_parts

L4_IDLE = "0, GPU-aaaa, NVIDIA L4, 0, 0, 210, 405, 2040, 16.12, 0x0000000000000001"
L4_CAPPED = "0, GPU-aaaa, NVIDIA L4, 98, 61, 1650, 6250, 2040, 71.90, 0x0000000000000004"
L4_NA = "1, GPU-bbbb, NVIDIA L4, [N/A], [Not Supported], 1800, 6250, 2040, [N/A], [N/A]"


# --- pure ----------------------------------------------------------------------------------------------


def test_parse_smi_reads_every_field_and_unsupported_values_become_none():
    rows = parse_smi(f"{L4_CAPPED}\n\n{L4_NA}\n")
    assert rows[0] == {
        "gpu_id": 0,
        "uuid": "GPU-aaaa",
        "name": "NVIDIA L4",
        "util_gpu": 98.0,
        "util_mem": 61.0,
        "sm_clock_mhz": 1650.0,
        "mem_clock_mhz": 6250.0,
        "sm_clock_max_mhz": 2040.0,
        "power_w": 71.9,
        "throttle": 0x4,
    }
    assert rows[1]["gpu_id"] == 1 and rows[1]["util_gpu"] is None and rows[1]["throttle"] is None
    with pytest.raises(ValueError, match="fields"):
        parse_smi("0, GPU-aaaa, NVIDIA L4")


def test_throttle_names_decode_the_nvml_bits():
    assert throttle_names(0x1) == ["gpu_idle"]
    assert throttle_names(0x4 | 0x40) == ["sw_power_cap", "hw_thermal"]
    assert throttle_names(0) == [] and throttle_names(None) == []
    assert throttle_names(0x1000) == ["0x1000"]


def _stat(pid, comm, ppid, sid, utime, stime, rss):
    # proc(5) layout: pid (comm) state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt
    # utime stime cutime cstime priority nice num_threads itrealvalue starttime vsize rss ...
    return (
        f"{pid} ({comm}) S {ppid} {pid} {sid} 0 -1 0 0 0 0 0 {utime} {stime} 0 0 20 0 1 0 100 1000 {rss} "
        + " ".join(["0"] * 20)
    )


def test_parse_stat_handles_spaces_and_parentheses_in_the_name():
    s = parse_stat(_stat(42, "VLLM::Engine (core) 1", 7, 42, 300, 100, 2560))
    assert s == {
        "pid": 42,
        "comm": "VLLM::Engine (core) 1",
        "ppid": 7,
        "pgrp": 42,
        "sid": 42,
        "ticks": 400,
        "rss_pages": 2560,
    }


def _procs(ticks: dict[int, int]) -> dict[int, dict]:
    # 10 = this client (session 10), 11 = a spawned load worker (same session), 20 = the engine (own session
    # 20) with its worker 21, 30 = nvidia-smi (client session, skipped), 99 = unrelated (not below 10)
    tree = {10: (1, 10, "python"), 11: (10, 10, "python"), 20: (10, 20, "python"), 21: (20, 20, "EngineCore")}
    tree |= {30: (10, 10, "nvidia-smi"), 99: (1, 99, "sshd")}
    return {
        pid: {"pid": pid, "comm": c, "ppid": pp, "sid": sid, "pgrp": sid, "ticks": ticks.get(pid, 0)}
        | {"rss_pages": 1000}
        for pid, (pp, sid, c) in tree.items()
    }


def test_split_tree_by_session_below_the_client():
    client, server = split_tree(_procs({}), root=10)
    assert client == {10, 11, 30} and server == {20, 21}
    assert split_tree(_procs({}), root=5) == (set(), set())
    no_sid = {pid: p | {"sid": 0} for pid, p in _procs({}).items()}  # a sandbox without session ids
    assert split_tree(no_sid, root=10) == ({10, 11, 30}, {20, 21})


def test_proc_row_cpu_percent_and_rss_per_side():
    prev = _procs({10: 0, 11: 0, 20: 0, 21: 0, 99: 0})
    cur = _procs({10: 50, 11: 100, 20: 20, 21: 190, 30: 500, 99: 999})  # one second at 100 ticks/s
    row = proc_row(prev, cur, dt_s=1.0, clk_tck=100, page_bytes=4096, root=10)
    assert row["engine_cpu_pct"] == 210.0 and row["engine_cpu_max_pct"] == 190.0
    assert row["engine_cpu_max_comm"] == "EngineCore" and row["engine_procs"] == 2
    assert row["client_cpu_pct"] == 150.0 and row["client_cpu_max_pct"] == 100.0  # nvidia-smi left out
    assert row["client_procs"] == 2 and row["engine_rss_gb"] == round(2000 * 4096 / 1e9, 3)


def test_lag_per_second_and_seconds_over_the_limit():
    lags, times = [1.0, 80.0, 2.0, 3.0, 60.0], [10.1, 10.5, 11.2, 12.9, 13.0]
    assert lag_per_second(lags, times) == {10: 80.0, 11: 2.0, 12: 3.0, 13: 60.0}
    assert lag_seconds(lags, times) == {"client_lag_s": 4, "client_lag_s_over_50ms": 2}
    assert lag_seconds([], []) == {"client_lag_s": 0, "client_lag_s_over_50ms": 0}


def test_lag_edge_is_the_smallest_u_with_lag_over_50ms():
    levels = [
        {"users": 800, "client_lag_p99_ms": 70.0},
        {"users": 400, "client_lag_p99_ms": 3.0},
        {"users": 1200, "client_lag_p99_ms": 120.0},
        {"users": 600, "client_lag_p99_ms": None},
    ]
    assert lag_edge(levels) == 800 and lag_edge(levels[1:2]) is None


def test_smi_summary_per_gpu_clocks_power_and_throttle_share():
    rows = parse_smi("\n".join([L4_IDLE, L4_CAPPED, L4_CAPPED, L4_NA]))
    out = smi_summary(rows)
    g0 = out["0"]
    assert g0["name"] == "NVIDIA L4" and g0["samples"] == 3
    assert g0["sm_clock_mhz_min"] == 210.0 and g0["sm_clock_mhz_p50"] == 1650.0 and g0["power_w_max"] == 71.9
    assert g0["throttle_share"] == round(2 / 3, 3)
    assert g0["throttle_reasons"] == {"sw_power_cap": round(2 / 3, 3)}
    assert out["1"]["power_w_p50"] is None and out["1"]["throttle_share"] is None


def test_host_summary_and_window_filter():
    rows = [
        {"t": t, "engine_cpu_pct": e, "engine_cpu_max_pct": e, "engine_rss_gb": 3.0}
        | {"client_cpu_pct": c, "client_cpu_max_pct": c, "client_rss_gb": 0.5}
        for t, e, c in ((1.0, 100.0, 20.0), (2.0, 120.0, 95.0), (3.0, 110.0, 30.0))
    ]
    s = host_summary(rows)
    assert s["engine_cpu_pct_p50"] == 110.0 and s["engine_cpu_pct_max"] == 120.0
    assert s["client_cpu_top_pct_max"] == 95.0 and s["engine_rss_gb_max"] == 3.0
    assert host_summary([]) == {}
    assert [r["t"] for r in in_window(rows, 1.5, 3.0)] == [2.0, 3.0]
    assert len(in_window(rows, None, None)) == 3


def test_telemetry_settings_off_defaults_and_bad_values():
    assert telemetry_settings(None) is None and telemetry_settings(False) is None
    assert telemetry_settings(True)["interval_s"] == 1.0 and telemetry_settings({})["noise_gate"] is True
    assert telemetry_settings({"interval_s": 2, "noise_gate": False})["interval_s"] == 2
    for bad in ({"interval": 1}, {"interval_s": 0}, {"noise_gate": "no"}, "yes"):
        with pytest.raises(ValueError):
            telemetry_settings(bad)


# --- adapters with fakes -------------------------------------------------------------------------------


def _fake_run(outputs: list[tuple[int, str, str]], calls: list):
    def run(cmd, **kw):
        calls.append(cmd)
        code, out, err = outputs.pop(0)
        return subprocess.CompletedProcess(cmd, code, out, err)

    return run


def test_smi_reader_parses_and_falls_back_to_the_event_reasons_field_once():
    calls: list = []
    bad = (2, "", 'Field "clocks_throttle_reasons.active" is not a valid field to query.')
    read = SmiReader(run=_fake_run([bad, (0, L4_CAPPED + "\n", ""), (0, L4_IDLE, "")], calls))
    assert read()[0]["throttle"] == 0x4
    assert read()[0]["throttle"] == 0x1
    assert SMI_EVENT_FIELD in calls[1][1] and SMI_EVENT_FIELD in calls[2][1] and len(calls) == 3


def test_smi_reader_without_nvidia_smi_raises_for_the_sampler_to_record():
    with pytest.raises(FileNotFoundError):
        SmiReader(cmd="/nonexistent/nvidia-smi")()
    with pytest.raises(RuntimeError, match="exit 9"):
        SmiReader(run=_fake_run([(9, "", "No devices were found")], []))()


def test_telemetry_sampler_rows_and_lag_of_the_last_second():
    lag = {"client_lag": [], "client_lag_t": []}
    n = {"i": 0}

    def procs():
        n["i"] += 1
        now = time.perf_counter()
        lag["client_lag"].append(70.0)
        lag["client_lag_t"].append(now)
        return {"engine_cpu_pct": 100.0, "client_cpu_pct": 10.0} if n["i"] > 1 else None  # 1st call primes

    with TelemetrySampler(0.02, smi=lambda: parse_smi(L4_CAPPED), procs=procs, lag=lag) as s:
        time.sleep(0.15)
    assert len(s.smi_rows) >= 3 and all("t" in r and r["gpu_id"] == 0 for r in s.smi_rows)
    assert s.host_rows and s.host_rows[0]["client_lag_max_ms"] == 70.0
    assert s.status() == {"smi": "sampled", "procs": "sampled"}


def test_telemetry_sampler_without_gpu_or_proc_records_why_and_stops():
    def no_smi():
        raise FileNotFoundError("nvidia-smi")

    def no_proc():
        raise RuntimeError("no /proc (not Linux)")

    with TelemetrySampler(0.01, smi=no_smi, procs=no_proc) as s:
        time.sleep(0.05)
    assert s.smi_rows == [] and s.host_rows == []
    assert "nvidia-smi" in s.status()["smi"] and "/proc" in s.status()["procs"]
    assert not s._thread.is_alive()  # both sources gone: the thread ended on its own


def test_gpu_sampler_runs_telemetry_beside_nvml_and_keeps_nvml_rows_unchanged():
    def nvml():
        return [{"gpu_id": 0, "util": 50.0, "mem_used_gb": 10.0, "power_w": 70.0}]

    tele = TelemetrySampler(0.02, smi=lambda: parse_smi(L4_IDLE), procs=lambda: None)
    with GpuSampler(interval_s=0.02, read=nvml, telemetry=tele) as gpu:
        time.sleep(0.1)
    assert gpu.rows and set(gpu.rows[0]) == {"t", "gpu_id", "util", "mem_used_gb", "power_w"}
    assert tele.smi_rows and not tele._thread.is_alive()


def _write_proc(root, pid, text):
    d = root / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    (d / "stat").write_text(text)


def test_proc_reader_on_a_fake_proc_tree(tmp_path):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "stat").write_text("x")
    clock = iter([0.0, 1.0])
    _write_proc(proc, 10, _stat(10, "python", 1, 10, 0, 0, 1000))
    _write_proc(proc, 20, _stat(20, "sglang", 10, 20, 0, 0, 5000))
    r = ProcReader(root=10, proc=proc, clock=lambda: next(clock))
    r.clk_tck = 100
    assert r() is None  # primes
    _write_proc(proc, 10, _stat(10, "python", 1, 10, 30, 10, 1000))
    _write_proc(proc, 20, _stat(20, "sglang", 10, 20, 90, 10, 5000))
    (proc / "77").mkdir()  # a process that ended: no stat file
    row = r()
    assert row["client_cpu_pct"] == 40.0 and row["engine_cpu_pct"] == 100.0 and row["engine_procs"] == 1


def test_proc_reader_without_proc_raises(tmp_path):
    with pytest.raises(RuntimeError, match="not Linux"):
        ProcReader(proc=tmp_path / "none")()


def test_lag_sampler_records_tick_times_when_asked():
    import asyncio

    async def run():
        lags, times = [], []
        task = asyncio.create_task(sample_loop_lag(lags, interval_s=0.01, times=times))
        await asyncio.sleep(0.06)
        task.cancel()
        return lags, times

    lags, times = asyncio.run(run())
    assert lags and len(lags) == len(times) and times == sorted(times)


def test_merge_parts_keeps_lag_times_aligned_with_lag_samples():
    a = {"all_records": [], "client_lag": [1.0, 2.0], "client_lag_t": [5.0, 5.1]}
    b = {"all_records": [], "client_lag": [80.0], "client_lag_t": [5.05]}
    _, stats = merge_parts([a, b], 0.0, 10.0)
    assert stats["client_lag"] == [1.0, 2.0, 80.0] and stats["client_lag_t"] == [5.0, 5.1, 5.05]


def test_container_info_and_client_location(tmp_path):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    cid = "ab" * 32
    (proc / "self" / "cgroup").write_text(f"0::/docker/{cid}\n")
    env = {"MODAL_TASK_ID": "ta-1", "MODAL_REGION": "us-east-1", "MODAL_TOKEN_SECRET": "s3cret"}
    info = container_info(env, proc)
    assert info["container_id"] == cid and info["modal_task_id"] == "ta-1"
    assert info["modal_region"] == "us-east-1"
    assert "s3cret" not in str(info)  # never a blanket env dump
    assert client_location(env, proc) == "modal-container"
    assert container_info({}, tmp_path / "none")["container_id"] is None


def test_noise_snapshot_reads_the_idle_window_and_never_raises(tmp_path):
    reads = iter([parse_smi(L4_IDLE), parse_smi(L4_CAPPED.replace(", 98,", ", 3,"))])
    naps: list = []
    snap = noise_snapshot(
        "before", read=lambda: next(reads), idle_s=1.0, interval_s=0.5, env={}, sleep=naps.append
    )
    assert snap["reads"] == 2 and naps == [0.5]
    g = snap["gpus"][0]
    assert g["name"] == "NVIDIA L4" and g["util_max"] == 3.0 and g["throttle"] == "0x5"

    def no_gpu():
        raise FileNotFoundError("nvidia-smi")

    off = noise_snapshot("after", read=no_gpu, env={"BENCH_RESTARTS": "1"})
    assert off["gpus"] == [] and "nvidia-smi" in off["unavailable"] and off["restarts"] == 1
    append_noise(tmp_path, snap)
    append_noise(tmp_path, off)
    assert [s["phase"] for s in read_noise(tmp_path)] == ["before", "after"]
    assert read_noise(tmp_path / "missing") == []
