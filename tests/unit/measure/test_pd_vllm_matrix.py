"""vLLM PD debug matrix (measure/domain + adapters pd_vllm_matrix, cli.pd_vllm_matrix, note 19): variant
specs, stage summaries, Prometheus / log parsing, verdicts, and the driver's isolation (a crashing variant
never stops the others; the verdict files exist after every variant). Fakes only, no processes."""

import json
import time

import pytest

import measure.pd_vllm_matrix_io as adp
from measure import pd_vllm_matrix as dom
from measure.engine import EngineError

BASE = {"n": 2, "policy": "pd", "pd_protocol": "vllm", "engine_env": {"UCX_NET_DEVICES": "all"}}


# ---- pure ---------------------------------------------------------------------------------------------


def test_variant_overrides_merge_env_and_extra_and_replace_the_rest():
    base = {**BASE, "kv_extra": {"kv_lease_duration": 30}}
    spec, flags = dom.variant_spec(
        base,
        {
            "kv_connector": "NixlConnector",
            "engine_env": {"UCX_TLS": "^cuda_ipc"},
            "kv_extra": {"num_threads": 8},
            "engine_args": {"enforce-eager": False},
            "note": "why",
        },
    )
    assert spec["kv_connector"] == "NixlConnector" and flags == {"enforce-eager": False}
    assert spec["engine_env"] == {"UCX_NET_DEVICES": "all", "UCX_TLS": "^cuda_ipc"}
    assert spec["kv_extra"] == {"kv_lease_duration": 30, "num_threads": 8} and "note" not in spec
    assert base["engine_env"] == {"UCX_NET_DEVICES": "all"}  # the base is not modified
    with pytest.raises(ValueError, match="unknown keys"):
        dom.variant_spec(BASE, {"connector": "x"})


def test_stages_need_names_and_one_load_shape():
    assert dom.check_stages(dom.DEFAULT_STAGES) == dom.DEFAULT_STAGES
    assert [dom.stage_requests(s) for s in dom.DEFAULT_STAGES] == [3, 8, 32, 64, 180]
    with pytest.raises(ValueError):
        dom.check_stages([{"name": "x", "concurrency": 2, "n": 4, "rate": 1, "duration_s": 3}])
    with pytest.raises(ValueError):
        dom.check_stages([{"name": "a", "concurrency": 1, "n": 1}, {"name": "a", "concurrency": 1, "n": 1}])


def test_stage_summary_counts_failures_and_keeps_the_first_error():
    rows = [
        {"ok": True, "status": 200, "ttft_s": 0.2, "total_s": 1.0},
        {"ok": True, "status": 200, "ttft_s": 0.4, "total_s": 1.2},
        {"ok": False, "status": 200, "error": "finish_reason error (KV load failed?)"},
        {"ok": False, "status": 502, "error": "HTTP 502: prefill"},
    ]
    s = dom.summarize_stage("c4", rows)
    assert (s["n"], s["ok"], s["failed"], s["ok_share"]) == (4, 2, 2, 0.5)
    assert s["ttft_p50_s"] == 0.4 and s["ttft_max_s"] == 0.4 and s["statuses"] == {"200": 3, "502": 1}
    assert s["first_error"].startswith("finish_reason error") and dom.stage_passed(s)
    assert not dom.stage_passed(dom.summarize_stage("seq", rows[2:]))


PROM = """# HELP vllm:nixl_bytes_transferred Histogram of bytes
vllm:nixl_bytes_transferred_bucket{engine="0",le="1e9"} 3
vllm:nixl_bytes_transferred_sum{engine="0",model_name="default"} 3.0e9
vllm:nixl_bytes_transferred_count{engine="0",model_name="default"} 3
vllm:nixl_xfer_time_seconds_sum{engine="0",model_name="default"} 1.5
vllm:nixl_num_kv_expired_reqs_total{engine="0",model_name="default"} 2.0
"""


def test_prometheus_text_and_kv_bandwidth_over_both_engines():
    m = dom.parse_prom(PROM)
    assert m["vllm:nixl_bytes_transferred_sum"] == 3.0e9 and "vllm:nixl_bytes_transferred_bucket" not in m
    kv = dom.kv_metrics([m, dom.parse_prom('vllm:nixl_num_failed_transfers_total{a="b"} 4\n')])
    assert (kv["transfers"], kv["kv_gb"], kv["xfer_s"], kv["kv_gbps"]) == (3, 3.0, 1.5, 2.0)
    assert (kv["kv_expired_reqs"], kv["failed_transfers"]) == (2, 4)
    assert dom.kv_metrics([{}])["kv_gbps"] is None  # nothing moved (Mooncake, or no request)


def test_logs_give_the_first_error_with_what_preceded_it_and_the_kv_throughput():
    log = "\n".join(["start", "a", "b", "c", "d", "e", "ERROR nixl: UCX cuda_ipc failed", "later Error: x"])
    err = dom.first_error(log)
    assert err.splitlines()[0] == "a" and err.splitlines()[-1].endswith("cuda_ipc failed")
    assert dom.first_error("all good\nready") is None
    line = "INFO KV Transfer metrics: Num successful transfers=4, Avg xfer time (ms)=1.4, "
    line += "Throughput (MB/s)=1629.5,"
    assert dom.log_throughputs(line + "\n" + line.replace("1629.5", "20.0")) == [1629.5, 20.0]


def test_router_stats_and_verdicts():
    rows = [
        {"status": 200, "kv": True, "prefill_s": 0.3, "decode_first_s": 0.05},
        {"status": 200, "kv": False, "prefill_s": 0.5, "decode_first_s": 0.07},
        {"status": 502},
    ]
    assert dom.router_stats(rows) == {
        "requests": 3,
        "kv_params_missing": 1,
        "prefill_s_p50": 0.4,
        "decode_first_s_p50": 0.06,
        "non_200": 1,
    }
    ok = {"ok": 3, "n": 3, "failed": 0, "ok_share": 1.0, "stage": "seq"}
    bad = {"ok": 0, "n": 1, "failed": 1, "ok_share": 0.0, "stage": "seq"}
    assert dom.verdict({"skipped": "deadline"}) == "not run"
    assert dom.verdict({"started": False}) == "no start"
    assert dom.verdict({"started": True, "smoke_ok": False}) == "no kv path"
    assert dom.verdict({"started": True, "smoke_ok": True, "stages": [bad]}) == "broken"
    assert dom.verdict({"started": True, "smoke_ok": True, "stages": [ok, {**ok, "failed": 2}]}) == "degrades"
    assert (
        dom.verdict(
            {"started": True, "smoke_ok": True, "stages": [ok, {"stage": "c4", "skipped": "deadline"}]}
        )
        == "works (partial)"
    )
    assert dom.verdict({"started": True, "smoke_ok": True, "stages": [ok]}) == "works"


def test_table_has_one_row_per_variant_in_order():
    res = [
        {
            "name": "push",
            "started": True,
            "smoke_ok": True,
            "ready_s": 80.0,
            "kv": {"kv_gbps": 9.1, "kv_expired_reqs": 0},
            "stages": [
                {"stage": "seq", "ok": 3, "n": 3, "failed": 0, "ok_share": 1.0},
                {"stage": "c16", "ok": 32, "n": 32, "failed": 0, "ok_share": 1.0, "ttft_p50_s": 0.6},
            ],
        },
        {"name": "pull", "started": False, "error": "EngineError: replica 0 did not start\nlast | line"},
        {"name": "lease", "skipped": "deadline", "verdict": "not run"},
    ]
    t = dom.table(res, ["seq", "c16"])
    lines = t.splitlines()
    assert lines[0].startswith("| variant | verdict | ready_s | seq | c16 |") and len(lines) == 5
    assert "| push | works | 80.0 | 3/3 | 32/32 | 0.6 | 9.1 | 0 |" in lines[2]
    assert lines[3].startswith("| pull | no start |") and "last / line" in lines[3]
    assert lines[4].startswith("| lease | not run |")


# ---- driver --------------------------------------------------------------------------------------------


def test_one_crashing_variant_never_stops_the_others_and_the_summary_is_written_each_time(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(adp, "cleanup", lambda dry: None)
    seen = []

    def runner(name, spec, preset, python, model_path, engine_args, out_dir, **kw):
        seen.append(
            (name, spec["kv_connector"], spec["side_channel_port"], spec["bootstrap_port"], engine_args)
        )
        assert (out_dir / "verdict.md").exists() == (name != "push")  # written after the previous variant
        if name == "pull":
            raise RuntimeError("runner bug")
        return {
            "name": name,
            "started": True,
            "smoke_ok": True,
            "stages": [{"stage": "seq", "ok": 1, "n": 1, "failed": 0, "ok_share": 1.0}],
        }

    variants = {
        "push": {},
        "pull": {"kv_connector": "NixlConnector"},
        "bad": {"kv_connector": "Nope"},
        "moon": {"kv_connector": "MooncakeConnector", "engine_args": {"enforce-eager": False}},
    }
    out = adp.run_matrix(
        BASE,
        variants,
        {"kind": "custom"},
        "py",
        "-",
        {"enforce-eager": True},
        tmp_path,
        stages=[{"name": "seq", "concurrency": 1, "n": 1}],
        dry=True,
        variant_runner=runner,
    )
    assert [r["verdict"] for r in out] == ["works", "no start", "no start", "works"]
    assert "runner bug" in out[1]["error"] and "kv_connector" in out[2]["error"]
    assert [s[2:4] for s in seen] == [(5600, 8998), (5610, 9008), (5630, 9028)]  # ports move per variant
    assert seen[0][4] == {"enforce-eager": True} and seen[2][4] == {"enforce-eager": False}
    saved = json.loads((tmp_path / "verdict.json").read_text())
    assert [v["name"] for v in saved["variants"]] == list(variants) and saved["probe"] == {
        "skipped": "dry run"
    }
    assert (tmp_path / "verdict.md").read_text().count("| works |") == 2


def test_variants_that_do_not_fit_before_the_deadline_are_not_run(tmp_path, monkeypatch):
    monkeypatch.setattr(adp, "cleanup", lambda dry: None)
    out = adp.run_matrix(
        BASE,
        {"push": {}, "pull": {}},
        {},
        "py",
        "-",
        {},
        tmp_path,
        dry=True,
        deadline=time.time() + 100,
        variant_estimate_s=300,
        variant_runner=lambda *a, **k: pytest.fail("must not run"),
    )
    assert [(r["name"], r["verdict"]) for r in out] == [("push", "not run"), ("pull", "not run")]


class FakeSet:
    """ReplicaSet stand-in: engines that start (or not), a smoke that passes (or not)."""

    fail_start, fail_smoke = False, False

    def __init__(self, preset, python, model_path, log_dir, spec, overrides=None):
        self.log_dir, self.spec = log_dir, spec
        self.engines = [FakeEng(self, i) for i in range(2)]
        self.router = FakeEng(self, 9)
        self.base_url, self.command = "http://router", [["env", "x"], ["router"]]

    def __enter__(self):
        (self.log_dir / "replica1-decode.server.log").write_text(
            "boot\nloading\nERROR KV load failed: timeout\n"
        )
        return self

    def __exit__(self, *exc):
        pass

    def smoke(self, timeout_s=120):
        if self.fail_smoke:
            raise EngineError("pd smoke request through the router failed")


class FakeEng:
    def __init__(self, rs, i):
        self.rs, self.base_url = rs, f"http://e{i}"

    def wait_ready(self, timeout_s):
        if self.rs.fail_start:
            raise EngineError("engine exited with code 1")


def _variant(tmp_path, monkeypatch, rows_by_stage, **flags):
    calls = []

    async def fake_stage(url, stage, i0, lengths, max_tokens, timeout_s):
        calls.append(stage["name"])
        return rows_by_stage[stage["name"]]

    monkeypatch.setattr(adp, "run_stage", fake_stage)
    cls = type("S", (FakeSet,), flags)
    fetch = lambda url, timeout: type("R", (), {"text": PROM})()  # noqa: E731
    spec = {"roles": ["prefill", "decode"]}
    stages = [
        {"name": "seq", "concurrency": 1, "n": 2},
        {"name": "c4", "concurrency": 4, "n": 4},
        {"name": "rate4", "rate": 4, "duration_s": 1},
    ]
    res = adp.run_variant(
        "push", spec, {}, "py", "-", {}, tmp_path, stages=stages, replica_set=cls, fetch=fetch
    )
    return res, calls


GOOD = [{"ok": True, "status": 200, "ttft_s": 0.1, "total_s": 0.5}]
BAD = [{"ok": False, "status": 200, "error": "finish_reason error (KV load failed?)"}]


def test_a_variant_stops_at_the_first_failing_stage_and_keeps_its_metrics_and_logs(tmp_path, monkeypatch):
    res, calls = _variant(tmp_path, monkeypatch, {"seq": GOOD * 2, "c4": BAD * 3 + GOOD, "rate4": GOOD})
    assert calls == ["seq", "c4"] and res["verdict"] == "degrades" and res["smoke_ok"]
    assert res["stages"][2] == {
        "stage": "rate4",
        "skipped": "earlier stage failed",
        "n": 0,
        "ok": 0,
        "failed": 0,
    }
    assert res["kv"]["kv_gbps"] == 2.0 and res["error"].startswith("finish_reason error")
    assert "ERROR KV load failed" in res["log_errors"]["replica1-decode.server.log"]
    assert json.loads((tmp_path / "push" / "result.json").read_text())["verdict"] == "degrades"
    assert (tmp_path / "push" / "requests.c4.jsonl").read_text().count("\n") == 4
    assert "nixl" in (tmp_path / "push" / "metrics0.txt").read_text()


def test_engines_that_never_start_and_a_failing_smoke_are_told_apart(tmp_path, monkeypatch):
    rows = {"seq": GOOD, "c4": GOOD, "rate4": GOOD}
    res, calls = _variant(tmp_path / "a", monkeypatch, rows, fail_start=True)
    assert res["verdict"] == "no start" and calls == [] and "did not start" in res["error"]
    res, calls = _variant(tmp_path / "b", monkeypatch, rows, fail_smoke=True)
    assert res["verdict"] == "no kv path" and res["started"] and calls == [] and "pd smoke" in res["error"]
    res, calls = _variant(tmp_path / "c", monkeypatch, rows)
    assert res["verdict"] == "works" and calls == ["seq", "c4", "rate4"]


def test_the_gpu_probe_records_every_answer_and_never_fails(tmp_path):
    def run(cmd, **kw):
        if cmd[0] == "nvidia-smi" and cmd[-1] == "w":
            raise FileNotFoundError("nvidia-smi")
        text = (
            "PROBE " + json.dumps({"can_access_peer_0_1": False, "cuda_ipc": {"ok": True}})
            if cmd[0] == "py"
            else "GPU0 X PHB"
        )
        return type("P", (), {"stdout": text, "stderr": ""})()

    res = adp.probe_gpus("py", tmp_path, run=run)
    assert res["topo_m"] == "GPU0 X PHB" and "FileNotFoundError" in res["topo_p2p_write"]
    assert res["torch"] == {"can_access_peer_0_1": False, "cuda_ipc": {"ok": True}}
    assert json.loads((tmp_path / "probe.json").read_text()) == res and (tmp_path / "p2p_probe.py").exists()
    compile(adp.PROBE_PY, "p2p_probe.py", "exec")  # the probe the GPU runs is valid python


def test_prompts_are_unique_per_request_and_about_the_asked_length():
    a, b = adp.prompt_text(0, 512, "n1"), adp.prompt_text(1, 512, "n1")
    assert a != b and adp.prompt_text(0, 512, "n2") != a
    assert 480 <= len(a.split()) <= 520


def test_cli_dry_shrinks_the_stages_and_keeps_the_fake_engine(tmp_path, monkeypatch):
    from cli import pd_vllm_matrix as cli

    exp = tmp_path / "e.yaml"
    exp.write_text(
        "name: x\nmodel_path: '-'\nengine: {kind: custom, health: /health, command: [fake]}\n"
        "engine_args: {kv-cache-dtype: fp8_e4m3}\n"
    )
    monkeypatch.setenv("SESSION_DEADLINE", "2000")
    kw = cli.setup(
        cli.parse_args(
            [
                "--experiment",
                str(exp),
                "--replicas",
                json.dumps(BASE),
                "--variants",
                '{"push": {}}',
                "--out",
                str(tmp_path / "o"),
                "--dry",
                "--margin-s",
                "100",
                "--engine-args",
                '{"enforce-eager": true}',
            ]
        )
    )
    assert kw["stages"] == cli.DRY_STAGES and kw["dry"] and kw["deadline"] == 1900.0
    assert kw["preset"]["kind"] == "custom" and kw["engine_args"] == {
        "kv-cache-dtype": "fp8_e4m3",
        "enforce-eager": True,
    }
    kw = cli.setup(
        cli.parse_args(
            [
                "--experiment",
                str(exp),
                "--engine",
                "vllm-default",
                "--replicas",
                "{}",
                "--variants",
                '{"a": {}}',
                "--out",
                "o",
                "--engine-args",
                '{"enforce-eager": true}',
            ]
        )
    )
    assert kw["preset"]["kind"] == "vllm" and kw["engine_args"] == {
        "enforce-eager": True
    }  # the engine's own flags only
    assert kw["stages"] == dom.DEFAULT_STAGES


def test_cleanup_kills_only_this_sessions_vllm_never_pkill(monkeypatch):
    import measure.pd_debug_io as pdio

    calls, seen = [], []
    monkeypatch.setattr(pdio, "kill_leftovers", lambda pattern=None, **k: seen.append(pattern) or {})
    ok = type("R", (), {"stdout": "0\n", "returncode": 0})()
    adp.cleanup(False, run=lambda cmd, **k: calls.append(cmd) or ok)
    assert seen == ["vllm.entrypoints|VLLM::|cli.route"]
    assert not any("pkill" in c for c in calls)
