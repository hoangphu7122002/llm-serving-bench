"""Two prepared experiments, nothing runs: (A) TensorRT-LLM on one L40S against the SGLang / vLLM L40S levels (plans
trtllm-l40s / trtllm-l40s-host, runbook docs/ops/plans/trtllm-l40s.md); (B) NVIDIA Dynamo on 2 x A100-80GB (plan
dynamo-a100, runbook docs/ops/plans/dynamo-a100.md). Plans, experiment files, the smoke TPOT gate, the NVLink gate,
the variant matrix, the dynamo engine kind, the comparison script and the gated Modal image. Pure: no processes."""

# ruff: noqa: E501  (long literal lines)

import importlib.util
import json
import sys
from decimal import Decimal as D
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from script_loader import load_script

from measure.adapters.engine import build_command
from shared.config import load_experiment

steps = load_script("ops/plan_steps")
acc = load_script("vendors/modal/accounts")
cmp = load_script("analysis/dynamo_compare")

ROOT = Path(__file__).parents[3]
MODAL = ROOT / "scripts" / "vendors" / "modal"
BASE = yaml.safe_load(
    (ROOT / "results/runs/20261009-1254_session4_quant-cache/configs/capacity-best.yaml").read_text()
)
CAP = {"tiers": [{"tier": "standard", "users_mean_z": 498.0}]}
TRT, HOST, DYN = (
    steps.load_plan("trtllm-l40s"),
    steps.load_plan("trtllm-l40s-host"),
    steps.load_plan("dynamo-a100"),
)
SLO = yaml.safe_load((ROOT / "configs/slo.yaml").read_text())


def args(plan):
    return json.loads(plan["params"]["VALIDATE_ENGINE_ARGS"])


def users(plan):
    return [int(x) for x in str(plan["params"]["VALIDATE_USERS"]).split(",")]


def built(plan, engine_args=None):
    p = plan["params"]
    kw = {"measure_s": float(p["VALIDATION_MEASURE_S"]), "engine": p["VALIDATE_ENGINE"], "users": users(plan),
          "engine_args": args(plan) if engine_args is None else engine_args}  # fmt: skip
    if "VALIDATE_MODEL" in p:
        kw["model"] = p["VALIDATE_MODEL"]
    if "VALIDATE_WORKERS" in p:
        kw["workers"] = int(p["VALIDATE_WORKERS"])
    return steps.build_validation(BASE, CAP, **kw)


# ---- A: TensorRT-LLM on one L40S -------------------------------------------------------------------------------


def test_trtllm_l40s_levels_are_the_ones_sglang_and_vllm_were_measured_at_with_the_same_config():
    table = (ROOT / "docs/reports/results-slo-table.md").read_text()
    for u in users(TRT):  # the reused baseline rows exist for BOTH engines on the L40S
        assert f"| 1xL40S | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | {u} |" in table
        assert f"| 1xL40S | vllm; fp8, budget 256, linear triton | {u} |" in table
    sg = steps.load_plan("capacity-l40s-sglang")["params"]
    assert TRT["params"]["VALIDATE_FROM"] == sg["VALIDATE_FROM"]  # same trace / workload / SLOs / seed 0
    assert TRT["params"]["VALIDATION_MEASURE_S"] == sg["VALIDATION_MEASURE_S"] == 600
    assert "VALIDATE_REPEATS" not in TRT["params"]  # base levels U=<n> = seed 0, like 9a / 9b / 10a / 10b
    assert (
        args(TRT) == {"max_num_tokens": 256}
        and steps.engine_kind(TRT["params"]["VALIDATE_ENGINE"]) == "trtllm"
    )
    assert (TRT["session_no"], HOST["session_no"]) == ("30a", "30b")


def test_trtllm_smoke_gate_is_the_standard_tpot_limit():
    assert float(TRT["params"]["SMOKE_MAX_TPOT_S"]) == SLO["tiers"]["standard"]["tpot_s"]
    assert TRT["steps"] == ["record", "smoke", "validate", "report", "push"] and TRT["dry_skip"] == [
        "record",
        "smoke",
    ]
    assert "--max-tpot-s" in (ROOT / "scripts/ops/steps/smoke.sh").read_text()


def test_host_twin_differs_only_in_the_host_tier_ram_and_levels():
    assert args(HOST) == {
        **args(TRT),
        "llm_api_options": {"kv_cache_config": {"host_cache_size": 64 * 2**30}},
    }
    assert HOST["memory_gb"] == 96 and "memory_gb" not in TRT
    assert set(users(HOST)) < set(users(TRT)) and users(HOST) == [1518, 1687]
    assert "smoke" not in HOST["steps"] and HOST["params"]["VALIDATE_FROM"] == TRT["params"]["VALIDATE_FROM"]


@pytest.mark.parametrize(
    ("plan", "exp_file", "name"),
    [(TRT, "trtllm-l40s", "l40s-trtllm"), (HOST, "trtllm-l40s-host", "l40s-trtllm-host")],
)
def test_trtllm_experiment_files_are_what_the_plans_build(plan, exp_file, name):
    out, levels = built(plan)
    written = load_experiment(ROOT / f"configs/experiments/{exp_file}.yaml")
    assert written == {**out, "name": name} and levels == users(plan)


def test_trtllm_costs_and_caps_match_the_runbook():
    l40s = D("1.95") / 3600 + 4 * D("0.0000131") + 16 * D("0.00000222")
    host = D("1.95") / 3600 + 4 * D("0.0000131") + 96 * D("0.00000222")
    assert round(l40s * 3600, 2) == D("2.27") and round(host * 3600, 2) == D("2.91")
    expected = l40s * 50 * 60 + host * 33 * 60
    assert D("3.0") <= expected <= D("4.0")  # target of the owner: about 3-4 USD
    assert round(l40s * 3600 * D(str(TRT["time_cap_h"])) + host * 3600 * D(str(HOST["time_cap_h"])), 2) == D(
        "4.82"
    )
    assert acc.run_cost("L40S", HOST["time_cap_h"], HOST["memory_gb"]) == D(
        "2.07"
    )  # chooser: GPU + RAM above 16 GiB


def test_smoke_tpot_gate_turns_a_slow_single_stream_into_a_skip():
    fast = {"qwen3-4b-fp8": {"ok": True, "tpot_s": 0.012}}
    slow = {"qwen3-4b-fp8": {"ok": True, "tpot_s": 0.080}}  # 19b on L4
    models = ["qwen3-4b-fp8", "qwen3-4b"]
    assert steps.smoke_verdict(fast, models, 0.05)["ok"] and "gate" not in steps.smoke_verdict(
        fast, models, 0.05
    )
    v = steps.smoke_verdict(slow, models, 0.05)
    assert (
        v["ok"] is False and v["model"] == "qwen3-4b-fp8" and "0.080 s > SMOKE_MAX_TPOT_S 0.050" in v["gate"]
    )
    assert steps.smoke_verdict(slow, models)["ok"]  # no gate: unchanged for trtllm-l4-screen
    assert steps.smoke_verdict({"qwen3-4b-fp8": {"ok": False}}, models, 0.05)["ok"] is False


# ---- B: Dynamo on 2 x A100-80GB --------------------------------------------------------------------------------

TOPO_NV = """\tGPU0\tGPU1\tNIC0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID
GPU0\t X \tNV12\tSYS\t0-31\t0\t\tN/A
GPU1\tNV12\t X \tSYS\t0-31\t0\t\tN/A

Legend:
  X    = Self
  NV#  = Connection traversing a bonded set of # NVLinks
"""
TOPO_PCIE = TOPO_NV.replace("NV12", "SYS")
NVLINK_S = """GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-x)
\t Link 0: 25 GB/s
\t Link 1: 25 GB/s
GPU 1: NVIDIA A100-SXM4-80GB (UUID: GPU-y)
\t Link 0: 25 GB/s
"""
NVLINK_OFF = "GPU 0: NVIDIA A100 (UUID: a)\n\t Link 0: <inactive>\nGPU 1: NVIDIA A100 (UUID: b)\n\t Link 0: <inactive>\n"


def test_topo_link_reads_the_matrix_and_says_none_when_there_is_none():
    assert steps.topo_link(TOPO_NV) == "NV12" and steps.topo_link(TOPO_PCIE) == "SYS"
    assert steps.topo_link("Failed to run topology matrix") is None and steps.topo_link("") is None


def test_nvlink_status_counts_active_links_per_gpu():
    assert steps.nvlink_active(NVLINK_S) == {0: 2, 1: 1}
    assert steps.nvlink_active(NVLINK_OFF) == {0: 0, 1: 0}
    assert steps.nvlink_active("NVML: not supported") is None


def test_topo_verdict_matrix_first_then_nvlink_status_then_bandwidth_unknown_stops():
    assert steps.topo_verdict(TOPO_NV, "", None) == {
        "ok": True,
        "nvlink": True,
        "source": "topo -m",
        "link": "NV12",
    }
    assert steps.topo_verdict(TOPO_PCIE, NVLINK_S, None)["ok"] is False  # the matrix wins when it exists
    assert steps.topo_verdict("Failed", NVLINK_S, None)["source"] == "nvlink -s"
    assert steps.topo_verdict("Failed", NVLINK_OFF, None)["ok"] is False
    fast = {"p2p_gbps": {"0->1": 180.0, "1->0": 175.0}}
    slow = {"p2p_gbps": {"0->1": 180.0, "1->0": 22.0}}
    assert steps.topo_verdict("", "", fast)["ok"] and steps.topo_verdict("", "", slow)["ok"] is False
    v = steps.topo_verdict("", "", None)
    assert v["ok"] is False and v["nvlink"] is None  # unknown is not ok: the plan stops


def test_topo_cli_writes_topo_json_and_topo_ok_exits_by_it(tmp_path, capsys):
    (tmp_path / "t.txt").write_text("Failed to run topology matrix")
    (tmp_path / "n.txt").write_text("")
    (tmp_path / "p.txt").write_text(
        'noise\nLINK {"p2p_gbps": {"0->1": 150.0, "1->0": 149.0}, "nixl": {"ok": false}}\n'
    )
    out = tmp_path / "topo.json"
    steps.main(
        [
            "topo",
            "--topo",
            str(tmp_path / "t.txt"),
            "--nvlink",
            str(tmp_path / "n.txt"),
            "--probe",
            str(tmp_path / "p.txt"),
            "--out",
            str(out),
        ]
    )
    v = json.loads(out.read_text())
    assert v["ok"] and v["probe"]["nixl"] == {"ok": False}
    with pytest.raises(SystemExit) as e:
        steps.main(["topo-ok", str(out)])
    assert e.value.code == 0
    out.write_text(json.dumps({"ok": False}))
    with pytest.raises(SystemExit) as e:
        steps.main(["topo-ok", str(out)])
    assert e.value.code == 1


def test_dynamo_plan_checks_nvlink_first_and_runs_three_variants_in_priority_order():
    assert DYN["steps"][0] == "topo" and DYN["steps"].index("topo") < DYN["steps"].index("dynamo-matrix")
    assert DYN["final_steps"] == ["dynamo-report", "report", "push"] and DYN["dry_skip"] == ["topo", "record"]
    assert DYN["time_cap_h"] == 1.5 and DYN["session_no"] == "31a"
    p = DYN["params"]
    variants = steps.matrix_variants(json.loads(p["DYNAMO_VARIANTS"]), args(DYN))
    assert variants == [
        ("agg-kv", {"layout": "agg", "router": "kv"}),
        ("disagg", {"layout": "disagg", "router": "kv"}),
        ("agg-rr", {"layout": "agg", "router": "round-robin"}),
    ]
    assert p["VALIDATE_MODEL"] == "qwen3-4b" and steps.engine_kind(p["VALIDATE_ENGINE"]) == "dynamo"
    assert users(DYN) == [1500, 2250, 3000] and float(p["VALIDATION_MEASURE_S"]) == 300
    validate = (ROOT / "scripts/ops/steps/validate.sh").read_text()
    assert 'steps topo-ok "$SESSION_DIR/topo.json"' in validate  # no NVLink → no measurement
    assert (
        'steps topo-ok "$SESSION_DIR/topo.json"' in (ROOT / "scripts/ops/steps/dynamo-matrix.sh").read_text()
    )


def test_matrix_variants_rejects_bad_specs():
    with pytest.raises(ValueError):
        steps.matrix_variants([{"name": "a"}, {"name": "a"}], {})
    with pytest.raises(ValueError):
        steps.matrix_variants([{"name": "a/b"}], {})
    with pytest.raises(ValueError):
        steps.matrix_variants([{"name": "a", "flags": {}}], {})
    with pytest.raises(ValueError):
        steps.matrix_variants([], {})
    assert steps.matrix_variants([{"name": "x", "args": {"router": "kv"}}], {"router": "rr", "b": 1}) == [
        ("x", {"router": "kv", "b": 1})
    ]


def test_dynamo_experiment_file_is_what_the_plan_builds_for_the_first_variant():
    first = steps.matrix_variants(json.loads(DYN["params"]["DYNAMO_VARIANTS"]), args(DYN))[0][1]
    out, levels = built(DYN, first)
    written = load_experiment(ROOT / "configs/experiments/dynamo-a100.yaml")
    assert written == {**out, "name": "a100-dynamo-agg-kv"} and levels == [1500, 2250, 3000]
    assert out["search"]["workers"] == 3 and out["model"] == "qwen3-4b" and out["seed"] == 0


def test_dynamo_costs_and_cap_match_the_runbook():
    rate = 2 * D("2.50") / 3600 + 8 * D("0.0000131") + 32 * D("0.00000222")
    assert round(rate * 3600, 2) == D("5.63")
    assert D("6") <= rate * 77 * 60 <= rate * 83 * 60 <= D("8")  # expected run: target 6-8 USD
    assert round(rate * 3600 * D("1.5"), 2) == D("8.45")  # hard cap
    assert acc.run_cost("A100-80GB:2", 1.5) == D("7.50")  # the account chooser counts the GPUs only


def test_dynamo_preset_is_a_launcher_formatted_with_python_port_and_model():
    preset = yaml.safe_load((ROOT / "configs/engines/dynamo-vllm.yaml").read_text())
    assert preset["kind"] == "dynamo" and preset["ready_chat"] is True
    cmd = build_command(preset, "/opt/dynamo/bin/python", "/models/m", 8000, {"layout": "disagg"})
    assert cmd[:8] == [
        "bash",
        "scripts/vendors/dynamo/launch.sh",
        "--python",
        "/opt/dynamo/bin/python",
        "--port",
        "8000",
        "--model",
        "/models/m",
    ]
    assert cmd[cmd.index("--layout") + 1] == "disagg" and cmd[cmd.index("--router") + 1] == "kv"
    assert cmd[cmd.index("--served-model-name") + 1] == "default"
    launch = (ROOT / "scripts/vendors/dynamo/launch.sh").read_text()
    for flag in preset["args"]:  # every preset flag is one the launcher parses
        assert f"--{flag})" in launch


def test_dynamo_compare_splits_queue_prefill_and_transfer_inside_the_window():
    def s(q_sum, q_n, x_sum, x_n, nbytes, wait):
        return {"vllm:request_queue_time_seconds_sum": q_sum, "vllm:request_queue_time_seconds_count": q_n,
                "vllm:nixl_xfer_time_seconds_sum": x_sum, "vllm:nixl_xfer_time_seconds_count": x_n,
                "vllm:nixl_bytes_transferred_sum": nbytes, "vllm:num_requests_waiting": wait}  # fmt: skip

    metrics = {
        "gpu0": [
            (0.0, s(0, 0, 0, 0, 0, 0)),
            (10.0, s(1, 10, 0.3, 10, 3e9, 2)),
            (20.0, s(2, 20, 0.6, 20, 6e9, 5)),
            (30.0, s(9, 30, 0.9, 30, 9e9, 0)),
        ],
        "gpu1": [
            (0.0, s(0, 0, 0, 0, 0, 0)),
            (10.0, s(50, 10, 0, 0, 0, 40)),
            (20.0, s(150, 20, 0, 0, 0, 90)),
            (30.0, s(150, 20, 0, 0, 0, 0)),
        ],
    }
    split = cmp.level_split(metrics, [10.0, 20.0], "disagg")
    assert split["decode"]["queue_s"] == pytest.approx(0.1) and split["prefill"]["queue_s"] == pytest.approx(
        10.0
    )
    assert split["nixl_xfer_s"] == pytest.approx(0.03) and split["nixl_gbps"] == pytest.approx(10.0)
    assert split["prefill"]["waiting_max"] == 90 and split["fe_ttft_s"] is None
    assert cmp.hist_mean({"x_count": 5}, {"x_count": 5}, "x") is None
    hit_a = {"vllm:prefix_cache_queries_total": 100.0, "vllm:prefix_cache_hits_total": 10.0}
    hit_b = {"vllm:prefix_cache_queries_total": 300.0, "vllm:prefix_cache_hits_total": 70.0}
    assert cmp.prefix_hit(hit_a, hit_b) == pytest.approx(0.3) and cmp.prefix_hit(hit_a, hit_a) is None
    assert split["decode"]["prefix_hit"] is None  # not exported in this sample: "-" in the table
    assert cmp.bracket([(5.0, {})], 1.0, 9.0) is None  # nothing before the window start
    assert set(cmp.level_split(metrics, [10.0, 20.0], "agg")) >= {"gpu0", "gpu1"}
    lines = ['dynamo_frontend_time_to_first_token_seconds_sum{model="default"} 4.5', "dynamo_frontend_time_to_first_token_seconds_count 9",
             'vllm:x_bucket{le="1"} 3', 'm{a="b c"} 2', 'm{a="d"} 1']  # fmt: skip
    p = cmp.parse_prom(lines)
    assert (
        p["dynamo_frontend_time_to_first_token_seconds_sum"] == 4.5
        and "vllm:x_bucket" not in p
        and p["m"] == 3
    )
    md = cmp.render([{"variant": "disagg", "layout": "disagg", "router": "kv", "users": 1500, "attainment": {"standard": 0.9},
                      "n": 10, "n_failed": 0, "lag": 5.0, "split": split}])  # fmt: skip
    assert (
        "| disagg | disagg | kv | 1500 | - | 0.900 | - | 10 | 0 | 5.0 |" in md and "| decode | 0.100 |" in md
    )


def test_scraper_keeps_only_the_named_series():
    scrape = load_script("vendors/dynamo/scrape")
    text = '# HELP x\nvllm:request_queue_time_seconds_sum 1\nvllm:request_queue_time_seconds_bucket{le="1"} 1\nvllm:other 2\ndynamo_frontend_queued_requests 3\n'
    assert scrape.keep(text) == ["vllm:request_queue_time_seconds_sum 1", "dynamo_frontend_queued_requests 3"]


@pytest.fixture()
def app(monkeypatch):
    def load(dynamo: bool):
        stub = MagicMock()
        stub.is_local.return_value = True
        stub.App.return_value.function.return_value = lambda f: f
        monkeypatch.setitem(sys.modules, "modal", stub)
        monkeypatch.delenv("BENCH_TRTLLM", raising=False)
        if dynamo:
            monkeypatch.setenv("BENCH_DYNAMO", "1")
        else:
            monkeypatch.delenv("BENCH_DYNAMO", raising=False)
        spec = importlib.util.spec_from_file_location(f"modal_app_dyn_{dynamo}", MODAL / "app.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    return load


def test_modal_dynamo_image_only_when_asked_and_its_check_prints_the_nvlink_verdict(app):
    mod = app(False)
    assert not hasattr(mod, "gpu_run_dynamo") and "ENGINE_PYTHON_DYNAMO" not in mod.IMAGE_ENV
    with pytest.raises(SystemExit):
        mod._remote("A100-80GB:2", "dynamo")
    mod = app(True)
    assert hasattr(mod, "gpu_run_dynamo") and mod.DYNAMO_ENV["ENGINE_PYTHON_DYNAMO"] == mod.DYNAMO_PY
    cmd = mod._check_cmd("dynamo")
    assert "nvidia-smi topo -m" in cmd and "NVLINK VERDICT" in cmd and "link_probe.py --nixl" in cmd
    assert all(f in cmd for f in (*mod.DYNAMO_FRONTEND_FLAGS, *mod.DYNAMO_VLLM_FLAGS))


def test_modal_cli_sets_the_dynamo_gate():
    spec = importlib.util.spec_from_file_location("modal_cli_dyn", MODAL / "cli.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    def cmd(*argv):
        return cli.commands(cli.parse_args(list(argv)))[0]

    s = cmd(
        "session",
        "--plan",
        "dynamo-a100",
        "--session",
        "31a",
        "--id",
        "i",
        "--gpu",
        "A100-80GB:2",
        "--image",
        "dynamo",
    )
    assert s[:2] == ["env", "BENCH_DYNAMO=1"] and s[-2:] == ["--image", "dynamo"]
    assert cmd("check", "--engine", "dynamo")[:2] == ["env", "BENCH_DYNAMO=1"]
    assert cmd("check", "--engine", "trtllm")[:2] == ["env", "BENCH_TRTLLM=1"] and cmd("check")[0] == "modal"
