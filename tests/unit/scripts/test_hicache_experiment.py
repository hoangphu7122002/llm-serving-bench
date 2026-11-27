"""KV-offload check (note 20 §5 item 3): plans one-l4-hicache-radix / -64, the experiment files, the warm-up and
container-RAM parameters, the cost table, the comparison script. Nothing runs: plans, configs and pure helpers."""

# ruff: noqa: E501  (long comment / doc lines)

import importlib.util
import json
import sys
from decimal import Decimal as D
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from script_loader import load_ops, load_script

from shared.config import load_experiment

steps = load_script("ops/plan_steps")
acc = load_ops("modal/accounts")
cmp = load_script("analysis/hicache_compare")
mem = load_ops("modal/hostmem_check")

ROOT = Path(__file__).parents[3]
RADIX, HIC = steps.load_plan("one-l4-hicache-radix"), steps.load_plan("one-l4-hicache-64")
BASE = load_experiment(ROOT / "results/runs/20261009-1254_session4_quant-cache/configs/capacity-best.yaml")
CAP = {"tiers": [{"tier": "standard", "users_mean_z": 498.0}]}
HICACHE_FLAGS = {
    "enable-hierarchical-cache": True,
    "hicache-size": 64,
    "hicache-write-policy": "write_through",
}


def flags(plan):
    return json.loads(plan["params"]["VALIDATE_ENGINE_ARGS"])


# ---- the plans ----------------------------------------------------------------------------------------------


def test_the_twins_differ_only_in_hicache_flags_and_container_ram():
    assert flags(HIC) == {**flags(RADIX), **HICACHE_FLAGS}
    assert flags(RADIX) == {"chunked-prefill-size": 256, "enable-cache-report": True}  # report = prefix_hit
    for key in ("VALIDATE_FROM", "VALIDATE_REPEATS", "VALIDATE_WARMUP_S", "VALIDATION_MEASURE_S", "steps"):
        assert (RADIX["params"] | {"steps": RADIX["steps"]})[key] == (
            HIC["params"] | {"steps": HIC["steps"]}
        )[key]
    assert HIC["memory_gb"] == 128 and "memory_gb" not in RADIX
    assert (RADIX["session_no"], HIC["session_no"]) == ("29a", "29b")


def test_the_load_is_u260_and_u520_with_three_seeds_and_a_20_minute_warmup_and_10_minute_window():
    p = HIC["params"]
    assert json.loads(p["VALIDATE_REPEATS"]) == {"levels": [260, 520], "seeds": [1, 2, 3]}
    assert (float(p["VALIDATE_WARMUP_S"]), float(p["VALIDATION_MEASURE_S"])) == (1200, 600)
    assert RADIX["deadline_guard"] and HIC["deadline_guard"] and HIC["time_cap_h"] == 3.6
    # 6 cells x (20 + 10 min + ~1 min tail) + engine start + report fit the cap before the deadline margin
    assert 6 * 31 * 60 + 8 * 60 + HIC["margin_s"] < HIC["time_cap_h"] * 3600


HOST_POOL_FLAGS = ("hicache-size", "host_cache_size", "kv-offloading-size")  # SGLang, TensorRT-LLM, vLLM


def test_only_the_host_kv_pool_plans_ask_for_more_ram():
    # memory_gb = container RAM on Modal (one-l4-hicache-64, trtllm-l40s-host, one-l4-vllm-offload-*-64) or the RAM
    # budget on the shared box (l40s-box-hicache-12): only a plan that pins a host KV pool may state it
    plans = [yaml.safe_load(p.read_text()) for p in (ROOT / "configs/plans").rglob("*.yaml")]
    with_ram = [p for p in plans if "memory_gb" in p]
    assert with_ram and len(with_ram) < len(plans)
    for p in with_ram:
        args = json.dumps(p["params"].get("VALIDATE_ENGINE_ARGS", "")) + json.dumps(
            p["params"].get("DYNAMO_VARIANTS", "")
        )
        assert any(f in args for f in HOST_POOL_FLAGS), p["name"]


@pytest.mark.parametrize(("plan", "exp_file"), [(RADIX, "hicache-radix-l4"), (HIC, "hicache-64-l4")])
def test_the_experiment_file_is_what_the_plan_builds(plan, exp_file):
    p = plan["params"]
    built, levels = steps.build_validation(
        BASE,
        CAP,
        measure_s=float(p["VALIDATION_MEASURE_S"]),
        engine_args=flags(plan),
        repeats=json.loads(p["VALIDATE_REPEATS"]),
        warmup_s=float(p["VALIDATE_WARMUP_S"]),
    )
    written = load_experiment(ROOT / f"configs/experiments/{exp_file}.yaml")
    assert levels == [260, 520]
    assert written == {**built, "name": f"l4-{exp_file.removesuffix('-l4')}"}
    assert written["search"]["warmup_s"] == 1200 and written["search"]["stationary_start"]


def test_the_sglang_flags_are_in_the_0_5_20_help_of_session_4():
    help_txt = (ROOT / "results/runs/20261009-1254_session4_quant-cache/sglang-help.txt").read_text()
    for flag in ("enable-hierarchical-cache", "hicache-size", "hicache-write-policy", "enable-cache-report"):
        assert f"--{flag}" in help_txt
    assert "write_through" in help_txt
    record = (
        ROOT / "scripts/ops/steps/record.sh"
    ).read_text()  # the machine's own help is checked again before the run
    assert "enable-hierarchical-cache hicache-size hicache-write-policy" in record


# ---- warm-up parameter ----------------------------------------------------------------------------------------


def test_validate_warmup_sets_the_level_warmup_and_unset_keeps_the_reused_config():
    on, _ = steps.build_validation(BASE, CAP, users=[260], measure_s=600, warmup_s=1200)
    off, _ = steps.build_validation(BASE, CAP, users=[260])
    assert on["search"]["warmup_s"] == 1200 and off["search"]["warmup_s"] == BASE["search"]["warmup_s"] == 30
    from measure.search import level_estimate_s  # the deadline guard sees the long warm-up

    assert level_estimate_s(on["search"]) == 1200 + 600 + 150
    with pytest.raises(ValueError, match="VALIDATE_WARMUP_S"):
        steps.build_validation(BASE, CAP, users=[260], warmup_s=-1)


def test_the_validate_step_passes_the_warmup_and_the_dry_run_shrinks_it():
    sh = (ROOT / "scripts/ops/steps/validate.sh").read_text()
    assert '${VALIDATE_WARMUP_S:+--warmup-s "$VALIDATE_WARMUP_S"}' in sh
    assert '"VALIDATE_WARMUP_S": "0.2"' in (ROOT / "scripts/ops/plan_steps.py").read_text()


# ---- Modal: container RAM, cost ----------------------------------------------------------------------------------


@pytest.fixture()
def app(monkeypatch):
    stub = MagicMock()
    stub.is_local.return_value = True
    monkeypatch.setitem(sys.modules, "modal", stub)
    spec = importlib.util.spec_from_file_location("modal_app_hicache", ROOT / "src/ops/modal/app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_remote_ram_defaults_are_unchanged_and_memory_gb_replaces_them(app):
    app._remote("L4")
    app.gpu_run.with_options.assert_called_with(gpu="L4", cpu=app.CPU, memory=app.MEMORY_MB)
    app._remote("L4:2")
    app.gpu_run.with_options.assert_called_with(gpu="L4:2", cpu=app.CPU * 2, memory=app.MEMORY_MB * 2)
    app._remote("L4", "", 128)
    app.gpu_run.with_options.assert_called_with(gpu="L4", cpu=app.CPU, memory=128 * 1024)  # MiB


def test_check_with_memory_prints_what_the_container_sees(app):
    assert "MemAvailable" in app.MEMINFO_CMD and "memory.max" in app.MEMINFO_CMD


def load_modal_cli():
    spec = importlib.util.spec_from_file_location("modal_cli_hicache", ROOT / "src/ops/modal/cli.py")
    mod = importlib.util.module_from_spec(spec)
    path = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = path  # cli.py puts src/ops/modal first: `import cli` would find IT, not src/cli
    return mod


def session_cmd(*argv):
    cli = load_modal_cli()
    return cli.commands(cli.parse_args(["session", "--session", "1", "--id", "x", *argv]))[0]


def test_session_command_carries_the_plans_memory_only_when_it_has_one():
    cli = load_modal_cli()
    assert cli.plan_memory_gb("one-l4-hicache-64") == 128.0
    assert cli.plan_memory_gb("one-l4-hicache-radix") == 0.0 and cli.plan_memory_gb("no-such-plan") == 0.0
    s = session_cmd("--plan", "one-l4-hicache-64", "--hours", "3.6")
    assert s[s.index("--memory-gb") + 1] == "128.0"
    assert "--memory-gb" not in session_cmd("--plan", "one-l4-hicache-radix")
    assert "--memory-gb" not in session_cmd("--plan", "validate-u")
    o = session_cmd("--plan", "one-l4-hicache-64", "--memory-gb", "96")  # the command line beats the plan
    assert o[o.index("--memory-gb") + 1] == "96.0"


def test_check_command_passes_memory_gb_and_the_estimate_counts_the_ram():
    cli = load_modal_cli()
    a = cli.parse_args(["check", "--memory-gb", "128"])
    assert cli.commands(a)[0][-2:] == ["--memory-gb", "128.0"]
    assert "--memory-gb" not in cli.commands(cli.parse_args(["check"]))[0]
    s = cli.parse_args(["session", "--plan", "one-l4-hicache-64", "--session", "1", "--hours", "3.6"])
    assert cli.need_usd(s) == acc.run_cost("L4", 3.6, 128) == D("6.10")  # GPU 2.88 + 112 GiB extra RAM 3.22
    r = cli.parse_args(["session", "--plan", "one-l4-hicache-radix", "--session", "1", "--hours", "3.6"])
    assert cli.need_usd(r) == acc.run_cost("L4", 3.6) == D("2.88")  # unchanged for every other plan


def test_run_cost_adds_only_the_ram_above_the_default():
    assert acc.run_cost("L4", 1, 16) == acc.run_cost("L4", 1) == D("0.80")
    assert acc.run_cost("L4:2", 1, 32) == D("1.60")
    assert acc.run_cost("L4", 1, 128) == D("1.70")  # + 112 GiB x 0.00000222 x 3600


# ---- cost table of the runbook ---------------------------------------------------------------------------------

L4_S, CORE_S, GIB_S = D("0.000222"), D("0.0000131"), D("0.00000222")
CELL_S, OVERHEAD_S = 30 * 60, 8 * 60  # warm-up 20 + window 10 min; engine start ~5 + report / push ~3 min


def usd(ram_gib, seconds):
    return (seconds * (L4_S + 4 * CORE_S + ram_gib * GIB_S)).quantize(D("0.01"))


def test_cost_table_of_the_runbook():
    cells3, cells1 = 6 * CELL_S, 2 * CELL_S
    assert (usd(16, cells3 + OVERHEAD_S), usd(128, cells3 + OVERHEAD_S)) == (D("3.50"), D("6.30"))
    assert (usd(16, cells1 + OVERHEAD_S), usd(128, cells1 + OVERHEAD_S)) == (D("1.26"), D("2.28"))
    assert usd(16, cells3 + OVERHEAD_S) + usd(128, cells3 + OVERHEAD_S) == D("9.80")
    assert (usd(16, D("12960")), usd(128, D("12960"))) == (D("4.02"), D("7.24"))  # the hard cap
    runbook = (ROOT / "docs/ops/plans/hicache-offload.md").read_text()
    for number in ("3.50", "6.30", "9.80", "1.26", "2.28", "3.54", "4.02", "7.24"):
        assert number in runbook


# ---- reading the result ------------------------------------------------------------------------------------------


def level(u, seed, hit, standard, busy=None, n=500):
    return {
        "users": u,
        "seed": seed,
        "prefix_hit": hit,
        "attainment": {"standard": standard, "relaxed": 0.97},
        "n": n,
        **({"busy": busy} if busy is not None else {}),
    }


def test_busy_is_uncached_prompt_tokens_times_prefill_cost_per_window_second():
    # 3 requests: 1000 uncached + 600 uncached + 2000 not reported (= fully uncached) = 3600 tokens x 0.2 ms / 100 s
    assert cmp.busy_from_rows([1000, 2000, 2000], [0, 1400, -1], 100.0) == pytest.approx(0.0072)
    with pytest.raises(ValueError):
        cmp.busy_from_rows([1], [0], 0)


def test_verdict_thresholds_are_half_of_the_prediction_above_the_seed_noise():
    assert cmp.verdict(0.13, -0.16) == "supported"  # the prediction itself
    assert cmp.verdict(0.065, -0.08) == "supported"
    assert cmp.verdict(0.02, -0.01) == "falsified"  # nothing measurable (seed noise is +-2-3 points)
    assert cmp.verdict(0.05, -0.05) == "inconclusive" and cmp.verdict(0.10, -0.03) == "inconclusive"
    assert cmp.verdict(None, None) == "no data"


def test_compare_reads_the_gain_and_the_busy_change_per_user_count():
    radix = cmp.aggregate([level(260, s, h, 0.88, busy=0.26) for s, h in ((1, 0.22), (2, 0.24), (3, 0.23))])
    hic = cmp.aggregate([level(260, s, h, 0.91, busy=0.22) for s, h in ((1, 0.35), (2, 0.37), (3, 0.36))])
    (row,) = cmp.compare(radix, hic)
    assert row["users"] == 260 and row["verdict"] == "supported"
    assert row["hit_gain"] == pytest.approx(0.13) and row["busy_change"] == pytest.approx(-0.1538, abs=1e-3)
    assert radix[260]["hit"][2] == 3 and radix[260]["hit"][1] == pytest.approx(0.01)
    text = cmp.render([row])
    assert "| 260 | radix | 3 | 23.0 ± 1.0 % |" in text and "+13.0" in text and "supported" in text
    assert cmp.compare(radix, cmp.aggregate([level(520, 1, 0.3, 0.8)])) == []  # no common U


def test_a_run_without_cache_report_has_no_hit_and_no_verdict():
    a = cmp.aggregate([level(260, 1, None, 0.88)])
    (row,) = cmp.compare(a, a)
    assert row["hit_gain"] is None and row["verdict"] == "no data"


def test_the_report_shows_the_prefix_hit_of_every_repeat_only_when_measured():
    from report.tables import repeat_level_rows

    base = {"users": 260, "attainment": {"standard": 0.9}, "n": 100}
    head, rows = repeat_level_rows(
        [base | {"seed": 1, "prefix_hit": 0.2349}, base | {"seed": 2, "prefix_hit": None}]
    )
    assert head == ["U", "seed", "standard", "prefix hit", "n", "client lag p99 ms"]
    assert [r[3] for r in rows] == ["0.235", None]
    assert "prefix hit" not in repeat_level_rows([base | {"seed": 1}])[0]


# ---- host memory pre-flight -------------------------------------------------------------------------------------


def test_meminfo_is_parsed_in_gb_and_the_free_check_uses_memavailable():
    text = "MemTotal:       134217728 kB\nMemFree:  1 kB\nMemAvailable:   125829120 kB\nBuffers: 5 kB\n"
    got = mem.parse_meminfo(text)
    assert got["MemTotal"] == pytest.approx(137.4, abs=0.1) and got["MemAvailable"] == pytest.approx(
        128.8, abs=0.1
    )
    assert mem.enough(got, 90) and not mem.enough(got, 130) and not mem.enough({}, 1)
    assert mem.enough({"MemTotal": 100.0}, 90)  # no MemAvailable line: MemTotal
