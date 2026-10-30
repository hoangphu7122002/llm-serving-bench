"""End to end: an experiment YAML → engine process → capacity search → recorded, resumable results."""

import json
import sys
from pathlib import Path

import polars as pl
import yaml

from cli.run import run_experiment

FAKE_ENGINE = str(Path(__file__).parents[2] / "fakes" / "fake_engine.py")


def experiment(tmp_path) -> Path:
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "name: s\nclasses:\n  chat: {share: 1.0, first_tok: 20, out_tok: 8}\nturns: 1\nthink: {fixed_s: 0}\n"
    )
    exp = {
        "name": "e2e",
        "model_path": "-",
        "engine": {
            "kind": "custom",
            "health": "/health",
            "command": [
                sys.executable,
                FAKE_ENGINE,
                "--port",
                "{port}",
                "--decode-s",
                "0.005",
                "--slowdown-at",
                "4",
            ],
        },
        "workload": str(spec),
        "prompts": "words",
        "slo_tiers": {"standard": {"ttft_s": 1.0, "tpot_s": 0.020}},  # capacity ≈ 12 users (see fake_engine)
        "pass_ratio": 0.9,
        "search": {"start": 2, "max_users": 64, "warmup_s": 0.3, "measure_s": 1.0, "rel_tol": 0},
        "results_dir": str(tmp_path / "results"),
    }
    path = tmp_path / "e2e.yaml"
    path.write_text(yaml.safe_dump(exp))
    return path


def test_experiment_finds_the_fake_engines_capacity_and_records_everything(tmp_path):
    out = run_experiment(experiment(tmp_path), argv=["cli.run", "e2e.yaml"])
    assert 6 <= out["users"]["standard"] <= 16
    run = Path(out["run_dir"])
    for f in (
        "command.txt",
        "engine_cmd.txt",
        "config.resolved.yaml",
        "metadata.json",
        "env.txt",
        "server.log",
        "summary.parquet",
    ):
        assert (run / f).exists(), f
    meta = json.loads((run / "metadata.json").read_text())
    assert meta["status"] == "ok"
    # telemetry off (no `telemetry` key): nothing of it runs, no new keys or files
    assert "noise" not in meta and "telemetry" not in meta and not (run / "noise.jsonl").exists()
    assert not list((run / "levels").glob("smi_U=*")) and not list((run / "levels").glob("host_U=*"))
    assert all("telemetry" not in json.loads(p.read_text()) for p in (run / "levels").glob("U=*.json"))
    levels = pl.read_parquet(run / "summary.parquet")
    assert set(levels["users"]) == {
        int(p.stem.split("=")[1]) for p in (run / "levels").glob("U=*.parquet") if "." not in p.stem
    }
    index = pl.read_csv(tmp_path / "results" / "runs.csv")
    assert index["users_standard"].to_list() == [out["users"]["standard"]]


def test_rerunning_into_the_same_run_dir_reuses_measured_levels(tmp_path):
    exp = experiment(tmp_path)
    first = run_experiment(exp, argv=["x"])
    again = run_experiment(exp, argv=["x"], run_dir=Path(first["run_dir"]))
    assert again["measured_now"] == [] and again["users"] == first["users"]


def test_a_level_cut_mid_way_is_measured_again_on_resume(tmp_path):
    exp = experiment(tmp_path)
    first = run_experiment(exp, argv=["x"])
    run = Path(first["run_dir"])
    cut = min(first["measured_now"])
    (run / "levels" / f"U={cut}.json").unlink()  # preempted after the parquet, before the json
    again = run_experiment(exp, argv=["x"], run_dir=run)
    assert again["measured_now"] == [cut] and (run / "levels" / f"U={cut}.json").exists()


def _search_experiment(tmp_path, **search) -> Path:
    path = experiment(tmp_path)
    exp = yaml.safe_load(path.read_text())
    exp["search"] = {"warmup_s": 0.3, "measure_s": 1.0, "rel_tol": 0, **search}
    path.write_text(yaml.safe_dump(exp))
    return path


def test_search_with_confirm_records_bracket_confirm_reused_levels_and_client_lag(tmp_path):
    known = {"1": {"standard": 1.0}}
    exp = _search_experiment(tmp_path, start=2, max_users=4, tiers=["standard"], confirm=True, known=known)
    out = run_experiment(exp, argv=["x"])
    run = Path(out["run_dir"])
    meta = json.loads((run / "metadata.json").read_text())
    assert meta["status"] == "ok" and meta["users"] == {"standard": 4}
    assert meta["bracket"] == {"standard": {"pass": 4, "fail": None}} and meta["stop_reason"] is None
    assert meta["reused_levels"] == known  # known levels are marked, and never measured
    assert out["measured_now"] == [2, 4] and not (run / "levels" / "U=1.json").exists()
    c = meta["confirm"]["standard"]
    assert c["U"] == 4 and c["agrees"] is True and c["first"] == 1.0 and c["attainment"] >= 0.9
    first = json.loads((run / "levels" / "U=4.json").read_text())
    again = json.loads((run / "levels" / "confirm_U=4.json").read_text())
    assert again["seed"] == 1 and "seed" not in first  # a different sample of the same load
    assert first["client_lag_p99_ms"] >= 0 and first["client_lag_max_ms"] >= first["client_lag_p99_ms"]
    assert set(pl.read_parquet(run / "summary.parquet")["users"]) == {2, 4}  # the confirm is not a level


def test_deadline_stops_the_search_cleanly_and_reports_the_bracket(tmp_path, monkeypatch):
    import cli.run as run_mod

    now = [0.0]
    real = run_mod.stop_before_deadline

    def fake_guard(fn, **kw):
        def timed(users):  # 250 s of fake time per level
            now[0] += 250
            return fn(users)

        return real(timed, **kw, clock=lambda: now[0])

    monkeypatch.setattr(run_mod, "stop_before_deadline", fake_guard)
    monkeypatch.setenv("SESSION_DEADLINE", "1000")
    exp = _search_experiment(
        tmp_path, start=1, max_users=64, tiers=["standard"], confirm=True, deadline_stop=True,
        deadline_margin_s=100,
    )  # fmt: skip
    out = run_experiment(exp, argv=["x"])
    run = Path(out["run_dir"])
    meta = json.loads((run / "metadata.json").read_text())
    # level estimate 1 + 30 + 150 = 181 s: levels 1, 2, 4 fit (ends 931 > 900 for the 4th)
    assert meta["status"] == "ok-partial" and "deadline" in meta["stop_reason"]
    assert out["measured_now"] == [1, 2, 4] and out["users"] == {}
    assert meta["bracket"] == {"standard": {"pass": 4, "fail": None}} and meta["confirm"] == {}
    assert set(pl.read_parquet(run / "summary.parquet")["users"]) == {1, 2, 4}
    assert pl.read_csv(tmp_path / "results" / "runs.csv")["status"].to_list() == ["ok-partial"]


def test_a_search_without_the_new_options_has_no_extra_metadata(tmp_path):
    exp = _search_experiment(tmp_path, start=2, max_users=4)
    meta = json.loads((Path(run_experiment(exp, argv=["x"])["run_dir"]) / "metadata.json").read_text())
    assert meta["status"] == "ok" and not {"bracket", "confirm", "reused_levels", "stop_reason"} & set(meta)


def test_repeats_run_each_level_once_per_seed_in_separate_files(tmp_path):
    exp = _search_experiment(
        tmp_path, fixed=True, levels=[4, 2], start=2, max_users=4, repeat_seeds=[1, 2, 3]
    )
    out = run_experiment(exp, argv=["x"])
    run = Path(out["run_dir"])
    levels = run / "levels"
    assert sorted(p.stem for p in levels.glob("rep*_U=*.json")) == sorted(
        f"rep{s}_U={u}" for u in (2, 4) for s in (1, 2, 3)
    )
    assert not list(levels.glob("U=*")) and not list(levels.glob("confirm_U=*"))  # base levels stay empty
    assert not list(levels.glob("gpu_U=?.parquet"))  # a repeat's GPU samples never take the base level's name
    assert json.loads((levels / "rep2_U=4.json").read_text())["seed"] == 2
    meta = json.loads((run / "metadata.json").read_text())
    assert (
        meta["status"] == "ok"
        and meta["repeats"]["seeds"] == [1, 2, 3]
        and meta["repeats"]["levels"] == [2, 4]
    )
    assert len(meta["repeats"]["done"]) == 6 and meta["users"]["standard"] == 4
    summary = pl.read_parquet(run / "summary.parquet").sort("users")
    assert summary["users"].to_list() == [2, 4] and summary["repeats"].to_list() == [3, 3]
    again = run_experiment(exp, argv=["x"], run_dir=run)  # resume: nothing is measured twice
    assert again["measured_now"] == [] and len(list(levels.glob("rep*_U=*.json"))) == 6


def test_deadline_cuts_the_repeats_cleanly_and_the_highest_level_loses_first(tmp_path, monkeypatch):
    import cli.run as run_mod

    now = [0.0]
    real = run_mod.stop_before_deadline

    def fake_guard(fn, **kw):
        def timed(users):  # 250 s of fake time per level-run
            now[0] += 250
            return fn(users)

        return real(timed, **kw, clock=lambda: now[0])

    monkeypatch.setattr(run_mod, "stop_before_deadline", fake_guard)
    monkeypatch.setenv("SESSION_DEADLINE", "1000")
    exp = _search_experiment(
        tmp_path, fixed=True, levels=[2, 4], start=2, max_users=4, repeat_seeds=[1, 2], deadline_stop=True,
        deadline_margin_s=100,
    )  # fmt: skip
    run = Path(run_experiment(exp, argv=["x"])["run_dir"])
    meta = json.loads((run / "metadata.json").read_text())
    # estimate 181 s per run: three fit (ends 931 > 900 for the 4th) = rep1_U=2, rep2_U=2, rep1_U=4
    assert meta["status"] == "ok-partial" and "deadline" in meta["stop_reason"]
    assert meta["repeats"]["done"] == ["rep1_U=2", "rep1_U=4", "rep2_U=2"]
    assert pl.read_parquet(run / "summary.parquet").sort("users")["repeats"].to_list() == [2, 1]


def test_a_fixed_run_without_repeats_is_unchanged(tmp_path):
    exp = _search_experiment(tmp_path, fixed=True, levels=[2, 4], start=2, max_users=4)
    run = Path(run_experiment(exp, argv=["x"])["run_dir"])
    meta = json.loads((run / "metadata.json").read_text())
    assert "repeats" not in meta and sorted(p.stem for p in (run / "levels").glob("U=*.json")) == [
        "U=2",
        "U=4",
    ]
    assert not list((run / "levels").glob("rep*"))


def _lora_experiment(tmp_path, style: str, served: list[str]) -> Path:
    """The fake engine started like vLLM with --lora-modules: it answers only `default` and those adapters."""
    path = _search_experiment(tmp_path, start=4, max_users=4, tiers=["standard"])
    exp = yaml.safe_load(path.read_text())
    exp["lora"] = {"n": 3, "dist": "uniform", "s": 1.0, "style": style}
    exp["engine_args"] = {"enable-lora": True, "lora-modules": [f"{a}=/x/{a}" for a in served]}
    path.write_text(yaml.safe_dump(exp))
    return path


def _answers(out) -> pl.DataFrame:
    run = Path(out["run_dir"])
    return pl.concat([pl.read_parquet(p) for p in (run / "levels").glob("U=*.answers.parquet")])


def test_vllm_style_lora_users_call_their_adapter_by_model_name(tmp_path):
    out = run_experiment(_lora_experiment(tmp_path, "model", ["a0", "a1", "a2"]), argv=["x"])
    rows = _answers(out)
    assert set(rows["adapter"]) <= {"a0", "a1", "a2"} and rows["adapter"].n_unique() >= 2
    assert set(rows["status"]) == {"ok"}  # every adapter name was a served model


def test_vllm_style_request_for_an_adapter_the_engine_does_not_serve_fails(tmp_path):
    out = run_experiment(_lora_experiment(tmp_path, "model", ["a0"]), argv=["x"])
    rows = _answers(out)
    assert set(rows.filter(pl.col("adapter") != "a0")["status"]) == {"404"}
    assert set(rows.filter(pl.col("adapter") == "a0")["status"]) == {"ok"}


def test_two_load_workers_measure_the_same_users_and_record_workers(tmp_path):
    """search.workers 2 (VALIDATE_WORKERS): the users run in 2 spawned processes, outputs merged."""
    exp = _search_experiment(tmp_path, fixed=True, levels=[4], start=4, max_users=4, workers=2)
    cfg = yaml.safe_load(exp.read_text())
    cfg["canary"] = {"every_s": 0.2, "max_tokens": 4}
    exp.write_text(yaml.safe_dump(cfg))
    run = Path(run_experiment(exp, argv=["x"])["run_dir"])
    level = json.loads((run / "levels" / "U=4.json").read_text())
    assert level["workers"] == 2 and level["n"] > 0 and level["client_lag_p99_ms"] is not None
    assert json.loads((run / "metadata.json").read_text())["workers"] == 2
    answers = pl.read_parquet(run / "levels" / "U=4.answers.parquet")
    assert set(answers["user"]) == {0, 1, 2, 3}  # users 0, 2 in one process, 1, 3 in the other
    assert (run / "levels" / "U=4.canary.jsonl").exists()  # one canary, from the parent


def test_one_load_worker_writes_no_workers_key_in_the_level(tmp_path):
    exp = _search_experiment(tmp_path, fixed=True, levels=[2], start=2, max_users=2)
    run = Path(run_experiment(exp, argv=["x"])["run_dir"])
    assert "workers" not in json.loads((run / "levels" / "U=2.json").read_text())  # as every earlier run
    assert json.loads((run / "metadata.json").read_text())["workers"] == 1
    assert not list((run / "levels").glob("sidecar/*")) and not (run / "sidecar0.server.log").exists()


def test_an_embedding_sidecar_starts_first_and_gets_a_poisson_load_in_every_repeat(tmp_path):
    """sidecars (VALIDATE_SIDECAR, note 26): the fake engine answers /v1/embeddings; one file per repeat."""
    exp = _search_experiment(tmp_path, fixed=True, levels=[2], start=2, max_users=2, repeat_seeds=[1, 2])
    cfg = yaml.safe_load(exp.read_text())
    side = {"kind": "embedding", "model": "emb", "model_path": "-", "engine": cfg["engine"]}
    cfg["sidecars"] = [side | {"rate_per_s": 20.0, "input_tokens": 16, "limit_p95_ms": 100.0}]
    exp.write_text(yaml.safe_dump(cfg))
    run = Path(run_experiment(exp, argv=["x"])["run_dir"])
    assert (run / "sidecar0.server.log").exists()
    assert len(json.loads((run / "metadata.json").read_text())["sidecar_cmds"]) == 1
    for seed in (1, 2):
        emb = json.loads((run / "levels" / "sidecar" / f"rep{seed}_U=2.embed.json").read_text())
        assert emb["n"] > 0 and emb["n_failed"] == 0 and emb["verdict"] == "pass" and emb["seed"] == seed
        assert emb["p95_ms"] < 100 and emb["rate_per_s"] == 20.0


def test_embedding_and_vlm_sidecars_write_one_file_each_per_repeat(tmp_path):
    """kind vlm (note 26): streamed chat requests with one data-URL image (the fake engine rejects any other
    image) → levels/sidecar/<stem>.vlm.json next to <stem>.embed.json."""
    exp = _search_experiment(tmp_path, fixed=True, levels=[2], start=2, max_users=2, repeat_seeds=[1, 2])
    cfg = yaml.safe_load(exp.read_text())
    base = {"model_path": "-", "engine": cfg["engine"], "rate_per_s": 10.0}
    emb = base | {"kind": "embedding", "model": "emb", "input_tokens": 16, "limit_p95_ms": 100.0}
    vlm = base | {"kind": "vlm", "model": "vl", "input_tokens": 16, "max_tokens": 4, "image_px": 64}
    cfg["sidecars"] = [emb, vlm]
    exp.write_text(yaml.safe_dump(cfg))
    run = Path(run_experiment(exp, argv=["x"])["run_dir"])
    assert (run / "sidecar1.server.log").exists()
    for seed in (1, 2):
        side = run / "levels" / "sidecar"
        assert json.loads((side / f"rep{seed}_U=2.embed.json").read_text())["verdict"] == "pass"
        v = json.loads((side / f"rep{seed}_U=2.vlm.json").read_text())
        assert v["kind"] == "vlm" and v["n"] > 0 and v["n_failed"] == 0 and v["seed"] == seed
        assert v["ttft_p95_ms"] > 0 and v["tpot_p95_ms"] > 0 and v["attainment"] is not None
        assert (v["max_tokens"], v["image_px"]) == (4, 64)
    assert not list((run / "levels" / "sidecar").glob("*.embed1.json"))  # the k-th of a kind, not the i-th


def test_an_image_workload_users_send_one_image_each_and_the_search_runs(tmp_path):
    """Workload class `vlm` (note 28): every user request carries one data-URL image (the fake engine rejects
    any other image and logs each image request) + text; the class's TTFT limit applies."""
    exp = _search_experiment(tmp_path, start=2, max_users=4, tiers=["standard"], below_start=False)
    cfg = yaml.safe_load(exp.read_text())
    spec = tmp_path / "vlm.yaml"
    spec.write_text(
        "name: v\nclasses:\n  vlm: {share: 1.0, first_tok: 20, out_tok: 8, turns: 1}\nturns: 1\n"
        "think: {fixed_s: 0}\n"
    )
    cfg["workload"] = str(spec)
    cfg["slo_tiers"] = {"standard": {"ttft_s": 0.001, "tpot_s": 0.020, "ttft_by_class": {"vlm": 1.0}}}
    exp.write_text(yaml.safe_dump(cfg))
    out = run_experiment(exp, argv=["x"])
    run = Path(out["run_dir"])
    level = pl.read_parquet(run / "levels" / "U=2.parquet")
    assert level.height > 0 and set(level["klass"]) == {"vlm"} and set(level["status"]) == {"ok"}
    assert set(level["turn"]) == {0} and set(level["out_tok"]) == {8}
    assert (run / "server.log").read_text().count("fake: image request") >= level.height
    # passes only through the class limit (1 s; the tier's own 1 ms would fail every request)
    assert json.loads((run / "levels" / "U=2.json").read_text())["attainment"]["standard"] >= 0.9
    assert out["users"]["standard"] >= 2


def test_a_failing_start_with_below_start_false_ends_the_search_without_probing_lower(tmp_path):
    exp = _search_experiment(tmp_path, start=2, max_users=4, tiers=["standard"], below_start=False)
    cfg = yaml.safe_load(exp.read_text())
    cfg["slo_tiers"] = {"standard": {"ttft_s": 0.0001, "tpot_s": 0.0001}}  # nothing can pass
    exp.write_text(yaml.safe_dump(cfg))
    out = run_experiment(exp, argv=["x"])
    meta = json.loads((Path(out["run_dir"]) / "metadata.json").read_text())
    assert out["measured_now"] == [2] and out["users"] == {"standard": 0}
    assert meta["bracket"] == {"standard": {"pass": None, "fail": 2}}


FAKE_SMI = """#!{python}
import sys
q = " ".join(sys.argv)
if {fail}:
    sys.exit(9)
assert "--format=csv,noheader,nounits" in q and "clocks_throttle_reasons.active" in q
print("0, GPU-fake-0, NVIDIA L4, 0, 0, 1800, 6250, 2040, 30.5, 0x0000000000000000")
"""


def _fake_smi(tmp_path, monkeypatch, fail: bool) -> None:
    import os

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    smi.write_text(FAKE_SMI.format(python=sys.executable, fail=fail))
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


def _telemetry_run(tmp_path) -> Path:
    path = _search_experiment(tmp_path, fixed=True, levels=[2], start=2, max_users=2)
    exp = yaml.safe_load(path.read_text())
    exp["telemetry"] = {"interval_s": 0.2, "idle_s": 0.4}
    path.write_text(yaml.safe_dump(exp))
    return Path(run_experiment(path, argv=["x"])["run_dir"])


def test_telemetry_with_a_fake_nvidia_smi_records_levels_and_a_clean_noise_label(tmp_path, monkeypatch):
    _fake_smi(tmp_path, monkeypatch, fail=False)
    run = _telemetry_run(tmp_path)
    meta = json.loads((run / "metadata.json").read_text())
    assert meta["status"] == "ok" and meta["noise"]["label"] == "clean"
    assert meta["noise"]["gpu_models"] == ["NVIDIA L4"] and meta["noise"]["snapshots"] == 2
    assert meta["telemetry"]["client_lag_edge_U"] is None and meta["telemetry"]["client_location"]
    lv = json.loads((run / "levels" / "U=2.json").read_text())
    t = lv["telemetry"]
    assert t["smi"] == "sampled" and t["gpus"]["0"]["sm_clock_max_mhz"] == 2040.0
    assert t["client_lag_s"] >= 1 and "client_lag_s_over_50ms" in t
    smi = pl.read_parquet(run / "levels" / "smi_U=2.parquet")
    assert {"t", "gpu_id", "sm_clock_mhz", "throttle", "users"} <= set(smi.columns) and smi.height >= 2
    phases = [json.loads(x)["phase"] for x in (run / "noise.jsonl").read_text().splitlines()]
    assert phases == ["before", "after"]


def test_telemetry_without_a_gpu_is_unchecked_and_the_run_still_passes(tmp_path, monkeypatch):
    _fake_smi(tmp_path, monkeypatch, fail=True)
    run = _telemetry_run(tmp_path)
    meta = json.loads((run / "metadata.json").read_text())
    assert meta["status"] == "ok" and meta["noise"]["label"] == "unchecked"
    lv = json.loads((run / "levels" / "U=2.json").read_text())
    assert lv["telemetry"]["smi"].startswith("RuntimeError") and lv["telemetry"]["gpus"] == {}
    assert lv["attainment"]["standard"] >= 0  # the level itself is measured as before
