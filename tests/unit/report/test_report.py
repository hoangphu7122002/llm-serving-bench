"""Session report: tables and verdicts from a GPU session directory (results/runs/<name>/)."""

import json

import polars as pl

from report.adapters import build_report
from report.domain import capacity_rows, md_table, validation_verdict

CAP = {
    "z_mean_s": 351.5,
    "z_median_s": 103.0,
    "tiers": [
        {"tier": "standard", "c_max": 4, "r_mean_s": 4.0, "users_mean_z": 355.5, "users_median_z": 107.0},
        {"tier": "strict", "c_max": 0, "r_mean_s": None, "users_mean_z": 0.0, "users_median_z": 0.0},
    ],
}


def test_capacity_rows_one_per_config_and_tier_in_file_order():
    rows = capacity_rows({"baseline": CAP, "best": CAP})
    assert [(r["config"], r["tier"]) for r in rows] == [
        ("baseline", "standard"),
        ("baseline", "strict"),
        ("best", "standard"),
        ("best", "strict"),
    ]
    assert rows[0]["users"] == 356 and rows[1]["r_mean_s"] is None


def test_validation_verdict_against_the_pass_ratio():
    assert validation_verdict({"standard": 0.93}).startswith("holds")
    assert validation_verdict({"standard": 0.71}).startswith("does not hold")
    assert validation_verdict({}) == "not measured"


def test_md_table_renders_none_as_dash():
    assert md_table(["a", "b"], [[1, None]]) == "| a | b |\n|---|---|\n| 1 | – |"


def test_report_from_a_partial_session_marks_missing_steps(tmp_path):
    (tmp_path / "probe").mkdir()
    pl.DataFrame(
        {
            "variant": ["x", "x"],
            "concurrency": [1, 4],
            "status": ["ok", "ok"],
            "n": [10, 20],
            "ttft_p90_ms": [500.0, 900.0],
            "tpot_p50_ms": [33.0, 40.0],
            "tpot_p90_ms": [35.0, 50.0],
            "itl_p99_ms": [40.0, 120.0],
            "stall_pct": [0.0, 1.0],
            "att_standard": [1.0, 0.9],
        }
    ).write_parquet(tmp_path / "probe" / "probe.parquet")
    (tmp_path / "capacity-baseline").mkdir()
    (tmp_path / "capacity-baseline" / "capacity.json").write_text(json.dumps(CAP))
    out = build_report(tmp_path)
    text = out.read_text()
    assert "## Probe" in text and "| x | 4 |" in text
    assert "## Capacity" in text and "| baseline | standard | 4 |" in text
    assert "Quality (F7): not run" in text and "Validation: not run" in text
    assert (out.parent / "fig_probe.png").stat().st_size > 0
    assert "Sidecar" not in text  # no VALIDATE_SIDECAR: the report as before


def test_a_sidecar_run_shows_the_embedding_latency_next_to_the_llm_attainment(tmp_path):
    levels = tmp_path / "validate" / "levels"
    (levels / "sidecar").mkdir(parents=True)
    att = {"strict": 0.5, "standard": 0.9, "relaxed": 0.99}
    for seed, p95 in ((1, 42.04), (2, 130.0)):
        stem = f"rep{seed}_U=225"
        lv = {"users": 225, "seed": seed, "attainment": att, "n": 300, "n_failed": 0, "total_tps": 9.0}
        (levels / f"{stem}.json").write_text(json.dumps(lv))
        emb = {"n": 120, "n_failed": 0, "p50_ms": 20.0, "p95_ms": p95, "p99_ms": 150.0, "model": "emb"}
        verdict = "pass" if p95 <= 100 else "fail"
        (levels / "sidecar" / f"{stem}.embed.json").write_text(
            json.dumps(emb | {"rate_per_s": 0.2, "verdict": verdict})
        )
    text = build_report(tmp_path).read_text()
    assert "Final configuration" in text and "### Sidecar on the same GPU" in text
    assert "| rep1_U=225 | emb | 0.2 | 0.9 | 120 | 0 | 20.0 | 42.0 | 150.0 | pass |" in text
    assert "| rep2_U=225 | emb | 0.2 | 0.9 | 120 | 0 | 20.0 | 130.0 | 150.0 | fail |" in text


def test_a_vlm_sidecar_row_sits_next_to_the_embedding_row_and_the_llm_attainment(tmp_path):
    levels = tmp_path / "validate" / "levels"
    (levels / "sidecar").mkdir(parents=True)
    att = {"strict": 0.5, "standard": 0.89, "relaxed": 0.99}
    lv = {"users": 225, "seed": 1, "attainment": att, "n": 300, "n_failed": 0, "total_tps": 9.0}
    (levels / "rep1_U=225.json").write_text(json.dumps(lv))
    emb = {"kind": "embedding", "model": "emb", "rate_per_s": 0.2, "n": 120, "n_failed": 0, "p50_ms": 20.0}
    emb |= {"p95_ms": 60.0, "p99_ms": 80.0, "verdict": "pass"}
    vlm = {"kind": "vlm", "model": "vl", "rate_per_s": 0.05, "n": 30, "n_failed": 1, "ttft_p95_ms": 912.34}
    vlm |= {"tpot_p95_ms": 31.25, "attainment": 0.9333, "verdict": "pass"}
    (levels / "sidecar" / "rep1_U=225.embed.json").write_text(json.dumps(emb))
    (levels / "sidecar" / "rep1_U=225.vlm.json").write_text(json.dumps(vlm))
    text = build_report(tmp_path).read_text()
    assert "VLM TTFT p95 ms | VLM TPOT p95 ms | VLM attainment | verdict |" in text
    assert "| rep1_U=225 | emb | 0.2 | 0.89 | 120 | 0 | 20.0 | 60.0 | 80.0 | – | – | – | pass |" in text
    assert "| rep1_U=225 | vl | 0.05 | 0.89 | 30 | 1 | – | – | – | 912.3 | 31.2 | 0.933 | pass |" in text
    assert "25a: U=225 0.904 ± 0.019" in text


def test_a_failed_quality_step_says_not_measured_with_the_exception_line(tmp_path):
    err = (
        "EngineError('engine exited:\\n  File x\\nValueError: no GPU memory for the KV cache"
        "\\nkill_process_tree')"
    )
    (tmp_path / "quality.json").write_text(json.dumps({"ok": False, "error": err, "within_noise": False}))
    text = build_report(tmp_path).read_text()
    assert "not measured — the step failed: ValueError: no GPU memory for the KV cache" in text
    assert "NOT within noise" not in text


def test_cache_rows_percentiles_and_prefix_hit():
    from report.domain import cache_rows

    level = {"users": 180, "n": 400, "attainment": {"standard": 0.934}, "prefix_hit": 0.71234}
    rows = cache_rows({"cache-on": {"level": level, "ttft_s": [0.1, 0.2, 0.3], "ttft_followup_s": [0.1]}})
    assert rows == [
        {
            "run": "cache-on",
            "users": 180,
            "n": 400,
            "att_standard": 0.934,
            "ttft_p50_ms": 200,
            "ttft_p90_ms": 280,
            "followup_ttft_p50_ms": 100,
            "prefix_hit": 0.712,
        }
    ]


def test_session4_report_shows_preflight_gate_and_cache_runs(tmp_path):
    from report.domain import gate_rows

    (tmp_path / "preflight.json").write_text(
        json.dumps({"int4_ok": False, "hicache_ok": True, "generate_ok": True, "errors": ["int4: OOM\nmore"]})
    )
    (tmp_path / "report").mkdir()
    (tmp_path / "report" / "quality.md").write_text(
        "# Quality pack\n\n| label | x |\n|---|---|\n| bf16 | 1 |\n"
    )
    gate = {
        "bf16": {"pass": True, "reasons": ["reference"]},
        "fp8": {"pass": False, "reasons": ["needle 1 < 2"]},
    }
    (tmp_path / "quality_gate.json").write_text(json.dumps(gate))
    lv = tmp_path / "cache-off" / "levels"
    lv.mkdir(parents=True)
    (lv / "U=50.json").write_text(json.dumps({"users": 50, "n": 9, "attainment": {"standard": 0.5}}))
    text = build_report(tmp_path).read_text()
    assert "| int4_ok | False |" in text and "- int4: OOM" in text
    assert "## Quality pack" in text and "| bf16 | 1 |" in text and "| fp8 | FAIL | needle 1 < 2 |" in text
    assert "| cache-off | 50 | 9 | 0.5 |" in text
    assert gate_rows({"x": {"pass": True, "reasons": []}}) == [["x", "PASS", "all thresholds met"]]


# ---- validation section: fixed levels and find-the-maximum searches -------------------------------------


def _levels(tmp_path, *rows):
    d = tmp_path / "validate" / "levels"
    d.mkdir(parents=True)
    for u, att, lag in rows:
        lv = {
            "users": u,
            "attainment": att,
            "n": 10 * u,
            "client_lag_p99_ms": lag,
            "client_lag_max_ms": lag * 3,
        }
        (d / f"U={u}.json").write_text(json.dumps(lv))
    (d / "confirm_U=450.json").write_text(json.dumps({"users": 450, "attainment": {"standard": 0.1}}))


def test_level_rows_sorted_numerically_with_reused_levels_marked():
    from report.domain import level_rows

    levels = [
        {"users": 1350, "attainment": {"standard": 0.98, "relaxed": 1.0}, "n": 9, "client_lag_p99_ms": 3.0},
        {"users": 450, "attainment": {"standard": 0.5, "relaxed": 0.6}, "n": 5},  # measured now wins
    ]
    head, rows = level_rows(levels, {"450": {"standard": 1.0, "relaxed": 1.0}, "900": {"standard": 1.0}})
    assert head == ["U", "standard", "relaxed", "n", "client lag p99 ms", "source"]
    assert [r[0] for r in rows] == [450, 900, 1350]  # not 1350 before 450
    assert rows[0][1] == 0.5 and rows[1][-1].startswith("reused") and rows[1][2] is None


def test_lag_warning_only_above_50_ms_p99():
    from report.domain import lag_warnings

    levels = [
        {"users": 2000, "client_lag_p99_ms": 120.0, "client_lag_max_ms": 900.0},
        {"users": 1000, "client_lag_p99_ms": 50.0},
        {"users": 500},
    ]
    out = lag_warnings(levels)
    assert len(out) == 1 and "U = 2000" in out[0] and "120 ms" in out[0] and "bottleneck" in out[0]


def test_search_and_confirm_rows():
    from report.domain import confirm_rows, search_rows

    meta = {
        "users": {"standard": 1700},
        "bracket": {
            "standard": {"pass": 1700, "fail": 1800},
            "relaxed": {"pass": 2700, "fail": None},
        },
    }
    _, rows = search_rows(meta)
    assert rows[0][:4] == ["standard", 1700, 1700, 1800]
    assert rows[1][1] is None and "NOT finished" in rows[1][4]  # no capacity: only the bracket
    meta["users"]["relaxed"] = 4096
    assert "at least" in search_rows(meta)[1][1][4]
    _, c = confirm_rows(
        {
            "standard": {"U": 1700, "attainment": 0.87, "first": 0.91, "agrees": False},
            "relaxed": {"U": 4096, "skipped": "deadline: 3 min left"},
        }
    )
    assert "DISAGREES" in c[0][4] and c[1][4].startswith("skipped")


def test_report_of_a_search_shows_sorted_levels_bracket_confirm_and_lag_warning(tmp_path):
    _levels(
        tmp_path,
        (1350, {"standard": 0.98, "relaxed": 1.0}, 4.0),
        (2700, {"standard": 0.84, "relaxed": 0.97}, 80.0),
    )
    meta = {
        "status": "ok-partial",
        "stop_reason": "deadline: 4 min left",
        "users": {"standard": 1350},
        "bracket": {"standard": {"pass": 1350, "fail": 2700}, "relaxed": {"pass": 2700, "fail": None}},
        "reused_levels": {"450": {"standard": 1.0, "relaxed": 1.0}},
        "confirm": {"standard": {"U": 1350, "attainment": 0.97, "first": 0.98, "agrees": True}},
    }
    (tmp_path / "validate" / "metadata.json").write_text(json.dumps(meta))
    text = build_report(tmp_path).read_text()
    assert "## Capacity search: 3 levels (U = 450..2700)" in text
    assert text.index("| 450 |") < text.index("| 1350 |") < text.index("| 2700 |")
    assert "status: ok-partial — search stopped early (deadline: 4 min left)" in text
    assert "| standard | 1350 | 1350 | 2700 |" in text and "NOT finished" in text
    assert "reused from an earlier run (not measured here): U = 450" in text
    assert "### Confirm" in text and "agrees" in text and "WARNING: client lag p99 = 80 ms" in text


def test_report_of_fixed_runs_keeps_working_one_level_and_several(tmp_path):
    _levels(tmp_path, (450, {"standard": 0.93}, 2.0))
    text = build_report(tmp_path).read_text()
    assert "## Validation: U = 450 with real think time" in text and "holds: 93.0%" in text
    assert "WARNING" not in text
    _levels_two = tmp_path / "validate" / "levels" / "U=900.json"
    _levels_two.write_text(json.dumps({"users": 900, "attainment": {"standard": 0.7}, "n": 5}))
    text = build_report(tmp_path).read_text()
    assert "## Validation: 2 levels (U = 450..900)" in text and "Capacity search" not in text
    assert text.index("| 450 |") < text.index("| 900 |")


# ---- repeats: mean ± sd, verdict, per-class ------------------------------------------------------------


def test_mean_sd_uses_the_sample_sd_and_a_single_run_has_none():
    from report.domain import mean_sd

    s = mean_sd([0.90, 0.92, 0.94])
    assert s["n"] == 3 and abs(s["mean"] - 0.92) < 1e-12 and abs(s["sd"] - 0.02) < 1e-12
    assert (s["min"], s["max"]) == (0.90, 0.94)
    assert mean_sd([0.9])["sd"] is None


def test_edge_holds_when_mean_minus_sd_reaches_the_pass_ratio():
    from report.domain import edge_verdict, mean_sd

    assert edge_verdict(mean_sd([0.93, 0.95, 0.97])) == "holds"  # 0.95 - 0.02 = 0.93
    assert edge_verdict(mean_sd([0.90, 0.92, 0.94])) == "holds"  # mean - sd = 0.90 exactly: inclusive
    assert edge_verdict(mean_sd([0.88, 0.92, 0.96])) == "fails"  # mean 0.92 passes, mean - sd = 0.88 does not
    assert edge_verdict(mean_sd([0.95])) == "holds (single run, no sd)"
    assert edge_verdict(mean_sd([0.89])) == "fails (single run, no sd)"


def _rec(klass, ttft, status="ok", t_send=0.0):
    from shared.types import RequestRecord

    tt = (t_send + ttft, t_send + ttft + 0.01, t_send + ttft + 0.02) if status == "ok" else ()
    return RequestRecord(t_send=t_send, token_times=tt, in_tok=10, status=status, klass=klass)


def test_class_attainment_counts_failures_and_uses_the_class_ttft_limit():
    from report.domain import class_attainment
    from shared.config import load_slos

    standard = next(s for s in load_slos()[0] if s.name == "standard")  # TTFT 1 s, rag / code 2 s
    recs = [
        _rec("chat", 0.5),
        _rec("chat", 1.5),
        _rec("rag", 1.5),
        _rec("rag", 2.5),
        _rec("code", 0.1, "500"),
    ]
    assert class_attainment(recs, standard) == {"chat": 0.5, "rag": 0.5, "code": 0.0}


def test_repeat_stats_and_class_rows():
    from report.domain import repeat_class_rows, repeat_stats, repeat_tier_rows

    lv = lambda u, s, std: {"users": u, "seed": s, "attainment": {"standard": std, "strict": 0.5}}  # noqa: E731
    stats = repeat_stats([lv(560, 1, 0.8), lv(260, 1, 0.93), lv(260, 2, 0.95), lv(260, 3, 0.97)])
    assert list(stats) == [260, 560] and stats[260]["standard"]["n"] == 3
    head, rows = repeat_tier_rows(stats, planned=3)
    assert head[:3] == ["U", "tier", "repeats"]
    by = {(r[0], r[1]): r for r in rows}
    assert by[(260, "standard")][3] == "0.950 ± 0.020" and by[(260, "standard")][-1] == "holds"
    assert by[(560, "standard")][2] == "1 of 3" and by[(560, "standard")][-1].startswith("fails")
    assert [r[1] for r in rows[:2]] == ["strict", "standard"]  # tier order, not alphabetical
    head, rows = repeat_class_rows(
        {260: {"standard": [{"chat": 0.9, "code": 1.0}, {"chat": 1.0, "rag": 0.8}]}}
    )
    assert head == ["U", "tier", "chat", "rag", "code"]
    assert rows == [[260, "standard", "0.950 ± 0.071", "0.800 ± –", "1.000 ± –"]]


def _rep_run(
    tmp_path, planned_seeds=(1, 2, 3), done=((260, 1, 0.95), (260, 2, 0.93), (260, 3, 0.97), (560, 1, 0.7))
):
    d = tmp_path / "validate" / "levels"
    d.mkdir(parents=True)
    for u, seed, att in done:
        lv = {
            "users": u,
            "seed": seed,
            "n": 3,
            "attainment": {"strict": 0.4, "standard": att, "relaxed": 1.0},
            "client_lag_p99_ms": 60.0 if (u, seed) == (560, 1) else 3.0,
            "client_lag_max_ms": 90.0,
        }
        (d / f"rep{seed}_U={u}.json").write_text(json.dumps(lv))
        recs = [_rec("chat", 0.1, t_send=i) for i in range(2)] + [_rec("rag", 5.0), _rec("code", 0.1)]
        pl.DataFrame(
            [
                {**{k: v for k, v in r.__dict__.items() if k != "answer"}, "token_times": list(r.token_times)}
                for r in recs
            ]
        ).write_parquet(d / f"rep{seed}_U={u}.parquet")
    (d / "U=260.json").write_text(
        json.dumps({"users": 260, "attainment": {"standard": 0.01}, "n": 1})
    )  # base level
    (d / "confirm_U=260.json").write_text(json.dumps({"users": 260, "attainment": {"standard": 0.02}}))
    meta = {
        "status": "ok-partial",
        "stop_reason": "deadline: 3 min left",
        "repeats": {"seeds": list(planned_seeds), "levels": [260, 560]},
    }
    (tmp_path / "validate" / "metadata.json").write_text(json.dumps(meta))


def test_report_of_a_repeats_run_shows_mean_sd_verdicts_classes_and_keeps_base_levels_out(tmp_path):
    _rep_run(tmp_path)
    text = build_report(tmp_path).read_text()
    assert "## Final configuration: 2 levels (U = 260..560), 3 repeats each (seeds 1, 2, 3)" in text
    assert "mean − sd >= 0.90" in text and "stopped early (deadline: 3 min left)" in text
    assert "| 260 | standard | 3 | 0.950 ± 0.020 | 0.930 | 0.970 | holds |" in text
    assert "| 560 | standard | 1 of 3 | 0.700 ± – | 0.700 | 0.700 | fails (single run, no sd) |" in text
    assert "| 260 | relaxed | 3 | 1.000 ± 0.000 |" in text and "| strict | None |" not in text
    assert (
        "### Attainment per class" in text
        and "| 260 | standard | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 |" in text
    )
    assert "| standard | 260 | 560 |" in text  # largest U that holds, next U that fails
    assert "WARNING: 4 of 6 planned repeats were measured" in text
    assert "WARNING: client lag p99 = 60 ms" in text and "U = 560" in text
    assert "0.01" not in text and "0.02" not in text.replace(
        "0.020", ""
    )  # U=260 / confirm_U=260 never mix in
