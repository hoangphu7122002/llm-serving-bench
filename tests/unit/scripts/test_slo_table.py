"""slo_table: config label, pass rule, aggregate, fixture run loading, cross-check."""

import json

import yaml
from script_loader import load_script

st = load_script("analysis/slo_table")


def _lv(users, strict, standard, relaxed, n=100, failed=0, **extra):
    return {
        "users": users,
        "attainment": {"strict": strict, "standard": standard, "relaxed": relaxed},
        "n": n,
        "n_failed": failed,
        **extra,
    }


def test_pass_rule_single_seed_uses_mean_multi_seed_uses_mean_minus_sd():
    assert st.passes(0.90, None, 0.90)
    assert not st.passes(0.899, None, 0.90)
    assert not st.passes(0.93, 0.04, 0.90)  # 0.89
    assert st.passes(0.931, 0.027, 0.90)


def test_config_label_layouts():
    cfg = {
        "model": "qwen3-4b-fp8",
        "engine": "sglang-default",
        "engine_args": {"chunked-prefill-size": 256, "tp-size": 2},
    }
    label, eng = st.config_label(cfg)
    assert eng == "sglang" and "fp8" in label and "chunk 256" in label and "TP=2" in label
    cfg["replicas"] = {"n": 2, "policy": "length_aware", "long_threshold_tokens": 3000}
    assert "length-aware thr 3000" in st.config_label(cfg)[0]
    assert st.gpu_count(cfg) == 2


def test_aggregate_mean_sd_and_flags():
    row = st.aggregate(
        [
            _lv(260, 0.6, 0.90, 0.97, n=100, seed=1, client_lag_p99_ms=10.0),
            _lv(260, 0.6, 0.88, 0.97, n=101, failed=1, seed=2, client_lag_p99_ms=20.0),
        ]
    )
    assert abs(row["standard"]["mean"] - 0.89) < 1e-9
    assert row["standard"]["sd"] is not None and not row["standard"]["pass"]
    assert row["relaxed"]["pass"] and row["n_failed"] == 1 and row["lag_p99"] == 20.0


def test_load_groups_reads_fixture_and_skips_best_case(tmp_path):
    g = tmp_path / "20260101-0000_session99a_demo" / "validate"
    (g / "levels").mkdir(parents=True)
    (g / "config.resolved.yaml").write_text(
        yaml.safe_dump({"model": "qwen3-4b-fp8", "engine": "vllm-default", "engine_args": {}})
    )
    (g / "metadata.json").write_text(json.dumps({"gpu": "L4"}))
    for name, lv in (
        ("rep1_U=100.json", _lv(100, 0.5, 0.95, 1.0)),
        ("rep2_U=100.json", _lv(100, 0.5, 0.85, 1.0)),
        ("U=200.json", _lv(200, 0.1, 0.2, 0.3)),
        ("C=4.json", {"concurrency": 4}),
    ):
        (g / "levels" / name).write_text(json.dumps(lv))
    rows = st.load_groups(tmp_path)
    assert [(r["session"], r["u"], r["k"], r["gpus"]) for r in rows] == [
        ("99a", 100, 2, "1xL4"),
        ("99a", 200, 1, "1xL4"),
    ]
    assert rows[1]["seeds"] == [None] and not rows[1]["standard"]["pass"]
    md = st.render(rows, extra_rows=[])
    assert "| 99a | 1xL4 |" in md and "0.900 ± 0.071" in md and "## Cross-check" in md


def test_cross_check_reports_a_quoted_number_that_differs():
    rows = [{"session": "15c", "u": 520, "seeds": [1], "k": 1, "gpus": "2xL4", "config": "x", "n": 1}]
    for t, v in zip(st.TIERS, (0.7, 0.9, 0.99), strict=True):
        rows[0][t] = {"mean": v, "sd": None, "per_seed": [v], "pass": True}
    out = "\n".join(st.cross_check(rows))
    assert "15c U=520 standard" in out and "0.951" in out  # note 16 quotes 0.951, the fixture says 0.900


def test_config_label_names_other_models_and_sidecars():
    base = {"engine": "sglang-default", "model": "qwen3-4b-fp8", "engine_args": {}}
    assert "model" not in st.config_label(base)[0] and "sidecar" not in st.config_label(base)[0]
    vl = {**base, "model": "qwen3-vl-4b-fp8"}
    assert "model qwen3-vl-4b-fp8" in st.config_label(vl)[0]
    side = {
        **base,
        "sidecars": [{"kind": "embedding", "rate_per_s": 0.2}, {"kind": "vlm", "rate_per_s": 0.05}],
    }
    label = st.config_label(side)[0]
    assert "+ embedding sidecar 0.2/s" in label and "+ vlm sidecar 0.05/s" in label


def test_a_noisy_run_is_labelled_and_older_runs_are_unchanged(tmp_path):
    for sess, meta in (("98a", {"gpu": "L4"}), ("99b", {"gpu": "L4", "noise": {"label": "noisy"}})):
        g = tmp_path / f"20260101-0000_session{sess}_demo" / "validate"
        (g / "levels").mkdir(parents=True)
        (g / "config.resolved.yaml").write_text(yaml.safe_dump({"model": "qwen3-4b-fp8", "engine": "vllm"}))
        (g / "metadata.json").write_text(json.dumps(meta))
        (g / "levels" / "U=100.json").write_text(json.dumps(_lv(100, 0.5, 0.95, 1.0)))
    rows = st.load_groups(tmp_path)
    md = st.render(rows, extra_rows=[])
    assert "| 99b [noisy] |" in md and "| 98a |" in md and "'[noisy]'" in md
    clean = st.render([r for r in rows if r["session"] == "98a"], extra_rows=[])
    assert "[noisy]" not in clean  # no noisy run: legend and table exactly as before
