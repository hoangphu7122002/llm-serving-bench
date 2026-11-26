"""Loading the YAML configs into the objects the code uses."""

from shared.config import load_slos


def test_slo_tiers_keep_their_order_and_the_pass_ratio(tmp_path):
    (tmp_path / "slo.yaml").write_text(
        "pass_ratio: 0.9\n"
        "tiers:\n"
        "  strict: {ttft_s: 0.5, tpot_s: 0.03}\n"
        "  standard: {ttft_s: 1.0, tpot_s: 0.05}\n"
    )
    slos, pass_ratio = load_slos(tmp_path / "slo.yaml")
    assert [(s.name, s.ttft_s, s.tpot_s) for s in slos] == [("strict", 0.5, 0.03), ("standard", 1.0, 0.05)]
    assert pass_ratio == 0.9


def test_tiers_can_set_per_class_ttft(tmp_path):
    (tmp_path / "slo.yaml").write_text(
        "pass_ratio: 0.9\ntiers:\n  standard: {ttft_s: 1.0, tpot_s: 0.05, ttft_by_class: {rag: 2.0}}\n"
    )
    (standard,), _ = load_slos(tmp_path / "slo.yaml")
    assert standard.ttft_for("rag") == 2.0 and standard.ttft_for("chat") == 1.0


def test_the_repo_slo_gives_class_vlm_twice_the_ttft_like_rag_and_code():
    slos, ratio = load_slos()
    by = {s.name: s for s in slos}
    assert ratio == 0.90
    for tier, ttft, tpot in (("strict", 0.5, 0.030), ("standard", 1.0, 0.050), ("relaxed", 2.0, 0.100)):
        s = by[tier]
        assert (s.ttft_s, s.tpot_s, s.ttft_for("chat")) == (ttft, tpot, ttft)
        assert s.ttft_for("vlm") == s.ttft_for("rag") == s.ttft_for("code") == 2 * ttft


def test_experiment_is_base_plus_its_diff(tmp_path):
    from shared.config import load_experiment

    base = tmp_path / "base.yaml"
    base.write_text("model: qwen3-4b\nseed: 0\nengine_args: {}\nsearch: {start: 4, max_users: 256}\n")
    exp = tmp_path / "x.yaml"
    exp.write_text("name: x\nseed: 3\nsearch: {max_users: 64}\nengine_args: {quantization: fp8}\n")
    got = load_experiment(exp, base=base)
    assert got == {
        "model": "qwen3-4b",
        "seed": 3,
        "engine_args": {"quantization": "fp8"},
        "search": {"start": 4, "max_users": 64},
        "name": "x",
    }


def test_a_full_config_reads_unchanged(tmp_path):
    """Configs written by earlier runs (results/…/configs/*.yaml) already hold every key."""
    from shared.config import load_experiment

    base = tmp_path / "base.yaml"
    base.write_text("model: qwen3-4b\nseed: 0\n")
    exp = tmp_path / "full.yaml"
    exp.write_text("name: y\nmodel: qwen3-0.6b\nseed: 1\n")
    assert load_experiment(exp, base=base) == {"name": "y", "model": "qwen3-0.6b", "seed": 1}


def test_shipped_experiments_load():
    from shared.config import CONFIG_DIR, load_experiment

    for path in sorted((CONFIG_DIR / "experiments").glob("*.yaml")):
        exp = load_experiment(path)
        assert exp["name"] and exp["model"] and exp["engine"], path


def test_an_old_run_config_finds_its_workload_in_configs_workloads(tmp_path):
    """Run folders before 2026-11-26 say workloads/specs/<x>.yaml; the spec is now in configs/workloads/."""
    from pathlib import Path

    from shared.config import load_experiment

    old = tmp_path / "config.yaml"
    old.write_text("name: x\nworkload: workloads/specs/assistant-mix.yaml\n")
    exp = load_experiment(old)
    assert exp["workload"] == "configs/workloads/assistant-mix.yaml"
    assert (Path(__file__).parents[3] / exp["workload"]).is_file()
