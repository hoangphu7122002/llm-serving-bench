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
