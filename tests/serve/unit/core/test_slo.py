from serve.core.slo.tier import TIERS
from serve.core.slo.window import AttainmentWindow


def test_tier_thresholds():
    std = TIERS["standard"]
    assert std.met_by(1.0, 0.05) and not std.met_by(1.01, 0.05) and not std.met_by(0.5, 0.051)
    assert std.met_by(0.5, None)  # a one-token answer has no TPOT
    assert not std.met_by(None, None)  # no first token = a miss


def test_window_counts_failures_and_forgets_old_requests():
    w = AttainmentWindow(window_s=100)
    w.add(0, 0.2, 0.02)
    w.add(50, None, None)  # failed
    assert w.attainment("standard", 60) == 0.5
    assert w.attainment("standard", 120) == 0.0  # the first request left the window
    assert w.attainment("standard", 1000) is None
