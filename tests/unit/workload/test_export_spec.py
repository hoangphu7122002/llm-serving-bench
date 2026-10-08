"""F3 step 7: spec export + validation maths on tiny inputs."""

import numpy as np
import pytest

from workload.analysis.s7_export_spec.adapters import model_z, validate
from workload.analysis.s7_export_spec.domain import (
    ks_statistic,
    render_yaml,
    request_mix,
    session_shares,
    turn_stats,
)
from workload.spec.domain.spec import WorkloadSpec


def test_turn_stats_from_histogram():
    s = turn_stats(np.array([1, 2, 3, 4]), np.array([50, 30, 10, 10]))
    assert s == {"median": 1, "p90": 3, "max": 4, "mean": pytest.approx(1.8)}


def test_session_shares_divide_by_turns_and_normalise():
    s = session_shares({"chat": 0.6, "code": 0.4}, {"chat": 3.0, "code": 1.0})
    assert sum(s.values()) == pytest.approx(1) and s["chat"] == pytest.approx(0.2 / 0.6)


def test_ks_is_zero_for_same_and_one_for_disjoint():
    a = np.arange(100)
    assert ks_statistic(a, a) == 0
    assert ks_statistic(a, a + 1000) == 1


L = {"in_p50": 500, "in_p90": 2000, "in_cap": 8000, "out_p50": 50, "out_p90": 300, "out_cap": 1500}
TURNS = {"median": 2, "p90": 9, "max": 20, "mean": 3.0}


def _text(think=(103.0, 1032.0, 3600.0)):
    return render_yaml(
        {"chat": 0.5, "rag": 0.3, "code": 0.2}, {c: L for c in ("chat", "rag", "code")}, TURNS, think, "# n"
    )


def test_rendered_yaml_loads_as_a_workload_spec():
    spec = WorkloadSpec.from_yaml(_text())
    assert [c.name for c in spec.classes] == ["chat", "rag", "code"]
    assert spec.classes[0].first_tok.median == 500 and spec.classes[0].first_tok.max == 8000
    assert spec.turns.p90 == 9 and (spec.think.median_s, spec.think.p90_s) == (103, 1032)


def test_validation_matches_a_spec_fitted_on_its_own_samples():
    spec = WorkloadSpec.from_yaml(_text())
    rng = np.random.default_rng(0)
    data = {
        c: {
            "in_tok": rng.lognormal(np.log(500), 0.9, 5000).astype(int) + 1,
            "out_tok": rng.lognormal(np.log(50), 1.4, 5000).astype(int) + 1,
        }
        for c in ("chat", "rag", "code")
    }
    t = validate(spec, data, (50.0, 500.0))
    assert t.height == 3 * 2 + 1 and t.filter(t["measure"] == "in_tok")["ks"].max() < 0.1
    assert t.filter(t["measure"] == "think_z_s")["spec_p50"][0] == pytest.approx(
        np.median(model_z(spec, "chat", 50_000))
    )


def test_request_mix_fixes_code_and_keeps_chat_rag_ratio():
    m = request_mix(0.10, {"chat": 0.85, "rag": 0.15})
    assert m == {"chat": pytest.approx(0.765), "rag": pytest.approx(0.135), "code": 0.10}
    assert request_mix(0, {"chat": 0.5, "rag": 0.5})["code"] == 0


def test_generated_think_time_matches_median_and_p90_targets():
    from workload.analysis.s7_export_spec.domain import fit_truncated_lognormal

    think = (*fit_truncated_lognormal(103, 1032, 3600), 3600.0)  # what the exporter writes
    z = model_z(WorkloadSpec.from_yaml(_text(think)), "chat", 50_000)
    assert np.median(z) == pytest.approx(103, rel=0.03)
    assert np.quantile(z, 0.9) == pytest.approx(1032, rel=0.05)


def test_rag_and_code_are_single_turn_and_the_generated_request_mix_hits_the_target():
    import random
    from collections import Counter

    from workload.analysis.s7_export_spec.domain import spec_mean_turns
    from workload.spec.domain.sampler import sample_session

    target = {"chat": 0.765, "rag": 0.135, "code": 0.10}
    mt = {"chat": spec_mean_turns(TURNS), "rag": 1.0, "code": 1.0}
    spec = WorkloadSpec.from_yaml(
        render_yaml(session_shares(target, mt), {c: L for c in target}, TURNS, (103.0, 1032.0, 3600.0), "# n")
    )
    assert {c.name: (c.turns.median if c.turns else None) for c in spec.classes} == {
        "chat": None,
        "rag": 1,
        "code": 1,
    }
    rng, reqs = random.Random(0), Counter()
    for _ in range(50_000):
        s = sample_session(spec, rng)
        reqs[s.class_name] += len(s.turns)
    total = sum(reqs.values())
    for c, share in target.items():
        assert reqs[c] / total == pytest.approx(share, abs=0.015)


def test_truncated_lognormal_fit_reproduces_the_trace_think_time():
    # s6: gaps > 1 h are a new visit, so the trace's Z is truncated at 3600 s (median 103, p90 1032,
    # mean 351.5)
    from workload.analysis.s7_export_spec.domain import fit_truncated_lognormal

    med, p90 = fit_truncated_lognormal(103, 1032, 3600)
    assert 110 < med < 125 and 1450 < p90 < 1650
    spec = WorkloadSpec.from_yaml(_text((med, p90, 3600.0)))
    import random

    r = random.Random(0)
    z = np.array([spec.think.seconds(1, 1, r) for _ in range(60000)])
    assert z.max() <= 3600
    assert abs(np.median(z) / 103 - 1) < 0.03 and abs(np.quantile(z, 0.9) / 1032 - 1) < 0.04
    assert abs(z.mean() / 351.5 - 1) < 0.05  # Little needs the mean: the untruncated fit gives ~532 s
