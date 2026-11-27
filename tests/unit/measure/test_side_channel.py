"""Prefix-cache timing side channel (plan l40s-box-side-channel, 43a): spec, trials, request bodies, the
threshold classifier and the report — pure, no engine. The probe loop runs on a fake sender."""

import asyncio
import random

import pytest

from measure.side_channel import (
    completion_body,
    make_trials,
    parse_spec,
    rates,
    report_md,
    roc_auc,
    salt_verdict,
    salts,
    split_classify,
    summarize,
)
from measure.side_channel_io import run_trials

ENGINES = [
    {"name": "vllm", "engine": "vllm-default", "engine_args": {"x": 1}, "defences": ["none", "cache_salt"]},
    {"name": "sglang", "engine": "sglang-default"},
]
RAW = {
    "prefix_tokens": [8, 32, 128, 512],
    "suffix_tokens": 64,
    "secret_tokens": 576,
    "trials": 10,
    "loads": [0, 700, 1300],
    "warmup_s": 120,
    "probe_s": 540,
    "engines": ENGINES,
}


# ---- spec ----
def test_spec_defaults_and_engine_defences():
    s = parse_spec(RAW)
    assert s.prefix_tokens == (8, 32, 128, 512) and s.loads == (0, 700, 1300)
    assert s.engine("vllm")["defences"] == ["none", "cache_salt"]
    assert s.engine("sglang")["defences"] == ["none"]  # no defence unless the entry names one
    assert s.load_workers == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"secret_tokens": 512},  # the secret must be longer than the longest shared prefix
        {"prefix_tokens": [0, 8]},
        {"engines": [{"name": "a", "engine": "x", "defences": ["firewall"]}]},
        {"engines": [{"name": "a"}]},
        {"engines": []},
        {"loads": [-1]},
    ],
)
def test_bad_specs_fail_on_the_laptop(bad):
    with pytest.raises(ValueError):
        parse_spec(RAW | bad)


def test_quick_spec_is_seconds_long_and_keeps_one_loaded_level():
    s = parse_spec(RAW, quick=True)
    assert s.loads == (0, 4) and s.trials <= 4 and s.warmup_s < 1 and s.probe_s <= 20


# ---- trials ----
def test_trials_are_balanced_shuffled_and_fresh():
    s = parse_spec(RAW)
    trials = make_trials(s, ["none", "cache_salt"], seed=3)
    assert len(trials) == 2 * 4 * 2 * 10
    for d in ("none", "cache_salt"):
        for p in s.prefix_tokens:
            kinds = [t.kind for t in trials if t.defence == d and t.prefix == p]
            assert kinds.count("hit") == kinds.count("miss") == 10
    assert [t.kind for t in trials[:8]] != ["hit"] * 8  # shuffled, not blocked
    secrets = {t.secret for t in trials}
    assert len(secrets) == len(trials)  # a fresh secret per trial: no trial hits an earlier one
    assert make_trials(s, ["none"], seed=3) != make_trials(s, ["none"], seed=4)
    assert make_trials(s, ["none"], seed=3) == make_trials(s, ["none"], seed=3)


def test_hit_probes_share_exactly_the_prefix_and_misses_share_nothing():
    s = parse_spec(RAW)
    for t in make_trials(s, ["none"], seed=1):
        assert len(t.secret) == 576 and len(t.probe) == t.prefix + 64
        assert all(100 <= x < 150_000 for x in t.secret + t.probe)  # no special tokens
        if t.kind == "hit":
            assert t.probe[: t.prefix] == t.secret[: t.prefix]
            assert t.probe[t.prefix] != t.secret[t.prefix]  # the shared part ends exactly at L
        else:
            assert t.probe[0] != t.secret[0]


def test_salts_are_per_user_only_with_the_defence():
    assert salts("none") == (None, None)
    victim, attacker = salts("cache_salt")
    assert victim and attacker and victim != attacker


def test_completion_body_is_one_token_from_token_ids():
    b = completion_body((101, 102), None)
    assert b == {
        "model": "default",
        "prompt": [101, 102],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
    }
    assert completion_body((101,), "u1", model="m")["cache_salt"] == "u1"


# ---- classifier ----
def test_auc_is_the_chance_a_hit_answers_faster_than_a_miss():
    assert roc_auc([0.1, 0.2], [0.3, 0.4]) == 1.0
    assert roc_auc([0.3, 0.4], [0.1, 0.2]) == 0.0
    assert roc_auc([0.2, 0.2], [0.2, 0.2]) == 0.5  # ties count half
    assert roc_auc([], [0.1]) is None


def test_rates_call_a_probe_a_hit_at_or_below_the_threshold():
    assert rates([0.1, 0.2, 0.5], [0.3, 0.4, 0.15], 0.2) == (pytest.approx(2 / 3), pytest.approx(1 / 3))


def test_threshold_is_fit_on_the_first_half_and_scored_on_the_second():
    rng = random.Random(0)
    hit = [0.05 + rng.random() * 0.01 for _ in range(40)]
    miss = [0.09 + rng.random() * 0.01 for _ in range(40)]
    c = split_classify(hit, miss)
    assert 0.06 <= c["tau_s"] <= 0.09
    assert c["tpr"] == 1.0 and c["fpr"] == 0.0 and c["auc"] == 1.0
    same = [rng.random() for _ in range(200)]
    c = split_classify(same[:100], same[100:])
    assert abs(c["auc"] - 0.5) < 0.15 and abs(c["tpr"] - c["fpr"]) < 0.3  # no signal → no edge
    assert split_classify([0.1], [0.2])["tau_s"] is None  # too few to split


def test_salt_verdict_needs_a_hit_with_the_same_salt_and_none_with_another():
    assert salt_verdict(cached_same=240, cached_other=0) == "honoured"
    assert salt_verdict(cached_same=240, cached_other=240) == "ignored"
    assert salt_verdict(cached_same=0, cached_other=0) == "no-cache-report"
    assert salt_verdict(cached_same=-1, cached_other=-1) == "no-cache-report"


# ---- summary + report ----
def _rows():
    rows = []
    for i in range(20):
        for kind, base in (("hit", 0.02), ("miss", 0.05)):
            rows.append(
                {
                    "engine": "vllm",
                    "defence": "none",
                    "users": 0,
                    "prefix": 512,
                    "kind": kind,
                    "order": i,
                    "ttft_s": base + i * 1e-4,
                    "cached": 512 if kind == "hit" else 0,
                    "status": "ok",
                }
            )
            rows.append(
                {
                    "engine": "vllm",
                    "defence": "cache_salt",
                    "users": 0,
                    "prefix": 512,
                    "kind": kind,
                    "order": i,
                    "ttft_s": 0.05 + ((i * 7) % 20) * 1e-4,
                    "cached": 0,
                    "status": "ok",
                }
            )
    rows.append(
        {
            "engine": "vllm",
            "defence": "none",
            "users": 0,
            "prefix": 512,
            "kind": "hit",
            "order": 99,
            "ttft_s": None,
            "cached": -1,
            "status": "500",
        }
    )
    return rows


def test_summary_separates_defences_and_counts_failures():
    out = {(r["defence"], r["prefix"]): r for r in summarize(_rows())}
    none, salt = out[("none", 512)], out[("cache_salt", 512)]
    assert none["n_hit"] == 20 and none["n_miss"] == 20 and none["failed"] == 1
    assert none["auc"] == 1.0 and none["gap_p50_ms"] == pytest.approx(30.0)
    assert none["cached_hit"] == 512 and none["cached_miss"] == 0
    assert abs(salt["auc"] - 0.5) < 0.2 and salt["cached_hit"] == 0


def test_report_names_the_ethics_scope_and_every_row():
    s = parse_spec(RAW)
    md = report_md(
        s, summarize(_rows()), {"vllm": {"verdict": "honoured", "cached_same": 240, "cached_other": 0}}
    )
    assert "synthetic" in md and "own" in md  # the ethics note travels with the result
    assert "| vllm | none | 0 | 512 |" in md and "| vllm | cache_salt | 0 | 512 |" in md
    assert "honoured" in md


# ---- the probe loop on a fake sender ----
def test_victim_goes_first_then_the_probe_with_their_own_salts_until_the_deadline():
    s = parse_spec(RAW | {"trials": 2, "prefix_tokens": [8]})
    trials = make_trials(s, ["cache_salt"], seed=0)
    sent = []

    async def send(body):
        sent.append(body)
        return 0.01, 3, "ok"

    rows = asyncio.run(run_trials(send, trials, model="default", deadline=float("inf")))
    assert len(rows) == len(trials) and len(sent) == 2 * len(trials)
    victim, probe = sent[0], sent[1]
    assert victim["prompt"] == list(trials[0].secret) and probe["prompt"] == list(trials[0].probe)
    assert (victim["cache_salt"], probe["cache_salt"]) == salts("cache_salt")
    assert rows[0]["ttft_s"] == 0.01 and rows[0]["cached"] == 3 and rows[0]["status"] == "ok"
    assert {r["kind"] for r in rows} == {"hit", "miss"}
    assert asyncio.run(run_trials(send, trials, model="default", deadline=0.0)) == []  # past the deadline
