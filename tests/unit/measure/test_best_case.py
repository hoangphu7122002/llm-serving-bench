"""Best-case throughput mode (note 21): settings, statistics, the closed loop on a fake sender, the plan."""

import asyncio
import json
import random
from pathlib import Path

import pytest
from script_loader import load_script

from measure.adapters.best_case import closed_loop
from measure.domain.best_case import (
    bandwidth_ceiling_tps,
    ceiling_line,
    level_stats,
    level_table,
    parse_spec,
    report_md,
)
from shared.types import RequestRecord

ROOT = Path(__file__).parents[3]
ENGINES = [
    {"name": "vllm", "engine": "vllm-default", "engine_args": {"x": 1}},
    {"name": "sglang", "engine": "sglang-default"},
]


def rec(t_send, first, n=256, gap=0.01, status="ok"):
    times = tuple(first + i * gap for i in range(n)) if status == "ok" else ()
    return RequestRecord(t_send, times, in_tok=150, status=status)


def test_defaults_are_the_best_case_sweep():
    s = parse_spec({"engines": ENGINES})
    assert s.levels == (1, 4, 16, 32, 64, 128) and s.prompt_tokens == (100, 200) and s.max_tokens == 256
    assert s.engine("sglang")["engine_args"] == {} and s.engine("vllm")["engine_args"] == {"x": 1}


@pytest.mark.parametrize(
    "raw",
    [
        {"engines": []},
        {"engines": [{"name": "a", "engine": "e"}, {"name": "a", "engine": "e"}]},
        {"engines": [{"name": "a"}]},
        {"engines": ENGINES, "concurrency": [0, 4]},
        {"engines": ENGINES, "prompt_tokens": [200, 100]},
    ],
)
def test_bad_specs_are_rejected(raw):
    with pytest.raises(ValueError):
        parse_spec(raw)


def test_quick_caps_c_and_shortens_levels():
    s = parse_spec({"engines": ENGINES}, quick=True)
    assert s.levels == (1, 4) and s.measure_s < 10


def test_ceiling_is_weights_over_bandwidth():
    assert bandwidth_ceiling_tps() == 75.0
    assert "4 GB FP8 weights / 300 GB/s" in ceiling_line() and "~75 tok/s" in ceiling_line()


def test_level_stats_counts_tokens_in_window_and_latencies_of_requests_sent_in_it():
    # window [10, 20); r1 sent before the window: its tokens inside count for throughput, not for latency
    r0 = rec(12.0, 12.5, gap=0.02)  # 256 tokens: 12.5 .. 17.6, all inside
    r1 = rec(8.0, 9.0, gap=0.02)  # 9.0 .. 14.1: tokens from t >= 10 count (~55)
    bad = rec(15.0, 0, status="503")
    short = rec(16.0, 16.5, n=10)
    s = level_stats([r0, r1, bad, short], concurrency=4, start=10.0, end=20.0, max_tokens=256)
    in_r1 = sum(t >= 10 for t in r1.token_times)
    assert s["agg_tps"] == pytest.approx((256 + in_r1 + 10) / 10)
    assert s["per_stream_tps"] == pytest.approx(s["agg_tps"] / 4)
    assert (s["ok"], s["failed"], s["short"]) == (2, 1, 1)
    assert s["ttft_p50"] == pytest.approx((0.5 + 0.5) / 2) and s["tpot_p50"] == pytest.approx(
        0.02 * 0.5 + 0.01 * 0.5
    )
    assert s["decode_tps_p50"] == pytest.approx(1 / s["tpot_p50"])


def test_level_stats_with_no_success_has_no_latency_instead_of_crashing():
    s = level_stats([rec(11.0, 0, status="500")], 1, 10.0, 20.0, 256)
    assert (s["ok"], s["failed"], s["agg_tps"], s["ttft_p50"], s["decode_tps_p50"]) == (0, 1, 0.0, None, None)
    assert "-" in level_table([s])


def test_report_has_tables_per_engine_and_the_ceiling_line():
    spec = parse_spec({"engines": ENGINES})
    row = level_stats([rec(11.0, 11.1)], 1, 10.0, 20.0, 256)
    md = report_md(spec, {"vllm": [row], "sglang": [row]})
    assert "## vllm" in md and "## sglang" in md and "~75 tok/s" in md
    assert (
        "| C | agg tok/s | per-stream tok/s |" in md
        and "TTFT p50 / p90 ms" in md
        and "TPOT p50 / p90 ms" in md
    )


class FakePrompts:
    def __init__(self):
        self.asked = []

    def message(self, kind, n_tok, rng: random.Random):
        self.asked.append((kind, n_tok))
        return "w " * n_tok


def make_fake_send(per_token_s=0.001, n_tokens=8, fail_every=0):
    """An async sender with a shared 'engine': decode slows with the requests in flight, like a real batch."""
    state = {"active": 0, "calls": 0, "peak": 0, "sent": []}

    async def send(messages, max_tokens, adapter):
        state["calls"] += 1
        state["sent"].append((messages, max_tokens, adapter))
        state["active"] += 1
        state["peak"] = max(state["peak"], state["active"])
        import time

        t0 = time.perf_counter()
        try:
            await asyncio.sleep(0.002)
            if fail_every and state["calls"] % fail_every == 0:
                return RequestRecord(t0, (), in_tok=0, status="503"), ""
            times = []
            for _ in range(min(n_tokens, max_tokens)):
                await asyncio.sleep(per_token_s * (1 + state["active"] / 8))
                times.append(time.perf_counter())
            return RequestRecord(t0, tuple(times), in_tok=0), ""
        finally:
            state["active"] -= 1

    return send, state


def test_closed_loop_keeps_exactly_c_requests_in_flight_with_no_think_time():
    spec = parse_spec({"engines": ENGINES, "warmup_s": 0.1, "measure_s": 0.4, "prompt_tokens": [100, 200]})
    send, state = make_fake_send()
    prompts = FakePrompts()
    records, start, end = asyncio.run(closed_loop(send, prompts, spec, concurrency=6))
    assert state["peak"] == 6  # C in flight, never more
    assert end - start == pytest.approx(0.4)
    per_user = {}
    for r in records:
        per_user.setdefault(r.user, []).append(r)
    assert set(per_user) == set(range(6)) and all(
        len(v) >= 3 for v in per_user.values()
    )  # many requests each
    for v in per_user.values():  # next request leaves right after the last token of the previous one
        for a, b in zip(v, v[1:], strict=False):
            assert 0 <= b.t_send - a.token_times[-1] < 0.05
    assert {n for _, n in prompts.asked} <= set(range(100, 201)) and len({n for _, n in prompts.asked}) > 1
    assert all(m == 256 for _, m, _ in state["sent"]) and all(a is None for _, _, a in state["sent"])
    assert all(r.klass == "chat" and r.out_tok == 256 and 100 <= r.in_tok <= 200 for r in records)


def test_closed_loop_sweep_throughput_rises_with_c_and_failures_are_counted():
    spec = parse_spec({"engines": ENGINES, "warmup_s": 0.1, "measure_s": 0.5, "max_tokens": 8})
    rows = []
    for c in (1, 4, 16):
        send, _ = make_fake_send(fail_every=7 if c == 16 else 0)
        records, start, end = asyncio.run(closed_loop(send, FakePrompts(), spec, c, seed=c))
        rows.append(level_stats(records, c, start, end, spec.max_tokens))
    assert [r["concurrency"] for r in rows] == [1, 4, 16]
    assert (
        rows[0]["agg_tps"] < rows[1]["agg_tps"] < rows[2]["agg_tps"]
    )  # batching: more streams, more tokens/s
    assert rows[0]["per_stream_tps"] > rows[2]["per_stream_tps"]  # ... but each stream slows down
    assert rows[0]["failed"] == 0 and rows[2]["failed"] > 0 and rows[2]["ok"] > 0
    assert all(r["short"] == 0 for r in rows)


def test_plan_runs_both_engines_in_one_step_with_the_final_l4_flags():
    steps = load_script("ops/plan_steps")
    plan = steps.load_plan("best-case-l4")
    assert plan["session_no"] == "20a" and plan["steps"] == ["best-case", "report", "push"]
    assert plan["final_steps"] == ["report", "push"] and plan["deadline_guard"]
    assert (ROOT / "scripts" / "ops" / "steps" / "best-case.sh").exists()
    spec = parse_spec(json.loads(plan["params"]["BEST_CASE"]))
    assert (
        spec.levels == (1, 4, 16, 32, 64, 128) and spec.max_tokens == 256 and spec.prompt_tokens == (100, 200)
    )
    assert spec.engine("vllm")["engine_args"] == json.loads(
        steps.load_plan("final-l4-vllm")["params"]["VALIDATE_ENGINE_ARGS"]
    )
    assert spec.engine("sglang")["engine_args"] == json.loads(
        steps.load_plan("final-l4-sglang")["params"]["VALIDATE_ENGINE_ARGS"]
    )
    assert [steps.engine_kind(e["engine"]) for e in spec.engines] == ["vllm", "sglang"]
    head = (ROOT / "configs" / "plans" / "best-case-l4.yaml").read_text().split("name:")[0]
    assert "DO NOT run before owner says so" in head and "UNVERIFIED" in head and "0.7 h" in head
    steps.skip_reason  # noqa: B018  (time-left knows the step)
    assert "best-case" in steps.QUANT_STEP_MIN
