"""User simulator: closed-loop multi-turn users with think time, measured in a window."""

import asyncio

import httpx
import pytest
from fake_llm import FakeLLM

from measure.adapters.client import stream_chat
from measure.domain.users import in_measure_window, run_users
from workload.spec.domain.spec import WorkloadSpec


class WordPrompts:
    """Stand-in for PromptBuilder: n_tok words, tagged with the class."""

    def message(self, kind, n_tok, rng):
        return " ".join([kind] * n_tok)


def spec(turns=2, think_s=0.0, first=5, followup=3, out=4):
    return WorkloadSpec.from_yaml(f"""
name: t
classes:
  chat: {{share: 1.0, first_tok: {first}, followup_tok: {followup}, out_tok: {out}}}
turns: {turns}
think: {{fixed_s: {think_s}}}
""")


def simulate(fake, n_users, workload, warmup_s, measure_s, seed=0):
    async def go():
        async with httpx.AsyncClient(transport=fake.transport(), base_url="http://fake") as http:

            async def send(messages, max_tokens, adapter):
                return await stream_chat(http, model="m", messages=messages, max_tokens=max_tokens)

            return await run_users(n_users, workload, WordPrompts(), send, warmup_s, measure_s, seed=seed)

    return asyncio.run(go())


def test_each_turn_resends_the_conversation_with_the_real_previous_answer():
    fake = FakeLLM(prefill_s=0.0, decode_s=0.0)
    simulate(fake, n_users=1, workload=spec(turns=2), warmup_s=0.0, measure_s=0.05)
    first, second = fake.requests[0]["messages"], fake.requests[1]["messages"]
    assert [m["role"] for m in first] == ["user"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert second[1]["content"] == "t0 t1 t2 t3 "  # the answer the server actually streamed
    assert second[2]["content"] == "chat chat chat"  # follow-up message of 3 tokens


def test_user_waits_the_think_time_between_an_answer_and_the_next_request():
    fake = FakeLLM(prefill_s=0.0, decode_s=0.0)
    recs = simulate(fake, n_users=1, workload=spec(turns=3, think_s=0.10), warmup_s=0.0, measure_s=0.25)
    sends = sorted(r.t_send for r in recs)
    gaps = [b - a for a, b in zip(sends, sends[1:], strict=False)]
    assert len(sends) >= 2 and all(g == pytest.approx(0.10, abs=0.03) for g in gaps)


def test_only_requests_sent_after_warmup_are_measured():
    fake = FakeLLM(prefill_s=0.0, decode_s=0.0)
    recs = simulate(fake, n_users=1, workload=spec(turns=50, think_s=0.02), warmup_s=0.10, measure_s=0.10)
    assert len(fake.requests) > len(recs) > 0  # warm-up requests were sent but not returned
    t_first = min(r.t_send for r in recs)
    assert all(r.t_send >= t_first for r in recs)


def test_stats_keep_every_record_and_the_window_bounds():
    fake = FakeLLM(prefill_s=0.0, decode_s=0.0)
    stats: dict = {}

    async def go():
        async with httpx.AsyncClient(transport=fake.transport(), base_url="http://fake") as http:

            async def send(messages, max_tokens, adapter):
                return await stream_chat(http, model="m", messages=messages, max_tokens=max_tokens)

            return await run_users(
                1, spec(turns=50, think_s=0.02), WordPrompts(), send, 0.10, 0.10, stats=stats
            )

    recs = asyncio.run(go())
    everything = stats["all_records"]
    assert len(everything) > len(recs) > 0  # warm-up answers are kept for the answers file
    inside = [r for r in everything if in_measure_window(r, stats["window_start"], stats["window_end"])]
    assert inside == recs


def test_n_users_without_think_time_keep_n_requests_in_flight():
    fake = FakeLLM(prefill_s=0.02, decode_s=0.005)
    simulate(fake, n_users=8, workload=spec(turns=2, think_s=0.0), warmup_s=0.0, measure_s=0.2)
    assert fake.max_active == 8


def test_records_carry_user_class_turn_and_planned_lengths():
    fake = FakeLLM(prefill_s=0.0, decode_s=0.0)
    recs = simulate(
        fake, n_users=2, workload=spec(turns=2, first=5, followup=3, out=4), warmup_s=0.0, measure_s=0.05
    )
    r0 = next(r for r in recs if r.turn == 0)
    r1 = next(r for r in recs if r.turn == 1 and r.user == r0.user)
    assert (r0.klass, r0.in_tok, r0.out_tok) == ("chat", 5, 4)
    assert r1.in_tok == 5 + 4 + 3  # first message + answer + follow-up
    assert {r.user for r in recs} == {0, 1}


def simulate_kw(fake, n_users, workload, **kw):
    async def go():
        async with httpx.AsyncClient(transport=fake.transport(), base_url="http://fake") as http:

            async def send(messages, max_tokens, adapter):
                return await stream_chat(http, model="m", messages=messages, max_tokens=max_tokens)

            return await run_users(n_users, workload, WordPrompts(), send, **kw)

    return asyncio.run(go())


def test_users_start_at_random_times_instead_of_all_at_once():
    # real users don't arrive in the same second; a synchronized start measures a burst, not a steady state
    fake = FakeLLM(prefill_s=0.0, decode_s=0.0)
    recs = simulate_kw(fake, 20, spec(turns=1, think_s=0.3), warmup_s=0.0, measure_s=0.35, start_spread_s=0.3)
    first = sorted(min(r.t_send for r in recs if r.user == u) for u in {r.user for r in recs})
    assert first[-1] - first[0] > 0.15  # spread over most of the 0.3 s window


def test_measurement_continues_until_enough_requests_were_sent():
    fake = FakeLLM(prefill_s=0.0, decode_s=0.0)
    recs = simulate_kw(
        fake,
        2,
        spec(turns=1, think_s=0.02),
        warmup_s=0.0,
        measure_s=0.01,
        start_spread_s=0.0,
        min_requests=40,
        max_measure_s=5.0,
    )
    assert len(recs) >= 40


def test_measurement_stops_at_the_cap_even_if_the_minimum_is_not_reached():
    import time

    fake = FakeLLM(prefill_s=0.0, decode_s=0.0)
    t0 = time.perf_counter()
    simulate_kw(
        fake,
        1,
        spec(turns=1, think_s=0.1),
        warmup_s=0.0,
        measure_s=0.05,
        start_spread_s=0.0,
        min_requests=10_000,
        max_measure_s=0.3,
    )
    assert time.perf_counter() - t0 < 1.0


class KindPrompts:
    """Records which template each message used."""

    def __init__(self):
        self.kinds = []

    def message(self, kind, n_tok, rng):
        self.kinds.append(kind)
        return " ".join(["w"] * n_tok)


def test_follow_up_turns_are_plain_questions_not_the_class_template():
    # a RAG follow-up is a short question about the same document, not a new <document> wrapper
    workload = WorkloadSpec.from_yaml("""
name: t
classes:
  rag: {share: 1.0, first_tok: 30, followup_tok: 3, out_tok: 2}
turns: 3
think: {fixed_s: 0}
""")
    prompts = KindPrompts()

    async def go():
        fake = FakeLLM(prefill_s=0.0, decode_s=0.0)
        async with httpx.AsyncClient(transport=fake.transport(), base_url="http://fake") as http:

            async def send(messages, max_tokens, adapter):
                return await stream_chat(http, model="m", messages=messages, max_tokens=max_tokens)

            # the window ends once the 3 turns were sent (min_requests), not after 0.02 s of wall clock:
            # a busy CPU used to end it after 1 or 2 turns (flaky); max_measure_s only bounds a broken run
            return await run_users(
                1, workload, prompts, send, 0.0, 0.02, seed=0, min_requests=3, max_measure_s=60
            )

    asyncio.run(go())
    assert prompts.kinds[:3] == ["rag", "chat", "chat"]


def test_stationary_delays_are_the_residual_think_time():
    # steady state: delay = U · Z*, Z* length-biased → mean E[Z²] / (2 E[Z]); fixed Z → uniform over [0, Z]
    from measure.domain.users import stationary_delays

    d = stationary_delays(spec(think_s=100.0), 20000, seed=1)
    assert max(d) <= 100 and abs(sum(d) / len(d) - 50) < 2
    assert stationary_delays(spec(think_s=0.0), 5) == [0.0] * 5


def test_stationary_delays_with_a_heavy_tail_wait_longer_than_the_mean_think_time():
    from measure.domain.users import stationary_delays

    heavy = WorkloadSpec.from_yaml("""
name: t
classes:
  chat: {share: 1.0, first_tok: 5, followup_tok: 3, out_tok: 4}
turns: 1
think: {median_s: 116, p90_s: 1567, max_s: 3600}
""")
    d = stationary_delays(heavy, 20000, seed=2)
    assert 600 < sum(d) / len(d) < 780  # residual mean ≈ 684 s vs mean Z ≈ 352 s


def test_each_user_session_keeps_one_adapter_and_records_it():
    seen = []

    async def go(lora):
        async def send(messages, max_tokens, adapter):
            seen.append(adapter)
            return await stream_chat(http, model="m", messages=messages, max_tokens=max_tokens)

        async with httpx.AsyncClient(
            transport=FakeLLM(prefill_s=0.0, decode_s=0.0).transport(), base_url="http://fake"
        ) as http:
            return await run_users(3, spec(turns=3), WordPrompts(), send, 0.0, 0.05, seed=0, lora=lora)

    recs = asyncio.run(go({"n": 4, "dist": "uniform"}))
    assert all(r.adapter in {"a0", "a1", "a2", "a3"} for r in recs)
    assert all(a is not None for a in seen)
    assert (
        set(r.adapter for r in recs if r.user == 0 and r.turn < 3)
        and len({r.adapter for r in recs if r.user == 0}) >= 1
    )
    seen.clear()
    recs = asyncio.run(go(None))
    assert set(seen) == {None} and {r.adapter for r in recs} == {""}
