"""User simulator: closed-loop multi-turn users with think time, measured in a window."""

import asyncio

import httpx
import pytest
from fake_llm import FakeLLM

from bench.adapters.client import stream_chat
from bench.domain.users import run_users
from workloads.domain.spec import WorkloadSpec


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

            async def send(messages, max_tokens):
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
