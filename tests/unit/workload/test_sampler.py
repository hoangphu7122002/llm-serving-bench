"""Sampling multi-turn chat sessions from a workload spec."""

import random
from collections import Counter

import pytest

from workload.spec.domain.sampler import sample_session
from workload.spec.domain.spec import WorkloadSpec

FIXED = WorkloadSpec.from_yaml("""
name: fixed
classes:
  chat: {share: 1.0, first_tok: 1000, followup_tok: 100, out_tok: 200}
turns: 3
think: {read_wpm: 250, type_wpm: 40, pause_s: 0}
""")


def test_each_turn_resends_the_whole_conversation_plus_the_new_message():
    s = sample_session(FIXED, random.Random(0))
    # turn 1: 1000 · turn 2: 1000 + 200 answer + 100 new · turn 3: 1300 + 200 + 100
    assert [t.context_tok for t in s.turns] == [1000, 1300, 1600]
    assert [t.new_tok for t in s.turns] == [1000, 100, 100]
    assert all(t.out_tok == 200 for t in s.turns)


def test_think_time_after_each_answer_uses_the_next_message_length():
    s = sample_session(FIXED, random.Random(0))
    read_200, type_100 = 200 * 0.75 / 250 * 60, 100 * 0.75 / 40 * 60
    assert [t.think_s for t in s.turns] == pytest.approx([read_200 + min(type_100, 60)] * 2 + [read_200])


MIX = WorkloadSpec.from_yaml("""
name: mix
classes:
  chat: {share: 0.6, first_tok: 800, out_tok: 250}
  rag:  {share: 0.3, first_tok: 4000, out_tok: 150}
  code: {share: 0.1, first_tok: 600, out_tok: 500}
turns: {median: 3, p90: 8, max: 20}
""")


def test_session_classes_follow_their_shares():
    rng = random.Random(0)
    counts = Counter(sample_session(MIX, rng).class_name for _ in range(10_000))
    assert counts["chat"] / 10_000 == pytest.approx(0.6, abs=0.02)
    assert counts["rag"] / 10_000 == pytest.approx(0.3, abs=0.02)
    assert counts["code"] / 10_000 == pytest.approx(0.1, abs=0.02)


def test_same_seed_gives_the_same_sessions():
    a = [sample_session(MIX, random.Random(42)) for _ in range(3)]
    b = [sample_session(MIX, random.Random(42)) for _ in range(3)]
    assert a == b
