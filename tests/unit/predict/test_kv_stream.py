"""KV-reuse request stream: same draws as the real load generator, prefix structure, sharing counts."""

import random

from predict.domain.kv_stream import (
    MSG_WRAP,
    StreamParams,
    _draw_prompt,
    request_stream,
    sharing,
    user_requests,
)
from workload.spec.domain.prompts import PromptBuilder
from workload.spec.domain.spec import WorkloadSpec

SPEC = WorkloadSpec.from_yaml(
    """
name: t
classes:
  chat: {share: 0.5, first_tok: {median: 300, p90: 900, max: 2000}, followup_tok: 40, out_tok: 30}
  rag: {share: 0.3, first_tok: {median: 1500, p90: 3000, max: 4000}, out_tok: 10, turns: 1}
  code: {share: 0.2, first_tok: 800, out_tok: 10, turns: 1}
turns: {median: 3, p90: 6, max: 8}
think: {median_s: 30, p90_s: 120, max_s: 600}
"""
)


class CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


CORPUS = {
    "chat": ["hello world " * 400],
    "rag": ["some long article text " * 600],
    "code": ["def f(x):\n    return x\n" * 400],
    "code_instructions": [f"Write function number {i}." for i in range(7)],
}


def test_the_prompt_draws_consume_the_rng_exactly_like_the_prompt_builder():
    builder = PromptBuilder(CharTokenizer(), CORPUS)
    lengths = {k: len(builder._stream(k)) for k in ("chat", "rag", "code")}
    params = StreamParams(stream_tokens=lengths, n_instructions=7)
    for kind, n in (("chat", 120), ("rag", 900), ("code", 300)):
        a, b = random.Random(5), random.Random(5)
        builder.message(kind, n, a)
        _draw_prompt(b, kind, n, params)
        assert a.getstate() == b.getstate()


PARAMS = StreamParams(stream_tokens={"chat": 100_000, "rag": 2_000_000, "code": 2_000_000}, n_instructions=7)


def test_each_turn_resends_the_previous_prompt_and_answer():
    reqs = user_requests(SPEC, uid=3, seed=1, start_s=0.0, end_s=5000.0, p=PARAMS)
    assert reqs == user_requests(SPEC, uid=3, seed=1, start_s=0.0, end_s=5000.0, p=PARAMS)  # deterministic
    for prev, cur in zip(reqs, reqs[1:], strict=False):
        assert cur.t > prev.t
        if cur.session == prev.session:
            assert cur.turn == prev.turn + 1
            assert cur.prompt[: len(prev.prompt) + 1] == (*prev.prompt, prev.answer)
            assert cur.prompt_tok == prev.prompt_tok + prev.answer.tokens + cur.prompt[-1].tokens
            assert cur.prompt[-1].tokens > MSG_WRAP


def test_only_the_template_head_is_shared_by_every_request():
    stream = request_stream(SPEC, n_users=40, seed=0, end_s=3000.0, p=PARAMS)
    firsts = {r.prompt[0].key for r in stream}
    assert firsts == {("hdr",)}
    assert {r.prompt[1].key for r in stream if r.klass == "rag"} == {("hdr", "rag")}
    assert len({r.prompt[1].key for r in stream if r.klass == "chat"}) == len(
        {r.session for r in stream if r.klass == "chat"}
    )  # chat bodies start at their own corpus offsets


def test_sharing_splits_reuse_into_own_session_and_other_sessions():
    stream = request_stream(SPEC, n_users=40, seed=0, end_s=3000.0, p=PARAMS)
    s = sharing(stream, (1000.0, 3000.0))
    assert s.requests == sum(1000.0 <= r.t < 3000.0 for r in stream)
    assert s.own_session_tok > 0 and 0 < s.other_session_tok < s.own_session_tok
    assert s.new_tok + s.own_session_tok + s.other_session_tok == s.prompt_tok
    assert 0 < s.followup_share < 1
