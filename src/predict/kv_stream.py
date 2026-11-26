"""The benchmark's request stream with prefix identity, for the KV-reuse simulation (note 20). PURE.

Same generator as a real run (measure.domain.users.run_users): one rng per user (seed * 1_000_003 + u),
first request after stationary_delays, sessions from workload.spec sample_session, the prompt builder's rng
draws mimicked in the same order (question, code instruction, corpus offset). With the real token length of
each corpus stream (`stream_tokens`) a user's sessions, lengths and think times are the ones a GPU run with
that seed sends; only the send times differ (a real run adds queueing to the response time).

A prompt is a tuple of segments. A segment's key names the whole prefix up to its end, so two prompts share
tokens exactly while their keys agree (radix-tree semantics without storing tokens):

    turn 0    [hdr] [class head] [body @ corpus offset] [end of message 0]
    turn i    turn i-1's prompt + [answer i-1] + [message i]

What is shared ACROSS sessions is only what the generator makes identical: the chat-template header
(every request), the rag instruction line (every rag request), the code instruction (when two code sessions
draw the same one of ~2000) and a corpus body when two sessions draw the same offset (same key, the shorter
length is shared). Everything after the first message is private to its session.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass

from measure.domain.users import FOLLOWUP_KIND, stationary_delays
from workload.spec.domain.prompts import RAG_QUESTIONS
from workload.spec.domain.sampler import sample_session
from workload.spec.domain.spec import WorkloadSpec

# Qwen3 chat template, measured with the model's tokenizer (no default system prompt):
USER_HEAD = 3  # "<|im_start|>user\n" — the only tokens EVERY request shares
MSG_WRAP = (
    8  # rest of a user message: "<|im_end|>\n" (2) + the generation prompt "<|im_start|>assistant\n" (3)
)
#               + the next message's "<|im_start|>user\n" (3, counted here from turn 1 on)
ANSWER_WRAP = 2  # "<|im_end|>\n" after an answer
RAG_HEAD = 10  # "Answer using only the document below.\n\n<document>\n" (prompts.TEMPLATES)
RAG_TAIL = 16  # "\n</document>\n\nQuestion: ..." (one of RAG_QUESTIONS)
CODE_INSTRUCTION = 19  # mean tokens of a CodeAlpaca instruction + "\n\n```python\n" (2000 instructions)


@dataclass(frozen=True)
class Segment:
    key: tuple  # identity of the prefix ending with this segment
    tokens: int


@dataclass(frozen=True)
class KvRequest:
    t: float  # send time, s since the start
    user: int
    session: int  # global session id (user, n-th session)
    turn: int
    klass: str
    prompt: tuple[Segment, ...]  # what prefill sees, in order
    answer: Segment  # generated tokens: cached after the request, re-sent in the next turn's prompt
    out_tok: int

    @property
    def prompt_tok(self) -> int:
        return sum(s.tokens for s in self.prompt)


@dataclass(frozen=True)
class StreamParams:
    stream_tokens: Mapping[str, int]  # tokens of each corpus stream (chat, rag, code): offset range
    n_instructions: int = 2000  # code_instructions in the corpus
    prefill_s_per_tok: float = 0.2e-3  # response time model (no queue), only to space a user's requests
    tpot_s: float = 0.030


def response_s(prompt_tok: int, out_tok: int, p: StreamParams) -> float:
    """Time from send to the last token without queueing; the same for every cache config (paired streams)."""
    return prompt_tok * p.prefill_s_per_tok + out_tok * p.tpot_s


def _first_message(kind: str, sid: int, n_tok: int, instr: int, offset: int) -> list[Segment]:
    hdr = ("hdr",)
    segs = [Segment(hdr, USER_HEAD)]
    if kind == "rag":
        head = (*hdr, "rag")
        segs.append(Segment(head, RAG_HEAD))
        body = max(1, n_tok - RAG_HEAD - RAG_TAIL)
        segs.append(Segment((*head, "o", offset), body))
        segs.append(Segment(("s", sid, "end0"), n_tok - RAG_HEAD - body + MSG_WRAP - USER_HEAD))
    elif kind == "code":
        head = (*hdr, "code", instr)
        segs.append(Segment(head, CODE_INSTRUCTION))
        body = max(1, n_tok - CODE_INSTRUCTION)
        segs.append(Segment((*head, "o", offset), body))
        segs.append(Segment(("s", sid, "end0"), n_tok - CODE_INSTRUCTION - body + MSG_WRAP - USER_HEAD))
    else:
        segs.append(Segment((*hdr, kind, "o", offset), n_tok))
        segs.append(Segment(("s", sid, "end0"), MSG_WRAP - USER_HEAD))
    return [s for s in segs if s.tokens > 0]


def _draw_prompt(rng: random.Random, kind: str, n_tok: int, p: StreamParams) -> tuple[int, int]:
    """The prompt builder's rng draws, in its order: question (always), instruction (code), corpus offset."""
    rng.choice(RAG_QUESTIONS)
    instr = rng.randrange(p.n_instructions) if kind == "code" else -1  # rng.choice == one _randbelow(n)
    offset = rng.randrange(max(1, p.stream_tokens[kind] - n_tok))
    return instr, offset


def user_requests(
    spec: WorkloadSpec, uid: int, seed: int, start_s: float, end_s: float, p: StreamParams
) -> list[KvRequest]:
    """Every request user `uid` sends in [start_s, end_s): sessions back to back, think time in between."""
    rng = random.Random(seed * 1_000_003 + uid)
    t, out, n_sess = start_s, [], 0
    while t < end_s:
        session = sample_session(spec, rng)
        sid = uid * 1_000_000 + n_sess
        n_sess += 1
        prompt: list[Segment] = []
        for i, turn in enumerate(session.turns):
            if t >= end_s:
                return out
            kind = session.class_name if i == 0 else FOLLOWUP_KIND
            instr, offset = _draw_prompt(rng, kind, turn.new_tok, p)
            if i == 0:
                prompt = _first_message(kind, sid, turn.new_tok, instr, offset)
            else:
                prompt = [*prompt, Segment(("s", sid, "m", i), turn.new_tok + MSG_WRAP)]
            answer = Segment(("s", sid, "a", i), turn.out_tok + ANSWER_WRAP)
            req = KvRequest(t, uid, sid, i, session.class_name, tuple(prompt), answer, turn.out_tok)
            out.append(req)
            prompt = [*prompt, answer]
            t += response_s(req.prompt_tok, turn.out_tok, p) + turn.think_s
    return out


def request_stream(
    spec: WorkloadSpec, n_users: int, seed: int, end_s: float, p: StreamParams
) -> list[KvRequest]:
    """All users' requests sent before end_s, by send time; users start mid-think (stationary_delays)."""
    delays = stationary_delays(spec, n_users, seed)
    reqs = [r for u in range(n_users) for r in user_requests(spec, u, seed, delays[u], end_s, p)]
    return sorted(reqs, key=lambda r: (r.t, r.user))


@dataclass(frozen=True)
class Sharing:
    """Token-weighted reuse potential with an infinite cache (page 1) over the requests of a window."""

    requests: int
    prompt_tok: int
    own_session_tok: int  # tokens already seen earlier in the same session (history re-sent)
    other_session_tok: int  # tokens first seen in ANOTHER session (template, instruction, same corpus offset)
    followup_share: float  # share of requests with turn >= 1

    @property
    def new_tok(self) -> int:
        return self.prompt_tok - self.own_session_tok - self.other_session_tok


def sharing(stream: list[KvRequest], window: tuple[float, float]) -> Sharing:
    """Who wrote each reusable prefix first: the same session or another one (all since t = 0 counts)."""
    seen: dict[tuple, tuple[int, int]] = {}  # key -> (longest length seen, session that first wrote it)
    n = tok = own = other = follow = 0
    for r in stream:
        counted = window[0] <= r.t < window[1]
        stop = False
        for s in r.prompt:
            if stop:
                break
            if s.key in seen:
                length, writer = seen[s.key]
                hit = min(length, s.tokens)
                stop = hit < s.tokens
            else:
                hit, writer, stop = 0, r.session, True
            if counted and hit:
                if writer == r.session:
                    own += hit
                else:
                    other += hit
        if counted:
            n, tok, follow = n + 1, tok + r.prompt_tok, follow + (r.turn > 0)
        for s in (*r.prompt, r.answer):
            length, writer = seen.get(s.key, (0, r.session))
            seen[s.key] = (max(length, s.tokens), writer)
    return Sharing(n, tok, own, other, follow / n if n else 0.0)
