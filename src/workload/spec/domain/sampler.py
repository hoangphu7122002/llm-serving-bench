"""Sample multi-turn chat sessions (token lengths + think times) from a WorkloadSpec."""

from __future__ import annotations

import random
from dataclasses import dataclass

from workload.spec.domain.spec import WorkloadSpec


@dataclass(frozen=True)
class Turn:
    new_tok: int  # tokens the user adds this turn
    context_tok: int  # prompt actually sent: whole history + new message (what prefill sees)
    out_tok: int  # answer length to request
    think_s: float  # user's pause after this answer before the next request


@dataclass(frozen=True)
class Session:
    class_name: str
    turns: tuple[Turn, ...]


def sample_session(spec: WorkloadSpec, rng: random.Random) -> Session:
    cls = rng.choices(spec.classes, weights=[c.share for c in spec.classes])[0]
    n_turns = max(1, (cls.turns or spec.turns).sample(rng))
    news = [cls.first_tok.sample(rng)] + [cls.followup_tok.sample(rng) for _ in range(n_turns - 1)]
    outs = [cls.out_tok.sample(rng) for _ in range(n_turns)]
    turns, context = [], 0
    for i, (new, out) in enumerate(zip(news, outs, strict=True)):
        context += new
        next_new = news[i + 1] if i + 1 < n_turns else 0  # after the last answer: read, then leave
        turns.append(Turn(new, context, out, spec.think.seconds(out, next_new, rng)))
        context += out
    return Session(cls.name, tuple(turns))
