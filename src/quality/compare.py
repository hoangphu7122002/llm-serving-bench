"""Tier-2 quality check: does an optimized configuration predict the same next tokens as bf16?

Portable across engines: uses the OpenAI API's top-k logprobs on a greedy continuation. Positions are
compared only while both runs saw the same prefix — up to and including the first position where the
chosen tokens differ. Mass outside the top-k is one "tail" bucket, so KL stays finite.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_EPS = 1e-9


@dataclass(frozen=True)
class Position:
    token: str  # token the run actually chose (greedy)
    top: Mapping[str, float]  # top-k alternatives: token → logprob


@dataclass(frozen=True)
class Comparison:
    compared: int  # positions with a shared prefix
    matched: int  # of those, positions where both runs chose the same token (before the first divergence)
    top1_agree: float  # matched / compared
    mean_kl: float  # KL(reference ‖ candidate) averaged over compared positions


def _with_tail(top: Mapping[str, float]) -> tuple[dict[str, float], float]:
    probs = {t: math.exp(lp) for t, lp in top.items()}
    return probs, max(_EPS, 1.0 - sum(probs.values()))


def topk_kl(reference: Mapping[str, float], candidate: Mapping[str, float]) -> float:
    """KL(ref ‖ cand) over the union of both top-k sets plus one tail bucket.

    A token outside a run's top-k gets that run's tail mass spread evenly over its unseen tokens.
    """
    p, p_tail = _with_tail(reference)
    q, q_tail = _with_tail(candidate)
    tokens = set(p) | set(q)
    p_unseen, q_unseen = [t for t in tokens if t not in p], [t for t in tokens if t not in q]
    p_share = p_tail / (len(p_unseen) + 1)  # +1: the rest of the vocabulary keeps a share too
    q_share = q_tail / (len(q_unseen) + 1)
    kl = 0.0
    for t in tokens:
        pt, qt = p.get(t, p_share), q.get(t, q_share)
        kl += pt * math.log(max(pt, _EPS) / max(qt, _EPS))
    kl += p_share * math.log(max(p_share, _EPS) / max(q_share, _EPS))  # the rest of the vocabulary
    return max(0.0, kl)


def compare_sequences(reference: Sequence[Position], candidate: Sequence[Position]) -> Comparison:
    kls, matched = [], 0
    for r, c in zip(reference, candidate, strict=False):
        kls.append(topk_kl(r.top, c.top))
        if r.token != c.token:
            break  # the prefixes differ from here on
        matched += 1
    compared = len(kls)
    return Comparison(
        compared, matched, matched / compared if compared else 0.0, sum(kls) / compared if compared else 0.0
    )


def aggregate(comparisons: Sequence[Comparison]) -> Comparison:
    """Pool many prompts: every compared position counts once."""
    compared = sum(c.compared for c in comparisons)
    matched = sum(c.matched for c in comparisons)
    kl = sum(c.mean_kl * c.compared for c in comparisons)
    return Comparison(
        compared, matched, matched / compared if compared else 0.0, kl / compared if compared else 0.0
    )


def within_noise(
    candidate: Comparison,
    noise: Comparison,
    kl_ratio: float = 3.0,
    agree_margin: float = 0.02,
    kl_floor: float = 0.005,
) -> bool:
    """Pass if the candidate differs from bf16 about as much as bf16 differs from a re-run of itself
    (Inference Engineering §5.1.3: "indistinguishable from noise")."""
    kl_ok = candidate.mean_kl <= max(noise.mean_kl * kl_ratio, kl_floor)
    agree_ok = candidate.top1_agree >= noise.top1_agree - agree_margin
    return kl_ok and agree_ok
