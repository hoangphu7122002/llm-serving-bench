"""Workload spec: what simulated users send, and how long they think between turns.

One schema for controlled synthetic workloads (fixed lengths) and trace-derived ones.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import yaml

_Z90 = 1.2815515655446004  # standard-normal 90th percentile
WORDS_PER_TOKEN = 0.75  # English rule of thumb


def _lognormal(rng: random.Random, median: float, p90: float) -> float:
    return rng.lognormvariate(math.log(median), math.log(p90 / median) / _Z90)


@dataclass(frozen=True)
class Length:
    """A token-length distribution: fixed, or lognormal given its median and p90, clipped to [min, max]."""

    median: float
    p90: float | None = None  # None → fixed at `median`
    min: int = 1
    max: int = 1_000_000

    @classmethod
    def fixed(cls, value: int) -> Length:
        return cls(median=value)

    @classmethod
    def lognormal(cls, median: float, p90: float, min: int = 1, max: int = 1_000_000) -> Length:
        return cls(median=median, p90=p90, min=min, max=max)

    def sample(self, rng: random.Random) -> int:
        if self.p90 is None:
            return int(self.median)
        x = _lognormal(rng, self.median, self.p90)
        return int(min(max(round(x), self.min), self.max))


def _length(value: int | dict) -> Length:
    return Length.fixed(value) if isinstance(value, int) else Length.lognormal(**value)


@dataclass(frozen=True)
class RequestClass:
    name: str
    share: float  # fraction of sessions in this class
    first_tok: Length  # new tokens in the first user message (e.g. a pasted document for RAG)
    followup_tok: Length  # new tokens in each later user message
    out_tok: Length  # answer length
    turns: Length | None = None  # per-class override of the spec's turns (e.g. rag / code: single requests)


@dataclass(frozen=True)
class ThinkTime:
    """Z = read the answer + type the next message + pause (not present in any trace, so modelled)."""

    read_wpm: float = 250
    type_wpm: float = 40
    pause_s: float = 0
    type_cap_s: float = 60  # long messages (documents, code) are pasted, not typed
    fixed_s: float | None = None  # controlled experiments: constant Z, ignores the model above
    median_s: float | None = None  # trace-fitted: lognormal Z from median and p90, ignores the model above
    p90_s: float | None = None
    # truncation (redraw above it): the traces count a gap > max_s as a new visit, not a think time, so an
    # untruncated lognormal has a far larger mean (532 s vs 351.5 s for the s6 fit); Little needs the mean
    max_s: float | None = None

    def __post_init__(self) -> None:
        if (self.median_s is None) != (self.p90_s is None):
            raise ValueError("think: median_s and p90_s must be given together")

    def seconds(self, out_tok: int, next_tok: int, rng: random.Random | None = None) -> float:
        if self.fixed_s is not None:
            return self.fixed_s
        if self.median_s is not None and self.p90_s is not None:
            if rng is None:
                raise ValueError("lognormal think time needs an rng")
            while True:
                z = _lognormal(rng, self.median_s, self.p90_s)
                if self.max_s is None or z <= self.max_s:
                    return z
        read = out_tok * WORDS_PER_TOKEN / self.read_wpm * 60
        typing = min(next_tok * WORDS_PER_TOKEN / self.type_wpm * 60, self.type_cap_s)
        return read + typing + self.pause_s


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    classes: tuple[RequestClass, ...]
    turns: Length
    think: ThinkTime

    @classmethod
    def from_yaml(cls, text: str) -> WorkloadSpec:
        cfg = yaml.safe_load(text)
        classes = tuple(
            RequestClass(
                name=name,
                share=c["share"],
                first_tok=_length(c["first_tok"]),
                followup_tok=_length(c.get("followup_tok", c["first_tok"])),
                out_tok=_length(c["out_tok"]),
                turns=_length(c["turns"]) if "turns" in c else None,
            )
            for name, c in cfg["classes"].items()
        )
        if not math.isclose(sum(c.share for c in classes), 1.0, abs_tol=1e-6):
            raise ValueError(f"class shares must add up to 1, got {sum(c.share for c in classes):.3f}")
        return cls(cfg["name"], classes, _length(cfg["turns"]), ThinkTime(**cfg.get("think", {})))
