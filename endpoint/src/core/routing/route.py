"""Which pool serves a model name."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelRoute:
    """A model with `pool_long` is split by prompt length: long prompts get their own replicas."""

    model: str
    pool_short: str
    pool_long: str | None = None
    long_threshold_tokens: int = 3000
