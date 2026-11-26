"""Held-out split of the prompt corpus: ~10 % of every class is kept for quality checks, never used as load.

The split is a pure function of the text (sha1), so every machine and every run sees the same two parts
without storing an index; the HF data tag fixes the texts themselves.
"""

from __future__ import annotations

import hashlib

EVAL_EVERY = 10  # 1 text in 10 is held out


def is_held_out(text: str) -> bool:
    return int(hashlib.sha1(text.encode()).hexdigest(), 16) % EVAL_EVERY == 0


def split(texts: list[str], part: str | None) -> list[str]:
    """part: None (all), "load" (prompts for load tests) or "eval" (held out for quality checks)."""
    if part is None:
        return texts
    if part not in ("load", "eval"):
        raise ValueError(f"part must be load / eval / None, got {part!r}")
    return [t for t in texts if is_held_out(t) == (part == "eval")]
