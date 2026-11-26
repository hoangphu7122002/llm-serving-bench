"""Tier-3 quality check: GSM8K grade-school math, scored by exact match on the final number.

Run only for the final configuration and the bf16 baseline (roadmap §2). Zero-shot with greedy decoding,
so the score reflects the weights rather than sampling luck.
"""

from __future__ import annotations

import re

_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def _normalize(raw: str) -> str:
    s = raw.replace("$", "").replace(",", "")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def extract_answer(text: str) -> str | None:
    """The number after '####' if present, else the last number in the text."""
    if "####" in text:
        m = _NUM.search(text.split("####", 1)[1])
        if m:
            return _normalize(m.group())
    nums = _NUM.findall(text)
    return _normalize(nums[-1]) if nums else None


def gold_answer(dataset_answer: str) -> str:
    return _normalize(dataset_answer.split("####")[-1].strip())


def is_correct(model_output: str, gold: str) -> bool:
    return extract_answer(model_output) == gold


def prompt_for(question: str) -> str:
    return (
        f"{question}\n\nSolve the problem step by step. "
        "At the end, write the final numeric answer on its own line after '#### '."
    )
