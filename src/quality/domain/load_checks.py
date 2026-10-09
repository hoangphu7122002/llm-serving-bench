"""Quality of the answers a load test streamed (pure: rows in, numbers / markdown out).

Load tests save every answer (levels/<level>.answers.parquet) and a greedy canary prompt sent every few
seconds (levels/<level>.canary.jsonl). From them, per config × level (× class):

    valid %        status ok, non-empty, no U+FFFD (a broken UTF-8 / detokenizer sign)
    repetitive %   degenerate loops (quality.domain.tasks.repetitive)
    agree %        prompts sent to both this config and the reference (same prompt_sha): share of answers
                   with ROUGE-L >= 0.8 vs the reference's answer
    divergence     median index of the first word where the answer leaves the reference's
    canary %       share of canary answers equal to the most common one (greedy: should be 100 %)

Agreement is only meaningful with greedy sampling (temperature 0) on both sides.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass

from quality.domain.score import AGREE_ROUGE
from quality.domain.tasks import first_divergence, repetitive, rouge_l

REPLACEMENT_CHAR = "�"
_PROBE = re.compile(r"^(?P<variant>.+)_C=(?P<c>\d+)$")


def is_valid(row: dict) -> bool:
    answer = row.get("answer") or ""
    return row.get("status", "ok") == "ok" and bool(answer.strip()) and REPLACEMENT_CHAR not in answer


def _pct(hits: int, n: int) -> float:
    return 100 * hits / n if n else float("nan")


def valid_pct(rows: list[dict]) -> float:
    return _pct(sum(is_valid(r) for r in rows), len(rows))


def repetitive_pct(rows: list[dict]) -> float:
    return _pct(sum(repetitive(r.get("answer") or "") for r in rows), len(rows))


def answers_by_prompt(rows: list[dict]) -> dict[str, str]:
    """prompt_sha → the first valid answer for it (a prompt may be sent more than once)."""
    out: dict[str, str] = {}
    for r in rows:
        sha = r.get("prompt_sha") or ""
        if sha and sha not in out and is_valid(r):
            out[sha] = r["answer"]
    return out


@dataclass(frozen=True)
class Agreement:
    pairs: int  # prompts answered (validly) by both
    agree_pct: float  # share of pairs with ROUGE-L >= AGREE_ROUGE
    divergence: float  # median first diverging word


def agreement(rows: list[dict], reference: dict[str, str]) -> Agreement:
    mine = answers_by_prompt(rows)
    shared = [sha for sha in mine if sha in reference]
    if not shared:
        return Agreement(0, float("nan"), float("nan"))
    agree = sum(rouge_l(mine[s], reference[s]) >= AGREE_ROUGE for s in shared)
    div = statistics.median(first_divergence(mine[s], reference[s]) for s in shared)
    return Agreement(len(shared), _pct(agree, len(shared)), float(div))


def canary_identical_pct(canary: list[dict]) -> float:
    """Share of canary answers equal to the most common one (failed requests count as different)."""
    if not canary:
        return float("nan")
    answers = [(c.get("answer") or "") if c.get("status", "ok") == "ok" else None for c in canary]
    counts = Counter(a for a in answers if a is not None)
    top = counts.most_common(1)[0][1] if counts else 0
    return _pct(top, len(canary))


def parse_label(label: str, run_name: str) -> tuple[str, str]:
    """File stem → (config, level): `fp8_C=8` → (fp8, C=8) · `U=12` → (<run_name>, U=12)."""
    if m := _PROBE.match(label):
        return m["variant"], f"C={m['c']}"
    return run_name, label  # capacity layout (U=<u>) or anything else: one config per run directory


def level_order(level: str) -> tuple[str, int]:
    key, _, num = level.partition("=")
    return (key, int(num)) if num.isdigit() else (level, 0)


@dataclass(frozen=True)
class Level:
    config: str
    level: str  # C=<c> or U=<u>
    rows: list[dict]
    canary: list[dict]

    @property
    def label(self) -> str:
        return f"{self.config}/{self.level}"


def is_reference(lv: Level, reference: str | None) -> bool:
    return bool(reference) and reference in (lv.config, lv.level, lv.label, f"{lv.config}_{lv.level}")


def summarize(levels: list[Level], reference: str | None = None) -> list[dict]:
    """One row per config × level × class (class "all" first, carrying the canary), sorted."""
    ref_rows = [r for lv in levels if is_reference(lv, reference) for r in lv.rows]
    ref_answers = answers_by_prompt(ref_rows) if reference else {}
    out = []
    for lv in sorted(levels, key=lambda x: (x.config, level_order(x.level))):
        classes = sorted({r.get("klass") or "" for r in lv.rows} - {""})
        for klass in ["all", *classes]:
            rows = lv.rows if klass == "all" else [r for r in lv.rows if r.get("klass") == klass]
            is_ref = is_reference(lv, reference)
            agr = agreement(rows, ref_answers) if reference and not is_ref else None
            out.append(
                {
                    "config": lv.config,
                    "level": lv.level,
                    "klass": klass,
                    "n": len(rows),
                    "valid_pct": valid_pct(rows),
                    "repetitive_pct": repetitive_pct(rows),
                    "agree_pct": agr.agree_pct if agr else float("nan"),
                    "divergence": agr.divergence if agr else float("nan"),
                    "pairs": agr.pairs if agr else 0,
                    "is_reference": is_ref,
                    "canary_pct": canary_identical_pct(lv.canary) if klass == "all" else float("nan"),
                    "canary_n": len(lv.canary) if klass == "all" else 0,
                }
            )
    return out


def _fmt(x: float, digits: int = 1) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def markdown(rows: list[dict], reference: str | None = None) -> str:
    head = (
        "| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs "
        "| canary identical % | n |\n|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:
        agree = "ref" if r["is_reference"] else _fmt(r["agree_pct"])
        div = "ref" if r["is_reference"] else _fmt(r["divergence"], 0)
        canary = f"{_fmt(r['canary_pct'])} ({r['canary_n']})" if r["canary_n"] else "—"
        pairs = "—" if r["is_reference"] else r["pairs"]
        lines.append(
            f"| {r['config']} | {r['level']} | {r['klass']} | {_fmt(r['valid_pct'])} "
            f"| {_fmt(r['repetitive_pct'])} | {agree} | {div} | {pairs} "
            f"| {canary} | {r['n']} |"
        )
    note = (
        f"\nReference: `{reference}` (agree % = ROUGE-L >= {AGREE_ROUGE} on the same prompt_sha).\n"
        if reference
        else "\nNo reference given (`--reference <variant or level>`): agreement not computed.\n"
    )
    return head + "\n".join(lines) + "\n" + note
