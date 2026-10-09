"""Score the raw answers of the quality pack per engine label (pure: tasks + rows in, numbers / markdown out).

    rows = what quality.adapters.pack wrote for one engine: {id, kind, klass, lm | answer | error}
    score_label(tasks, rows, ref_rows) → one dict of metrics (see METRICS)
    score_all(tasks, {label: rows}, reference) → {label: metrics}, the reference first
    markdown(scores, reference) → one table + a delta-vs-reference line per label

A failed task (row with "error") counts as a miss in every rate; `errors` counts them.
"""

from __future__ import annotations

import math
import statistics

from quality.domain.tasks import (
    Task,
    code_block_valid,
    code_line_exact,
    code_line_valid,
    first_divergence,
    needle_found,
    perplexity,
    quoted,
    repetitive,
    rouge_l,
)

CLASSES = ("chat", "rag", "code")
AGREE_ROUGE = 0.8  # a chat answer "agrees" with the reference at ROUGE-L ≥ this
SUFFIX = {"pt": " pt", "%": " %", "n": ""}

# (key, column header, delta unit: "pt" = difference of %, "%" = relative change, "n" = difference of counts)
METRICS: dict[str, list[tuple[str, str, str]]] = {
    "chat": [
        ("chat_acc", "acc %", "pt"),
        ("chat_ppl", "PPL", "%"),
        ("chat_agree", "agree %", "pt"),
        ("chat_div", "div (words)", "n"),
    ],
    "rag": [
        ("rag_acc", "acc %", "pt"),
        ("rag_ppl", "PPL", "%"),
        ("needle", "needle %", "pt"),
        ("quote", "quote %", "pt"),
    ],
    "code": [
        ("code_acc", "acc %", "pt"),
        ("code_ppl", "PPL", "%"),
        ("line_exact", "line exact %", "pt"),
        ("line_valid", "line valid %", "pt"),
        ("instr_valid", "instr valid %", "pt"),
    ],
    "all": [("repetitive", "repetitive %", "pt"), ("errors", "errors", "n")],
}


def _pct(hits: int, n: int) -> float:
    return 100 * hits / n if n else float("nan")


def score_label(tasks: dict[str, Task], rows: list[dict], ref_rows: list[dict] | None = None) -> dict:
    unknown = [r["id"] for r in rows if r["id"] not in tasks]
    if unknown:
        raise ValueError(f"{len(unknown)} answers match no task (other corpus / n / seed?): {unknown[0]}")
    by_kind: dict[str, list[dict]] = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r)
    out: dict = {}

    for klass in CLASSES:
        stats = [r["lm"] for r in by_kind.get("lm", []) if r["klass"] == klass and "lm" in r]
        n, hits = sum(s["n"] for s in stats), sum(s["hits"] for s in stats)
        out[f"{klass}_acc"] = _pct(hits, n)
        out[f"{klass}_ppl"] = perplexity(n, sum(s["sum_logprob"] for s in stats))
        out[f"{klass}_tokens"] = n

    chat = by_kind.get("chat", [])
    ref = {r["id"]: r["answer"] for r in ref_rows or [] if "answer" in r}
    pairs = [(r.get("answer"), ref[r["id"]]) for r in chat if r["id"] in ref]
    out["chat_agree"] = _pct(
        sum(a is not None and rouge_l(a, b) >= AGREE_ROUGE for a, b in pairs), len(pairs)
    )
    divs = [first_divergence(a, b) if a is not None else 0 for a, b in pairs]
    out["chat_div"] = statistics.median(divs) if divs else float("nan")

    rated = {
        "needle": ("needle", lambda t, a: needle_found(a, t.truth)),
        "quote": ("quote", lambda t, a: quoted(a, t.truth)),
        "line_exact": ("code_line", lambda t, a: code_line_exact(a, t.truth)),
        "line_valid": ("code_line", lambda t, a: code_line_valid(a, t.extra["src"], t.extra["k"])),
        "instr_valid": ("code_instr", lambda t, a: code_block_valid(a)),
    }
    for key, (kind, ok) in rated.items():
        kind_rows = by_kind.get(kind, [])
        out[key] = _pct(
            sum("answer" in r and ok(tasks[r["id"]], r["answer"]) for r in kind_rows), len(kind_rows)
        )

    answers = [r for r in rows if "answer" in r]
    out["repetitive"] = _pct(sum(repetitive(r["answer"]) for r in answers), len(answers))
    out["errors"] = sum("error" in r for r in rows)
    out["n_rows"] = len(rows)
    return out


def score_all(tasks: list[Task], runs: dict[str, list[dict]], reference: str) -> dict[str, dict]:
    if reference not in runs:
        raise ValueError(f"reference label {reference!r} not among {sorted(runs)}")
    by_id = {t.id: t for t in tasks}
    labels = [reference] + sorted(k for k in runs if k != reference)
    return {label: score_label(by_id, runs[label], runs[reference]) for label in labels}


def delta(value: float, ref: float, unit: str) -> float:
    if unit == "%":
        return 100 * (value / ref - 1) if ref else float("nan")
    return value - ref


def _fmt(x: float) -> str:
    if isinstance(x, int):
        return str(x)
    return "–" if math.isnan(x) else f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"


def markdown(scores: dict[str, dict], reference: str) -> str:
    cols = [(group, key, head, unit) for group, items in METRICS.items() for key, head, unit in items]
    header = "| label | " + " | ".join(f"{g} {h}" if g != "all" else h for g, _, h, _ in cols) + " |"
    lines = [header, "|" + "---|" * (len(cols) + 1)]
    for label, s in scores.items():
        lines.append(f"| {label} | " + " | ".join(_fmt(s[k]) for _, k, _, _ in cols) + " |")
    lines.append("")
    ref = scores[reference]
    for label, s in scores.items():
        if label == reference:
            continue
        parts = []
        for g, k, h, unit in cols:
            d = delta(s[k], ref[k], unit)
            name = f"{g} {h}" if g != "all" else h
            parts.append(f"{name} {'–' if math.isnan(d) else f'{d:+.1f}'}{SUFFIX[unit]}")
        lines.append(f"- **{label}** vs {reference}: " + " · ".join(parts))
    return "\n".join(lines) + "\n"
