"""Score the raw answers of the quality pack per engine label (pure: tasks + rows in, numbers / markdown out).

    rows = what quality.adapters.pack wrote for one engine: {id, kind, klass, lm | answer | error}
    score_label(tasks, rows, ref_rows) → one dict of metrics (see METRICS)
    score_all(tasks, {label: rows}, reference) → {label: metrics}, the reference first
    markdown(scores, reference) → one table + a delta-vs-reference line per label
    passes_gate(scores, label, reference, noise) → (ok, reasons): the thresholds of docs/ops/quality-pack.md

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
        out[f"{key}_n"] = len(kind_rows)  # tasks behind the rate: its sampling error (gate)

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


# Gate (docs/ops/quality-pack.md "Thresholds"): (metric, kind, tolerance) vs the reference.
#   "drop"  rate in %, candidate ≥ reference − tolerance points
#   "ppl"   perplexity, candidate ≤ reference × (1 + tolerance)
#   "floor" rate in %, candidate ≥ tolerance (absolute)
#   "info"  reported, never fails: chat_agree = exact greedy text vs the reference; any change of numerics
#           (bf16-noise: 68 %, FP8: 12 % with acc / PPL ≈ bf16 — note 07) rewrites a long answer after one
#           token, so it measures sameness, not quality
# A "drop" on a task rate also allows one standard error of the DIFFERENCE of two rates each measured on n
# tasks, 100·√(2p(1−p)/n) (n = `<metric>_n`): with n = 50–100 a 2–4 task difference is noise, not a loss.
GATE: list[tuple[str, str, float]] = [
    *[(f"{k}_acc", "drop", 1.0) for k in CLASSES],
    *[(f"{k}_ppl", "ppl", 0.03) for k in CLASSES],
    ("chat_agree", "info", 60.0),
    ("needle", "drop", 2.0),
    ("quote", "drop", 3.0),
    ("line_exact", "drop", 3.0),
    ("line_valid", "drop", 2.0),
    ("instr_valid", "drop", 2.0),
]


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


MAX_ERROR_SHARE = 0.05  # more failed tasks than this: the label's numbers are not a measurement


def _error_share(s: dict) -> float:
    return s.get("errors", 0) / s["n_rows"] if s.get("n_rows") else 0.0


def _sampling_se(pct: float, n) -> float:
    """One standard error, in points, of the difference of two rates near `pct` % on n tasks each
    (0 when n is unknown)."""
    if not n:
        return 0.0
    p = pct / 100
    return 100 * math.sqrt(2 * p * (1 - p) / n)


def passes_gate(
    scores: dict[str, dict], label: str, reference: str, noise: str | None = None
) -> tuple[bool, list[str]]:
    """Does `label` pass the quality thresholds vs `reference`? Returns (ok, reasons).

    `noise` names a harmless variant of the reference (bf16 with another attention kernel): where IT is
    already worse than a threshold allows, the tolerance widens to its deviation — a candidate is never
    asked to be closer to the reference than the reference is to itself. Metrics that were not measured
    (NaN on either side) are skipped and listed. Reasons: every failed check, then notes."""
    cand, ref = scores[label], scores[reference]
    if _error_share(ref) > MAX_ERROR_SHARE:  # session #4: the bf16 engine OOMed → every candidate "passed"
        return False, [f"reference {reference} invalid: {ref['errors']}/{ref['n_rows']} tasks failed"]
    if label == reference:
        return True, ["reference"]
    if _error_share(cand) > MAX_ERROR_SHARE:
        return False, [f"{label} invalid: {cand['errors']}/{cand['n_rows']} tasks failed"]
    floor = scores.get(noise) if noise and noise != label else None
    fails, notes = [], []
    for key, kind, tol in GATE:
        c, r = cand.get(key), ref.get(key)
        n = floor.get(key) if floor else None
        if _nan(c) or (kind != "floor" and _nan(r)):
            notes.append(f"{key} not measured")
            continue
        if kind == "info":
            notes.append(f"{key} {c:.1f} (info only: exact-text sameness, not quality)")
            continue
        if kind == "drop":  # allowed drop in points: the threshold, the noise floor's own drop, one SE
            allowed = max(tol, r - n) if not _nan(n) else tol
            allowed = max(allowed, _sampling_se(r, ref.get(f"{key}_n")))
            limit, ok = r - allowed, c >= r - allowed
            rule = f"{key} {c:.1f} < {limit:.1f} (ref {r:.1f} − {allowed:.1f} pt)"
        elif kind == "ppl":  # allowed relative rise
            allowed = max(tol, n / r - 1) if not _nan(n) and r else tol
            limit, ok = r * (1 + allowed), c <= r * (1 + allowed)
            rule = f"{key} {c:.3f} > {limit:.3f} (ref {r:.3f} + {100 * allowed:.1f} %)"
        else:  # absolute floor
            allowed = min(tol, n) if not _nan(n) else tol
            limit, ok = allowed, c >= allowed
            rule = f"{key} {c:.1f} < {limit:.1f}"
        if not ok:
            fails.append(rule)
        elif allowed != tol:
            why = f"noise floor {noise} / sampling error" if noise else "sampling error"
            notes.append(f"{key} tolerance widened to {allowed:.1f} pt ({why})")
    return not fails, fails + notes


def gate_all(scores: dict[str, dict], reference: str, noise: str | None = None) -> dict[str, dict]:
    """{label: {"pass": bool, "reasons": [...]}} for every label; the noise label is judged unwidened."""
    out = {}
    for label in scores:
        ok, reasons = passes_gate(scores, label, reference, None if label == noise else noise)
        out[label] = {"pass": ok, "reasons": reasons}
    return out
