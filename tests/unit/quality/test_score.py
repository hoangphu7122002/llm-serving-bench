"""Aggregation of raw quality-pack answers into one row of metrics per engine label."""

import math

import pytest

from quality.domain.score import delta, markdown, score_all, score_label
from quality.domain.tasks import Task

SRC = "def f(x):\n    y = x + 1\n    return y\n"
TASKS = [
    Task("lm", "chat", "lm-chat-0", "p"),
    Task("lm", "chat", "lm-chat-1", "p"),
    Task("lm", "rag", "lm-rag-0", "p"),
    Task("chat", "chat", "chat-0", "p"),
    Task("chat", "chat", "chat-1", "p"),
    Task("needle", "rag", "needle-0", "p", truth="K3-456"),
    Task("needle", "rag", "needle-1", "p", truth="B2-111"),
    Task("quote", "rag", "quote-0", "p", truth="The bridge was completed in 1932 after nine years."),
    Task("code_line", "code", "code-line-0", "p", truth="    y = x + 1", extra={"k": 1, "src": SRC}),
    Task("code_instr", "code", "code-instr-0", "p"),
]
BY_ID = {t.id: t for t in TASKS}
CHAT_A = "Paris is the capital of France and its largest city by far"
REF = [
    {"id": "lm-chat-0", "kind": "lm", "klass": "chat", "lm": {"n": 10, "sum_logprob": -5.0, "hits": 8}},
    {"id": "lm-chat-1", "kind": "lm", "klass": "chat", "lm": {"n": 10, "sum_logprob": -5.0, "hits": 6}},
    {"id": "lm-rag-0", "kind": "lm", "klass": "rag", "lm": {"n": 4, "sum_logprob": 0.0, "hits": 4}},
    {"id": "chat-0", "kind": "chat", "klass": "chat", "answer": CHAT_A},
    {"id": "chat-1", "kind": "chat", "klass": "chat", "answer": "one two three four"},
    {"id": "needle-0", "kind": "needle", "klass": "rag", "answer": "K3-456"},
    {"id": "needle-1", "kind": "needle", "klass": "rag", "answer": "B2-111"},
    {
        "id": "quote-0",
        "kind": "quote",
        "klass": "rag",
        "answer": "The bridge was completed in 1932 after nine years.",
    },
    {"id": "code-line-0", "kind": "code_line", "klass": "code", "answer": "    y = x + 1"},
    {"id": "code-instr-0", "kind": "code_instr", "klass": "code", "answer": "```python\nx = 1\n```"},
]
CAND = [
    {**REF[0], "lm": {"n": 10, "sum_logprob": -6.0, "hits": 7}},
    REF[1],
    REF[2],
    {**REF[3], "answer": CHAT_A.replace("largest", "biggest")},  # ROUGE-L 0.92: agrees, diverges at 8
    {**REF[4], "answer": "five six seven eight"},  # disagrees at word 0
    REF[5],
    {"id": "needle-1", "kind": "needle", "klass": "rag", "error": "ReadTimeout: "},
    {**REF[7], "answer": "The bridge was completed."},
    {**REF[8], "answer": "    y = = 1"},
    {**REF[9], "answer": "go " * 20},
]


def test_reference_scores_perfectly_against_itself():
    s = score_label(BY_ID, REF, REF)
    assert s["chat_acc"] == 70.0 and math.isclose(s["chat_ppl"], math.exp(0.5)) and s["chat_tokens"] == 20
    assert s["rag_acc"] == 100.0 and s["rag_ppl"] == 1.0
    assert math.isnan(s["code_acc"]) and math.isnan(s["code_ppl"])  # no code lm task here
    assert s["chat_agree"] == 100.0 and s["needle"] == 100.0 and s["quote"] == 100.0
    assert s["line_exact"] == 100.0 and s["line_valid"] == 100.0 and s["instr_valid"] == 100.0
    assert s["repetitive"] == 0.0 and s["errors"] == 0


def test_candidate_misses_errors_and_loops_are_counted():
    s = score_label(BY_ID, CAND, REF)
    assert s["chat_acc"] == 65.0 and math.isclose(s["chat_ppl"], math.exp(11 / 20))
    assert s["chat_agree"] == 50.0 and s["chat_div"] == (8 + 0) / 2
    assert s["needle"] == 50.0  # the failed request counts as a miss
    assert s["quote"] == 0.0 and s["line_exact"] == 0.0 and s["line_valid"] == 0.0
    assert s["instr_valid"] == 0.0  # "go go go …" is a loop and not Python
    assert s["errors"] == 1 and s["repetitive"] == pytest.approx(100 / 6)  # 6 generated answers


def test_answers_from_another_task_set_are_rejected():
    with pytest.raises(ValueError, match="match no task"):
        score_label(BY_ID, [{"id": "needle-99", "kind": "needle", "klass": "rag", "answer": "x"}])


def test_score_all_puts_the_reference_first_and_markdown_shows_deltas():
    scores = score_all(TASKS, {"fp8": CAND, "bf16": REF}, "bf16")
    assert list(scores) == ["bf16", "fp8"]
    md = markdown(scores, "bf16")
    rows = [line for line in md.splitlines() if line.startswith("| ")]
    assert rows[0].startswith("| label | chat acc %") and rows[1].startswith("| bf16 |")
    assert "**fp8** vs bf16" in md and "rag needle % -50.0 pt" in md and "chat acc % -5.0 pt" in md
    with pytest.raises(ValueError):
        score_all(TASKS, {"fp8": CAND}, "bf16")


def test_delta_is_points_for_rates_and_relative_for_perplexity():
    assert delta(95.0, 97.0, "pt") == -2.0
    assert delta(10.3, 10.0, "%") == pytest.approx(3.0)


def _row(**over):
    base = {f"{k}_acc": 60.0 for k in ("chat", "rag", "code")}
    base |= {f"{k}_ppl": 5.0 for k in ("chat", "rag", "code")}
    base |= {"chat_agree": 100.0, "needle": 90.0, "quote": 80.0, "line_exact": 50.0}
    base |= {"line_valid": 90.0, "instr_valid": 95.0}
    return base | over


def test_gate_passes_a_candidate_inside_every_threshold():
    from quality.domain.score import passes_gate

    scores = {"bf16": _row(), "fp8": _row(chat_acc=59.2, rag_ppl=5.14, chat_agree=61.0, needle=88.0)}
    ok, reasons = passes_gate(scores, "fp8", "bf16")
    assert ok and reasons == ["chat_agree 61.0 (info only: exact-text sameness, not quality)"]
    assert passes_gate(scores, "bf16", "bf16") == (True, ["reference"])


def test_gate_fails_with_one_reason_per_broken_threshold():
    from quality.domain.score import passes_gate

    scores = {"bf16": _row(), "int4": _row(chat_acc=58.5, code_ppl=5.2, chat_agree=40.0, quote=76.0)}
    ok, reasons = passes_gate(scores, "int4", "bf16")
    assert not ok
    assert [r.split()[0] for r in reasons] == ["chat_acc", "code_ppl", "quote", "chat_agree"]
    assert "info only" in reasons[-1]  # chat_agree is reported, never a failure


def test_gate_widens_a_tolerance_where_the_noise_floor_is_already_worse():
    from quality.domain.score import gate_all, passes_gate

    # the harmless bf16 variant itself drops 4 pt of needle and agrees on only 55 % of chat answers
    scores = {
        "bf16": _row(),
        "bf16-noise": _row(needle=86.0, chat_agree=55.0, chat_ppl=5.25),
        "fp8": _row(needle=86.5, chat_agree=57.0, chat_ppl=5.2),
    }
    assert not passes_gate(scores, "fp8", "bf16")[0]  # without the floor: needle and ppl fail
    ok, reasons = passes_gate(scores, "fp8", "bf16", noise="bf16-noise")
    assert ok and any("needle tolerance widened" in r for r in reasons)
    gates = gate_all(scores, "bf16", noise="bf16-noise")
    assert gates["fp8"]["pass"] and gates["bf16"]["pass"]
    assert not gates["bf16-noise"]["pass"]  # judged on the plain thresholds: it shows how noisy they are


def test_gate_skips_metrics_that_were_not_measured():
    from quality.domain.score import passes_gate

    scores = {"bf16": _row(code_acc=math.nan), "int4": _row(code_acc=10.0, needle=math.nan)}
    ok, reasons = passes_gate(scores, "int4", "bf16")
    assert ok and "code_acc not measured" in reasons and "needle not measured" in reasons


def test_gate_is_invalid_when_the_reference_or_the_candidate_mostly_failed():
    from quality.domain.score import passes_gate

    ok = {"errors": 0, "n_rows": 400}
    scores = {"bf16": {**ok, "errors": 353}, "fp8": dict(ok)}  # session #4: the bf16 engine OOMed
    passed, reasons = passes_gate(scores, "fp8", "bf16")
    assert not passed and "reference bf16 invalid" in reasons[0]
    assert not passes_gate(scores, "bf16", "bf16")[0]
    scores = {"bf16": dict(ok), "fp8": {**ok, "errors": 40}}
    assert "fp8 invalid" in passes_gate(scores, "fp8", "bf16")[1][0]


def test_chat_agree_never_fails_a_label():
    """Session #4c: FP8 agreed on 12 % of greedy chat answers (bf16-noise 68 %) with acc / PPL ≈ bf16."""
    from quality.domain.score import passes_gate

    scores = {"bf16": _row(), "fp8": _row(chat_agree=12.0)}
    ok, reasons = passes_gate(scores, "fp8", "bf16")
    assert ok and reasons == ["chat_agree 12.0 (info only: exact-text sameness, not quality)"]


def test_a_task_rate_may_drop_by_one_sampling_error():
    """n = 50 tasks at 84 %: the difference of two such rates has an SE of ~7.3 pt → −4 pt passes, −8 pt not."""
    from quality.domain.score import passes_gate

    ref = _row(line_valid=84.0, line_valid_n=50)
    ok, reasons = passes_gate({"bf16": ref, "fp8": _row(line_valid=80.0)}, "fp8", "bf16")
    assert ok and any("line_valid tolerance widened" in r for r in reasons)
    assert not passes_gate({"bf16": ref, "fp8": _row(line_valid=76.0)}, "fp8", "bf16")[0]
    no_n = _row(line_valid=84.0)  # scores written before `<metric>_n` existed: the plain threshold
    assert not passes_gate({"bf16": no_n, "fp8": _row(line_valid=80.0)}, "fp8", "bf16")[0]
