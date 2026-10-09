"""Load-test answer checks on hand-made rows."""

import math

from quality.domain.load_checks import (
    Level,
    agreement,
    answers_by_prompt,
    canary_identical_pct,
    is_valid,
    markdown,
    parse_label,
    repetitive_pct,
    summarize,
    valid_pct,
)

LOOP = " ".join(["the cat sat down"] * 10)


def row(sha, answer, klass="chat", status="ok"):
    return {"prompt_sha": sha, "answer": answer, "klass": klass, "status": status}


def test_valid_needs_ok_status_text_and_no_replacement_char():
    assert is_valid(row("a", "hello"))
    assert not is_valid(row("a", "hello", status="error"))
    assert not is_valid(row("a", "  "))
    assert not is_valid(row("a", "bro�ken"))
    assert valid_pct([row("a", "x"), row("b", ""), row("c", "y"), row("d", "z", status="timeout")]) == 50


def test_repetitive_share_counts_loops():
    assert repetitive_pct([row("a", LOOP), row("b", "a normal short answer")]) == 50
    assert math.isnan(repetitive_pct([]))


def test_answers_by_prompt_keeps_the_first_valid_answer():
    rows = [row("a", "", status="error"), row("a", "first"), row("a", "second"), row("", "no sha")]
    assert answers_by_prompt(rows) == {"a": "first"}


def test_agreement_pairs_on_prompt_sha_only():
    ref = {"a": "one two three four", "b": "alpha beta gamma delta", "z": "never sent"}
    rows = [row("a", "one two three four"), row("b", "alpha other words here"), row("c", "unpaired")]
    agr = agreement(rows, ref)
    assert agr.pairs == 2 and agr.agree_pct == 50
    assert agr.divergence == (4 + 1) / 2  # identical → len 4; second leaves at word 1
    none = agreement([row("q", "x")], ref)
    assert none.pairs == 0 and math.isnan(none.agree_pct)


def test_canary_identical_is_the_share_of_the_most_common_answer():
    same = [{"status": "ok", "answer": "blue"}] * 3
    assert canary_identical_pct(same) == 100
    assert canary_identical_pct([*same, {"status": "ok", "answer": "red"}]) == 75
    assert canary_identical_pct([*same, {"status": "error", "answer": "blue"}]) == 75
    assert math.isnan(canary_identical_pct([]))


def test_labels_map_to_config_and_level():
    assert parse_label("fp8_C=8", "probe") == ("fp8", "C=8")
    assert parse_label("fi_chunk_C=16", "probe") == ("fi_chunk", "C=16")
    assert parse_label("U=12", "capacity/run1") == ("capacity/run1", "U=12")


def test_summarize_rows_per_config_level_class_with_reference():
    ref_rows = [row("a", "same answer here", "chat"), row("b", "code answer x", "code")]
    cand_rows = [row("a", "same answer here", "chat"), row("b", "different thing", "code")]
    canary = [{"status": "ok", "answer": "k"}, {"status": "ok", "answer": "k"}]
    levels = [
        Level("fp8", "C=8", cand_rows, canary),
        Level("base", "C=8", ref_rows, []),
        Level("fp8", "C=2", cand_rows, []),
    ]
    out = summarize(levels, reference="base")
    assert [(r["config"], r["level"], r["klass"]) for r in out][:3] == [
        ("base", "C=8", "all"),
        ("base", "C=8", "chat"),
        ("base", "C=8", "code"),
    ]
    assert [r["level"] for r in out if r["config"] == "fp8" and r["klass"] == "all"] == ["C=2", "C=8"]
    fp8 = {(r["level"], r["klass"]): r for r in out if r["config"] == "fp8"}
    assert fp8[("C=8", "all")]["agree_pct"] == 50 and fp8[("C=8", "all")]["canary_pct"] == 100
    assert fp8[("C=8", "chat")]["agree_pct"] == 100 and fp8[("C=8", "code")]["agree_pct"] == 0
    assert math.isnan(fp8[("C=8", "chat")]["canary_pct"])  # the canary belongs to the level, not a class
    assert all(r["is_reference"] for r in out if r["config"] == "base")
    md = markdown(out, "base")
    assert "| fp8 | C=8 | all | 100.0 | 0.0 | 50.0 |" in md
    assert "| base | C=8 | all | 100.0 | 0.0 | ref |" in md


def test_a_level_label_can_be_the_reference():
    levels = [Level("run", "U=1", [row("a", "x y z")], []), Level("run", "U=8", [row("a", "x y q")], [])]
    out = {r["level"]: r for r in summarize(levels, reference="U=1") if r["klass"] == "all"}
    assert out["U=1"]["is_reference"] and out["U=8"]["pairs"] == 1
    no_ref = summarize(levels)
    assert all(math.isnan(r["agree_pct"]) for r in no_ref)
    assert "agreement not computed" in markdown(no_ref)
