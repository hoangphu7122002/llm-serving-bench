"""Quality-pack tasks built from the corpus, and every scorer on hand-made cases."""

import math
import re
from collections import Counter

from fake_corpus import make_corpus

from quality.domain.tasks import (
    build_tasks,
    code_block_valid,
    code_line_exact,
    code_line_valid,
    first_divergence,
    lm_stats,
    needle_found,
    perplexity,
    quoted,
    repetitive,
    rouge_l,
)

CORPUS = make_corpus(30, seed=1)


def test_tasks_are_deterministic_for_a_corpus_and_seed():
    assert build_tasks(CORPUS, 5, 0) == build_tasks(CORPUS, 5, 0)
    assert build_tasks(CORPUS, 5, 0) != build_tasks(CORPUS, 5, 1)


def test_every_kind_is_present_with_unique_ids():
    tasks = build_tasks(CORPUS, 5, 0)
    kinds = Counter(t.kind for t in tasks)
    assert kinds == {"lm": 15, "chat": 5, "needle": 5, "quote": 5, "code_line": 10, "code_instr": 5}
    assert {t.klass for t in tasks if t.kind == "lm"} == {"chat", "rag", "code"}
    assert len({t.id for t in tasks}) == len(tasks)


def test_needle_truth_is_inserted_in_the_document_at_a_sentence_boundary():
    for t in (t for t in build_tasks(CORPUS, 5, 0) if t.kind == "needle"):
        assert re.fullmatch(r"[A-Z]\d-\d{3}", t.truth)
        doc = t.prompt.split("<document>\n", 1)[1].split("\n</document>", 1)[0]
        assert doc.count(f"The secret code is {t.truth}. ") == 1
        i = doc.index("The secret code")
        assert i == 0 or doc[i - 2 : i] == ". "


def test_quote_word_points_at_exactly_one_sentence_of_the_document():
    for t in (t for t in build_tasks(CORPUS, 5, 0) if t.kind == "quote"):
        word = re.search(r'contains the word "(\w+)"', t.prompt).group(1)
        doc = t.prompt.split("<document>\n", 1)[1].split("\n</document>", 1)[0]
        assert len(re.findall(rf"\b{word}\b", doc)) == 1
        assert word in t.truth and t.truth in doc and 60 <= len(t.truth) <= 220


def test_code_line_truth_is_the_next_line_of_the_file():
    for t in (t for t in build_tasks(CORPUS, 5, 0) if t.kind == "code_line"):
        lines = t.extra["src"].splitlines()
        assert t.prompt == "\n".join(lines[: t.extra["k"]]) + "\n" and t.truth == lines[t.extra["k"]]


def test_missing_classes_give_no_tasks_instead_of_failing():
    tasks = build_tasks({"chat": CORPUS["chat"]}, 3, 0)
    assert Counter(t.kind for t in tasks) == {"lm": 3, "chat": 3}


def test_needle_found_ignores_case_and_surrounding_text():
    assert needle_found("The code is k3-456.", "K3-456")
    assert not needle_found("K3-457", "K3-456")


def test_quoted_accepts_the_sentence_with_quotes_or_spacing_differences():
    s = "The bridge was completed in 1932 after nine years of work."
    assert quoted(f'"{s}"', s) and quoted(s.replace(" ", "  ").lower(), s)
    assert quoted(s.replace("nine", "9"), s)  # ROUGE-L ≥ 0.9 tolerates one word
    assert not quoted("The bridge was completed.", s)


def test_code_line_exact_compares_the_first_line_without_outer_spaces():
    assert code_line_exact("    return x  \nmore", "    return x")
    assert not code_line_exact("return y", "return x")


def test_code_line_valid_puts_the_prediction_back_into_the_file():
    src = "def f(x):\n    y = x + 1\n    return y\n"
    assert code_line_valid("    y = x * 2", src, 1)
    assert not code_line_valid("    y = = 2", src, 1)
    assert not code_line_valid("y = 2", src, 1)  # wrong indentation breaks the file


def test_code_block_valid_reads_the_python_block_or_the_whole_answer():
    assert code_block_valid("Here:\n```python\ndef f():\n    return 1\n```\nDone.")
    assert code_block_valid("x = 1")
    assert not code_block_valid("```python\ndef f(:\n```")


def test_lm_stats_skip_the_unscored_first_position():
    s = lm_stats([None, -1.0, -3.0, -0.5], [False, True, False, True])
    assert s == {"n": 3, "sum_logprob": -4.5, "hits": 2}
    assert math.isclose(perplexity(s["n"], s["sum_logprob"]), math.exp(1.5))
    assert math.isnan(perplexity(0, 0.0))


def test_rouge_l_and_first_divergence():
    assert rouge_l("a b c d", "a b c d") == 1.0
    assert rouge_l("a b c d", "x y") == 0.0 and rouge_l("", "a") == 0.0
    assert math.isclose(rouge_l("a b c d", "a c d"), 2 * (3 / 4) * 1 / (3 / 4 + 1))
    assert first_divergence("a b c", "a b x") == 2
    assert first_divergence("a b", "a b c") == 2


def test_repetitive_flags_loops_not_normal_text():
    assert repetitive("the cat sat on " * 10)
    assert not repetitive(" ".join(f"w{i}" for i in range(40)))
    assert not repetitive("ok ok ok")  # too short to judge
