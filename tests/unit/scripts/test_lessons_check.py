"""lessons_check: number tracing, leak patterns, post shape (front matter, sections, closing line)."""

from script_loader import load_script

lc = load_script("lessons_check")

CORPUS = lc.numbers_in(
    "standard 0.906 ± 0.017 at U=225; prefix hit 23.1 % -> 34.6 %; 1 297 users; 1,518 users"
)

GOOD = f"""---
title: "A post"
description: "One line."
pubDatetime: 2026-10-25T00:00:00Z
kind: fieldnote
series: field notes
part: 4
tags: [trtllm, l4]
status: draft
---

## Key results

Standard attainment was 0.906 at U=225.

## 1. Symptom

Standard attainment was 0.906 at U=225, with 1,297 users elsewhere.

```bash
python run.py --rate 0.123
```

## 2. Limits

One seed.

## 3. Reproduce

Our runs, Oct 2026: one L4 for 2 hours, cost 9.99 USD; we run 3 seeds, 30 steps each.

## 4. Sources

- Kwon et al., PagedAttention, https://arxiv.org/abs/2309.06180, section 4.2.

{lc.CLOSING}
"""


def _check(text, tmp_path, corpus=CORPUS):
    p = tmp_path / "04-post.md"
    p.write_text(text, encoding="utf-8")
    return lc.check_file(p, corpus, root=tmp_path)


def test_canon_drops_separators_and_trailing_zeros():
    assert lc.canon("1,518") == "1518"
    assert lc.canon("0.90") == "0.9"
    assert lc.canon("12.0") == "12"
    assert {"1297", "1518", "0.906", "34.6"} <= CORPUS


def test_claimed_numbers_catch_decimals_percent_users_and_skip_versions():
    line = "SGLang v0.5.20 and 1.3.0rc29: 0.667 at U=260, 12 % misses, 225 users, `0.555` in code"
    assert lc.claimed_numbers(line) == ["0.667", "12", "225", "260"]


def test_good_post_passes(tmp_path):
    assert _check(GOOD, tmp_path) == []


def test_untraced_number_is_reported_with_its_line(tmp_path):
    out = _check(GOOD.replace("0.906 at", "0.912 at", 1), tmp_path)
    assert len(out) == 1 and "[number]" in out[0] and "0.912" in out[0] and ":14:" in out[0]


def test_calc_marker_accepts_correct_arithmetic_only(tmp_path):
    ok = GOOD.replace("elsewhere.", "elsewhere, a ratio of 4.03. <!-- calc: 0.906 / 0.225 = 4.03 -->")
    assert _check(ok, tmp_path) == []
    bad = ok.replace("= 4.03 -->", "= 4.10 -->").replace("of 4.03", "of 4.10")
    assert any("calc does not hold" in x for x in _check(bad, tmp_path))


def test_src_marker_adds_that_file(tmp_path):
    (tmp_path / "report.md").write_text("rag 0.492", encoding="utf-8")
    text = GOOD.replace("elsewhere.", "elsewhere; rag 0.492. <!-- src: report.md -->")
    assert _check(text, tmp_path) == []
    missing = text.replace("src: report.md", "src: nope.md")
    assert any("src file not found" in x for x in _check(missing, tmp_path))


def test_leaks_fail(tmp_path):
    for leak in (
        "key sk-abcdefghijklmnop",
        "ghp_" + "a" * 36,
        "AKIA" + "ABCDEFGHIJKLMNOP",
        "account 123456789012",
        "mail someone@example.com",
        "path /Users/hoangphu/Triton",
        "workspace ngocle",
        "https://x.io/a?token=abc",
        "the HCMUT course",
    ):
        out = _check(GOOD.replace("One seed.", f"One seed. {leak}"), tmp_path)
        assert any("[leak]" in x for x in out), leak


def test_shape_needs_fields_sections_box_and_closing_line(tmp_path):
    out = _check(
        GOOD.replace("kind: fieldnote", "kind: essay").replace("## 2. Limits", "## 2. Caveats"), tmp_path
    )
    assert any("kind 'essay'" in x for x in out)
    assert any("'Limits' section" in x for x in out)
    out = _check(GOOD.replace("status: draft\n", "").replace("Key results", "Summary"), tmp_path)
    assert any("'status'" in x for x in out) and any("Key results" in x for x in out)
    out = _check(GOOD.replace(lc.CLOSING, "Thanks for reading."), tmp_path)
    assert any("last line" in x for x in out)


def test_repo_refs_images_and_word_limit(tmp_path):
    bad = GOOD.replace(
        "## 2. Limits", "See scripts/run.py:42 and `docs/x.md`.\n\n![](missing.png)\n\n## 2. Limits"
    )
    out = _check(bad, tmp_path)
    assert any("repo path" in x for x in out) and any("alt text" in x for x in out)
    assert any("image file not found" in x for x in out)
    long = GOOD.replace("One seed.", "word " * 900)
    assert any("words; the limit" in x for x in _check(long, tmp_path))


def test_repo_internal_refs_fail_anywhere_visible(tmp_path):
    for ref in (
        "Note 22, section 3.",
        "notes 13 and 20.",
        "CHANGELOG Step 167.",
        "Step 80 has it.",
        "Report chapter 7.",
        "Chapter 5 says so.",
        "Run `make session PLAN=x`.",
        "Figure script 01_memory_split.py.",
        "Run 20261014-0200_session19b_trtllm-l4-screen.",
        "Server log of session 4.",
        "Runs 24a and 29a.",
    ):
        out = _check(GOOD.replace("- Kwon et al.", f"- {ref} Kwon et al."), tmp_path)
        assert any("repo-internal" in x for x in out), ref
    fenced = GOOD.replace("python run.py --rate 0.123", "make dry PLAN=one-l4-edge-seeds")
    assert any("repo-internal" in x for x in _check(fenced, tmp_path))
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs/CHANGELOG.md").write_text("Step 167", encoding="utf-8")
    hidden = GOOD.replace("One seed.", "One seed. <!-- src: docs/CHANGELOG.md --> <!-- calc: 1 + 1 = 2 -->")
    assert _check(hidden, tmp_path) == []


def test_repo_path_fails_in_sources_too(tmp_path):
    out = _check(GOOD.replace("- Kwon et al.", "- results/runs/x/smoke.json; Kwon et al."), tmp_path)
    assert any("repo path" in x for x in out)
