"""Check blog drafts in docs/lessons/ before a human or a reviewer agent reads them.

Three checks per post (`docs/lessons/NN-slug.md`; README, TEMPLATE and STYLE are not posts):

1. numbers  every decimal, percentage and user count in the text must also appear in
            docs/reports/results-slo-table.md, a note under docs/notes/ or docs/CHANGELOG.md.
            Two per-line escapes, both mechanical:
              <!-- src: path/to/file -->     also search that file (it must exist)
              <!-- calc: 600 / 9 = 67 -->    accept 67 if the arithmetic holds to the shown decimals
            Not checked: front matter, ```bash / ```sh / ```console blocks, inline `code`, URLs,
            and the "Reproduce" and "Sources" sections (run ids and paths are full of digits).
2. leaks    API keys (sk-, ghp_, github_pat_, hf_, AKIA), 12-digit AWS account ids, e-mail addresses,
            private paths, account and machine names, tokens in URLs, course context.
            Extra patterns: env LESSONS_DENY="name1,name2" (kept out of git on purpose).
3. shape    front matter fields and values; "Key results", "Limits", "Reproduce" and "Sources"
            headings; the closing line; word limit (series/concept 1500, fieldnote/method 800, the
            fenced code, Reproduce and Sources not counted); every image has alt text and an existing
            file; no repo path or `file:line` in the visible text, Reproduce and Sources included, and
            no repo-internal reference anywhere visible, code blocks included: Note NN, CHANGELOG,
            Step NN, report chapter, `make` target, figure script (NN_name.py), run folder or run id
            (session 4, run 24a). The repo is private, so a post must stand without it; the
            <!-- src: --> and <!-- calc: --> markers keep the trail and are stripped on sync.

Usage:  python scripts/lessons_check.py [FILE ...]      (default: docs/lessons/[0-9]*.md)
Output: one line per problem, `path:line: [check] message`; exit 1 if any, else 0. Stdlib only.
"""

from __future__ import annotations

import argparse
import ast
import operator
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LESSONS = ROOT / "docs" / "lessons"
SOURCES = ("docs/reports/results-slo-table.md", "docs/notes/*.md", "docs/CHANGELOG.md")

KINDS = {"series", "concept", "fieldnote", "method"}
STATUSES = {"draft", "review", "approved"}
REQUIRED_FIELDS = ("title", "description", "pubDatetime", "kind", "series", "part", "tags", "status")
REQUIRED_SECTIONS = ("Key results", "Limits", "Reproduce", "Sources")
WORD_LIMITS = {"series": 1500, "concept": 1500, "fieldnote": 800, "method": 800}
UNCHECKED_SECTIONS = ("Reproduce", "Sources")
CLOSING = "Written with Claude Code. Numbers checked against the runs under Sources."
REPO_REF = re.compile(
    r"\b[\w/.-]+\.(?:py|yaml|yml|md|json|sh):\d+|(?<![\w/])(?:docs|scripts|results|src|config|tests|report|slides|endpoint)/[\w./-]+"
)
# Repo-internal references a reader of the published post cannot follow (the repo is private).
INTERNAL_REF = [
    re.compile(
        r"\bnotes?\s+\d{1,3}\b|\bchangelog\b|\breport\s+chapters?\b|\bchapters?\s+\d"
        r"|\bsessions?\s+\d|\bruns?\s+\d{1,3}[a-z]\b",
        re.I,
    ),
    re.compile(
        r"\bSteps?\s+\d|(?:^\s*|`)make\s+[a-z][\w-]*|\b\d{2}_[\w-]+\.py\b|\b20\d{6}-\d{4,6}(?:_[\w-]+)?"
    ),
]
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)")

# A number: 1,518 · 0.906 · 12 · not part of a word, a version (v0.5.20, 1.3.0rc29) or a path.
NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_B = r"(?<![\w.,/-])"
_A = r"(?![\d]|\.\d|,\d{3})"
DECIMAL = re.compile(_B + r"(\d{1,3}(?:,\d{3})+\.\d+|\d+\.\d+)" + _A)
PERCENT = re.compile(_B + r"(" + NUM + r")\s?%")
USERS = re.compile(_B + r"(" + NUM + r")\s+(?:concurrent\s+)?users?\b")
U_EQ = re.compile(r"\bU\s?=\s?(" + NUM + r")" + _A)
CORPUS_NUM = re.compile(r"\d+(?:\.\d+)?")
THOUSANDS = re.compile(r"(?<![\d.])(\d{1,3})(?:[ ,  ]|\\,)(\d{3})(?![\d])")

SRC_MARK = re.compile(r"<!--\s*src:\s*(.*?)\s*-->")
CALC_MARK = re.compile(r"<!--\s*calc:\s*(.*?)=\s*(" + NUM + r")\s*-->")
COMMENT = re.compile(r"<!--.*?-->")
INLINE_CODE = re.compile(r"`[^`]*`")
URL = re.compile(r"\]\([^)]*\)|https?://\S+")
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")

LEAKS = [
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{8,}")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghs|ghu)_[A-Za-z0-9]{16,}|\bgithub_pat_\w+")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("12-digit id (AWS account?)", re.compile(r"(?<![\d.-])\d{12}(?![\d-])")),
    ("e-mail address", re.compile(r"[\w.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]+")),
    ("private path", re.compile(r"/Users/hoangphu|/home/hoangphu|/private/tmp/claude", re.I)),
    ("account or machine name", re.compile(r"ngocle|hoangphu7122002ai|inference-devbox", re.I)),
    (
        "token in a URL",
        re.compile(
            r"[?&](?:token|key|api_key|apikey|access_token|auth|sig|signature|secret|password)=[^&\s)]+", re.I
        ),
    ),
    ("course context", re.compile(r"\bHCMUT\b|HPC Lab|\bBách Khoa\b", re.I)),
]

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.Pow: operator.pow,
}


def canon(num: str) -> str:
    """'1,518' -> '1518', '0.90' -> '0.9', '12.0' -> '12'."""
    s = num.replace(",", "")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def numbers_in(text: str) -> set[str]:
    """Every number of a source file, also with its thousands separator removed (1 297, 1,297, 1\\,297)."""
    found = {canon(m) for m in CORPUS_NUM.findall(text)}
    found |= {canon(m) for m in CORPUS_NUM.findall(THOUSANDS.sub(r"\1\2", text))}
    return found


def load_corpus(root: Path = ROOT) -> set[str]:
    nums: set[str] = set()
    for pattern in SOURCES:
        for path in sorted(root.glob(pattern)):
            nums |= numbers_in(path.read_text(encoding="utf-8"))
    return nums


def safe_eval(expr: str) -> float:
    """Arithmetic only: numbers, + - * / ** and parentheses."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"not arithmetic: {expr}")

    cleaned = expr.replace(",", "").replace("×", "*").replace("x", "*").replace("÷", "/")
    return ev(ast.parse(cleaned.strip(), mode="eval"))


def calc_ok(expr: str, value: str) -> bool:
    try:
        got = safe_eval(expr)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return False
    decimals = len(value.split(".")[1]) if "." in value else 0
    return abs(got - float(value.replace(",", ""))) <= 0.5 * 10**-decimals + 1e-9


def claimed_numbers(line: str) -> list[str]:
    """Decimals, percentages and user counts of one line of prose, table or diagram."""
    text = URL.sub(" ", INLINE_CODE.sub(" ", COMMENT.sub(" ", line)))
    found = []
    for rx in (DECIMAL, PERCENT, USERS, U_EQ):
        found += rx.findall(text)
    return found


def front_matter(lines: list[str]) -> tuple[dict[str, str], int]:
    """Top-level `key: value` pairs of the leading --- block and the index of its closing line."""
    if not lines or lines[0].strip() != "---":
        return {}, -1
    fm: dict[str, str] = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return fm, i
        m = re.match(r"^([A-Za-z_]+):\s*(.*)$", line)
        if m:
            fm[m.group(1)] = m.group(2).strip()
        elif line.startswith(("  -", "- ")) and fm:
            last = list(fm)[-1]
            fm[last] = (fm[last] + " " + line.strip()).strip()
    return {}, -1


def check_shape(
    lines: list[str], fm: dict[str, str], end: int, path: Path | None = None
) -> list[tuple[int, str]]:
    probs: list[tuple[int, str]] = []
    if end < 0:
        return [(1, "no front matter (--- block at the top)")]
    for key in REQUIRED_FIELDS:
        if not fm.get(key, "").strip("'\" "):
            probs.append((1, f"front matter: missing or empty '{key}'"))
    kind = fm.get("kind", "").strip("'\"")
    if kind and kind not in KINDS:
        probs.append((1, f"front matter: kind '{kind}' not in {sorted(KINDS)}"))
    status = fm.get("status", "").strip("'\"")
    if status and status not in STATUSES:
        probs.append((1, f"front matter: status '{status}' not in {sorted(STATUSES)}"))
    if fm.get("part") and not fm["part"].strip("'\"").isdigit():
        probs.append((1, "front matter: part must be a whole number"))
    if fm.get("pubDatetime") and not re.match(r"['\"]?\d{4}-\d{2}-\d{2}", fm["pubDatetime"]):
        probs.append((1, "front matter: pubDatetime must start with YYYY-MM-DD"))
    if fm.get("tags") and fm["tags"] in ("[]", ""):
        probs.append((1, "front matter: tags is empty"))
    headings = [HEADING.match(x).group(2) for x in lines[end + 1 :] if HEADING.match(x)]
    for name in REQUIRED_SECTIONS:
        if not any(re.search(rf"\b{name}\b", h) for h in headings):
            probs.append((end + 1, f"missing a '{name}' section"))
    probs += check_body(lines, end, kind, path)
    body = [x.strip().strip("*_ ") for x in lines if x.strip()]
    if not body or body[-1] != CLOSING:
        probs.append((len(lines), f"last line must be: {CLOSING}"))
    return probs


def check_body(lines: list[str], end: int, kind: str, path: Path | None) -> list[tuple[int, str]]:
    """Word limit, images and repo references in the visible text."""
    probs: list[tuple[int, str]] = []
    words = 0
    in_fence = False
    skip_level = 0
    for i, line in enumerate(lines, start=1):
        if i - 1 <= end:
            continue
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        h = HEADING.match(line) if not in_fence else None
        if h:
            level = len(h.group(1))
            if skip_level and level <= skip_level:
                skip_level = 0
            if any(re.search(rf"\b{s}\b", h.group(2)) for s in UNCHECKED_SECTIONS):
                skip_level = level
        text = COMMENT.sub(" ", line)
        if any(rx.search(URL.sub(" ", text)) for rx in INTERNAL_REF):
            probs.append(
                (
                    i,
                    "repo-internal reference (Note, CHANGELOG Step, report chapter, make target, "
                    "figure script, run id) in the visible text; keep it in a <!-- src: --> marker",
                )
            )
        if in_fence:
            continue
        visible = IMAGE.sub(" ", URL.sub(" ", text))
        if REPO_REF.search(visible):
            probs.append(
                (i, "repo path or file:line in the visible text (drop it; keep it in a <!-- src: --> marker)")
            )
        if skip_level:
            continue
        words += len(text.split())
        for m in IMAGE.finditer(text):
            if not m.group(1).strip():
                probs.append((i, "image without alt text"))
            if (
                path is not None
                and not m.group(2).startswith("http")
                and not (path.parent / m.group(2)).is_file()
            ):
                probs.append((i, f"image file not found: {m.group(2)}"))
    limit = WORD_LIMITS.get(kind)
    if limit and words > limit:
        probs.append((end + 1, f"{words} words; the limit for a {kind} is {limit}"))
    return probs


def check_leaks(lines: list[str]) -> list[tuple[int, str]]:
    extra = [x.strip() for x in os.environ.get("LESSONS_DENY", "").split(",") if x.strip()]
    rules = LEAKS + [("denied name", re.compile(re.escape(x), re.I)) for x in extra]
    probs = []
    for i, line in enumerate(lines, start=1):
        for label, rx in rules:
            if rx.search(line):
                probs.append((i, f"{label}: remove it before the post leaves the repo"))
    return probs


def check_numbers(lines: list[str], end: int, corpus: set[str], root: Path = ROOT) -> list[tuple[int, str]]:
    probs: list[tuple[int, str]] = []
    in_fence = skip_fence = False
    skip_level = 0
    for i, line in enumerate(lines, start=1):
        if i - 1 <= end:
            continue
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_fence:
                lang = stripped[3:].strip().lower()
                skip_fence = lang in {"bash", "sh", "shell", "console", "zsh"}
            in_fence = not in_fence
            continue
        if in_fence and skip_fence:
            continue
        h = HEADING.match(line) if not in_fence else None
        if h:
            level = len(h.group(1))
            if skip_level and level <= skip_level:
                skip_level = 0
            if any(re.search(rf"\b{s}\b", h.group(2)) for s in UNCHECKED_SECTIONS):
                skip_level = level
            continue
        if skip_level:
            continue
        allowed = set(corpus)
        for m in SRC_MARK.finditer(line):
            for rel in (p.strip() for p in m.group(1).split(",")):
                path = root / rel
                if not path.is_file():
                    probs.append((i, f"src file not found: {rel}"))
                    continue
                allowed |= numbers_in(path.read_text(encoding="utf-8"))
        for m in CALC_MARK.finditer(line):
            expr, value = m.group(1), m.group(2)
            if calc_ok(expr, value):
                allowed.add(canon(value))
            else:
                probs.append((i, f"calc does not hold: {expr.strip()} = {value}"))
        missing = [n for n in claimed_numbers(line) if canon(n) not in allowed]
        if missing:
            uniq = ", ".join(dict.fromkeys(missing))
            probs.append((i, f"not found in the SLO table, notes or CHANGELOG: {uniq}"))
    return probs


def check_file(path: Path, corpus: set[str], root: Path = ROOT) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    fm, end = front_matter(lines)
    out = []
    for check, probs in (
        ("shape", check_shape(lines, fm, end, path)),
        ("leak", check_leaks(lines)),
        ("number", check_numbers(lines, end, corpus, root)),
    ):
        out += [f"{path}:{line}: [{check}] {msg}" for line, msg in probs]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", type=Path, help="posts to check (default: docs/lessons/[0-9]*.md)")
    args = ap.parse_args(argv)
    files = args.files or sorted(LESSONS.glob("[0-9]*.md"))
    if not files:
        print("no posts found")
        return 0
    corpus = load_corpus()
    problems = [p for f in files for p in check_file(f, corpus)]
    for p in problems:
        print(p)
    print(f"{len(files)} post(s), {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
