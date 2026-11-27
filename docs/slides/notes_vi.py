"""Put the Vietnamese video script into a deck's speaker notes (for the presenter view).

usage: python3 notes_vi.py <deck>.md <script>.md <out>.md
The script (docs/submission/video-script-*-vi.md) has one "## Slide N — title" section per slide. Each
slide's English notes are replaced by section N. Marp directives (<!-- _class: … -->) are kept.
The output is a generated deck (gitignored); `make slides-vi` builds its .html (press P for the presenter
view) and .pptx (notes in PowerPoint's presenter view).
"""

from __future__ import annotations

import re
import sys

DIRECTIVE = re.compile(r"^\s*_?[A-Za-z]+\s*:")  # <!-- _class: cover --> is a directive, not a note
COMMENT = re.compile(r"<!--(.*?)-->", re.S)


def script_sections(text: str) -> dict[int, str]:
    parts = re.split(r"^## Slide (\d+)\b[^\n]*\n", text, flags=re.M)
    out = {}
    for i in range(1, len(parts), 2):
        body = re.split(r"^## ", parts[i + 1], flags=re.M)[0].strip()
        out[int(parts[i])] = body.replace("--", "–")  # "--" may not appear inside an HTML comment
    return out


def split_slides(deck: str) -> tuple[str, list[str]]:
    m = re.match(r"---\n.*?\n---\n", deck, re.S)  # front matter
    head, rest = (m.group(0), deck[m.end() :]) if m else ("", deck)
    return head, re.split(r"^---$", rest, flags=re.M)


def renote(slide: str, note: str | None) -> str:
    kept = COMMENT.sub(lambda c: c.group(0) if DIRECTIVE.match(c.group(1)) else "", slide).rstrip()
    return f"{kept}\n\n<!--\n{note}\n-->\n\n" if note else kept + "\n\n"


def main(deck_path: str, script_path: str, out_path: str) -> None:
    head, slides = split_slides(open(deck_path, encoding="utf-8").read())
    notes = script_sections(open(script_path, encoding="utf-8").read())
    if len(notes) != len(slides):
        print(f"warning: {len(slides)} slides but {len(notes)} script sections", file=sys.stderr)
    body = "---".join(renote(s, notes.get(i + 1)) for i, s in enumerate(slides))
    open(out_path, "w", encoding="utf-8").write(head + body)


if __name__ == "__main__":
    main(*sys.argv[1:4])
