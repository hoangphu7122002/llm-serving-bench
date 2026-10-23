#!/usr/bin/env python3
"""List every [TBD ...] placeholder in the given Markdown decks: deck, slide number, text.

Exit 1 if any remain (so `make slides-todo` can gate a final submission), 0 if none.
Slide numbers follow Marp: slides are separated by a line `---`; the front matter at the top,
code fences and HTML comments do not count as separators.
"""
import re
import sys
from pathlib import Path

TBD = re.compile(r"\[TBD[^\]]*\]?")


def scan(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    if lines and lines[0].strip() == "---":  # front matter
        i = 1
        while i < len(lines) and lines[i].strip() != "---":
            i += 1
        i += 1
    slide, fence, comment = 1, False, False
    for n in range(i, len(lines)):
        line = lines[n]
        s = line.strip()
        if s.startswith("```"):
            fence = not fence
        if not fence:
            if "<!--" in s and "-->" not in s.split("<!--", 1)[1]:
                comment = True
            if comment and "-->" in s:
                comment = False
            if not comment and re.fullmatch(r"-{3,}", s):
                slide += 1
                continue
        for m in TBD.finditer(line):
            yield slide, n + 1, m.group(0).strip()


def main(argv):
    found = 0
    for name in argv:
        p = Path(name)
        for slide, line_no, text in scan(p):
            print(f"{p.stem}  slide {slide:>2}  (line {line_no})  {text}")
            found += 1
    if found:
        print(f"\n{found} placeholder(s) left. Fill them, or delete the slide, then run again.")
        return 1
    print("No [TBD] left.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
