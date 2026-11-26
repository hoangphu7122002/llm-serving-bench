#!/usr/bin/env python3
"""Make a Marp HTML file work from build/: file paths in it are relative to docs/slides/, so add one '../'.

Usage: fix_html_paths.py build/<deck>.html   (the PDF and PPTX do not need this)
"""
import re
import sys
from pathlib import Path

SKIP = ("http:", "https:", "data:", "//", "/", "#", "file:")


def up(path: str) -> str:
    return path if path.startswith(SKIP) else "../" + path


def main(files):
    for name in files:
        p = Path(name)
        s = p.read_text(encoding="utf-8")
        s = re.sub(r'(<img[^>]*?\ssrc=")([^"]+)(")', lambda m: m[1] + up(m[2]) + m[3], s)
        s = re.sub(r"(url\(['\"]?)([^'\")]+)(['\"]?\))", lambda m: m[1] + up(m[2]) + m[3], s)
        p.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
