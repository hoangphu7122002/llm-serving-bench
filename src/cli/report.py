"""make report SESSION=results/session3/<id> — one Markdown page from a GPU session directory.

Writes <session>/report/report.md + fig_probe.png: probe table and figure, winner and ranking, FP8 quality
verdict, capacity per config × SLO tier (C, R, users by Little's law), validation verdict.
Missing steps show "not run".
"""

from __future__ import annotations

import argparse
from pathlib import Path

from report.adapters import build_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path, help="session directory, e.g. results/session3/20261008-2029")
    path = build_report(ap.parse_args().session)
    print(path.read_text())
    print(path)


if __name__ == "__main__":
    main()
