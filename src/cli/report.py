"""make report SESSION=results/runs/<name> — one Markdown page from a GPU session directory.

Writes <session>/report/report.md + fig_probe.png: step status and preflight (session 4), probe table and
figure, winner and ranking, quality (session 3: FP8 KL verdict · session 4: quality pack table + gate),
capacity per config × SLO tier (C, R, users by Little's law), validation verdict, prefix-cache / HiCache runs.
Missing steps show "not run".
"""

from __future__ import annotations

import argparse
from pathlib import Path

from report.adapters import build_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "session", type=Path, help="session directory, e.g. results/runs/20261008-2029_session3_backends"
    )
    path = build_report(ap.parse_args().session)
    print(path.read_text())
    print(path)


if __name__ == "__main__":
    main()
