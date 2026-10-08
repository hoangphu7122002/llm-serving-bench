"""make corpus — rebuild the prompt corpora → data/corpus/{chat,rag,code,code_instructions}.jsonl.

    make corpus   (= PYTHONPATH=src uv run python -m cli.corpus)   — usually `make data-pull` instead

Sources and licenses: src/workload/README.md.
"""

from __future__ import annotations

import argparse

from workload.corpus.adapters import build


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000, help="texts per class")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.n, a.seed)


if __name__ == "__main__":
    main()
