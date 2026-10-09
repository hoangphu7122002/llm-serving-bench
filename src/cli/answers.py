"""Quality of the answers streamed during load tests (probe or capacity runs), CPU only.

    PYTHONPATH=src python -m cli.answers <run_dir> [--reference <variant or level>] [--out <file.md>]
    make answers RUN=results/session4/<id> ARGS="--reference base"

Finds every *.answers.parquet under <run_dir> — probe layout levels/<variant>_C=<c>.answers.parquet,
capacity layout levels/U=<u>.answers.parquet — with its .canary.jsonl, and prints one markdown table
(rows = config × level × class): valid %, repetitive %, agreement with the reference on the same prompt_sha
(ROUGE-L >= 0.8, median first diverging word), canary identical %, n. Writes the table to --out
(default <run_dir>/report/answers.md) and the numbers next to it (.json). Metrics:
src/quality/domain/load_checks.py.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import polars as pl

from quality.domain.load_checks import Level, markdown, parse_label, summarize

SUFFIX = ".answers.parquet"


def _config_name(levels_dir: Path, root: Path) -> str:
    run_dir = levels_dir.parent if levels_dir.name == "levels" else levels_dir
    return run_dir.relative_to(root).as_posix() if run_dir != root else root.name


def load_levels(root: Path) -> list[Level]:
    levels = []
    for path in sorted(root.rglob(f"*{SUFFIX}")):
        label = path.name[: -len(SUFFIX)]
        config, level = parse_label(label, _config_name(path.parent, root))
        canary_path = path.with_name(f"{label}.canary.jsonl")
        canary = (
            [json.loads(line) for line in canary_path.read_text().splitlines() if line.strip()]
            if canary_path.exists()
            else []
        )
        levels.append(Level(config, level, pl.read_parquet(path).to_dicts(), canary))
    return levels


def _no_nan(x):
    return None if isinstance(x, float) and math.isnan(x) else x


def answers(run_dir: Path, reference: str | None, out: Path | None) -> str:
    levels = load_levels(run_dir)
    if not levels:
        raise SystemExit(f"no *{SUFFIX} under {run_dir}")
    rows = summarize(levels, reference)
    md = f"# Load-test answers — {run_dir.name}\n\n" + markdown(rows, reference)
    md += "Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md\n"
    out = out or run_dir / "report" / "answers.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    summary = {"reference": reference, "rows": [{k: _no_nan(v) for k, v in r.items()} for r in rows]}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    return md


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="a run or session directory (searched recursively)")
    ap.add_argument("--reference", help="variant / config name, or a level label (e.g. base, U=1, base_C=1)")
    ap.add_argument("--out", type=Path, help="markdown output (default <run_dir>/report/answers.md)")
    a = ap.parse_args(argv)
    print(answers(a.run_dir, a.reference, a.out))


if __name__ == "__main__":
    main()
