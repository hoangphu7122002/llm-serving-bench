"""make analysis STEP=<name> — trace analysis (F3), one folder per step under src/workload/analysis/.

    make analysis STEP=lengths   (= PYTHONPATH=src uv run python -m cli.analysis lengths)

Steps are discovered: a module `s<N>_<name>_io.py` that defines `run(traces: Path, out: Path)` is
the step `<name>`. Adding a step needs no change here or in the Makefile.
Input: data/traces/requests.parquet (make traces, or make data-pull). Output: results/traces/.
"""

from __future__ import annotations

import argparse
import importlib
import re
from pathlib import Path

import workload.analysis as analysis_pkg
from shared.paths import RESULTS_DIR, TRACES

STEP_IO = re.compile(r"s(\d+)_(\w+)_io\.py")


def steps() -> dict[str, str]:
    """step name → its I/O module (has `run`), in order: {"lengths": "workload.analysis.s1_lengths_io"}."""
    found = []
    for f in Path(analysis_pkg.__file__).parent.iterdir():
        m = STEP_IO.fullmatch(f.name)
        if m:
            found.append((int(m.group(1)), m.group(2), f"workload.analysis.{f.stem}"))
    return {name: mod for _, name, mod in sorted(found)}


def main() -> None:
    available = steps()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(available))
    ap.add_argument("--traces", type=Path, default=TRACES)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "traces")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    importlib.import_module(available[a.step]).run(a.traces, a.out)


if __name__ == "__main__":
    main()
