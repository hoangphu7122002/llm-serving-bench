"""make analysis STEP=<name> — trace analysis (F3), one folder per step under src/workload/analysis/.

    make analysis STEP=lengths   (= PYTHONPATH=src uv run python -m cli.analysis lengths)

Steps are discovered: a folder `s<N>_<name>/` whose `adapters.py` defines `run(traces: Path, out: Path)` is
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

STEP_DIR = re.compile(r"s(\d+)_(\w+)")


def steps() -> dict[str, str]:
    """step name → module, in step order: {"lengths": "workload.analysis.s1_lengths", …}."""
    found = []
    for d in Path(analysis_pkg.__file__).parent.iterdir():
        m = STEP_DIR.fullmatch(d.name)
        if m and (d / "adapters.py").exists():
            found.append((int(m.group(1)), m.group(2), f"workload.analysis.{d.name}"))
    return {name: mod for _, name, mod in sorted(found)}


def main() -> None:
    available = steps()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(available))
    ap.add_argument("--traces", type=Path, default=TRACES)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "traces")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    importlib.import_module(f"{available[a.step]}.adapters").run(a.traces, a.out)


if __name__ == "__main__":
    main()
