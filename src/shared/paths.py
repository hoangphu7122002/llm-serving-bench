"""Repo-level folders, so no module counts `parents[N]` to find them."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SPECS_DIR = ROOT / "configs" / "workloads"
TRACES = DATA_DIR / "traces" / "requests.parquet"
