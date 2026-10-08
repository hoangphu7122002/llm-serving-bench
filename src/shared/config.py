"""Load shared config/*.yaml files. Paths default to the repo's config/ directory."""

from __future__ import annotations

from pathlib import Path

import yaml

from shared.types import SLO

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def load_slos(path: Path = CONFIG_DIR / "slo.yaml") -> tuple[list[SLO], float]:
    """SLO tiers in file order, and the share of requests a load level needs to pass."""
    cfg = read_yaml(path)
    slos = [
        SLO(name, t["ttft_s"], t["tpot_s"], tuple(sorted(t.get("ttft_by_class", {}).items())))
        for name, t in cfg["tiers"].items()
    ]
    return slos, cfg["pass_ratio"]
