"""Load shared configs/*.yaml files. Paths default to the repo's config/ directory."""

from __future__ import annotations

from pathlib import Path

import yaml

from shared.types import SLO

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


BASE = CONFIG_DIR / "base.yaml"
PLANS_DIR = CONFIG_DIR / "plans"
OLD_SPECS = "workloads/specs/"  # before 2026-11-26; run folders still say it


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        both = isinstance(value, dict) and isinstance(out.get(key), dict)
        out[key] = _merge(out[key], value) if both else value
    return out


def load_experiment(path: Path, base: Path = BASE) -> dict:
    """An experiment yaml on top of configs/base.yaml: the file states only what it changes
    (nested keys merge). A full config (e.g. one written into a run folder) reads unchanged, except an old
    `workloads/specs/<x>.yaml` path, which now points to configs/workloads/<x>.yaml (moved 2026-11-26)."""
    exp = _merge(read_yaml(base) or {}, read_yaml(path) or {})
    workload = exp.get("workload")
    if isinstance(workload, str) and workload.startswith(OLD_SPECS):
        exp["workload"] = "configs/workloads/" + workload.removeprefix(OLD_SPECS)
    return exp


def plan_path(name: str, plans: Path = PLANS_DIR) -> Path:
    """configs/plans/<family>/<name>.yaml (plans are grouped in folders; a name is unique). Missing → the flat
    path configs/plans/<name>.yaml, which does not exist (callers check)."""
    found = sorted(plans.rglob(f"{name}.yaml"))
    return found[0] if found else plans / f"{name}.yaml"


def load_slos(path: Path = CONFIG_DIR / "slo.yaml") -> tuple[list[SLO], float]:
    """SLO tiers in file order, and the share of requests a load level needs to pass."""
    cfg = read_yaml(path)
    slos = [
        SLO(name, t["ttft_s"], t["tpot_s"], tuple(sorted(t.get("ttft_by_class", {}).items())))
        for name, t in cfg["tiers"].items()
    ]
    return slos, cfg["pass_ratio"]
