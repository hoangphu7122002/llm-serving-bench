"""Load scripts/*.py and src/ops/*.py by path (neither is a package)."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
SCRIPTS = ROOT / "scripts"
OPS = ROOT / "src" / "ops"


def load_script(path: str, base: Path = SCRIPTS):
    """`ops/plan_steps` (relative to scripts/, no .py)."""
    name = path.rsplit("/", 1)[-1]
    spec = importlib.util.spec_from_file_location(name, base / f"{path}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_ops(path: str):
    """`lightning/gpu_session_watch` (relative to src/ops/, no .py)."""
    return load_script(path, OPS)
