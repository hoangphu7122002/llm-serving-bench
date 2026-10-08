"""Load scripts/*.py by path (scripts/ is not a package)."""

import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).parents[2] / "scripts"


def load_script(path: str):
    """`session_steps` or `vendors/lightning/gpu_session_watch` (relative to scripts/, no .py)."""
    name = path.rsplit("/", 1)[-1]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{path}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
