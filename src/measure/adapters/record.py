"""Write the reproducibility files of one run (docs/reference/structure.md §4) and append the run index.

A run without command.txt + metadata.json does not go into the report.
"""

from __future__ import annotations

import csv
import json
import platform
import shlex
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

SECRET_MARKERS = ("TOKEN", "KEY", "SECRET", "PASSWORD", "PASS", "CREDENTIAL")
ENV_PREFIXES = ("MODEL_", "CUDA_", "NCCL_", "SGLANG_", "VLLM_", "TRTLLM_", "BENCH_", "HF_HUB_", "PYTORCH_")
ENV_EXACT = ("MODEL_DIR", "RESULTS_DIR", "PATH", "HOSTNAME")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False).stdout


def _safe_env(env: Mapping[str, str]) -> dict[str, str]:
    """Relevant variables only, and never anything that looks like a secret."""
    keep = {}
    for k, v in env.items():
        if any(m in k.upper() for m in SECRET_MARKERS):
            continue
        if k in ENV_EXACT or k.startswith(ENV_PREFIXES):
            keep[k] = v
    return dict(sorted(keep.items()))


def write_run_files(
    run_dir: Path,
    command: Sequence[str],
    engine_cmd: Sequence[str] | Sequence[Sequence[str]],
    config: Mapping,
    extra: Mapping,
    repo: Path,
    env: Mapping[str, str],
) -> dict:
    """Create run_dir with command.txt, engine_cmd.txt, config.resolved.yaml, metadata.json, env.txt
    (+ git.diff when the working tree has uncommitted changes). Returns the metadata."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "command.txt").write_text(shlex.join(command) + "\n")
    # one engine → one line; several processes (replicas + router, a list of commands) → one line each
    cmds = [engine_cmd] if not engine_cmd or isinstance(engine_cmd[0], str) else engine_cmd
    (run_dir / "engine_cmd.txt").write_text("".join(shlex.join(c) + "\n" for c in cmds))
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(dict(config), sort_keys=False))
    diff = _git(repo, "diff", "HEAD", "--", ".", ":(exclude)results")  # run outputs are not "code changes"
    if diff:
        (run_dir / "git.diff").write_text(diff)
    meta = {
        # no .git in a container (Modal): the launcher passes the laptop checkout's commit / dirty flag
        "git_commit": _git(repo, "rev-parse", "HEAD").strip() or (env or {}).get("BENCH_GIT_COMMIT", ""),
        "git_dirty": bool(diff) or (env or {}).get("BENCH_GIT_DIRTY") == "1",
        "host": platform.node(),
        "python": platform.python_version(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **extra,
    }
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (run_dir / "env.txt").write_text("".join(f"{k}={v}\n" for k, v in _safe_env(env).items()))
    return meta


def append_run_index(index: Path, row: Mapping) -> None:
    """One row per run in results/runs.csv; the header is written once."""
    index = Path(index)
    new = not index.exists()
    index.parent.mkdir(parents=True, exist_ok=True)
    with index.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row), extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
