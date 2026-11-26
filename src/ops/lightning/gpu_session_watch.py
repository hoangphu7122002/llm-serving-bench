"""TEMPORARY shim — deleted by the refactor-cleanup task together with scripts/session3|4.

The watcher moved to watch.py (plans, `scripts/ops/run_plan.sh`). The old session-3 dry-run integration tests
(tests/integration/scripts/test_dry_run.py) still build their fake-engine configs from here until the
refactor-plans PR replaces them.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def write_dry_run_configs(out: Path) -> dict[str, str]:
    """Probe / baseline / best-template experiments on the fake engine; returns the driver's env overrides."""
    import yaml

    out.mkdir(parents=True, exist_ok=True)
    spec = out / "spec.yaml"
    spec.write_text(  # short think time: the dry validation window is ~1 s
        "name: s\nclasses:\n  chat: {share: 1.0, first_tok: 20, out_tok: 8}\n"
        "turns: 1\nthink: {fixed_s: 0.2}\n"
    )
    fake = str(ROOT / "tests" / "fakes" / "fake_engine.py")
    engine = {
        "kind": "custom",
        "health": "/health",
        "command": [sys.executable, fake, "--port", "{port}", "--slowdown-at", "4"],
    }
    common = {
        "model_path": "-",
        "engine": engine,
        "workload": str(spec),
        "prompts": "words",
        "slo_tiers": {"standard": {"ttft_s": 1.0, "tpot_s": 0.050}},
        "pass_ratio": 0.9,
        "results_dir": str(out / "results"),
    }
    search = {"start": 2, "max_users": 16, "warmup_s": 0.2, "measure_s": 0.8, "rel_tol": 0}
    probe = {
        **common,
        "name": "dry-probe",
        "probe": {
            "concurrency": [1, 4],
            "warmup_s": 0.2,
            "measure_s": 0.8,
            "start_spread_s": 0.05,
            "ready_timeout_s": 3,
        },
        "variants": {
            "slow": {"decode-s": "0.008"},
            "broken": {"delay": "60"},  # never ready, like an OOM at start-up: the probe must go on
            "fast": {"decode-s": "0.002", "_env": {"SESSION3_DRY_MARK": "1"}},
        },
    }
    files = {
        "PROBE_EXP": probe,
        "BASE_EXP": {
            **common,
            "name": "dry-baseline",
            "search": search,
            "engine_args": {"decode-s": "0.008"},
        },
        "BEST_TEMPLATE": {**common, "name": "dry-best", "search": search},
    }
    prompts = out / "quality_prompts.txt"
    prompts.write_text(
        "Explain what a KV cache is.\nSummarise the plot of Hamlet in two lines.\nWrite a haiku about GPUs.\n"
    )
    env = {  # dry-run sizes for steps 04 / 06 (real values: 200 corpus prompts, 900 s at the predicted U)
        "QUALITY_PROMPTS_FILE": str(prompts),
        "QUALITY_N_PROMPTS": "3",
        "VALIDATION_MEASURE_S": "1",
        "VALIDATION_MAX_U": "8",
    }
    for key, exp in files.items():
        path = out / f"{key.lower()}.yaml"
        path.write_text(yaml.safe_dump(exp))
        env[key] = str(path)
    return env
