"""make pd-vllm-matrix — the vLLM PD debug matrix (plan pd-debug-vllm, note 19): which KV transfer variant
works between two L4 in one container, and how well. Run by scripts/ops/steps/pd-vllm-matrix.sh; alone:

    PYTHONPATH=src python -m cli.pd_vllm_matrix \\
        --experiment <run>/configs/capacity-best.yaml --engine vllm-default \\
        --engine-args '{"max-num-batched-tokens": 256, "linear-backend": "triton", "enforce-eager": true}' \\
        --replicas '{"n": 2, "policy": "pd", "pd_protocol": "vllm"}' \\
        --variants '{"push": {}, "pull": {"kv_connector": "NixlConnector"}}' \\
        --out results/runs/<id>/pd-matrix

Inputs: the experiment gives the model (and, without --engine, the engine preset + flags: the dry run's fake);
--engine replaces the engine AND its flags (--engine-args are then the new engine's own), as validate does.
Each variant = --replicas + its overrides (measure/domain/pd_vllm_matrix.py variant_spec). Stages default:
sequential 3 → concurrency 4 / 16 / 64 → ~4 req/s for 45 s; --dry shrinks them and skips the GPU probe.
Deadline: SESSION_DEADLINE (epoch s) - --margin-s; a variant that no longer fits is "not run".
Outputs (--out): probe.json, verdict.md (the table), verdict.json, <variant>/{result.json, *.server.log,
requests.*.jsonl, metrics<i>.txt}. Exit 0 even when variants fail (the table is the result).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from cli.run import _model
from measure.adapters.pd_vllm_matrix import run_matrix
from measure.domain.pd_vllm_matrix import DEFAULT_PROMPT_TOKENS, DEFAULT_STAGES, check_stages
from shared.config import CONFIG_DIR, load_experiment, read_yaml

DRY_STAGES = [
    {"name": "seq", "concurrency": 1, "n": 2},
    {"name": "c4", "concurrency": 4, "n": 4},
    {"name": "rate4", "rate": 4.0, "duration_s": 1},
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--experiment", type=Path, required=True, help="experiment YAML: model (+ engine without --engine)"
    )
    ap.add_argument("--engine", help="engine preset (configs/engines/<name>.yaml); replaces the experiment's")
    ap.add_argument("--engine-args", default="{}", help="JSON flags shared by both engines")
    ap.add_argument("--replicas", required=True, help="JSON base replica spec (policy pd, pd_protocol vllm)")
    ap.add_argument("--variants", required=True, help="JSON {name: overrides}, in run order")
    ap.add_argument("--stages", help="JSON stage list (default: seq, c4, c16, c64, rate4)")
    ap.add_argument("--prompt-tokens", default=",".join(map(str, DEFAULT_PROMPT_TOKENS)))
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--ready-timeout-s", type=float, default=600)
    ap.add_argument("--request-timeout-s", type=float, default=90)
    ap.add_argument(
        "--variant-estimate-s", type=float, default=300, help="skip a variant with less time left"
    )
    ap.add_argument("--margin-s", type=float, default=300, help="stop this long before SESSION_DEADLINE")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry", action="store_true", help="fake engine: tiny stages, no GPU probe, no pkill")
    return ap.parse_args(argv)


def setup(a: argparse.Namespace) -> dict:
    """The run_matrix keyword arguments of the command line."""
    exp = load_experiment(a.experiment)
    model_path, _ = _model(exp)
    if a.engine:
        preset = read_yaml(CONFIG_DIR / "engines" / f"{a.engine}.yaml")
        flags = json.loads(a.engine_args)
    else:
        eng = exp["engine"]
        preset = eng if isinstance(eng, dict) else read_yaml(CONFIG_DIR / "engines" / f"{eng}.yaml")
        flags = {**(exp.get("engine_args") or {}), **json.loads(a.engine_args)}
    variants = json.loads(a.variants)
    if not isinstance(variants, dict) or not variants:
        raise SystemExit("--variants: need a non-empty JSON object {name: overrides}")
    stages = check_stages(json.loads(a.stages) if a.stages else (DRY_STAGES if a.dry else DEFAULT_STAGES))
    deadline = os.environ.get("SESSION_DEADLINE")
    return {
        "base_spec": json.loads(a.replicas),
        "variants": variants,
        "preset": preset,
        "python": os.environ.get("ENGINE_PYTHON", sys.executable),
        "model_path": model_path,
        "engine_args": flags,
        "out_dir": a.out,
        "stages": stages,
        "lengths": [int(x) for x in a.prompt_tokens.split(",")],
        "max_tokens": 4 if a.dry else a.max_tokens,
        "ready_timeout_s": a.ready_timeout_s,
        "request_timeout_s": a.request_timeout_s,
        "deadline": float(deadline) - a.margin_s if deadline else None,
        "variant_estimate_s": a.variant_estimate_s,
        "dry": a.dry,
    }


def main(argv: list[str] | None = None) -> None:
    kw = setup(parse_args(argv))
    results = run_matrix(**kw)
    print((kw["out_dir"] / "verdict.md").read_text(), flush=True)
    print(f"[pd-matrix] {sum(r.get('verdict') == 'works' for r in results)}/{len(results)} variants work")


if __name__ == "__main__":
    main()
