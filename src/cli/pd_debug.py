"""make pd-debug — the PD debug matrix (session 16b, docs/notes/18): why does the prefill → decode KV transfer
fail on 2 x L4, and which setting works? One fresh prefill (GPU0) + decode (GPU1) pair per variant, behind
the router (policy pd); per variant: engines ready?, sequential requests, waves of 2 / 4 / 8 / 16 / 64
concurrent requests (short + 3k-token prompts), an open-loop 4 req/s phase; then stop and clean up.

    PYTHONPATH=src python -m cli.pd_debug --experiment <run>/configs/capacity-best.yaml \\
        --engine-args '{"chunked-prefill-size": 256}' --spec "$PD_DEBUG" --out <session>/pd-debug [--quick]

--spec = the plan param PD_DEBUG (JSON: replicas, engine_args, probe, variants, sysctl;
measure/domain/pd_debug.py).
--quick: seconds-long probes (dry runs on the fake engine). The deadline is SESSION_DEADLINE − --margin-s.
Outputs: <out>/<variant>/{replica0-prefill,replica1-decode,router}.server.log, requests.jsonl, result.json;
<out>/summary.{md,json} (the verdict table). Resumable: a variant with result.json is not run again.
Never fails because a variant failed (exit 0 with the table); exit 2 = bad --spec.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from cli.run import _model
from measure.adapters.pd_debug import kill_leftovers, module_check, read_net, run_matrix, try_sysctl
from measure.adapters.replicas import ReplicaSet
from measure.domain.pd_debug import probe_settings, variants
from shared.config import CONFIG_DIR, load_experiment, read_yaml


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--experiment", type=Path, required=True, help="the validated config (model, engine, flags)"
    )
    ap.add_argument(
        "--engine-args", default="", help="JSON flags over the experiment's (VALIDATE_ENGINE_ARGS)"
    )
    ap.add_argument("--spec", required=True, help="JSON: the plan param PD_DEBUG")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quick", action="store_true", help="seconds-long probes (dry run)")
    ap.add_argument(
        "--margin-s", type=float, default=300, help="stop starting variants this long before the deadline"
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    try:
        spec = json.loads(a.spec)
        vs, settings = variants(spec), probe_settings(spec, quick=a.quick)
    except (ValueError, KeyError, TypeError) as e:
        print(f"pd-debug: bad --spec: {e}", file=sys.stderr)
        sys.exit(2)
    exp = load_experiment(a.experiment)
    model_path, _ = _model(exp)
    preset = (
        exp["engine"]
        if isinstance(exp["engine"], dict)
        else read_yaml(CONFIG_DIR / "engines" / f"{exp['engine']}.yaml")
    )
    base_args = {**(exp.get("engine_args") or {}), **(json.loads(a.engine_args) if a.engine_args else {})}
    python = os.environ.get("ENGINE_PYTHON", sys.executable)
    real = preset.get("kind") != "custom"  # the fake engine (dry runs): no GPU, no pkill, no sysctl

    def make_set(v: dict, log_dir: Path) -> ReplicaSet:
        return ReplicaSet(
            preset, python, model_path, log_dir, v["replicas"], overrides={**base_args, **v["engine_args"]}
        )

    gpu_read = None
    if real:
        from measure.adapters.gpu import nvml_read

        gpu_read = nvml_read
    deadline = (
        float(os.environ["SESSION_DEADLINE"]) - a.margin_s if os.environ.get("SESSION_DEADLINE") else None
    )
    extra = {
        "experiment": str(a.experiment),
        "engine_args": base_args,
        "probe": settings,
        "sysctl": try_sysctl(spec.get("sysctl") or {}) if real else "not tried (fake engine)",
        "net_start": read_net(),
    }
    records = run_matrix(
        vs,
        settings,
        a.out,
        make_set,
        deadline=deadline,
        cleanup=(lambda: kill_leftovers(gpu_read)) if real else None,
        check_module=(lambda m: module_check(python, m)) if real else None,
        net=True,
        extra=extra,
        min_variant_s=60 if a.quick else 240,
    )
    print((a.out / "summary.md").read_text())
    print(f"pd-debug: {len(records)} variants → {a.out}/summary.md", flush=True)


if __name__ == "__main__":
    main()
