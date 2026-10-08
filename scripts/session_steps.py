"""Helpers for scripts/session3/*.sh (GPU session 3): build configs from winner.json, F7 quality, validation.

    PYTHONPATH=src python scripts/session_steps.py configs  --winner W --probe-exp P --template T --out DIR
    PYTHONPATH=src python scripts/session_steps.py quality  --f7 DIR/f7.json --out DIR
    PYTHONPATH=src python scripts/session_steps.py fp8-ok   DIR/quality.json  # exit 0 ok, 1 no, 2 unreadable
    PYTHONPATH=src python scripts/session_steps.py time-left --step validate  (exit 1 = skip)
    PYTHONPATH=src python scripts/session_steps.py validate --capacity-json C --experiment E --out FILE

Outputs (in DIR): capacity-best.yaml (bf16 winner), capacity-best-fp8.yaml (winner + FP8 weights + FP8 KV),
best.env (the winner's `_env`, `source` it before running), f7.json (two engines for the quality check);
quality.json (ok, kl, noise floor, verdict; ok=false + error if the step failed);
validation.yaml (one run at the predicted U, real think time).
The pure builders are importable and unit-tested; engines are only started by `quality`.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

import yaml

F7_MEM_FRACTION = 0.42  # two engines share one 24 GB L4
# noise floor = bf16 vs a harmless bf16 variant: same weights, the other attention kernel (different float
# summation order). Re-querying the same deterministic engine gives KL 0, so any change "failed" (run #3b).
NOISE_ATTENTION = {"flashinfer": "triton", "triton": "flashinfer"}
FP8_MODEL = "qwen3-4b-fp8"
FP8_KV_FLAGS = {"kv-cache-dtype": "fp8_e4m3"}  # verified against `launch_server --help` at session start
VALIDATION_MEASURE_S = 900  # ~15 min with the real think time
STEP_ESTIMATE_MIN = {"capacity-best-fp8": 25, "validate": 15}  # from the GPU3 time budget (2 h 15 cap)
MARGIN_MIN = 5  # copy results back + stop the Studio


def winner_args(winner: dict, probe_exp: dict) -> tuple[dict, dict]:
    """(engine_args, env) of the winning variant, from the probe experiment that defined it."""
    variants = probe_exp["variants"]
    if winner["variant"] not in variants:
        raise KeyError(f"winner {winner['variant']!r} is not a variant of the probe experiment")
    args = dict(variants[winner["variant"]] or {})
    env = {k: str(v) for k, v in (args.pop("_env", None) or {}).items()}
    return {**probe_exp.get("engine_args", {}), **args}, env


def build_configs(winner: dict, probe_exp: dict, template: dict) -> dict[str, dict]:
    """Capacity experiments for the best config (bf16 and FP8) and the F7 quality-check engines."""
    args, env = winner_args(winner, probe_exp)
    bf16 = {**template, "name": "g3-capacity-best", "engine_args": args}
    fp8 = {
        **template,
        "name": "g3-capacity-best-fp8",
        "model": FP8_MODEL,
        "engine_args": {**args, **FP8_KV_FLAGS},
    }
    fp8.pop("model_path", None)
    # a template with a literal model_path (tests, dry run) has no FP8 sibling: both engines use it
    ref_model = (
        {"model_path": template["model_path"]} if "model_path" in template else {"model": template["model"]}
    )
    cand_model = ref_model if "model_path" in template else {"model": FP8_MODEL}
    # F7 compares the model's answers, not speed: drop speculative decoding (lossless in theory), whose draft
    # model does not fit next to the target at 0.42 of an L4 (run #3b: eagle3 winner → OOM, FP8 never ran)
    plain = {k: v for k, v in args.items() if not k.startswith("speculative-")}
    f7 = {
        "model_ref": ref_model,
        "model_cand": cand_model,
        "engine": template["engine"],  # preset name or inline dict (the fake engine in the dry run)
        "mem_fraction_static": F7_MEM_FRACTION,
        "reference": {**plain, "mem-fraction-static": F7_MEM_FRACTION},
        "candidate": {**plain, **FP8_KV_FLAGS, "mem-fraction-static": F7_MEM_FRACTION},
        "noise": {
            **plain,
            "attention-backend": NOISE_ATTENTION.get(plain.get("attention-backend", "triton"), "flashinfer"),
            "mem-fraction-static": F7_MEM_FRACTION,
        },
        "env": env,
        "winner": winner["variant"],
    }
    return {"capacity-best": bf16, "capacity-best-fp8": fp8, "f7": f7, "env": env}


def env_lines(env: dict[str, str]) -> str:
    return "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items())


def skip_reason(
    now: float, deadline: float | None, needs_min: float, margin_min: float = MARGIN_MIN
) -> str | None:
    """Why a step must be skipped (not enough time before the session deadline), or None to run it."""
    if deadline is None:
        return None
    left_min = (deadline - now) / 60
    if left_min < needs_min + margin_min:
        return f"skipped: {max(left_min, 0):.0f} min left, needs ~{needs_min:g} (+{margin_min:g} margin)"
    return None


def build_validation(
    experiment: dict,
    capacity: dict,
    tier: str = "standard",
    measure_s: float = VALIDATION_MEASURE_S,
    max_users: int | None = None,
) -> tuple[dict, int]:
    """One run at the predicted U (Little, mean Z) with the REAL think time, exactly that level (`fixed`; a
    plain search would go on below a failing U), users starting in steady state (`stationary_start`)."""
    row = next(t for t in capacity["tiers"] if t["tier"] == tier)
    u = int(round(row["users_mean_z"]))
    if max_users:  # dry-run guard: the fake engine's R is tiny, so Little's U would be huge
        u = min(u, max_users)
    search = {**experiment.get("search", {}), "start": u, "max_users": u, "rel_tol": 0}
    search.update(fixed=True, stationary_start=True)
    search.update(measure_s=measure_s, max_measure_s=measure_s + 300)
    search.pop("min_requests", None)
    return {**experiment, "name": f"{experiment['name']}-validate", "search": search}, u


def quality_verdict(kl: dict, noise: dict) -> dict:
    from quality.domain.compare import Comparison, within_noise

    fields = ("compared", "matched", "top1_agree", "mean_kl")
    cand = Comparison(**{k: kl[k] for k in fields})
    floor = Comparison(**{k: noise[k] for k in fields})
    return {"kl": kl, "noise": noise, "within_noise": within_noise(cand, floor)}


def _engine(exp_dir: Path, name: str, model: dict, args: dict, env: dict, engine="sglang-default"):
    from cli.run import _model
    from measure.adapters.engine import Engine
    from shared.config import CONFIG_DIR, read_yaml

    path, _ = _model(model)
    preset = engine if isinstance(engine, dict) else read_yaml(CONFIG_DIR / "engines" / f"{engine}.yaml")
    return Engine(
        preset,
        python=os.environ.get("ENGINE_PYTHON", sys.executable),
        model_path=path,
        port=0,
        log_path=exp_dir / f"f7-{name}.server.log",
        overrides=args,
        env=env,
    )


def _kl(ref_url: str, cand_url: str, out: Path, prompts: list[str]) -> dict:
    import asyncio

    import httpx

    from cli.quality import run_kl

    async def go():
        async with httpx.AsyncClient(base_url=ref_url) as ref, httpx.AsyncClient(base_url=cand_url) as cand:
            return await run_kl(ref, cand, "default", prompts, n_tokens=32, top_k=5)

    result = {"check": "kl", **asyncio.run(go()).__dict__}
    out.write_text(json.dumps(result, indent=2))
    return result


def load_prompts(n: int, prompts_file: Path | None) -> list[str]:
    """Real corpus text (the session) or one prompt per line from a fixture file (dry run / offline)."""
    if prompts_file:
        lines = [x for x in prompts_file.read_text().splitlines() if x.strip()]
        return [lines[i % len(lines)] for i in range(n)]
    from cli.quality import _kl_prompts

    return _kl_prompts(n, 0)


def f7_placement(f7: dict, gpus: str, side: str = "candidate") -> tuple[dict, dict, dict, dict]:
    """(ref args, `side` args, ref env, `side` env); side = "candidate" (FP8) or "noise" (bf16 variant).

    With two GPUs (F7_GPUS="0,1") the second engine gets its own GPU and the engine's default memory fraction;
    otherwise both share one GPU at mem-fraction 0.42 each. SGLang 0.5.20 sizes the KV pool from the memory
    free at start, so a second engine on a shared L4 OOMs (run #3b, twice)."""
    ids = [g.strip() for g in gpus.split(",") if g.strip()]
    other = f7.get(side, f7["reference"])  # older f7.json without "noise": falls back to the reference flags
    if len(ids) < 2:
        return f7["reference"], other, f7["env"], f7["env"]
    own = lambda args: {k: v for k, v in args.items() if k != "mem-fraction-static"}  # noqa: E731
    return (
        own(f7["reference"]),
        own(other),
        {**f7["env"], "CUDA_VISIBLE_DEVICES": ids[0]},
        {**f7["env"], "CUDA_VISIBLE_DEVICES": ids[1]},
    )


def run_quality(
    f7: dict,
    out_dir: Path,
    n_prompts: int = 200,
    ready_timeout_s: float = 900,
    prompts_file: Path | None = None,
) -> dict:
    engine = f7.get("engine", "sglang-default")
    ref_args, cand_args, ref_env, cand_env = f7_placement(f7, os.environ.get("F7_GPUS", ""))
    _, noise_args, _, noise_env = f7_placement(f7, os.environ.get("F7_GPUS", ""), side="noise")
    ref = _engine(out_dir, "bf16", f7["model_ref"], ref_args, ref_env, engine)
    prompts = load_prompts(n_prompts, prompts_file)
    with ref:
        ref.wait_ready(ready_timeout_s)
        # one second engine at a time (fits next to the reference): FP8 first, then the bf16 noise variant
        with _engine(out_dir, "fp8", f7["model_cand"], cand_args, cand_env, engine) as cand:
            cand.wait_ready(ready_timeout_s)
            kl = _kl(ref.base_url, cand.base_url, out_dir / "kl.json", prompts)
        with _engine(out_dir, "bf16-noise", f7["model_ref"], noise_args, noise_env, engine) as alt:
            alt.wait_ready(ready_timeout_s)
            noise = _kl(ref.base_url, alt.base_url, out_dir / "kl-noise.json", prompts)
    result = quality_verdict(kl, noise)
    (out_dir / "quality.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def run_quality_soft(f7: dict, out_dir: Path, **kw) -> dict:
    """F7 must never take the session down: on any failure (OOM, engine crash) record it and report FP8 off.

    Both engines are context managers inside run_quality, so they are killed on the way out.
    """
    try:
        result = {"ok": True, **run_quality(f7, out_dir, **kw)}
    except Exception as e:
        print(f"WARNING: quality step failed, FP8 stays off: {e!r}", file=sys.stderr)
        result = {"ok": False, "error": repr(e), "within_noise": False}
        (out_dir / "quality.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def fp8_ok(path: Path) -> bool:
    return bool(path.exists() and json.loads(path.read_text()).get("within_noise", False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs")
    c.add_argument("--winner", type=Path, required=True)
    c.add_argument("--probe-exp", type=Path, required=True)
    c.add_argument("--template", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("quality")
    q.add_argument("--f7", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--n-prompts", type=int, default=200)
    q.add_argument(
        "--prompts-file", type=Path, help="one prompt per line (dry run); default: the real corpus"
    )
    f = sub.add_parser("fp8-ok")
    f.add_argument("quality_json", type=Path)
    v = sub.add_parser("validate")
    v.add_argument("--capacity-json", type=Path, required=True)
    v.add_argument("--experiment", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--tier", default="standard")
    v.add_argument("--measure-s", type=float, default=VALIDATION_MEASURE_S)
    v.add_argument("--max-users", type=int, help="clamp U (dry run only)")
    t = sub.add_parser("time-left", help="exit 1 when the session deadline leaves too little time for a step")
    t.add_argument("--step", required=True, choices=sorted(STEP_ESTIMATE_MIN))
    a = ap.parse_args()

    if a.cmd == "configs":
        cfgs = build_configs(
            json.loads(a.winner.read_text()),
            yaml.safe_load(a.probe_exp.read_text()),
            yaml.safe_load(a.template.read_text()),
        )
        a.out.mkdir(parents=True, exist_ok=True)
        for name in ("capacity-best", "capacity-best-fp8"):
            (a.out / f"{name}.yaml").write_text(yaml.safe_dump(cfgs[name], sort_keys=False))
        (a.out / "f7.json").write_text(json.dumps(cfgs["f7"], indent=2) + "\n")
        (a.out / "best.env").write_text(env_lines(cfgs["env"]))
    elif a.cmd == "quality":
        r = run_quality_soft(
            json.loads(a.f7.read_text()), a.out, n_prompts=a.n_prompts, prompts_file=a.prompts_file
        )
        print(json.dumps({"ok": r["ok"], "within_noise": r["within_noise"]}))
    elif a.cmd == "fp8-ok":
        try:
            ok = fp8_ok(a.quality_json)
        except Exception as e:  # unreadable verdict: FP8 off, but say so loudly (exit 2, not the quiet 1)
            print(f"WARNING: fp8-ok crashed ({e!r}); FP8 stays off", file=sys.stderr)
            sys.exit(2)
        print("fp8 within noise" if ok else "fp8 NOT within noise (or no verdict)")
        sys.exit(0 if ok else 1)
    elif a.cmd == "time-left":
        deadline = float(os.environ["SESSION_DEADLINE"]) if os.environ.get("SESSION_DEADLINE") else None
        why = skip_reason(time.time(), deadline, STEP_ESTIMATE_MIN[a.step])
        if why:
            print(f"{a.step} {why}")
        sys.exit(1 if why else 0)
    else:
        exp, u = build_validation(
            yaml.safe_load(a.experiment.read_text()),
            json.loads(a.capacity_json.read_text()),
            a.tier,
            a.measure_s,
            a.max_users,
        )
        if u <= 0:
            sys.exit("predicted U is 0: nothing to validate")
        a.out.write_text(yaml.safe_dump(exp, sort_keys=False))
        print(u)


if __name__ == "__main__":
    main()
