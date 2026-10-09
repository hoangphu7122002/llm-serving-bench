"""Helpers for scripts/session4/*.sh (GPU session 4): preflight, quality pack + gate, configs, time guards.

    PYTHONPATH=src python scripts/session4_steps.py preflight     --session-exp S --out DIR [--help-file F]
    PYTHONPATH=src python scripts/session4_steps.py quality       --session-exp S --preflight P --out DIR
    PYTHONPATH=src python scripts/session4_steps.py gate          --session-exp S --scores Q --out FILE
    PYTHONPATH=src python scripts/session4_steps.py probe-config  --probe-exp P --preflight J --out FILE
    PYTHONPATH=src python scripts/session4_steps.py allowed       --probe-exp P --session-exp S --gate G
    PYTHONPATH=src python scripts/session4_steps.py best-config   --winner W --probe-exp P --template T
                                                                   --out DIR
    PYTHONPATH=src python scripts/session4_steps.py cache-configs --best-exp E --capacity-json C --on T
                                                                   --off T --preflight J --out DIR
    PYTHONPATH=src python scripts/session4_steps.py time-left     --step NAME        (exit 1 = skip)
    PYTHONPATH=src python scripts/session4_steps.py deadline      --reserve-min M    (epoch, or nothing)

Outputs: preflight.json {int4_ok, hicache_ok, generate_ok, errors, missing_flags, engines} ·
quality/raw/<label>.jsonl + quality/labels.json (per label: ok / skipped / error) ·
quality_gate.json {label: {pass, reasons}} · configs/probe.yaml (variants on failed weights dropped) ·
configs/capacity-best.yaml + best.env · configs/cache-{on,off,hicache}.yaml.
Every GPU helper fails soft: it records why and the session goes on.
The pure builders are importable and unit-tested (tests/unit/scripts/test_session4_steps.py); engines are
only started by `preflight` and `quality`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))  # session_steps (shared helpers of session 3)
from session_steps import build_validation, env_lines, skip_reason  # noqa: E402

PRIVATE = ("_env", "_model", "_sampling", "_concurrency")  # per-variant keys that are not engine flags
KV_FLAG = "kv-cache-dtype"
HICACHE_FLAGS = {"enable-hierarchical-cache": True, "hicache-size": 8}
# minutes per step / unit on 1×L4 (runbook-gpu-session-4.md); MARGIN = report + push + copy back
STEP_ESTIMATE_MIN = {
    "quality-label": 8,
    "probe-variant": 10,
    "capacity": 45,
    "validate": 18,
    "cache-run": 17,
}
MARGIN_MIN = 10
SESSION3_STANDARD_USERS = 214  # session 3: flashinfer-mixed bf16, standard tier (note 06 §3) — fallback U
CACHE_MEASURE_S = 600
CACHE_RUNS = ("on", "off", "hicache")


# ---- pure builders ------------------------------------------------------------------------------------


def engine_args(base: dict, entry: dict | None) -> tuple[dict, dict, str | None]:
    """(flags, env, model) of one engine entry merged over the base flags; private keys popped."""
    entry = dict(entry or {})
    env = {k: str(v) for k, v in (entry.pop("_env", None) or {}).items()}
    model = entry.pop("_model", None)
    for k in PRIVATE:
        entry.pop(k, None)
    return {**base, **entry}, env, model


def weights_key(entry: dict | None) -> tuple[str | None, str | None]:
    """What changes the numbers: (weights, KV dtype). Kernels, chunking and scheduling do not (by design)."""
    entry = entry or {}
    return entry.get("_model"), entry.get(KV_FLAG)


def label_for(variant: dict | None, labels: dict, noise: str | None = None) -> str | None:
    """The quality label whose weights + KV dtype match the variant's (the noise label never matches)."""
    key = weights_key(variant)
    return next((name for name, e in labels.items() if name != noise and weights_key(e) == key), None)


def is_check_variant(variant: dict | None) -> bool:
    """A variant with its own sampling or levels (e.g. bf16-t07) is a side check, never a winner."""
    return bool(variant) and ("_sampling" in variant or "_concurrency" in variant)


def failed_models(preflight: dict, engines: dict) -> set[str]:
    """Weights the preflight could not serve (only the int4 engine has its own weights)."""
    out = set()
    if preflight.get("int4_ok") is False and (engines.get("int4") or {}).get("_model"):
        out.add(engines["int4"]["_model"])
    return out


def drop_failed(entries: dict, bad_models: set[str]) -> tuple[dict, list[str]]:
    """(kept entries, dropped names): entries whose `_model` failed the preflight are dropped."""
    kept = {k: v for k, v in entries.items() if (v or {}).get("_model") not in bad_models}
    return kept, [k for k in entries if k not in kept]


def allowed_variants(
    variants: dict, labels: dict, reference: str, noise: str | None, gate: dict | None
) -> list[str]:
    """Variants that may win: no side check, a quality label, and that label is the reference or passed."""
    out = []
    for name, v in variants.items():
        label = label_for(v, labels, noise)
        if is_check_variant(v) or label is None:
            continue
        if label == reference or (gate or {}).get(label, {}).get("pass"):
            out.append(name)
    return out


def best_config(winner: str, probe_exp: dict, template: dict) -> tuple[dict, dict]:
    """(capacity experiment, env) for the winner: template + base flags + the winner's flags and weights."""
    variants = probe_exp["variants"]
    if winner not in variants:
        raise KeyError(f"winner {winner!r} is not a variant of the probe experiment")
    flags, env, model = engine_args(probe_exp.get("engine_args", {}), variants[winner])
    exp = {**template, "engine_args": flags, "winner": winner}
    if model and "model_path" not in template:  # a literal model_path (dry run) serves every variant
        exp["model"] = model
    return exp, env


def standard_users(capacity: dict | None, tier: str = "standard") -> int | None:
    if not capacity:
        return None
    row = next((t for t in capacity.get("tiers", []) if t["tier"] == tier), None)
    return int(round(row["users_mean_z"])) if row and row.get("c_max") else None


def cache_configs(
    best: dict,
    templates: dict[str, dict],
    users: int,
    hicache_ok: bool,
    measure_s: float = CACHE_MEASURE_S,
) -> dict[str, dict]:
    """Fixed-level steady-state runs at U with the winner's engine: radix on, off, HiCache (if it started).

    Template engine_args go over the winner's; weights, sampling and canary come from the winner's config."""
    out = {}
    for run in CACHE_RUNS:
        if run == "hicache" and not hicache_ok:
            continue
        t = templates["off" if run == "off" else "on"]
        flags = {**best.get("engine_args", {}), **t.get("engine_args", {})}
        if run == "hicache":
            flags |= HICACHE_FLAGS
        exp = {**t, "name": f"g4-cache-{run}", "engine_args": flags}
        for key in ("model", "model_path", "engine", "sampling", "canary", "slo_tiers", "pass_ratio"):
            if key in best:
                exp[key] = best[key]
        if "model_path" in exp:
            exp.pop("model", None)
        cap = {"tiers": [{"tier": "standard", "users_mean_z": users}]}
        exp, _ = build_validation(exp, cap, measure_s=measure_s)
        exp["name"] = f"g4-cache-{run}"
        out[f"cache-{run}"] = exp
    return out


def deadline_for(session_deadline: float | None, reserve_min: float) -> float | None:
    return None if session_deadline is None else session_deadline - 60 * reserve_min


# ---- engines (preflight, quality) ---------------------------------------------------------------------


def _engine(session_exp: dict, entry: dict | None, log_path: Path):
    from cli.run import _model
    from measure.adapters.engine import Engine
    from shared.config import CONFIG_DIR, read_yaml

    flags, env, model = engine_args(session_exp.get("engine_args", {}), entry)
    if model and "model_path" not in session_exp:
        path, _ = _model({"model": model})
    else:
        path, _ = _model(session_exp)
    eng = session_exp["engine"]
    preset = eng if isinstance(eng, dict) else read_yaml(CONFIG_DIR / "engines" / f"{eng}.yaml")
    return Engine(
        preset,
        python=os.environ.get("ENGINE_PYTHON", sys.executable),
        model_path=path,
        port=0,
        log_path=log_path,
        overrides=flags,
        env=env,
    )


def check_chat(url: str) -> str:
    import httpx

    body = {
        "model": "default",
        "messages": [{"role": "user", "content": "Say hello in three words."}],
        "max_tokens": 16,
        "temperature": 0,
    }
    r = httpx.post(f"{url}/v1/chat/completions", json=body, timeout=120)
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    if not text or not text.strip():
        raise ValueError("empty chat answer")
    return text


def check_generate(url: str) -> int:
    """SGLang /generate with prompt logprobs (the quality pack's lm tasks): returns the positions seen."""
    import httpx

    body = {
        "text": "The quick brown fox jumps over the lazy dog.",
        "sampling_params": {"max_new_tokens": 1, "temperature": 0},
        "return_logprob": True,
        "logprob_start_len": 0,
        "top_logprobs_num": 1,
    }
    r = httpx.post(f"{url}/generate", json=body, timeout=120)
    r.raise_for_status()
    meta = r.json()["meta_info"]
    tokens, tops = meta["input_token_logprobs"], meta["input_top_logprobs"]
    if not tokens or len(tokens) != len(tops):
        raise ValueError(f"bad prompt logprobs: {len(tokens or [])} tokens, {len(tops or [])} top lists")
    return len(tokens)


def missing_flags(help_text: str, flags: list[str]) -> list[str]:
    return [f for f in flags if f"--{f}" not in help_text]


def run_preflight(session_exp: dict, out_dir: Path, help_text: str | None = None) -> dict:
    """Smoke-start each preflight engine (health + one chat + /generate logprobs); never raises."""
    cfg = session_exp.get("preflight", {})
    result: dict = {"errors": [], "engines": {}, "missing_flags": []}
    if help_text is not None:
        result["missing_flags"] = missing_flags(help_text, cfg.get("flags", []))
        result["errors"] += [f"flag --{f} missing in this sglang" for f in result["missing_flags"]]
    gen: list[bool] = []
    for name, entry in (cfg.get("engines") or {}).items():
        rec: dict = {"ok": False}
        flags = engine_args({}, entry)[0]
        missing = [f for f in flags if f in result["missing_flags"]]
        if missing:
            rec["error"] = f"flags missing: {missing}"
        else:
            t0 = time.time()
            try:
                with _engine(session_exp, entry, out_dir / "preflight" / f"{name}.server.log") as eng:
                    eng.wait_ready(cfg.get("ready_timeout_s", 900))
                    rec["ready_s"] = round(time.time() - t0, 1)
                    rec["chat"] = check_chat(eng.base_url)[:200]
                    rec["ok"] = True
                    try:
                        rec["generate_positions"] = check_generate(eng.base_url)
                        gen.append(True)
                    except Exception as e:
                        rec["generate_error"] = f"{type(e).__name__}: {e}"[-300:]
                        result["errors"].append(f"{name} /generate: {rec['generate_error']}")
                        gen.append(False)
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"[-600:]
        if not rec["ok"]:
            result["errors"].append(f"{name}: {rec['error']}")
        result["engines"][name] = rec
    engines = result["engines"]
    result["int4_ok"] = engines.get("int4", {}).get("ok", False)
    result["hicache_ok"] = engines.get("hicache", {}).get("ok", False)
    result["generate_ok"] = bool(gen) and all(gen)
    (out_dir / "preflight.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def run_quality(
    session_exp: dict,
    preflight: dict | None,
    out_dir: Path,
    corpus_dir: Path | None = None,
    deadline: float | None = None,
) -> dict:
    """One engine at a time: start → quality pack → stop. Existing raw files are kept (resume)."""
    from cli.quality import pack
    from workload.corpus.adapters import DATA_DIR

    cfg = session_exp["quality"]
    raw = out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "labels.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    engines = (session_exp.get("preflight") or {}).get("engines") or {}
    labels, dropped = drop_failed(cfg["labels"], failed_models(preflight or {}, engines))
    for name in dropped:
        status[name] = {"status": "skipped", "why": "its weights failed the preflight"}
    for label, entry in labels.items():
        out = raw / f"{label}.jsonl"
        if out.exists():
            status.setdefault(label, {"status": "ok", "why": "raw file already there"})
            continue
        why = skip_reason(time.time(), deadline, STEP_ESTIMATE_MIN["quality-label"], 0)
        if why:
            status[label] = {"status": "skipped", "why": why}
            print(f"[quality] {label} {why}", flush=True)
            continue
        t0 = time.time()
        try:
            with _engine(session_exp, entry, out_dir / f"{label}.server.log") as eng:
                eng.wait_ready(cfg.get("ready_timeout_s", 900))
                r = pack(
                    eng.base_url,
                    label,
                    out,
                    cfg.get("n", 50),
                    cfg.get("seed", 0),
                    cfg.get("concurrency", 16),
                    "default",
                    corpus_dir or DATA_DIR / "corpus",
                )
            if not r["n_tasks"]:  # an empty / missing held-out corpus would "pass" every threshold
                raise RuntimeError(f"no quality tasks built (corpus {corpus_dir or DATA_DIR / 'corpus'})")
            status[label] = {"status": "ok", "errors": r["errors"], "s": round(time.time() - t0)}
        except Exception as e:
            out.unlink(missing_ok=True)
            status[label] = {"status": "error", "why": f"{type(e).__name__}: {e}"[-600:]}
            print(f"[quality] {label} FAILED, continuing: {status[label]['why'][-200:]}", flush=True)
        status_path.write_text(json.dumps(status, indent=2) + "\n")
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    return status


# ---- dry run ------------------------------------------------------------------------------------------


def write_dry_configs(out: Path) -> dict[str, str]:
    """Session-4 experiments on the fake engine (tiny windows); returns the driver's env overrides."""
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    out.mkdir(parents=True, exist_ok=True)
    spec_mod = importlib.util.spec_from_file_location(
        "fake_corpus", root / "tests" / "fakes" / "fake_corpus.py"
    )
    fake_corpus = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(fake_corpus)
    fake_corpus.write_corpus(out / "corpus", n_per_class=60)
    spec = out / "spec.yaml"
    spec.write_text(  # two turns (the prefix cache has something to reuse), short think time
        "name: s\nclasses:\n  chat: {share: 1.0, first_tok: 20, followup_tok: 5, out_tok: 8}\n"
        "turns: 2\nthink: {fixed_s: 0.2}\n"
    )
    fake = str(root / "tests" / "fakes" / "fake_engine.py")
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
        "sampling": {"temperature": 0},
        "seed": 0,
    }
    int4 = {"_model": "qwen3-4b-w4a16"}
    kv = {KV_FLAG: "fp8_e4m3"}
    session = {
        **common,
        "name": "dry-session",
        "engine_args": {},
        "preflight": {
            "ready_timeout_s": 5,
            "flags": [],
            "engines": {"int4": int4, "hicache": dict(HICACHE_FLAGS)},
        },
        "quality": {
            "n": 3,
            "concurrency": 4,
            "ready_timeout_s": 5,
            "reference": "bf16",
            "noise": "bf16-noise",
            "labels": {
                "bf16": {},
                "fp8": {"_model": "qwen3-4b-fp8", **kv},
                "int4": {**int4, "quality-noise": 0.5},  # spoiled answers: fails the gate
                "int4-kvfp8": {**int4, **kv},
                "bf16-noise": {"attention-backend": "triton"},
            },
        },
    }
    probe = {
        **common,
        "name": "dry-probe",
        "canary": {"every_s": 0.3, "max_tokens": 8},
        "probe": {"concurrency": [1, 4], "warmup_s": 0.2, "measure_s": 0.8, "start_spread_s": 0.05},
        "variants": {
            "bf16": {"decode-s": "0.03"},  # TPOT 60 ms at C = 4: fails the SLO
            "fp8": {"_model": "qwen3-4b-fp8", **kv, "decode-s": "0.01"},
            "int4": {**int4, "decode-s": "0.002"},  # fastest, fewest flags — but its quality fails
            "int4-kvfp8": {**int4, **kv, "decode-s": "0.003"},
            "bf16-t07": {
                "decode-s": "0.03",
                "_sampling": {"temperature": 0.7},
                "_concurrency": [4],
                "_env": {"SESSION4_DRY_MARK": "1"},
            },
        },
    }
    search = {"start": 2, "max_users": 8, "warmup_s": 0.2, "measure_s": 0.8, "rel_tol": 0}
    best = {**common, "name": "dry-best", "engine_args": {}, "canary": {"every_s": 0.3}, "search": search}
    cache_search = {"warmup_s": 0.2, "measure_s": 1}
    on = {
        **common,
        "name": "dry-cache-on",
        "engine_args": {"enable-cache-report": True},
        "search": cache_search,
    }
    off = {
        **on,
        "name": "dry-cache-off",
        "engine_args": {"enable-cache-report": True, "disable-radix-cache": True},
    }
    files = {
        "SESSION_EXP": session,
        "PROBE_EXP": probe,
        "BEST_TEMPLATE": best,
        "CACHE_ON_TEMPLATE": on,
        "CACHE_OFF_TEMPLATE": off,
    }
    env = {  # dry-run sizes (real: 900 s validation, 600 s per cache run at the predicted U)
        "QUALITY_CORPUS_DIR": str(out / "corpus"),
        "VALIDATION_MEASURE_S": "1",
        "VALIDATION_MAX_U": "4",
        "CACHE_MEASURE_S": "1",
        "CACHE_MAX_U": "4",
    }
    for key, exp in files.items():
        path = out / f"{key.lower()}.yaml"
        path.write_text(yaml.safe_dump(exp, sort_keys=False))
        env[key] = str(path)
    return env


# ---- command line -------------------------------------------------------------------------------------


def _read(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    text = path.read_text()
    return json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)


def _session_deadline() -> float | None:
    v = os.environ.get("SESSION_DEADLINE")
    return float(v) if v else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--session-exp", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--help-file", type=Path, help="sglang --help output (flags check); none in a dry run")
    q = sub.add_parser("quality")
    q.add_argument("--session-exp", type=Path, required=True)
    q.add_argument("--preflight", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True, help="quality dir: raw/<label>.jsonl + labels.json")
    q.add_argument("--corpus-dir", type=Path, help="default: data/corpus")
    q.add_argument("--reserve-min", type=float, default=0, help="minutes to keep for the later steps")
    g = sub.add_parser("gate")
    g.add_argument("--session-exp", type=Path, required=True)
    g.add_argument("--scores", type=Path, required=True, help="report/quality.json of `cli.quality score`")
    g.add_argument("--out", type=Path, required=True)
    pc = sub.add_parser("probe-config")
    pc.add_argument("--probe-exp", type=Path, required=True)
    pc.add_argument("--session-exp", type=Path, required=True)
    pc.add_argument("--preflight", type=Path, required=True)
    pc.add_argument("--out", type=Path, required=True)
    al = sub.add_parser("allowed")
    al.add_argument("--probe-exp", type=Path, required=True)
    al.add_argument("--session-exp", type=Path, required=True)
    al.add_argument("--gate", type=Path, required=True)
    b = sub.add_parser("best-config")
    b.add_argument("--winner", type=Path, required=True)
    b.add_argument("--probe-exp", type=Path, required=True)
    b.add_argument("--template", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("cache-configs")
    c.add_argument("--best-exp", type=Path, required=True)
    c.add_argument("--capacity-json", type=Path, required=True)
    c.add_argument("--on", type=Path, required=True)
    c.add_argument("--off", type=Path, required=True)
    c.add_argument("--preflight", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--measure-s", type=float, default=CACHE_MEASURE_S)
    c.add_argument("--max-users", type=int, help="cap U (a run must fit; dry run: tiny)")
    c.add_argument("--fallback-users", type=int, default=SESSION3_STANDARD_USERS)
    t = sub.add_parser("time-left", help="exit 1 when the session deadline leaves too little time")
    t.add_argument("--step", required=True, choices=sorted(STEP_ESTIMATE_MIN))
    t.add_argument("--reserve-min", type=float, default=0, help="minutes to keep for the later steps")
    d = sub.add_parser("deadline", help="print SESSION_DEADLINE − reserve (nothing when no deadline)")
    d.add_argument("--reserve-min", type=float, required=True)
    a = ap.parse_args(argv)

    if a.cmd == "preflight":
        a.out.mkdir(parents=True, exist_ok=True)
        help_text = a.help_file.read_text() if a.help_file and a.help_file.exists() else None
        r = run_preflight(_read(a.session_exp), a.out, help_text)
        print(json.dumps({k: r[k] for k in ("int4_ok", "hicache_ok", "generate_ok", "errors")}, indent=2))
    elif a.cmd == "quality":
        dl = deadline_for(_session_deadline(), a.reserve_min + MARGIN_MIN)
        r = run_quality(_read(a.session_exp), _read(a.preflight), a.out, a.corpus_dir, dl)
        print(json.dumps(r, indent=2))
        sys.exit(1 if any(v["status"] == "error" for v in r.values()) else 0)
    elif a.cmd == "gate":
        from quality.domain.score import gate_all

        cfg = _read(a.session_exp)["quality"]
        scores = _read(a.scores)["labels"]
        ref, noise = cfg.get("reference", "bf16"), cfg.get("noise")
        gate = gate_all(scores, ref, noise if noise in scores else None)
        a.out.write_text(json.dumps(gate, indent=2) + "\n")
        for label, v in gate.items():
            print(f"{label}: {'PASS' if v['pass'] else 'FAIL'} {'; '.join(v['reasons'])}")
    elif a.cmd == "probe-config":
        probe, session = _read(a.probe_exp), _read(a.session_exp)
        pre = _read(a.preflight) or {}
        bad = failed_models(pre, (session.get("preflight") or {}).get("engines") or {})
        probe["variants"], dropped = drop_failed(probe["variants"], bad)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(yaml.safe_dump(probe, sort_keys=False))
        print(f"dropped (weights failed the preflight): {dropped}" if dropped else "all variants kept")
    elif a.cmd == "allowed":
        probe, cfg = _read(a.probe_exp), _read(a.session_exp)["quality"]
        gate = _read(a.gate)
        if gate is None:
            print("no quality gate: only reference-weight variants may win", file=sys.stderr)
        ok = allowed_variants(
            probe["variants"], cfg["labels"], cfg.get("reference", "bf16"), cfg.get("noise"), gate
        )
        print(",".join(ok))
    elif a.cmd == "best-config":
        winner = _read(a.winner)["variant"]
        exp, env = best_config(winner, _read(a.probe_exp), _read(a.template))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "capacity-best.yaml").write_text(yaml.safe_dump(exp, sort_keys=False))
        (a.out / "best.env").write_text(env_lines(env))
        print(f"capacity-best.yaml: winner {winner}")
    elif a.cmd == "cache-configs":
        best = _read(a.best_exp)
        users = standard_users(_read(a.capacity_json))
        source = str(a.capacity_json)
        if users is None:
            users, source = a.fallback_users, f"session-3 fallback ({a.fallback_users})"
        if a.max_users:
            users = min(users, a.max_users)
        pre = _read(a.preflight) or {}
        cfgs = cache_configs(
            best, {"on": _read(a.on), "off": _read(a.off)}, users, pre.get("hicache_ok", False), a.measure_s
        )
        a.out.mkdir(parents=True, exist_ok=True)
        for name, exp in cfgs.items():
            (a.out / f"{name}.yaml").write_text(yaml.safe_dump(exp, sort_keys=False))
        print(f"U={users} (from {source}): {' '.join(cfgs)}")
    elif a.cmd == "time-left":
        why = skip_reason(
            time.time(), _session_deadline(), STEP_ESTIMATE_MIN[a.step] + a.reserve_min, MARGIN_MIN
        )
        if why:
            print(f"{a.step} {why}")
        sys.exit(1 if why else 0)
    else:
        dl = deadline_for(_session_deadline(), a.reserve_min)
        if dl is not None:
            print(int(dl))


if __name__ == "__main__":
    main()
