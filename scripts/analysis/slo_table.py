"""One table of measured SLO attainment for every load level in results/runs/ (docs/results/results-slo-table.md).

    python scripts/analysis/slo_table.py [--runs results/runs] [--out docs/results/results-slo-table.md]

CPU only, stdlib + yaml. Reads the light files committed in git: <group>/levels/[rep<k>_]U=<U>.json (attainment, n,
n_failed, client_lag_p99_ms), <group>/config.resolved.yaml and metadata.json (engine, layout, GPUs, and the noise-gate
label "noise": {"label": "noisy"} of runs with VALIDATE_TELEMETRY, shown as "[noisy]" after the session). No parquet needed.
A group = a folder holding levels/ next to its config.resolved.yaml (validate/, capacity-best/, cache-on/ ...).
Pass rule = the repo's capacity-edge rule (see report/report.md of sessions 12a/12b): 1 seed -> mean >= 0.90;
>= 2 seeds -> mean - sd >= 0.90 (sample sd, n - 1). The 0.90 comes from configs/slo.yaml (pass_ratio).
Pure helpers (no I/O): config_label, aggregate, passes, render, cross_check; tests: tests/unit/scripts/test_slo_table.py.
"""

# ruff: noqa: E501  (report-printing script: wide table lines)
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
TIERS = ("strict", "standard", "relaxed")
LEVEL_RE = re.compile(r"(?:rep(\d+)_)?U=(\d+)\.json")
SESSION_RE = re.compile(r"_session(\w+?)_")

# Numbers quoted in the notes, to be compared with the table: (note, session id, U, seed or None, tier, value[, sd]).
# 10 §1 (1 seed, SGLang FP8 chunk 256 = 8a, U 300/450 = 4e; vLLM triton 256 = 8b, U 450 = 7b); 15 §1 (3 seeds); 16 §8.
QUOTED: list[tuple] = []


def _q(
    note: str, session: str, u: int, strict: float, standard: float, relaxed: float, seed: int | None = None
) -> None:
    for tier, v in zip(TIERS, (strict, standard, relaxed), strict=True):
        QUOTED.append((note, session, u, seed, tier, v))


for _s, _u, _v in (
    ("8a", 150, (0.752, 0.898, 0.952)),
    ("8a", 225, (0.717, 0.956, 1.000)),
    ("4e", 300, (0.587, 0.860, 0.931)),
    ("4e", 450, (0.459, 0.842, 0.982)),
    ("8a", 600, (0.198, 0.521, 0.872)),
    ("8a", 750, (0.045, 0.140, 0.327)),
    ("8a", 900, (0.001, 0.009, 0.042)),
    ("8b", 150, (0.724, 0.901, 0.949)),
    ("8b", 225, (0.665, 0.953, 1.000)),
    ("8b", 300, (0.575, 0.912, 0.988)),
    ("7b", 450, (0.435, 0.825, 0.915)),
    ("8b", 600, (0.229, 0.706, 0.935)),
    ("8b", 750, (0.092, 0.367, 0.574)),
    ("8b", 900, (0.006, 0.037, 0.111)),
):
    _q("10", _s, _u, *_v)
for _s, _u, _v in (
    ("12a", 260, (0.599, 0.886, 0.973)),
    ("12a", 560, (0.186, 0.506, 0.804)),
    ("12b", 320, (0.535, 0.861, 0.961)),
    ("12b", 615, (0.169, 0.565, 0.802)),
    ("15a", 400, (0.719, 0.895, 0.942)),
    ("15a", 520, (0.677, 0.921, 0.981)),
    ("15a", 800, (0.462, 0.828, 0.971)),
    ("15b", 400, (0.606, 0.880, 0.929)),
    ("15b", 520, (0.621, 0.872, 0.984)),
    ("15b", 800, (0.284, 0.641, 0.881)),
    ("15b", 1100, (0.0, 0.0, 0.0)),
    ("15c", 400, (0.722, 0.916, 0.946)),
    ("15c", 520, (0.724, 0.951, 0.994)),
    ("15c", 800, (0.502, 0.882, 0.977)),
    ("15c", 1100, (0.257, 0.709, 0.844)),
    ("15e", 520, (0.587, 0.930, 0.985)),
    ("15e", 800, (0.345, 0.824, 0.973)),
    ("16d", 400, (0.321, 0.569, 0.779)),
    ("16d", 520, (0.117, 0.243, 0.393)),
    ("16d", 800, (0.0, 0.0, 0.0)),
    ("16d", 1100, (0.0, 0.0, 0.0)),
    ("16e", 400, (0.460, 0.736, 0.891)),
    ("16e", 520, (0.360, 0.617, 0.833)),
    ("16e", 800, (0.0, 0.0, 0.0)),
    ("16e", 1100, (0.0, 0.0, 0.0)),
):
    _q("15" if _s.startswith("12") else "16", _s, _u, *_v)
for _seed, _v in ((1, (0.701, 0.902, 0.956)), (2, (0.651, 0.935, 0.988)), (3, (0.725, 0.956, 0.999))):
    _q("16", "15d", 520, *_v, seed=_seed)
# sd quoted in note 15 §1 (mean +- sd): (session, U, tier) -> sd
QUOTED_SD = {
    ("12a", 260, "strict"): 0.009, ("12a", 260, "standard"): 0.021, ("12a", 260, "relaxed"): 0.020,
    ("12a", 560, "strict"): 0.056, ("12a", 560, "standard"): 0.149, ("12a", 560, "relaxed"): 0.125,
    ("12b", 320, "strict"): 0.069, ("12b", 320, "standard"): 0.045, ("12b", 320, "relaxed"): 0.039,
    ("12b", 615, "strict"): 0.085, ("12b", 615, "standard"): 0.144, ("12b", 615, "relaxed"): 0.101,
}  # fmt: skip


def pass_ratio() -> float:
    return float(yaml.safe_load((ROOT / "configs" / "slo.yaml").read_text())["pass_ratio"])


def session_id(run_name: str, group: str) -> str:
    """'20261009-1254_session4_quant-cache' + 'cache-on' -> '4/cache-on'; group 'validate' is left out."""
    m = SESSION_RE.search(run_name)
    sid = m.group(1) if m else run_name
    return sid if group in ("", "validate") else f"{sid}/{group}"


def config_label(cfg: dict) -> tuple[str, str]:
    """(layout label, engine label) from a config.resolved.yaml dict; GPUs are added by the caller."""
    eng = cfg.get("engine", "?").removesuffix("-default")
    a = cfg.get("engine_args") or {}
    parts = ["fp8" if "fp8" in cfg.get("model", "") else "bf16"]
    if "kv-cache-dtype" in a:
        parts.append(f"kv {a['kv-cache-dtype'].split('_')[0]}")
    if "chunked-prefill-size" in a:
        parts.append(f"chunk {a['chunked-prefill-size']}")
    if "max-num-batched-tokens" in a:
        parts.append(f"budget {a['max-num-batched-tokens']}")
    for key, tag in (
        ("attention-backend", "flashinfer"),
        ("enable-mixed-chunk", "mixed"),
        ("enable-cache-report", "cache-report"),
        ("linear-backend", None),
        ("enable-torch-compile", "compile"),
        ("schedule-policy", None),
        ("disable-radix-cache", "radix off"),
        ("enable-hierarchical-cache", "hicache"),
    ):
        if key in a:
            parts.append(tag or f"{key.split('-')[0]} {a[key]}")
    lo = cfg.get("lora")
    if lo:
        rank = a.get("max-lora-rank", "?")
        slots = a.get("max-loras-per-batch", a.get("max-loras", "?"))
        parts.append(f"LoRA n{lo.get('n')} r{rank} {lo.get('dist')} slots {slots}")
        if "lora-backend" in a:
            parts.append(f"lora-backend {a['lora-backend']}")
    rp = cfg.get("replicas")
    if rp:
        pol = rp.get("policy", "?")
        if pol == "length_aware":
            parts.append(f"replicas length-aware thr {rp.get('long_threshold_tokens')}")
        elif pol == "pd":
            pc = (rp.get("role_args") or {}).get("prefill", {}).get("chunked-prefill-size")
            parts.append("PD 1 prefill + 1 decode" + (f" (prefill chunk {pc})" if pc else ""))
        else:
            parts.append(f"replicas {pol}")
    if "tp-size" in a:
        parts.append(f"TP={a['tp-size']}")
    model = cfg.get("model", "")
    if model and not model.startswith(("qwen3-4b", "qwen3-0.6b")):
        parts.append(
            f"model {model}"
        )  # other weights (30B-A3B, the VL model): rows must not look like the 4B
    for sc in cfg.get("sidecars") or []:  # models sharing the GPU with the LLM (note 26)
        parts.append(f"+ {sc.get('kind')} sidecar {sc.get('rate_per_s')}/s")
    return ", ".join(parts), eng


def gpu_count(cfg: dict) -> int:
    a = cfg.get("engine_args") or {}
    return int(cfg.get("replicas", {}).get("n", 0) or a.get("tp-size", 1) or 1)


def aggregate(levels: list[dict]) -> dict:
    """levels = level dicts of one (group, U); one per seed. Returns means, sds, pass flags for the table."""
    ratio = pass_ratio()
    k = len(levels)
    row: dict = {"seeds": [lv.get("seed") for lv in levels], "k": k}
    row["n"] = round(statistics.mean(lv["n"] for lv in levels))
    row["n_failed"] = sum(lv["n_failed"] for lv in levels)
    lags = [lv["client_lag_p99_ms"] for lv in levels if "client_lag_p99_ms" in lv]
    row["lag_p99"] = max(lags) if lags else None
    for t in TIERS:
        xs = [lv["attainment"][t] for lv in levels]
        mean = statistics.mean(xs)
        sd = statistics.stdev(xs) if k > 1 else None
        row[t] = {"mean": mean, "sd": sd, "per_seed": xs, "pass": passes(mean, sd, ratio)}
    return row


def passes(mean: float, sd: float | None, ratio: float) -> bool:
    """1 seed: mean >= ratio; several: mean - sd >= ratio (rounded to 6 digits, like the reports)."""
    return round(mean - (sd or 0.0), 6) >= ratio


def load_groups(runs: Path) -> list[dict]:
    """One dict per (group, U): session, GPUs, config, aggregate(). Skips C=*.json (best-case throughput)."""
    rows = []
    for cfg_path in sorted(runs.glob("*/**/config.resolved.yaml")):
        g = cfg_path.parent
        if not (g / "levels").is_dir():
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        meta = json.loads((g / "metadata.json").read_text()) if (g / "metadata.json").exists() else {}
        label, eng = config_label(cfg)
        gpu_type = meta.get("gpu") or "?"
        n = gpu_count(cfg)
        by_u: dict[int, list[dict]] = {}
        for f in sorted((g / "levels").glob("*.json")):
            m = LEVEL_RE.fullmatch(f.name)
            if not m:
                continue
            lv = json.loads(f.read_text())
            if "attainment" not in lv:
                continue
            if m.group(1):
                lv["seed"] = int(m.group(1))
            by_u.setdefault(int(m.group(2)), []).append(lv)
        rel = g.relative_to(runs)
        sid = session_id(rel.parts[0], "/".join(rel.parts[1:]))
        for u, lvs in by_u.items():
            row = aggregate(lvs)
            row.update(session=sid, u=u, gpus=f"{n}x{gpu_type}", gpu_n=n, config=f"{eng}; {label}")
            if (meta.get("noise") or {}).get("label"):  # noise gate (VALIDATE_TELEMETRY); older runs: none
                row["noise"] = meta["noise"]["label"]
            rows.append(row)
    rows.sort(key=lambda r: (r["gpu_n"], r["gpus"], r["config"], r["u"], r["session"]))
    return rows


def _seed_value(r: dict, tier: str, seed: int) -> float | None:
    return dict(zip(r["seeds"], r[tier]["per_seed"], strict=True)).get(seed)


def _cell(t: dict) -> str:
    return f"{t['mean']:.3f}" + (f" ± {t['sd']:.3f}" if t["sd"] is not None else "")


def _yn(b: bool) -> str:
    return "y" if b else "n"


def table_rows(rows: list[dict]) -> list[str]:
    head = "| session | GPUs | config | U | seeds | strict | standard | relaxed | pass S/T/R | n req | n failed | lag p99 ms |"
    out = [head, "|" + "---|" * 12]
    for r in rows:
        seeds = ",".join(str(s) for s in r["seeds"]) if all(s is not None for s in r["seeds"]) else "-"
        lag = "-" if r["lag_p99"] is None else f"{r['lag_p99']:.1f}"
        flags = " ".join(_yn(r[t]["pass"]) for t in TIERS)
        sess = r["session"] + (" [noisy]" if r.get("noise") == "noisy" else "")
        out.append(
            f"| {sess} | {r['gpus']} | {r['config']} | {r['u']} | {seeds} | "
            f"{_cell(r['strict'])} | {_cell(r['standard'])} | {_cell(r['relaxed'])} | {flags} | "
            f"{r['n']} | {r['n_failed']} | {lag} |"
        )
    return out


def cross_check(rows: list[dict]) -> list[str]:
    """Quoted-vs-table differences, then same (GPUs, config, U) measured in more than one session."""
    idx = {(r["session"], r["u"]): r for r in rows}
    out, missing = [], []
    for note, sess, u, seed, tier, val in QUOTED:
        r = idx.get((sess, u))
        if r is None:
            missing.append(f"{sess} U={u}")
            continue
        got = r[tier]["mean"] if seed is None else _seed_value(r, tier, seed)
        if got is None:
            missing.append(f"{sess} U={u} seed {seed}")
        elif abs(got - val) > 0.0006:
            where = f"seed {seed}" if seed is not None else "mean"
            out.append(
                f"- note {note} quotes {sess} U={u} {tier} {where} = {val:.3f}; table = {got:.3f} (diff {got - val:+.3f})"
            )
    for (sess, u, tier), sd in QUOTED_SD.items():
        r = idx.get((sess, u))
        if r and r[tier]["sd"] is not None and abs(r[tier]["sd"] - sd) > 0.0006:
            out.append(f"- note 15 quotes {sess} U={u} {tier} sd = {sd:.3f}; table = {r[tier]['sd']:.3f}")
    if missing:
        out.append(f"- quoted but not in the table: {', '.join(sorted(set(missing)))}")
    if not out:
        out.append(
            "- every number quoted in notes 10 / 15 / 16 (tables listed in the script) matches the table at 3 decimals."
        )
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["gpus"], r["config"], r["u"]), []).append(r)
    out.append("")
    out.append(
        "Same GPUs, config and U measured in more than one session (standard tier; spread = run-to-run noise):"
    )
    for (gpus, cfg, u), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        if len(rs) < 2:
            continue
        vals = "; ".join(
            f"{r['session']} ({r['k']} seed{'s' if r['k'] > 1 else ''}) {_cell(r['standard'])}" for r in rs
        )
        out.append(f"- {gpus} U={u} {cfg}: {vals}")
    return out


# Planned runs whose level files are NOT in the repo (no results/runs/ folder): cells stay '?'.
MISSING_ROWS: list[str] = []  # 19b is now in results/runs/


def notable(rows: list[dict]) -> list[str]:
    """Readings that need a second look: 1-seed vs 3-seed edges, repeats, non-monotonic standard scores."""
    idx = {(r["session"], r["u"]): r for r in rows}
    out = []

    def std(sess: str, u: int) -> dict | None:
        r = idx.get((sess, u))
        return r["standard"] if r else None

    a, b, c, d = std("8a", 225), std("4e", 300), std("12a", 260), std("12b", 320)
    if a and b and c:
        line = a["mean"] + (b["mean"] - a["mean"]) * 35 / 75
        out.append(
            f"- SGLang L4 standard: 1-seed 8a U=225 {a['mean']:.3f} (pass) and 4e U=300 {b['mean']:.3f} (fail) put the edge between them; "
            f"12a (3 seeds) U=260 {_cell(c)} fails (mean - sd = {c['mean'] - c['sd']:.3f}), so the 3-seed edge is below 260 "
            f"(a straight line from 225 to 300 would give about {line:.3f})."
        )
    e = std("8b", 300)
    if e and d:
        out.append(
            f"- vLLM L4 standard: 1-seed 8b U=300 {e['mean']:.3f} passes, 12b (3 seeds) U=320 {_cell(d)} fails "
            f"(per seed {', '.join(f'{x:.3f}' for x in d['per_seed'])}); the 1-seed baseline overstates the edge."
        )
    r15c, r15d = idx.get(("15c", 520)), idx.get(("15d", 520))
    if r15c and r15d:
        s1 = _seed_value(r15d, "standard", 1)
        out.append(
            f"- 2xL4 length-aware thr 3000, U=520, same settings, seed 1: 15c standard {r15c['standard']['mean']:.3f} vs 15d {s1:.3f} "
            f"(diff {s1 - r15c['standard']['mean']:+.3f}); 15d 3 seeds {_cell(r15d['standard'])}, mean - sd = "
            f"{r15d['standard']['mean'] - r15d['standard']['sd']:.3f} (passes). "
            f"Strict: 15c {r15c['strict']['mean']:.3f} vs 15d seed 1 {_seed_value(r15d, 'strict', 1):.3f}."
        )
    if idx.get(("10a", 2700)):
        out.append(
            "- 10a U=2700 (all tiers 0.000) is flagged untrustworthy in its PARTIAL.txt (client event-loop lag max 12-15 s); "
            "10a was stopped by hand, no confirm level."
        )
    by_cfg: dict[tuple, list[dict]] = {}
    for r in rows:
        by_cfg.setdefault((r["gpus"], r["config"]), []).append(r)
    for (gpus, cfg), rs in by_cfg.items():
        rs = sorted(rs, key=lambda r: r["u"])
        for lo, hi in zip(rs, rs[1:], strict=False):
            if lo["session"] == hi["session"] and hi["standard"]["mean"] - lo["standard"]["mean"] > 0.02:
                out.append(
                    f"- non-monotonic standard ({gpus}; {cfg}): {lo['session']} U={lo['u']} {lo['standard']['mean']:.3f} < "
                    f"{hi['session']} U={hi['u']} {hi['standard']['mean']:.3f} (higher load scores higher; the notes read this as noise)."
                )
    return out


LEGEND = """\
Legend. Tiers (configs/slo.yaml): strict TTFT 0.5 s / TPOT 30 ms, standard 1 s / 50 ms, relaxed 2 s / 100 ms (rag, code: TTFT x2).
Attainment = share of ALL requests (failures count as misses) meeting both limits of the tier; every cell shows its real score.
Pass rule (repo capacity-edge rule): pass_ratio 0.90; 1 seed -> mean >= 0.90; 3 seeds -> mean - sd >= 0.90 (sample sd, n - 1).
Multi-seed cells are mean ± sd; n req = mean over seeds, n failed = sum, lag p99 = max over seeds; '-' = not recorded by that harness version (or seed id unknown).
Source: levels/*.json of each run (no parquet needed); session = id of results/runs/<ts>_session<id>_<plan>; 'N/dir' = sub-run of session N."""


NOISY_LEGEND = (
    "'[noisy]' after a session = the run's noise gate failed (metadata.json noise.reasons: GPU busy at start, throttled, "
    "or the machine changed); its numbers are kept but are not comparable."
)


def render(rows: list[dict], extra_rows: list[str] | None = None) -> str:
    body = table_rows(rows) + (MISSING_ROWS if extra_rows is None else extra_rows)
    noisy = [NOISY_LEGEND] if any(r.get("noise") == "noisy" for r in rows) else []
    return "\n".join(
        [
            "# SLO attainment of every measured load level",
            "",
            *LEGEND.splitlines(),
            *noisy,
            "",
            *body,
            "",
            "## Cross-check",
            "",
            *cross_check(rows),
            "",
            "Readings to check:",
            *notable(rows),
            "",
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "reports" / "results-slo-table.md")
    args = ap.parse_args()
    rows = load_groups(args.runs)
    args.out.write_text(render(rows))
    print(f"{len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
