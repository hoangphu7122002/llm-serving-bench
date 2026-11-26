"""make kv-reuse — would KV offload to host RAM, a shared KV pool or PD cut the prefill load? (note 20)

    make kv-reuse                         (= PYTHONPATH=src uv run python -m cli.kv_reuse all)
    make kv-reuse ARGS="check"            only the comparison with the measured runs (note 07 §4, note 16 §8)

CPU only, deterministic (seeds in configs/kv_reuse.yaml). Replays the benchmark's own request stream
(predict.domain.kv_stream: the load generator's sessions, lengths, think times and prompt structure) through
GPU / host prefix pools for 1, 2, 4 GPUs, the router policies and PD layouts (predict.domain.kv_reuse).

Corpus stream lengths (needed to draw the same corpus offsets as a real run) come from
<out>/stream_tokens.json; when missing they are counted once with the model's tokenizer on the "load" part of
data/corpus (--corpus-dir), else estimated as characters / 3.8 (printed).

Outputs in --out (default results/analysis/kv_reuse/): stream_tokens.json · sharing.csv (reuse structure) ·
check.csv (measured-run conditions) · warmup.csv (10-min level
after a short / long warm-up) · grid.csv (one row per seed x page x users x topology) · tables.md (means
over seeds, the tables of note 20).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from predict.domain.kv_reuse import Result, Topology, simulate
from predict.domain.kv_stream import StreamParams, request_stream, sharing
from shared.config import CONFIG_DIR, read_yaml
from shared.paths import DATA_DIR, RESULTS_DIR, ROOT
from workload.spec.domain.spec import WorkloadSpec

CHARS_PER_TOKEN = 3.8  # fallback only (gateway default; measured 3.57-4.22 per corpus with the tokenizer)
KINDS = ("chat", "rag", "code")


def stream_tokens(out: Path, corpus_dir: Path, hf_id: str) -> tuple[dict[str, int], int, str]:
    """(tokens per corpus stream, number of code instructions, how they were obtained)."""
    cache = out / "stream_tokens.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        return d["stream_tokens"], d["n_instructions"], d["source"]
    from workload.corpus.adapters import load_corpus

    corpus = load_corpus(corpus_dir, part="load")
    n_instr = len(corpus["code_instructions"])
    try:
        from workload.spec.adapters import load_tokenizer

        tok = load_tokenizer(hf_id)
        lengths = {k: len(tok.encode("\n\n".join(corpus[k]))) for k in KINDS}
        source = f"tokenizer {hf_id}, {corpus_dir.name} part=load"
    except Exception as e:  # no tokenizer offline: the measured rule of thumb
        lengths = {k: int(len("\n\n".join(corpus[k])) / CHARS_PER_TOKEN) for k in KINDS}
        source = f"characters / {CHARS_PER_TOKEN} (tokenizer unavailable: {type(e).__name__})"
    cache.write_text(
        json.dumps({"stream_tokens": lengths, "n_instructions": n_instr, "source": source}, indent=1)
    )
    return lengths, n_instr, source


def topologies(cfg: dict, n_users: int) -> list[Topology]:
    """Every topology simulated at this number of users (config `users` per layout)."""
    kv = cfg["kv_bytes_per_token"]
    hosts = [int(gb * 1e9 / kv) for gb in cfg["host_gb"]]
    th = cfg["long_threshold"]
    out: list[Topology] = []
    if n_users in cfg["users"][1]:
        out += [Topology(host_tok=h) for h in hosts]
        out += [Topology(host_tok=h, write="write_back") for h in hosts if h]
    for n in (2, 4):
        if n_users not in cfg["users"][n]:
            continue
        for route in cfg["routes"]:
            extra = {"long_threshold": th, "long_gpus": n // 2} if route == "length_aware" else {}
            out.append(Topology(n_gpu=n, route=route, **extra))
            for h in hosts[1:]:
                out.append(Topology(n_gpu=n, route=route, host_tok=h, host_shared=True, **extra))
                out.append(Topology(n_gpu=n, route=route, host_tok=h, host_shared=False, **extra))
    if n_users in cfg["users"]["pd"]:
        for p, d in cfg["pd_layouts"]:
            for route in cfg["pd_routes"] if p > 1 else cfg["pd_routes"][:1]:
                out += [Topology(n_gpu=p, pd_decode=d, route=route, host_tok=h) for h in hosts]
    return out


def row(seed: int, page: int, users: int, topo: Topology, r: Result, cfg: dict, kv: int) -> dict:
    pre, rel = cfg["prefill_s_per_tok"], cfg["reload_s_per_tok"]
    d = {
        "seed": seed,
        "page": page,
        "users": users,
        "layout": f"{topo.n_gpu}P+{topo.pd_decode}D" if topo.pd_decode else f"{topo.n_gpu}xL4",
        "cache_gpus": topo.n_gpu,
        "route": topo.route,
        "host_gb": round(topo.host_tok * kv / 1e9),
        "host": ("shared" if topo.host_shared or topo.n_gpu == 1 else "private") if topo.host_tok else "-",
        "write": topo.write if topo.host_tok else "-",
        "requests": r.requests,
        "prompt_tok": r.prompt_tok,
        "gpu_hit_tok": r.gpu_hit_tok,
        "host_hit_tok": r.host_hit_tok,
        "computed_tok": r.computed_tok,
        "hit": round(r.hit_share, 4),
        "gpu_hit": round(r.gpu_hit_tok / r.prompt_tok, 4),
        "host_hit": round(r.host_hit_tok / r.prompt_tok, 4),
        "busy_nocache": round(r.busy_no_cache(pre), 4),
    }
    for f in cfg["reload_factors"]:
        mean, peak = r.busy(pre, rel * f)
        d[f"busy_r{f}"], d[f"busy_max_r{f}"] = round(mean, 4), round(peak, 4)
    return d


def _run_level(args: tuple) -> tuple[list[dict], dict]:
    """One (seed, users): build the stream once, replay it through every topology and page."""
    cfg, spec_text, params, seed, users = args
    spec = WorkloadSpec.from_yaml(spec_text)
    st = cfg["steady"]
    window = (st["warmup_s"], st["warmup_s"] + st["window_s"])
    stream = request_stream(spec, users, seed, window[1], params)
    kv = cfg["kv_bytes_per_token"]
    rows = [
        row(seed, page, users, topo, simulate(stream, topo, cfg["gpu_tok"], page, window, seed), cfg, kv)
        for page in cfg["pages"]
        for topo in topologies(cfg, users)
    ]
    s = sharing(stream, window)
    share = {
        "seed": seed,
        "users": users,
        "requests": s.requests,
        "followup_share": round(s.followup_share, 4),
        "prompt_tok": s.prompt_tok,
        "own_session": round(s.own_session_tok / s.prompt_tok, 4),
        "other_sessions": round(s.other_session_tok / s.prompt_tok, 4),
        "new": round(s.new_tok / s.prompt_tok, 4),
    }
    return rows, share


def check(cfg: dict, spec: WorkloadSpec, params: StreamParams) -> list[dict]:
    """The measured runs' own conditions: note 07 §4 (1xL4, cache on / HiCache 8 GB) and 2xL4 (note 16 §8)."""
    c, b, kv = cfg["check"], cfg["bench"], cfg["kv_bytes_per_token"]
    window = (b["warmup_s"], b["warmup_s"] + b["window_s"])
    rows = []
    stream = request_stream(spec, c["users"], c["seed"], window[1], params)
    hicache = int(c["hicache_gb"] * 1e9 / kv)
    for name, topo in (("note07 radix on", Topology()), ("note07 HiCache 8 GB", Topology(host_tok=hicache))):
        r = simulate(stream, topo, c["gpu_tok"], c["page"], window)
        rows.append({"run": name, "users": c["users"], "pool": c["gpu_tok"], **_short(r)})
    for name, gpu_tok in (("note07 infinite GPU pool", 10**12), ("note07 pool 199770", cfg["gpu_tok"])):
        r = simulate(stream, Topology(), gpu_tok, c["page"], window)
        rows.append({"run": name, "users": c["users"], "pool": gpu_tok, **_short(r)})
    v = cfg["check_vllm"]  # vLLM page 16: 7a (one level, fresh engine) and 8b (levels in a row on one engine)
    vw = (v["warmup_s"], v["warmup_s"] + v["window_s"])
    stream = request_stream(spec, 450, 0, vw[1], params)
    r = simulate(stream, Topology(), v["gpu_tok"], 16, vw)
    rows.append({"run": "vLLM 7a (measured 0.133)", "users": 450, "pool": v["gpu_tok"], **_short(r)})
    level_s, seq = vw[1], []
    for k, users in enumerate(v["levels"]):  # same seed every level: user u resends the same sessions
        off = k * level_s
        seq += [replace(q, t=q.t + off) for q in request_stream(spec, users, 0, vw[1], params)]
        r = simulate(seq, Topology(), v["gpu_tok"], 16, (off + vw[0], off + vw[1]))
        measured = v["measured_8b"][k]
        rows.append(
            {
                "run": f"vLLM 8b level {k + 1} (measured {measured})",
                "users": users,
                "pool": v["gpu_tok"],
                **_short(r),
            }
        )
    for users in (
        400,
        520,
        800,
        1100,
    ):  # the 2xL4 screen (15a round robin, 15c length-aware), seed 1, chunk 256
        stream = request_stream(spec, users, 1, window[1], params)
        for route in ("round_robin", "length_aware", "prefix_hash"):
            r = simulate(stream, Topology(n_gpu=2, route=route), cfg["gpu_tok"], 1, window, 1)
            rows.append({"run": f"2xL4 {route}", "users": users, "pool": cfg["gpu_tok"], **_short(r)})
    return rows


def warmup_sweep(cfg: dict, spec: WorkloadSpec, params: StreamParams) -> list[dict]:
    """How much of the steady-state gain a 600 s level shows after a short / long warm-up (page 1, seed 0)."""
    w, kv, rows = cfg["warmup_sweep"], cfg["kv_bytes_per_token"], []
    for users, n_gpu, route in w["cases"]:
        for warm in w["warmup_s"]:
            window = (warm, warm + cfg["bench"]["window_s"])
            stream = request_stream(spec, users, 0, window[1], params)
            s = sharing(stream, window)
            for gb in cfg["host_gb"]:
                topo = Topology(n_gpu=n_gpu, route=route, host_tok=int(gb * 1e9 / kv))
                r = simulate(stream, topo, cfg["gpu_tok"], 1, window)
                rows.append(
                    {
                        "users": users,
                        "gpus": n_gpu,
                        "route": route,
                        "warmup_s": warm,
                        "host_gb": gb,
                        "potential": round((s.own_session_tok + s.other_session_tok) / s.prompt_tok, 4),
                        **_short(r),
                        "busy_r1": round(r.busy(cfg["prefill_s_per_tok"], cfg["reload_s_per_tok"])[0], 4),
                    }
                )
    return rows


def _short(r: Result) -> dict:
    return {
        "requests": r.requests,
        "hit": round(r.hit_share, 4),
        "gpu_hit": round(r.gpu_hit_tok / r.prompt_tok, 4),
        "host_hit": round(r.host_hit_tok / r.prompt_tok, 4),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


KEY = ("page", "users", "layout", "cache_gpus", "route", "host_gb", "host", "write")


def mean_over_seeds(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in KEY)].append(r)
    out = []
    for key, rs in groups.items():
        m = dict(zip(KEY, key, strict=True))
        for k in rs[0]:
            if k not in KEY and k != "seed":
                m[k] = round(statistics.mean(r[k] for r in rs), 4)
        m["seeds"] = len(rs)
        out.append(m)
    return out


def tables(mean: list[dict], cfg: dict) -> str:
    """Markdown tables of note 20: per page size, per layout, rows = topology, columns = users."""
    lines = []
    f_hi = max(cfg["reload_factors"])
    for page in cfg["pages"]:
        rows = [r for r in mean if r["page"] == page]
        lines.append(
            f"\n### page {page}: hit share (GPU + host) · prefill busy per cache GPU, reload x1 / x{f_hi}\n"
        )
        for layout in dict.fromkeys(r["layout"] for r in rows):
            sub = [r for r in rows if r["layout"] == layout]
            users = sorted({r["users"] for r in sub})
            lines.append(
                f"\n**{layout}** (no cache: busy "
                + " / ".join(
                    f"U{u} {next(r['busy_nocache'] for r in sub if r['users'] == u):.2f}" for u in users
                )
                + ")\n"
            )
            lines.append("| route | host | " + " | ".join(f"U={u}" for u in users) + " |")
            lines.append("|---|---|" + "---|" * len(users))
            for key in dict.fromkeys((r["route"], r["host_gb"], r["host"], r["write"]) for r in sub):
                cells = []
                for u in users:
                    m = next(
                        r
                        for r in sub
                        if r["users"] == u and (r["route"], r["host_gb"], r["host"], r["write"]) == key
                    )
                    cells.append(
                        f"{m['hit']:.3f} ({m['gpu_hit']:.3f}+{m['host_hit']:.3f}) · "
                        f"{m['busy_r1']:.2f}/{m[f'busy_r{f_hi}']:.2f}"
                        f" max {m['busy_max_r1']:.2f}"
                    )
                host = "none" if key[2] == "-" else f"{key[1]} GB {key[2]} {key[3]}"
                lines.append(f"| {key[0]} | {host} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="all", choices=["all", "check", "grid"])
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "kv_reuse.yaml")
    ap.add_argument("--corpus-dir", type=Path, default=DATA_DIR / "corpus")
    ap.add_argument("--hf-id", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "analysis" / "kv_reuse")
    ap.add_argument("--workers", type=int, default=None, help="processes for the grid (default: all cores)")
    a = ap.parse_args()
    cfg = read_yaml(a.config)
    cfg["users"] = {(int(k) if str(k).isdigit() else k): v for k, v in cfg["users"].items()}
    a.out.mkdir(parents=True, exist_ok=True)
    spec_text = (ROOT / cfg["workload"]).read_text()
    spec = WorkloadSpec.from_yaml(spec_text)
    lengths, n_instr, source = stream_tokens(a.out, a.corpus_dir, a.hf_id)
    print(f"corpus streams: {lengths} tokens, {n_instr} code instructions ({source})")
    params = StreamParams(lengths, n_instr, cfg["prefill_s_per_tok"], cfg["tpot_s"])
    if a.what in ("all", "check"):
        rows = check(cfg, spec, params)
        write_csv(a.out / "check.csv", rows)
        for r in rows:
            print(r)
        write_csv(a.out / "warmup.csv", warmup_sweep(cfg, spec, params))
    if a.what in ("all", "grid"):
        all_users = sorted({u for us in cfg["users"].values() for u in us})
        jobs = [(cfg, spec_text, params, s, u) for s in cfg["seeds"] for u in all_users]
        with ProcessPoolExecutor(a.workers) as pool:
            results = list(pool.map(_run_level, jobs))
        rows = [r for rs, _ in results for r in rs]
        write_csv(a.out / "grid.csv", rows)
        write_csv(a.out / "sharing.csv", [s for _, s in results])
        (a.out / "tables.md").write_text(tables(mean_over_seeds(rows), cfg))
        print(f"{len(rows)} rows -> {a.out}/grid.csv, sharing.csv, tables.md")


if __name__ == "__main__":
    main()
