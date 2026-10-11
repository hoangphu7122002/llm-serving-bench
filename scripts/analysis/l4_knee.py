"""Knee / GPU / strict analysis of the validate-u runs (notes 10-11). CPU only, reads level files.

    uv run --with pandas --with pyarrow python scripts/analysis/l4_knee.py <section> --runs <dir> [<dir> ...]
    section: knee | gpu | strict | lengths | common        <dir> = a run dir holding validate/levels/ (name = last path part)

Heavy level files are not in git; point --runs at local copies. Pure helpers: scripts/analysis/levels.py.
"""

# ruff: noqa: E501  (report-printing script: wide table lines)
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import levels as lv  # noqa: E402

PD = {"display.width": 220, "display.max_columns": 50}


def load(run: Path) -> dict[int, pd.DataFrame]:
    """{U: ok requests with ttft/tpot/in-flight columns}, plus raw frame in .attrs."""
    out = {}
    for f in sorted((run / "validate" / "levels").glob("U=*.parquet")):
        u = lv.level_users(f.name)
        if u is None:
            continue
        raw = pd.read_parquet(f)
        d = raw[raw.status == "ok"].copy().reset_index(drop=True)
        d["t_first"] = d.token_times.map(lambda t: t[0])
        d["t_end"] = d.token_times.map(lambda t: t[-1])
        d["ttft"] = d.t_first - d.t_send
        d["tpot"] = d.token_times.map(lv.tpot)
        d["inflight"] = lv.in_flight_at_send(d.t_send.to_numpy(), d.t_end.to_numpy())
        d["prefill_pending"] = lv.in_prefill_at_send(
            d.t_send.to_numpy(), d.t_first.to_numpy(), d.in_tok.to_numpy()
        )
        d["long_prefill_pending"] = lv.in_prefill_at_send(
            d.t_send.to_numpy(), d.t_first.to_numpy(), d.in_tok.to_numpy(), 3000
        )
        d["bucket"] = d.in_tok.map(lv.in_tok_bucket)
        d.attrs["n_raw"] = len(raw)
        out[u] = d
    return out


def flag(d: pd.DataFrame, tier: str) -> pd.DataFrame:
    d = d.copy()
    d["ttft_miss"] = d.ttft > d.klass.map(lambda c: lv.ttft_limit(c, tier))
    d["tpot_miss"] = d.tpot > lv.tpot_limit(tier)
    d["miss"] = d.ttft_miss | d.tpot_miss
    return d


def pct(x: pd.Series) -> float:
    return round(100 * float(x.mean()), 1)


def knee(runs: list[Path], us=(150, 225, 300, 450)) -> None:
    for run in runs:
        for u, d in load(run).items():
            if u not in us:
                continue
            d = flag(d, "standard")
            n = len(d)
            print(
                f"\n=== {run.name}  U={u}  n={n}  misses={int(d.miss.sum())} ({pct(d.miss)}%)  "
                f"TTFT-only={int((d.ttft_miss & ~d.tpot_miss).sum())} TPOT-only={int((~d.ttft_miss & d.tpot_miss).sum())} "
                f"both={int((d.ttft_miss & d.tpot_miss).sum())}"
            )
            g = d.groupby("klass").agg(
                n=("miss", "size"),
                in_p50=("in_tok", "median"),
                ttft_miss=("ttft_miss", "sum"),
                tpot_miss=("tpot_miss", "sum"),
                miss=("miss", "sum"),
            )
            g["miss%"] = (100 * g.miss / g.n).round(1)
            print(g.to_string())
            b = d.groupby("bucket", observed=True).agg(
                n=("miss", "size"),
                ttft_miss=("ttft_miss", "sum"),
                tpot_miss=("tpot_miss", "sum"),
                miss=("miss", "sum"),
            )
            b["miss%"] = (100 * b.miss / b.n).round(1)
            print(b.reindex(lv.IN_LABELS).dropna().astype(int, errors="ignore").to_string())
            d["q"] = pd.qcut(d.inflight, 3, labels=["low", "mid", "high"], duplicates="drop")
            q = d.groupby("q", observed=True).agg(
                inflight_min=("inflight", "min"),
                inflight_max=("inflight", "max"),
                n=("miss", "size"),
                miss=("miss", "sum"),
                ttft_miss=("ttft_miss", "sum"),
            )
            q["miss%"] = (100 * q.miss / q.n).round(1)
            print("by in-flight at send (terciles):\n" + q.to_string())
            lp = d.groupby(d.long_prefill_pending > 0).agg(
                n=("miss", "size"), miss=("miss", "sum"), ttft_miss=("ttft_miss", "sum")
            )
            lp["miss%"] = (100 * lp.miss / lp.n).round(1)
            lp.index = (
                ["no long prefill pending", ">=1 long (>=3k) prefill pending"][: len(lp)]
                if len(lp) == 2
                else lp.index
            )
            print(lp.to_string())
            d["busy"] = np.where(d.inflight >= 3, "inflight>=3", "inflight<3")
            d["lp"] = np.where(d.long_prefill_pending > 0, "long pending", "no long")
            x = d.groupby(["busy", "lp"]).agg(
                n=("miss", "size"), miss=("miss", "sum"), ttft_miss=("ttft_miss", "sum")
            )
            x["miss%"] = (100 * x.miss / x.n).round(1)
            print("queue x long prefill (2x2):\n" + x.to_string())
            m = d[d.miss]
            print(
                f"in-flight at send: median misses {m.inflight.median():.0f} vs hits {d[~d.miss].inflight.median():.0f}; "
                f"TTFT misses with in_tok<2k: {int((m.ttft_miss & (m.in_tok < 2000)).sum())} of {int(m.ttft_miss.sum())}; "
                f"corr(inflight, ttft)={d.inflight.corr(d.ttft):.2f} corr(in_tok, ttft)={d.in_tok.corr(d.ttft):.2f}"
            )


def common(runs: list[Path], us=(150, 225, 300)) -> None:
    """Same request stream per U for two engines: how many standard misses are the SAME requests (prompt_sha)?"""
    a, b = runs[:2]
    la, lb = load(a), load(b)
    for u in us:
        if u not in la or u not in lb:
            continue
        ma, mb = (flag(x[u], "standard") for x in (la, lb))
        ma, mb = ma[ma.miss], mb[mb.miss]
        both = set(ma.prompt_sha) & set(mb.prompt_sha)
        c = ma[ma.prompt_sha.isin(both)]
        print(
            f"U={u}: misses {a.name[-22:]}={len(ma)} {b.name[-22:]}={len(mb)} same requests={len(both)}; "
            f"classes={c.klass.value_counts().to_dict()}; median in_tok={c.in_tok.median():.0f} median in-flight={c.inflight.median():.0f}"
        )


def gpu(runs: list[Path]) -> None:
    rows = []
    for run in runs:
        for u, d in load(run).items():
            f = run / "validate" / "levels" / f"gpu_U={u}.parquet"
            g = pd.read_parquet(f)
            t0 = float(d.t_send.min())
            t1 = t0 + 600.0
            g = g[(g.t >= t0) & (g.t <= t1)]
            late = d[d.t_send >= t0 + 300]  # second half: queue growth shows here
            std = flag(d, "standard")
            rows.append(
                dict(
                    run=run.name.split("_", 1)[1][:22],
                    U=u,
                    util_p50=g.util.median(),
                    util_p90=g.util.quantile(0.9),
                    util_mean=round(g.util.mean(), 1),
                    pow_p50=round(g.power_w.median()),
                    pow_max=round(g.power_w.max()),
                    tok_s=round(lv.tokens_in_window(list(d.token_times), t0, t1) / 600, 1),
                    infl_p50=int(d.inflight.median()),
                    infl_p90=int(d.inflight.quantile(0.9)),
                    ttft_p50_1st=round(d[d.t_send < t0 + 300].ttft.median(), 2),
                    ttft_p50_2nd=round(late.ttft.median(), 2),
                    mem_gb=round(g.mem_used_gb.max(), 1),
                    std=round(1 - std.miss.sum() / d.attrs["n_raw"], 3),
                )
            )
    with pd.option_context(*[x for kv in PD.items() for x in kv]):
        print(pd.DataFrame(rows).to_string(index=False))


def strict(runs: list[Path], us=(150, 225)) -> None:
    for run in runs:
        for u, d in load(run).items():
            if u not in us:
                continue
            s = flag(d, "strict")
            n = d.attrs["n_raw"]
            print(
                f"\n=== {run.name}  U={u}  n={n}  strict attainment={1 - s.miss.sum() / n:.3f}  misses={int(s.miss.sum())}  "
                f"TTFT-only={int((s.ttft_miss & ~s.tpot_miss).sum())} TPOT-only={int((~s.ttft_miss & s.tpot_miss).sum())} "
                f"both={int((s.ttft_miss & s.tpot_miss).sum())}"
            )
            g = s.groupby("klass").agg(
                n=("miss", "size"),
                ttft_miss=("ttft_miss", "sum"),
                tpot_miss=("tpot_miss", "sum"),
                miss=("miss", "sum"),
                ttft_p50=("ttft", "median"),
                ttft_p90=("ttft", lambda x: x.quantile(0.9)),
                tpot_p50_ms=("tpot", lambda x: 1000 * x.median()),
                tpot_p90_ms=("tpot", lambda x: 1000 * x.quantile(0.9)),
            )
            g["miss%"] = (100 * g.miss / g.n).round(1)
            g["tpot>30ms%"] = (100 * g.tpot_miss / g.n).round(1)
            print(g.round(2).to_string())
            print(
                f"all classes TPOT p50={1000 * s.tpot.median():.1f} ms p90={1000 * s.tpot.quantile(0.9):.1f} ms; "
                f"share of requests with TPOT>30ms={pct(s.tpot_miss)}%; "
                f"strict if TPOT only: {1 - s.tpot_miss.sum() / n:.3f}; if TTFT only: {1 - s.ttft_miss.sum() / n:.3f}"
            )
            idle = s[s.inflight == 0]
            b = idle.groupby("bucket", observed=True).agg(
                n=("ttft", "size"),
                ttft_p50=("ttft", "median"),
                ttft_p90=("ttft", lambda x: x.quantile(0.9)),
                tpot_p50_ms=("tpot", lambda x: 1000 * x.median()),
            )
            print(
                "requests sent into an EMPTY server (inflight=0): the floor of what this GPU does\n"
                + b.reindex(lv.IN_LABELS).dropna().round(2).to_string()
            )
            print(
                "TTFT miss by bucket:",
                s.groupby("bucket", observed=True).ttft_miss.agg(["sum", "size"]).T.to_dict(),
            )


def lengths(runs: list[Path], traces_csv: Path = Path("results/traces/class_lengths.csv")) -> None:
    """Prompt / output length per class of the load we sent (all requests of all levels) vs the public traces."""
    frames = [
        pd.read_parquet(f)
        for run in runs
        for f in sorted((run / "validate" / "levels").glob("U=*.parquet"))
        if lv.level_users(f.name) is not None
    ]
    a = pd.concat(frames)
    ours = a.groupby("klass").agg(
        n=("in_tok", "size"),
        in_p50=("in_tok", "median"),
        in_p90=("in_tok", lambda x: x.quantile(0.9)),
        in_max=("in_tok", "max"),
        out_p50=("out_tok", "median"),
        out_p90=("out_tok", lambda x: x.quantile(0.9)),
    )
    tr = pd.read_csv(traces_csv).set_index("class")
    print("OUR LOAD (all level files)\n" + ours.round(0).to_string())
    print("TRACES (results/traces/class_lengths.csv)\n" + tr.round(0).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("section", choices=["knee", "gpu", "strict", "lengths", "common"])
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    a = ap.parse_args()
    np.seterr(all="ignore")
    {"knee": knee, "gpu": gpu, "strict": strict, "lengths": lengths, "common": common}[a.section](a.runs)


if __name__ == "__main__":
    main()
