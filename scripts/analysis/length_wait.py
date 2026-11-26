"""Who waits behind long prefills (plan 0.1) and where the prefix-cache hits land (plan 0.2). CPU only, no GPU.

    uv run --with pandas --with pyarrow python scripts/analysis/length_wait.py \
        [--runs results/runs] [--out results/analysis/report/length-wait.md] [--runs-ids 9a 9b 12a 12b 24a 32a 32b 33a 33b]

Reads the per-request level files <run>/validate/levels/[rep<k>_]U=<U>.parquet (heavy, NOT in git: pull them from the
HF runs repo into --runs first). Per run and load level U (seeds pooled; the pending flag is computed per seed file):
  * TTFT p50 / p90 and standard-tier TTFT miss rate by prompt bucket (<1k, 1-3k, >=3k tokens) and by "a >=3k-token
    prefill sent earlier was still waiting for its first token when this request arrived" (self excluded);
  * prefix-cache hit (cached prompt tokens / prompt tokens, requests where the engine reported it) by bucket.
Only status "ok" requests count (failures have no TTFT). A run whose request files are missing is listed as missing,
never filled in. Plan 0.3 (answer identity) is reported as a status per run: answers_compare.sh needs the gitignored answers.parquet.
Pure helpers (numpy only): bucket, pending_long, summarize, summarize_with_flags; tests: tests/unit/scripts/test_length_wait.py.
"""

# ruff: noqa: E501  (report-printing script: wide table lines)
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import levels as lv  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EDGES = [1000, 3000]
LABELS = ["<1k", "1-3k", ">=3k"]
LONG_TOK = 3000
TIER = "standard"
CMD_ANS = (
    "scripts/analysis/answers_compare.sh <out_dir> <runs_root> (after pulling the answers.parquet files)"
)
DEFAULT_IDS = ["9a", "9b", "12a", "12b", "24a", "32a", "32b", "33a", "33b"]
FILE_RE = re.compile(r"(?:rep(\d+)_)?U=(\d+)\.parquet")
CMD = "uv run --with pandas --with pyarrow python scripts/analysis/length_wait.py --runs <dir holding the run dirs> --out results/analysis/report/length-wait.md"


def bucket(in_tok: int) -> str:
    return LABELS[int(np.searchsorted(EDGES, in_tok, side="right"))]


def pending_long(t_send: np.ndarray, t_first: np.ndarray, in_tok: np.ndarray) -> np.ndarray:
    """True where another request with in_tok >= 3000, sent earlier, had no first token yet at this arrival."""
    return lv.in_prefill_at_send(t_send, t_first, in_tok, LONG_TOK) > 0


def _group(name: str, mask: np.ndarray, ttft: np.ndarray, miss: np.ndarray) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"group": name, "n": 0, "p50": None, "p90": None, "miss": None}
    return {
        "group": name,
        "n": n,
        "p50": float(np.percentile(ttft[mask], 50)),
        "p90": float(np.percentile(ttft[mask], 90)),
        "miss": float(miss[mask].mean()),
    }


def summarize(
    t_send: np.ndarray, t_first: np.ndarray, in_tok: np.ndarray, klass: list[str], cached_tok: np.ndarray
) -> dict:
    """{'wait': rows by bucket and by pending flag, 'hit': prefix-hit rows by bucket} for ONE level file's ok requests."""
    ttft = t_first - t_send
    lim = np.array([lv.ttft_limit(k, TIER) for k in klass])
    miss = ttft > lim
    bk = np.array([bucket(int(x)) for x in in_tok])
    pend = pending_long(t_send, t_first, in_tok)
    wait = [_group(b, bk == b, ttft, miss) for b in LABELS]
    wait += [_group("pending >=3k", pend, ttft, miss), _group("no >=3k pending", ~pend, ttft, miss)]
    hit = []
    seen = cached_tok >= 0
    for b in [*LABELS, "all"]:
        m = seen & ((bk == b) if b != "all" else True)
        tot = int(in_tok[m].sum())
        hit.append({"group": b, "n": int(m.sum()), "hit": float(cached_tok[m].sum() / tot) if tot else None})
    return {"wait": wait, "hit": hit}


def _f(x: float | None, spec: str) -> str:
    return "n/a" if x is None else format(x, spec)


ANSWER_IDS = ["32a", "32b", "33a", "33b"]


def answers_status(root: Path) -> dict[str, str]:
    """Per run of plan 0.3: 'ok' if its answer files are present, else why not."""
    out = {}
    for rid in ANSWER_IDS:
        run = find_run(root, rid)
        if run is None:
            out[rid] = "run directory not found"
        elif not list(run.glob("validate/levels/*.answers.parquet")):
            out[rid] = "no answers.parquet (heavy file, in the HF runs repo, not in git)"
        else:
            out[rid] = "ok"
    return out


def render(results: list[dict], missing: list[dict], answers: dict[str, str] | None = None) -> str:
    out = [
        "# Length and wait: TTFT by prompt bucket and by pending long prefill (plan 0.1), prefix hit by bucket (plan 0.2)",
        "",
        f"Recompute: `{CMD}`",
        "",
        f"Miss = TTFT above the {TIER} tier limit of the request's class (configs/slo.yaml). Only ok requests. "
        "Pending = another request with >= 3000 prompt tokens was sent earlier and had no first token yet. "
        "Seeds pooled per (run, U). Every row is labelled with its source run.",
        "",
    ]
    if missing:
        out += ["## Runs that could not be computed", "", "| run | reason |", "|---|---|"]
        out += [f"| {m['id']} | {m['reason']} |" for m in missing]
        out.append("")
    if results:
        out += [
            "## TTFT by bucket and pending flag",
            "",
            f"Recompute: `{CMD}`",
            "",
            "| run | engine | U | group | n | TTFT p50 s | TTFT p90 s | miss rate |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in results:
            for g in r["wait"]:
                out.append(
                    f"| {r['id']} | {r['engine']} | {r['u']} | {g['group']} | {g['n']} | {_f(g['p50'], '.3f')} | {_f(g['p90'], '.3f')} | {_f(g['miss'], '.3f')} |"
                )
        cr = [r for r in results if any(h["n"] for h in r["hit"])]
        out += [
            "",
            "## Prefix-cache hit by bucket (cached tokens / prompt tokens)",
            "",
            f"Recompute: `{CMD}`",
            "",
        ]
        out += ["| run | engine | U | bucket | n reported | prefix hit |", "|---|---|---|---|---|---|"]
        for r in cr:
            for h in r["hit"]:
                out.append(
                    f"| {r['id']} | {r['engine']} | {r['u']} | {h['group']} | {h['n']} | {_f(h['hit'], '.3f')} |"
                )
        if not cr:
            out.append("| (no run reported cached tokens) | | | | | |")
    if answers is not None:
        out += [
            "",
            "## Answer identity (plan 0.3): 32a vs 32b, 33a vs 33b",
            "",
            f"Recompute: `{CMD_ANS}`",
            "",
        ]
        out += ["| run | answer files |", "|---|---|"] + [f"| {k} | {v} |" for k, v in answers.items()]
        if all(v == "ok" for v in answers.values()):
            out.append(
                "\nFiles present: run `scripts/analysis/answers_compare.sh` (its run list is hard-coded to sessions 8/9; add 32/33 groups) and read its answers-*.md."
            )
        else:
            out.append(
                "\nIdentical/different counts for 32a vs 32b and 33a vs 33b CANNOT be computed from what is stored here: "
                "`cli.answers` (called by `scripts/analysis/answers_compare.sh`) reads `U=*.answers.parquet`, which is gitignored. "
                "Pull those files from the HF runs repo, then run the script."
            )
    out.append("")
    return "\n".join(out)


def find_run(root: Path, rid: str) -> Path | None:
    hits = sorted(root.glob(f"*_session{rid}_*"))
    return hits[0] if hits else None


def engine_of(run: Path) -> str:
    try:
        return json.loads((run / "validate" / "metadata.json").read_text()).get("engine", "?")
    except (OSError, ValueError):
        return "?"


def load_level_files(run: Path):
    """{U: [DataFrame of ok requests, one per seed file]}; pandas imported lazily (not a project dependency)."""
    import pandas as pd

    out: dict[int, list] = {}
    for f in sorted((run / "validate" / "levels").glob("*U=*.parquet")):
        m = FILE_RE.fullmatch(f.name)
        if not m:
            continue
        raw = pd.read_parquet(f)
        d = raw[raw.status == "ok"].reset_index(drop=True)
        out.setdefault(int(m.group(2)), []).append(d)
    return out


def run_result(rid: str, run: Path, files: dict) -> list[dict]:
    res = []
    for u, frames in sorted(files.items()):
        parts = []
        for d in frames:
            tf = d.token_times.map(lambda t: t[0]).to_numpy(float)
            ts = d.t_send.to_numpy(float)
            it = d.in_tok.to_numpy(int)
            kl = list(d.klass) if "klass" in d else [""] * len(d)
            ct = d.cached_tok.to_numpy(int) if "cached_tok" in d else np.full(len(d), -1)
            parts.append((ts, tf, it, kl, ct, pending_long(ts, tf, it)))
        ts = np.concatenate([p[0] for p in parts])
        tf = np.concatenate([p[1] for p in parts])
        it = np.concatenate([p[2] for p in parts])
        kl = [k for p in parts for k in p[3]]
        ct = np.concatenate([p[4] for p in parts])
        pend = np.concatenate([p[5] for p in parts])
        s = summarize_with_flags(ts, tf, it, kl, ct, pend)
        res.append({"id": rid, "engine": engine_of(run), "u": u, **s})
    return res


def summarize_with_flags(ts, tf, it, kl, ct, pend) -> dict:
    """Like summarize() but with the pending flag given (computed per seed file before pooling)."""
    s = summarize(ts, tf, it, kl, ct)
    ttft = tf - ts
    lim = np.array([lv.ttft_limit(k, TIER) for k in kl])
    miss = ttft > lim
    s["wait"][3] = _group("pending >=3k", pend, ttft, miss)
    s["wait"][4] = _group("no >=3k pending", ~pend, ttft, miss)
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "analysis" / "report" / "length-wait.md")
    ap.add_argument("--run-ids", nargs="+", default=DEFAULT_IDS)
    a = ap.parse_args()
    results, missing = [], []
    for rid in a.run_ids:
        run = find_run(a.runs, rid)
        if run is None:
            missing.append(
                {"id": rid, "reason": f"run directory *_session{rid}_* not found under the runs dir"}
            )
            continue
        files = load_level_files(run)
        if not files:
            missing.append(
                {
                    "id": rid,
                    "reason": f"{run.name}: no per-request level parquet (heavy files live in the HF runs repo; only light level JSON is in git)",
                }
            )
            continue
        results += run_result(rid, run, files)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render(results, missing, answers_status(a.runs)))
    print(f"wrote {a.out}: {len(results)} level rows, {len(missing)} runs missing")


if __name__ == "__main__":
    main()
