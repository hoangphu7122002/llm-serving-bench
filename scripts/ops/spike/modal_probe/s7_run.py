"""Driver of S7: deploy the engine app, wait until ready, probe it direct and through Modal, stop the app.

    uv run --with modal==1.6.1 --with httpx python scripts/ops/spike/modal_probe/s7_run.py --account backup
Result: results/spike/<utc>_s7.json (both runs, per level, and the overhead of Modal). The app is ALWAYS
stopped at the end (also on error or Ctrl-C); the function timeout (3000 s) is the second guard.
Mixes: 500 in / 150 out tokens at 8, 24, 48 streams; 3000 in / 150 out at 4, 12 streams; 60 s per level.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts" / "vendors" / "modal"))
import accounts  # noqa: E402

HERE = Path(__file__).resolve().parent
MIXES = [(500, 150, [8, 24, 48]), (3000, 150, [4, 12])]


def sh(acc, *args, env=None, timeout=3600):
    e = {**os.environ, **acc.env(), **(env or {})}
    return subprocess.run(["modal", *args], env=e, capture_output=True, text=True, timeout=timeout, cwd=ROOT)


def overhead(direct: dict, via: dict) -> list[dict]:
    rows = []
    for d, v in zip(direct["rows"], via["rows"], strict=False):
        rows.append(
            {
                "level": d["level"],
                "in_tokens": d["in_tokens"],
                "ttft_p50_direct": d["ttft_s"].get("p50"),
                "ttft_p50_modal": v["ttft_s"].get("p50"),
                "ttft_p95_direct": d["ttft_s"].get("p95"),
                "ttft_p95_modal": v["ttft_s"].get("p95"),
                "tpot_p95_direct": d["tpot_s"].get("p95"),
                "tpot_p95_modal": v["tpot_s"].get("p95"),
                "failed_direct": d["failed"],
                "failed_modal": v["failed"],
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--account", default="backup")
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--max-minutes", type=float, default=25, help="wall limit; the app is stopped after it")
    a = ap.parse_args()
    acc = {x.name: x for x in accounts.accounts(accounts.load_env())}[a.account]
    spent = accounts.month_spend(acc)
    print(f"[s7] account {a.account}, spent {spent}")
    if spent is not None and spent > 29.3:
        print("[s7] not enough credit left (> $29.3 of $30 spent): stop")
        return 2
    out: dict = {"account": a.account, "mixes": []}
    d = ROOT / "results" / "spike"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{datetime.now(UTC):%Y%m%d-%H%M%S}_s7.json"
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("wall limit")))
    signal.alarm(int(a.max_minutes * 60))  # a hard wall limit: the finally below stops the app
    try:
        p = sh(acc, "deploy", str(HERE / "s7_app.py"), env={"S7_MIN": "1"}, timeout=900)
        urls = re.findall(r"https://[^\s']*modal\.(?:run|direct)", p.stdout + p.stderr)
        if not urls:
            print((p.stdout + p.stderr)[-1500:])
            return 1
        url = urls[-1]
        print(f"[s7] deployed {url}; waiting for the engine (cold start ~4 min)")
        t0 = time.time()
        with httpx.Client(follow_redirects=True, timeout=300) as c:
            while time.time() - t0 < 900:
                try:
                    if c.get(f"{url}/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(10)
            else:
                print("[s7] engine not ready in 900 s")
                return 1
        out["ready_after_s"] = round(time.time() - t0)
        os.environ.update(acc.env())
        import modal

        eng = modal.Cls.from_name("probe-s7", "Engine")()
        for in_tok, out_tok, levels in MIXES:
            direct = eng.direct.remote(levels, a.duration, in_tok, out_tok)
            out["mixes"].append({"in": in_tok, "out": out_tok, "direct": direct})
            f.write_text(json.dumps(out, indent=2) + "\n")
            print(f"[s7] direct {in_tok}/{out_tok}: {json.dumps(direct)}")
            r = sh(
                acc, "run", str(HERE / "remote_client.py"), "--probe", "s7", "--url", url,
                "--levels", ",".join(map(str, levels)), "--duration", str(a.duration),
                "--in-tokens", str(in_tok), "--out-tokens", str(out_tok),
            )  # fmt: skip
            line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
            via = json.loads(line[-1][12:]) if line else {"rows": [], "error": (r.stdout + r.stderr)[-800:]}
            print(f"[s7] via modal {in_tok}/{out_tok}: {json.dumps(via)}")
            out["mixes"][-1]["via_modal"] = via
            if via["rows"]:
                out["mixes"][-1]["overhead"] = overhead(direct, via)
            f.write_text(json.dumps(out, indent=2) + "\n")
        return 0
    finally:
        sh(acc, "app", "stop", "--yes", "probe-s7")
        print("[s7] app stopped")
        f.write_text(json.dumps(out, indent=2) + "\n")
        print(f"[s7] saved {f}")


if __name__ == "__main__":
    raise SystemExit(main())
