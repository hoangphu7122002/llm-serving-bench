"""Run probes of client.py from a Modal container in the probe app region (no laptop limits, AWS-like RTT).

    modal run scripts/ops/spike/modal_probe/remote_client.py --probe s2 --url https://<ws>--probe-x-serve.modal.run
    ... --probe s6 --calls 50 | --probe s2 --levels 100,300,600,1000 --duration 30
Result is saved to results/spike/<utc>_<probe>-remote.json on the laptop. CPU only (cents).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("httpx==0.28.1")
    .add_local_file(HERE / "client.py", "/root/client.py")
)
app = modal.App("probe-remote-client", image=image)


@app.function(cpu=2.0, memory=1024, timeout=1800, region="us-east")
def run(
    probe: str,
    url: str,
    levels: list[int],
    duration: float,
    calls: int,
    in_tokens: int = 500,
    out_tokens: int = 150,
) -> dict:
    sys.path.insert(0, "/root")
    import client

    if probe == "s2":
        return asyncio.run(client.s2(url, levels, duration, 60, 30))
    if probe == "s7":
        return asyncio.run(client.s7(url, levels, duration, in_tokens, out_tokens))
    if probe == "s6":
        return asyncio.run(client.s6(url, calls, None))
    if probe == "s5":
        return asyncio.run(client.s5(url, calls))
    raise SystemExit(f"unknown probe {probe}")


@app.local_entrypoint()
def main(
    probe: str,
    url: str,
    levels: str = "100,300",
    duration: float = 30,
    calls: int = 100,
    in_tokens: int = 500,
    out_tokens: int = 150,
):
    out = run.remote(
        probe, url.rstrip("/"), [int(x) for x in levels.split(",")], duration, calls, in_tokens, out_tokens
    )
    sys.path.insert(0, str(HERE))
    import client

    data = {"probe": probe, "where": "modal us-east container", "url": url, "result": out}
    print(f"saved {client.save(probe + '-remote', data)}")
    print("RESULT_JSON " + json.dumps(out))  # the whole result (the driver s7_run.py reads this line)
