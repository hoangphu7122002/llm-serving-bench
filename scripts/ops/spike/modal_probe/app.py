"""Modal side of the spike (docs/notes/34-modal-spike-plan.md): one fake-engine pool per deployment.

Variants come from the environment at deploy time, so each probe deploys its own app:
    PROBE_VARIANT=s3 PROBE_START_DELAY=240 PROBE_MIN=0 modal deploy scripts/ops/spike/modal_probe/app.py
    PROBE_VARIANT=s2 PROBE_MAX_INPUTS=64 PROBE_MIN=1 modal deploy scripts/ops/spike/modal_probe/app.py
    modal app stop probe-<variant>        # always, at the end
Env: PROBE_VARIANT (app name probe-<v>), PROBE_START_DELAY seconds (emulates the engine cold start),
PROBE_MIN, PROBE_MAX (containers), PROBE_MAX_INPUTS (modal.concurrent), PROBE_SCALEDOWN seconds,
PROBE_REGION (e.g. us-east), PROBE_KIND=asgi (default) | flash (modal.experimental.http_server, S5b).
CPU only: about $0.047 per core-hour, so a probe costs cents.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
env = os.environ.get
VARIANT = env("PROBE_VARIANT", "dev")
START_DELAY = float(env("PROBE_START_DELAY", "0"))
KIND = env("PROBE_KIND", "asgi")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("uvicorn==0.34.0")
    # the container imports this file again without the deploy-time environment: bake PROBE_* into the image
    .env({k: v for k, v in os.environ.items() if k.startswith("PROBE_")})
    .add_local_file(HERE / "fake_engine.py", "/root/fake_engine.py")  # local files last
)
app = modal.App(f"probe-{VARIANT}", image=image)

common = dict(
    cpu=1.0,
    memory=512,
    timeout=3600,  # the default is 300 s, which would cut every long stream: S1 measures Modal, not this
    min_containers=int(env("PROBE_MIN", "0")),
    max_containers=int(env("PROBE_MAX", "5")),
    scaledown_window=int(env("PROBE_SCALEDOWN", "60")),
    region=env("PROBE_REGION") or None,
)


if KIND == "asgi":

    @app.function(**common)
    @modal.concurrent(max_inputs=int(env("PROBE_MAX_INPUTS", "32")))
    @modal.asgi_app()
    def serve():
        time.sleep(START_DELAY)  # the cold start of a real engine; the first request waits for it (S3)
        sys.path.insert(0, "/root")
        from fake_engine import app as fake

        return fake

else:  # S5b: Modal's experimental HTTP server (Flash); best effort, the API is not stable

    @app.cls(**common)
    @modal.experimental.http_server(port=8000, proxy_regions=[env("PROBE_REGION") or "us-east"])
    @modal.concurrent(target_inputs=int(env("PROBE_MAX_INPUTS", "32")))  # Flash: no max_inputs
    class Flash:
        @modal.enter()
        def start(self):
            time.sleep(START_DELAY)
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "fake_engine:app", "--app-dir", "/root", "--port", "8000"]
            )

        @modal.exit()
        def stop(self):
            self.proc.terminate()
