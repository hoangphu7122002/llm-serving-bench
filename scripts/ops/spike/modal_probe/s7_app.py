"""S7 (docs/notes/34): the REAL engine behind a Modal web endpoint, to measure what Modal adds to TTFT / TPOT.

One GPU container (1 x L4) starts SGLang with the best 1 x L4 config of the benchmark (FP8 weights and KV,
chunk 256, mixed chunk, flashinfer; note 24a) and exposes it with `modal.web_server`. Two clients drive it:
  direct     `Engine.direct` runs client.py s7 INSIDE the container (localhost:30000)
  via Modal  remote_client.py --probe s7 runs it from a CPU container against the public URL
Same prompts, same levels: the difference is Modal's entry path.

    S7_MIN=1 modal deploy scripts/ops/spike/modal_probe/s7_app.py   (or run the driver s7_run.py)
    modal app stop probe-s7                                       # always
Cost: L4 ~$0.80/h, the container lives ~20 min (function timeout 3000 s is the hard stop): ~$0.3-0.4.
Needs the Volumes bench-models (qwen3-4b-instruct-2507-fp8) and bench-cache of the account.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

LOCAL = modal.is_local()
ROOT = Path(__file__).resolve().parents[4] if LOCAL else Path("/root/bench")
spec = importlib.util.spec_from_file_location("bench_modal_app", ROOT / "scripts/vendors/modal/app.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)  # only its image and volumes are used; its own functions stay on its own app

PORT = 30000
MODEL = "/models/qwen3-4b-instruct-2507-fp8"
SGLANG_PY = "/opt/sglang/bin/python"
BENCH_PY = "/opt/bench/bin/python"
CLIENT = "/root/bench/scripts/spike/modal_probe/client.py"
ENGINE_ARGS = [
    "--attention-backend", "flashinfer",
    "--sampling-backend", "flashinfer",
    "--enable-mixed-chunk",
    "--kv-cache-dtype", "fp8_e4m3",
    "--chunked-prefill-size", "256",
]  # fmt: skip

app = modal.App("probe-s7", image=bench.image)


@app.cls(
    gpu="L4",
    cpu=bench.CPU,
    memory=bench.MEMORY_MB,
    volumes=bench.GPU_VOLUMES,
    timeout=1500,  # hard stop of the paid container
    min_containers=int(os.environ.get("S7_MIN", "0")),
    max_containers=1,
    scaledown_window=120,
)
@modal.concurrent(max_inputs=64)
class Engine:
    @modal.enter()
    def start(self):
        cmd = [SGLANG_PY, "-m", "sglang.launch_server", "--model-path", MODEL, "--host", "0.0.0.0"]
        cmd += ["--port", str(PORT), *ENGINE_ARGS]
        self.log = open("/tmp/sglang.log", "w")
        # the venv bin/ (ninja, nvcc wrappers) must be on PATH: flashinfer JIT-compiles by calling them
        # and we start the venv python directly (the benchmark does the same, measure/adapters/engine.py)
        env = {**os.environ, "PATH": f"{Path(SGLANG_PY).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.proc.poll() is not None:
                raise RuntimeError("sglang exited: " + Path("/tmp/sglang.log").read_text()[-1500:])
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3).status == 200:
                    break
            except Exception:
                time.sleep(3)
        else:
            raise RuntimeError("sglang not ready in 900 s")
        print(f"[s7] engine ready after {time.time() - t0:.0f} s, region {os.environ.get('MODAL_REGION')}")

    @modal.exit()
    def stop(self):
        self.proc.terminate()

    @modal.web_server(PORT, startup_timeout=900)
    def serve(self):
        pass

    @modal.method()
    def direct(self, levels: list[int], duration: float, in_tokens: int, out_tokens: int) -> dict:
        """client.py s7 against localhost, in this container (the bench venv has httpx)."""
        argv = [BENCH_PY, CLIENT, "s7", "--url", f"http://127.0.0.1:{PORT}", "--duration", str(duration)]
        argv += [
            "--levels",
            *map(str, levels),
            "--in-tokens",
            str(in_tokens),
            "--out-tokens",
            str(out_tokens),
        ]
        p = subprocess.run(argv, capture_output=True, text=True, env={**os.environ, "PROBE_NO_SAVE": "1"})
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
        if not lines:
            raise RuntimeError("no result: " + (p.stdout + p.stderr)[-1500:])
        return {"region": os.environ.get("MODAL_REGION"), **json.loads(lines[-1][12:])}
