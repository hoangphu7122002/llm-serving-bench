"""The endpoint on the laptop with its pool on Modal (`make serve-modal-up`): what the real-GPU checks run against.

Starts Redis, LocalStack, Prometheus and Alertmanager in Docker, and the gateway, scaler, Batch API and worker on
the host (the scaler needs the Modal SDK and the active Modal profile). Ctrl-C stops all of it. It never deploys
or stops the Modal pool: `modal deploy src/ops/serve/modal/pool.py` and `python src/ops/serve/modal/down.py` do that.

Needs `.env.modal` (git-ignored) with MODAL_PROXY_KEY and MODAL_PROXY_SECRET (a Proxy Auth Token
from the Modal dashboard; the pool refuses calls without it). Values are never printed. The pool URL is read from the deployed
Server of the active Modal profile (`modal deploy src/ops/serve/modal/pool.py` first).

    python scripts/serve/modal_stack.py            # render configs to .modal-run/, start everything
    python scripts/serve/modal_stack.py --render   # only render (what the tests use)
"""

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]  # the repo
OUT = ROOT / ".modal-run"
REQUIRED = ("MODAL_PROXY_KEY", "MODAL_PROXY_SECRET")
COMPOSE = ["docker", "compose", "-f", str(ROOT / "docker" / "compose.serve.yml"), "--profile", "modal"]


def read_env(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip("\"'")
    return env


def render(template: str, env: dict[str, str]) -> str:
    """Replace ${VAR}; a variable that is not set fails here, not later inside a running app."""

    def sub(m: re.Match) -> str:
        if m[1] not in env:
            raise SystemExit(f"{m[1]} is not set in .env.modal")
        return env[m[1]]

    return re.sub(r"\$\{(\w+)\}", sub, template)


def warm_window(minutes: int, tz: str = "Asia/Ho_Chi_Minh") -> str:
    """A warm window that covers now (case E): replicas stay 1 for `minutes`. It must not cross midnight."""
    now = datetime.now(ZoneInfo(tz))
    start, end = now - timedelta(minutes=5), now + timedelta(minutes=minutes)
    if end.date() != start.date():
        raise SystemExit("warm window would cross midnight: try again later")
    days = "[mon, tue, wed, thu, fri, sat, sun]"
    return f'schedule:\n  - {{pool: llm-short, replicas: 1, days: {days}, from: "{start:%H:%M}", to: "{end:%H:%M}", tz: {tz}}}\n'


def render_all(env: dict[str, str], out: Path = OUT) -> list[Path]:
    out.mkdir(exist_ok=True)
    paths = []
    for tmpl in sorted((ROOT / "configs" / "serve" / "modal").glob("*.tmpl.yaml")):
        target = out / tmpl.name.replace(".tmpl", "")
        text = render(tmpl.read_text(), env)
        if tmpl.name.startswith("scaler") and os.environ.get(
            "LLMEP_MAX_REPLICAS"
        ):  # e.g. 1: a one-GPU measurement
            text = text.replace("max_replicas: 4", f"max_replicas: {int(os.environ['LLMEP_MAX_REPLICAS'])}")
        if tmpl.name.startswith("scaler") and os.environ.get("LLMEP_WARM_WINDOW"):
            text += warm_window(int(os.environ["LLMEP_WARM_WINDOW"]))
        target.write_text(text)
        target.chmod(0o600)  # the gateway one holds the proxy secret
        paths.append(target)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    env_file = ROOT / ".env.modal"
    if not env_file.exists():
        sys.exit("missing .env.modal (MODAL_PROXY_KEY, MODAL_PROXY_SECRET)")
    env = read_env(env_file)
    missing = [k for k in REQUIRED if k not in env]
    if missing:
        sys.exit(f"missing in .env.modal: {missing}")
    if args.render:
        render_all({**env, "MODAL_POOL_URL": "https://example.invalid"})
        return
    import modal  # noqa: PLC0415 (the active profile finds the workspace; only a real run needs the SDK)

    env["MODAL_POOL_URL"] = modal.Server.from_name("llmep-llm-short", "serve").get_url()
    render_all(env)
    subprocess.run([*COMPOSE, "up", "-d", "--wait", "redis", "localstack", "prometheus-modal", "alertmanager-modal"],
                   cwd=ROOT, check=True)  # fmt: skip
    host_env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "AWS_ACCESS_KEY_ID": "test",
                "AWS_SECRET_ACCESS_KEY": "test", "AWS_DEFAULT_REGION": "us-east-1"}  # fmt: skip
    apps = {
        "gateway": ["serve.apps.gateway.entrypoint", "--config", "gateway.yaml", "--port", "18080"],
        "scaler": ["serve.apps.scaler.entrypoint", "--config", "scaler.yaml", "--port", "18090"],
        "batch-api": ["serve.apps.batch_api.entrypoint", "--config", "batch.yaml", "--port", "18081"],
        "batch-worker": ["serve.apps.batch_worker.entrypoint", "--config", "batch.yaml"],
    }

    def spawn(name: str, mode: str = "w") -> subprocess.Popen:
        module, *rest = apps[name]
        rest = [str(OUT / a) if a.endswith(".yaml") else a for a in rest]
        log = (OUT / f"{name}.log").open(mode)
        return subprocess.Popen([sys.executable, "-m", module, *rest], env=host_env, stdout=log, stderr=log)  # noqa: S603

    procs = {}
    for name in apps:
        procs[name] = spawn(name)
        print(f"started {name} (log .modal-run/{name}.log)", flush=True)
    stop = False

    def on_signal(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    print("up: gateway :18080, Batch API :18081, scaler :18090. Ctrl-C to stop.", flush=True)
    while not stop:
        for name in (
            "gateway",
            "scaler",
        ):  # cases G and I kill these on purpose: bring them back, keep the rest
            if procs[name].poll() is not None:
                procs[name] = spawn(name, "a")
                print(f"{name} restarted", flush=True)
        if any(p.poll() is not None for n, p in procs.items() if n not in ("gateway", "scaler")):
            break
        time.sleep(1)
    for p in procs.values():
        p.terminate()
    for p in procs.values():
        p.wait(timeout=20)
    subprocess.run([*COMPOSE, "stop", "prometheus-modal", "alertmanager-modal"], cwd=ROOT, check=False)
    print("stopped (Redis and LocalStack left running; the Modal pool is not touched)", flush=True)


if __name__ == "__main__":
    main()
