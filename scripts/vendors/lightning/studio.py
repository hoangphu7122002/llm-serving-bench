"""Control the Lightning AI Studio from the laptop.

Authenticates with LIGHTNING_PROJECT_KEY from .env (teamspace-scoped, budget-capped; see
docs/ADR/0001-project-key-for-automation.md). Studio/teamspace names come from .env with defaults.

Usage:
    python scripts/vendors/lightning/studio.py [--studio NAME] status  # default studio from .env / DEFAULTS
    python scripts/vendors/lightning/studio.py --studio inference-devbox-gcp create --cloud GCP  # new Studio
    python scripts/vendors/lightning/studio.py start [--machine L4]   # costs credits while running
    python scripts/vendors/lightning/studio.py switch CPU             # change machine, keep disk
    python scripts/vendors/lightning/studio.py stop
    python scripts/vendors/lightning/studio.py exec "nvidia-smi"

Outputs: human-readable status / command output on stdout. Never prints secrets.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parents[3] / ".env"
DEFAULTS = {
    "LIGHTNING_TEAMSPACE": "inference-optimization-project",
    "LIGHTNING_STUDIO": "inference-devbox",
    "LIGHTNING_OWNER": "hoangphu7122002ai",
}


def _configure_auth() -> dict[str, str]:
    """Map the project key to LIGHTNING_API_KEY and drop the personal user id.

    Must run before importing lightning_sdk, which reads credentials at import time.
    """
    values = {**DEFAULTS, **{k: v for k, v in dotenv_values(ENV_FILE).items() if v}}
    key = os.environ.get("LIGHTNING_PROJECT_KEY") or values.get("LIGHTNING_PROJECT_KEY")
    if key:
        os.environ.pop("LIGHTNING_USER_ID", None)  # project key + user id fails auth
        os.environ["LIGHTNING_API_KEY"] = key
        return values
    # fallback: personal key (user id + API key), used since the project key returned 401 on 2026-10-08
    user, api = values.get("LIGHTNING_USER_ID"), values.get("LIGHTNING_API_KEY")
    if not (user and api):
        sys.exit("set LIGHTNING_PROJECT_KEY, or LIGHTNING_USER_ID + LIGHTNING_API_KEY, in .env")
    os.environ["LIGHTNING_USER_ID"], os.environ["LIGHTNING_API_KEY"] = user.strip(), api.strip()
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--studio", help="studio name (default: LIGHTNING_STUDIO from .env)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="show studio status and machine")
    create = sub.add_parser("create", help="create the studio (no machine is started)")
    create.add_argument("--cloud", default="AWS", help="CloudProvider: AWS, GCP, … (default AWS)")
    start = sub.add_parser("start", help="start the studio (costs credits)")
    start.add_argument("--machine", default="L4", help="lightning_sdk.Machine name (default: L4)")
    switch = sub.add_parser("switch", help="switch a running studio to another machine (disk is kept)")
    switch.add_argument("machine", help="lightning_sdk.Machine name, e.g. CPU, T4, L4")
    sub.add_parser("stop", help="stop the studio")
    exe = sub.add_parser("exec", help="run a shell command inside the running studio")
    exe.add_argument("command")
    args = parser.parse_args()

    cfg = _configure_auth()
    from lightning_sdk import Machine, Studio  # imported late: needs auth env first
    from lightning_sdk.machine import CloudProvider

    creating = args.cmd == "create"
    studio = Studio(
        name=args.studio or cfg["LIGHTNING_STUDIO"],
        teamspace=cfg["LIGHTNING_TEAMSPACE"],
        user=cfg["LIGHTNING_OWNER"],
        cloud=getattr(CloudProvider, args.cloud) if creating else None,
        create_ok=creating,
    )

    if args.cmd == "create":
        print(f"studio={studio.name} status={studio.status} cloud={args.cloud} (created or already existed)")
    elif args.cmd == "status":
        print(f"studio={studio.name} status={studio.status} machine={studio.machine}")
    elif args.cmd == "start":
        machine = getattr(Machine, args.machine)
        print(f"starting {studio.name} on {args.machine} … remember: make studio-stop")
        studio.start(machine=machine)
        print(f"status={studio.status} machine={studio.machine}")
    elif args.cmd == "switch":
        print(f"switching {studio.name} → {args.machine} …")
        studio.switch_machine(getattr(Machine, args.machine))
        print(f"status={studio.status} machine={studio.machine}")
    elif args.cmd == "stop":
        studio.stop()
        print(f"status={studio.status}")
    elif args.cmd == "exec":
        output, code = studio.run_with_exit_code(args.command)
        print(output)
        sys.exit(code)


if __name__ == "__main__":
    main()
