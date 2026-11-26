"""Stop every Modal app of the endpoint (name starts with `llmep-`): the guard against a forgotten GPU.

    python src/ops/serve/modal/down.py                  # stop now
    python src/ops/serve/modal/down.py --after-hours 2  # wait, then stop (a session's deadline)
    python src/ops/serve/modal/down.py --dry-run        # list what would stop

Run it before and after every GPU session.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

PREFIX = "llmep-"


def apps_to_stop(apps: list[dict]) -> list[str]:
    """App ids of the endpoint's live apps; anything else in the workspace is left alone."""
    stopped = {"stopped", "stopping"}
    return [
        a["app_id"]
        for a in apps
        if str(a.get("description", "")).startswith(PREFIX) and str(a.get("state", "")).lower() not in stopped
    ]


def list_apps() -> list[dict]:
    out = subprocess.run(["modal", "app", "list", "--json"], capture_output=True, text=True, check=True)  # noqa: S607
    return json.loads(out.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--after-hours", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.after_hours:
        time.sleep(args.after_hours * 3600)
    ids = apps_to_stop(list_apps())
    print(f"{'would stop' if args.dry_run else 'stopping'} {len(ids)} app(s): {ids}")
    if not args.dry_run:
        for app_id in ids:
            subprocess.run(["modal", "app", "stop", "-y", app_id], check=True)  # noqa: S603, S607


if __name__ == "__main__":
    main()
