"""Several Modal accounts, used in order: the next one takes over when this month's free credit runs out.

    .env                                   (never committed; .env.example lists the names)
      MODAL_PROFILE=… MODAL_TOKEN_ID=… MODAL_TOKEN_SECRET=…   the main account (standard Modal names)
      MODAL_ACCOUNTS=main,backup           priority order; unset → only the main account
      MODAL_BACKUP_TOKEN_ID=…  MODAL_BACKUP_TOKEN_SECRET=…   other accounts: MODAL_<NAME>_TOKEN_*
      MODAL_CREDIT_USD=30                  free credit per account per month (Starter plan; resets monthly)
      MODAL_RESERVE_USD=1                  never start a run that would leave less than this

    python scripts/vendors/modal/accounts.py status     spend this month per account and which one runs next

Every account runs with spend limit $0, so Modal itself refuses work past the credit; this module avoids
starting a run that would hit that wall: spent this month (`modal billing summary --json`, metered cost) +
the run's estimated cost (GPU price × count × hours) must stay under credit − reserve. If Modal still refuses
(the estimate was low), cli.py retries on the next account. A new account is made ready on first use: secret
`hf` (from HF_TOKEN) and the models on its own Volume (`setup`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODAL = os.environ.get("MODAL_BIN", "modal")
GPU_USD_PER_H = {
    "T4": 0.59,
    "L4": 0.80,
    "A10G": 1.10,
    "L40S": 1.95,
    "A100": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
}
# Modal RAM price (2026-10, per GiB and second); RAM every container gets per GPU (app.py MEMORY_MB)
RAM_USD_PER_GIB_S = Decimal("0.00000222")
DEFAULT_RAM_GIB_PER_GPU = 16
CPU_RUN_USD = Decimal("0.5")  # setup / check / score: a few CPU minutes, rounded up
# what Modal says when a workspace is out of credit / over its spend limit (checked on a failed run's output)
CREDIT_ERRORS = (
    "spend limit",
    "spending limit",
    "billing",
    "insufficient credit",
    "out of credit",
    "ResourceExhausted",
)


@dataclass(frozen=True)
class Account:
    name: str
    token_id: str
    token_secret: str

    def env(self) -> dict[str, str]:
        """Environment for a `modal` subprocess on this account (env tokens beat ~/.modal.toml profiles)."""
        return {"MODAL_TOKEN_ID": self.token_id, "MODAL_TOKEN_SECRET": self.token_secret}


def load_env(path: Path = ROOT / ".env") -> dict[str, str]:
    """KEY=VALUE lines of .env under the process environment (the environment wins)."""
    out: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                out[key.strip()] = value.strip().strip("'\"")
    return {**out, **os.environ}


def accounts(env: dict[str, str]) -> list[Account]:
    """The accounts of MODAL_ACCOUNTS in order (missing tokens → skipped with a note); else the single one."""
    names = [n.strip() for n in env.get("MODAL_ACCOUNTS", "").split(",") if n.strip()]
    if not names:
        tid, sec = env.get("MODAL_TOKEN_ID"), env.get("MODAL_TOKEN_SECRET")
        return [Account("default", tid, sec)] if tid and sec else []
    out = []
    for name in names:
        key = name.upper().replace("-", "_")
        tid, sec = env.get(f"MODAL_{key}_TOKEN_ID"), env.get(f"MODAL_{key}_TOKEN_SECRET")
        if not (tid and sec) and name == names[0]:  # the main account keeps the standard Modal names
            tid, sec = env.get("MODAL_TOKEN_ID"), env.get("MODAL_TOKEN_SECRET")
        if tid and sec:
            out.append(Account(name, tid, sec))
        else:
            print(
                f"[accounts] {name}: MODAL_{key}_TOKEN_ID / _SECRET missing in .env — skipped",
                file=sys.stderr,
            )
    return out


def run_cost(gpu: str | None, hours: float, memory_gb: float | None = None) -> Decimal:
    """Estimated cost of a run: GPU price × count × hours (CPU-only verbs: CPU_RUN_USD). `memory_gb` (a plan's
    `memory_gb:`): RAM above the default 16 GiB per GPU is added at RAM_USD_PER_GIB_S; None: as before."""
    if not gpu:
        return CPU_RUN_USD
    kind, _, count = gpu.partition(":")
    n = int(count or 1)
    price = GPU_USD_PER_H.get(kind.upper(), max(GPU_USD_PER_H.values()))  # unknown GPU: assume the dearest
    cost = Decimal(str(price)) * n * Decimal(str(hours))
    if memory_gb:
        extra_gib = max(Decimal(str(memory_gb)) - DEFAULT_RAM_GIB_PER_GPU * n, Decimal(0))
        cost += extra_gib * RAM_USD_PER_GIB_S * 3600 * Decimal(str(hours))
    return cost.quantize(Decimal("0.01"))


def pick(names: list[str], spent: dict[str, Decimal], need: Decimal, credit: Decimal, reserve: Decimal):
    """First account whose spend this month + need stays ≤ credit − reserve; None when none fits.
    An account whose spend is unknown (API error) is tried last, after every known one."""
    known = [n for n in names if spent.get(n) is not None]
    for name in known + [n for n in names if spent.get(n) is None]:
        s = spent.get(name)
        if s is None or s + need <= credit - reserve:
            return name
    return None


def is_credit_error(output: str) -> bool:
    low = output.lower()
    return any(e.lower() in low for e in CREDIT_ERRORS)


# ---- adapters (call Modal) -----------------------------------------------------------------------------


def _modal(
    acc: Account, *args: str, check: bool = False, timeout: float = 120
) -> subprocess.CompletedProcess:
    env = {**os.environ, **acc.env()}
    env.pop("MODAL_PROFILE", None)
    return subprocess.run(
        [MODAL, *args], env=env, capture_output=True, text=True, timeout=timeout, check=check
    )


def month_spend(acc: Account) -> Decimal | None:
    """Metered cost of this month (before credits), or None when the billing API does not answer."""
    try:
        p = _modal(acc, "billing", "summary", "--json")
        return Decimal(json.loads(p.stdout)["metered_cost"]) if p.returncode == 0 else None
    except Exception:
        return None


def ensure_ready(acc: Account, env: dict[str, str], models: str) -> list[str]:
    """Secret `hf` and the models on this account's Volume; returns what had to be done (first use only)."""
    done = []
    secrets = _modal(acc, "secret", "list", "--json")
    if secrets.returncode == 0 and '"hf"' not in secrets.stdout:
        if not env.get("HF_TOKEN"):
            raise RuntimeError(f"{acc.name}: secret hf missing and no HF_TOKEN in .env")
        _modal(acc, "secret", "create", "hf", f"HF_TOKEN={env['HF_TOKEN']}", check=True)
        done.append("secret hf")
    vol = _modal(acc, "volume", "ls", "bench-models")
    wanted = [m.strip() for m in models.split(",") if m.strip()]
    if vol.returncode != 0 or any(m not in vol.stdout for m in wanted):
        app = str(Path(__file__).resolve().parent / "app.py")
        _modal(acc, "run", f"{app}::setup", "--models", models, check=True, timeout=3 * 3600)
        done.append(f"models {models}")
    return done


def choose(env: dict[str, str], need: Decimal, log=print) -> Account | None:
    """The account to run on now (spend checked live), or None when every account is out of credit."""
    accs = accounts(env)
    credit = Decimal(env.get("MODAL_CREDIT_USD", "30"))
    reserve = Decimal(env.get("MODAL_RESERVE_USD", "1"))
    spent = {a.name: month_spend(a) for a in accs}
    for a in accs:
        s = spent[a.name]
        left = "unknown" if s is None else f"${credit - s:.2f} left"
        log(
            f"[accounts] {a.name}: spent this month {'?' if s is None else f'${s:.2f}'} of ${credit} ({left})"
        )
    name = pick([a.name for a in accs], spent, need, credit, reserve)
    log(f"[accounts] run needs ~${need} → {name or 'NO ACCOUNT HAS ENOUGH CREDIT'}")
    return next((a for a in accs if a.name == name), None)


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if argv[:1] != ["status"]:
        print(__doc__)
        return 2
    return 0 if choose(load_env(), CPU_RUN_USD) else 1


if __name__ == "__main__":
    sys.exit(main())
