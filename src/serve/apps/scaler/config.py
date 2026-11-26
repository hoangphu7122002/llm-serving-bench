"""Operator configuration of the scaler (one YAML file). Like the gateway's: what an operator must decide
has no default, so a missing value fails at start."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from serve.core.scaling.rules import ScaleRules
from serve.core.scaling.schedule import DAYS, WarmWindow
from serve.core.scaling.service import ScalerSettings


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class PoolScale:
    rules: ScaleRules
    target: (
        str  # where the platform knows it: modal "app/function", aws "auto-scaling-group", memory: ignored
    )


@dataclass(frozen=True)
class ScalerConfig:
    redis_url: str | None  # None: in-memory state (the same process as the gateway only)
    platform: str  # modal | aws | memory
    pools: dict[str, PoolScale]
    windows: list[WarmWindow]
    settings: ScalerSettings
    reconcile_interval_s: float
    dynamo: dict | None = None  # state.backend 'dynamo': {"table": ..., "region_name"?, "endpoint_url"?}

    @classmethod
    def from_file(cls, path: str | Path) -> ScalerConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    @classmethod
    def from_dict(cls, raw: dict) -> ScalerConfig:
        for required in ("platform", "pools", "state"):
            if not raw.get(required):
                raise ConfigError(f"'{required}' is required and has no default")
        if raw["platform"] not in ("modal", "aws", "memory"):
            raise ConfigError("platform must be 'modal', 'aws' or 'memory'")
        st = raw["state"]
        if st.get("backend") not in ("memory", "redis", "dynamo"):
            raise ConfigError("state.backend must be 'memory', 'redis' or 'dynamo' and has no default")
        if st["backend"] == "dynamo" and not st.get("table"):
            raise ConfigError("state.table is required when state.backend is 'dynamo'")
        if st["backend"] == "redis" and not st.get("redis_url"):
            raise ConfigError("state.redis_url is required when state.backend is 'redis'")
        pools: dict[str, PoolScale] = {}
        for name, p in raw["pools"].items():
            for k in ("min_replicas", "max_replicas", "max_inflight_per_replica"):
                if k not in p:
                    raise ConfigError(f"pool {name!r}: '{k}' is required and has no default")
            if raw["platform"] != "memory" and not p.get("target"):
                raise ConfigError(f"pool {name!r}: 'target' is required for platform {raw['platform']!r}")
            if raw["platform"] == "modal" and "/" not in p["target"]:
                raise ConfigError(f"pool {name!r}: modal target must be 'app/function'")
            knobs = {k: p[k] for k in ("up_wait_s", "up_load_fraction", "down_quiet_s", "step") if k in p}
            rules = ScaleRules(
                min_replicas=int(p["min_replicas"]),
                max_replicas=int(p["max_replicas"]),
                max_inflight_per_replica=int(p["max_inflight_per_replica"]),
                **knobs,
            )
            if not 0 <= rules.min_replicas <= rules.max_replicas:
                raise ConfigError(f"pool {name!r}: need 0 <= min_replicas <= max_replicas")
            pools[name] = PoolScale(rules, str(p.get("target", "")))
        windows = []
        for w in raw.get("schedule", []):
            if w["pool"] not in pools:
                raise ConfigError(f"schedule names pool {w['pool']!r} that is not in 'pools'")
            bad = [d for d in w["days"] if d not in DAYS]
            if bad:
                raise ConfigError(f"schedule days must be among {DAYS}, got {bad}")
            if int(w["replicas"]) > pools[w["pool"]].rules.max_replicas:
                raise ConfigError(f"schedule asks more replicas than max_replicas for {w['pool']!r}")
            windows.append(
                WarmWindow(w["pool"], int(w["replicas"]), tuple(w["days"]), w["from"], w["to"], w["tz"])
            )
        keys = ("cooldown_up_s", "cooldown_down_s", "busy_fraction", "overload_for_s", "idle_fraction")
        knobs = {k: raw[k] for k in (*keys, "refused_window_s") if k in raw}
        return cls(
            redis_url=st.get("redis_url") if st["backend"] == "redis" else None,
            platform=raw["platform"],
            pools=pools,
            windows=windows,
            settings=ScalerSettings(**knobs),
            reconcile_interval_s=float(raw.get("reconcile_interval_s", 10)),
            dynamo={k: v for k, v in st.items() if k != "backend"} if st["backend"] == "dynamo" else None,
        )
