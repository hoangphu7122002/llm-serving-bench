"""Operator configuration of the gateway, read from one YAML file. No defaults for the things an operator
must decide (keys, routes, pools): a missing one fails at start with a message, not at the first request."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from serve.core.gateway.settings import GatewaySettings
from serve.core.identity.principal import Principal
from serve.core.routing.route import ModelRoute


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class PoolConfig:
    url: str
    max_in_flight: int  # slots granted until a scaler takes over capacity


@dataclass(frozen=True)
class StateConfig:
    """Where the state shared by gateway copies lives: `memory` (one copy), `redis` or `dynamo`."""

    backend: str
    redis_url: str | None = None
    capacity_owner: str = "gateway"  # gateway: writes max_in_flight at start | scaler: leaves capacity alone
    dynamo: dict | None = None  # backend 'dynamo': {table, batch_reserve?, region_name?, endpoint_url?}


@dataclass(frozen=True)
class GatewayConfig:
    state: StateConfig
    telemetry: str  # memory | prometheus
    settings: GatewaySettings
    keys: dict[str, Principal]
    pools: dict[str, PoolConfig]
    upstream_headers: dict[str, str]

    @classmethod
    def from_file(cls, path: str | Path) -> GatewayConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    @classmethod
    def from_dict(cls, raw: dict) -> GatewayConfig:
        for required in ("keys", "routes", "pools", "state"):
            if not raw.get(required):
                raise ConfigError(f"'{required}' is required and has no default")
        keys = {
            k: Principal(
                key_id=k[-4:],
                department=v["department"],
                weight=float(v.get("weight", 1.0)),
                status_frames=bool(v.get("status_frames", False)),
            )
            for k, v in raw["keys"].items()
        }
        st = raw["state"]
        if st.get("backend") not in ("memory", "redis", "dynamo"):
            raise ConfigError("state.backend must be 'memory', 'redis' or 'dynamo' and has no default")
        if st["backend"] == "dynamo" and not st.get("table"):
            raise ConfigError("state.table is required when state.backend is 'dynamo'")
        if st["backend"] == "redis" and not st.get("redis_url"):
            raise ConfigError("state.redis_url is required when state.backend is 'redis'")
        owner = st.get("capacity_owner", "gateway")
        if owner not in ("gateway", "scaler"):
            raise ConfigError("state.capacity_owner must be 'gateway' or 'scaler'")
        if owner == "scaler" and st["backend"] == "memory":
            raise ConfigError("state.capacity_owner 'scaler' needs a shared state.backend (redis or dynamo)")
        telemetry = raw.get("telemetry", "memory")
        if telemetry not in ("memory", "prometheus"):
            raise ConfigError("telemetry must be 'memory' or 'prometheus'")
        pools = {n: PoolConfig(p["url"], int(p["max_in_flight"])) for n, p in raw["pools"].items()}
        routes = {m: ModelRoute(model=m, **r) for m, r in raw["routes"].items()}
        for route in routes.values():
            for pool in filter(None, (route.pool_short, route.pool_long)):
                if pool not in pools:
                    raise ConfigError(f"route {route.model!r} names pool {pool!r} that is not in 'pools'")
        weights: dict[str, float] = {}
        for p in keys.values():
            weights[p.department] = p.weight
        knobs = {
            k: raw[k]
            for k in ("queue_timeout_s", "cold_start_timeout_s", "status_after_s", "rate_capacity")
            if k in raw
        }
        settings = GatewaySettings(routes=routes, weights=weights, **knobs)
        return cls(
            StateConfig(
                st["backend"],
                st.get("redis_url"),
                owner,
                {k: v for k, v in st.items() if k != "backend"} if st["backend"] == "dynamo" else None,
            ),
            telemetry,
            settings,
            keys,
            pools,
            dict(raw.get("upstream_headers") or {}),
        )
