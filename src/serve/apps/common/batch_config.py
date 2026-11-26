"""Operator configuration shared by the Batch API and the batch worker: one YAML file, where the state,
the queue and the files live. What an operator must decide has no default."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from serve.core.batch.retry import RetryPolicy
from serve.core.identity.principal import Principal


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class BatchConfig:
    redis_url: str | None  # None: batch state in memory (one process, tests)
    tasks: dict  # {backend: memory | sqs, endpoint_url?, region?}
    blobs: dict  # {backend: memory | s3, bucket?, endpoint_url?, region?}
    keys: dict[str, Principal] = field(default_factory=dict)  # Batch API: api key -> department
    gateway_url: str | None = None  # worker: the gateway to call
    department_keys: dict[str, str] = field(default_factory=dict)  # worker: department -> api key
    concurrency: int = 8
    poll_interval_s: float = 1.0
    sweep_interval_s: float = 60.0  # how often the worker looks for stuck batches
    stale_s: float = 300.0  # a batch untouched this long is stuck (must exceed one finalize)
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    dynamo: dict | None = None  # state.backend 'dynamo': {table, region_name?, endpoint_url?}

    @classmethod
    def from_file(cls, path: str | Path, need: str) -> BatchConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {}, need)

    @classmethod
    def from_dict(cls, raw: dict, need: str) -> BatchConfig:
        """`need` is 'api' or 'worker': each app requires its own part."""
        for required in ("state", "tasks", "blobs"):
            if not raw.get(required):
                raise ConfigError(f"'{required}' is required and has no default")
        st = raw["state"]
        if st.get("backend") not in ("memory", "redis", "dynamo"):
            raise ConfigError("state.backend must be 'memory', 'redis' or 'dynamo' and has no default")
        if st["backend"] == "dynamo" and not st.get("table"):
            raise ConfigError("state.table is required when state.backend is 'dynamo'")
        if st["backend"] == "redis" and not st.get("redis_url"):
            raise ConfigError("state.redis_url is required when state.backend is 'redis'")
        if raw["tasks"].get("backend") not in ("memory", "sqs"):
            raise ConfigError("tasks.backend must be 'memory' or 'sqs' and has no default")
        blobs = raw["blobs"]
        if blobs.get("backend") not in ("memory", "s3"):
            raise ConfigError("blobs.backend must be 'memory' or 's3' and has no default")
        if blobs["backend"] == "s3" and not blobs.get("bucket"):
            raise ConfigError("blobs.bucket is required when blobs.backend is 's3'")
        keys, gateway_url, dept_keys = {}, None, {}
        if need == "api":
            if not raw.get("keys"):
                raise ConfigError("'keys' is required for the Batch API and has no default")
            keys = {
                k: Principal(key_id=k[-4:], department=v["department"], weight=float(v.get("weight", 1.0)))
                for k, v in raw["keys"].items()
            }
        else:
            w = raw.get("worker") or {}
            if not w.get("gateway_url") or not w.get("department_keys"):
                raise ConfigError(
                    "worker.gateway_url and worker.department_keys are required and have no default"
                )
            gateway_url, dept_keys = w["gateway_url"], dict(w["department_keys"])
        w = raw.get("worker") or {}
        retry = {k: w["retry"][k] for k in ("max_attempts", "base_s", "cap_s") if k in w.get("retry", {})}
        return cls(
            redis_url=st.get("redis_url") if st["backend"] == "redis" else None,
            tasks=dict(raw["tasks"]),
            blobs=dict(blobs),
            keys=keys,
            gateway_url=gateway_url,
            department_keys=dept_keys,
            concurrency=int(w.get("concurrency", 8)),
            poll_interval_s=float(w.get("poll_interval_s", 1.0)),
            sweep_interval_s=float(w.get("sweep_interval_s", 60.0)),
            stale_s=float(w.get("stale_s", 300.0)),
            retry=RetryPolicy(**retry),
            dynamo={k: v for k, v in st.items() if k != "backend"} if st["backend"] == "dynamo" else None,
        )
