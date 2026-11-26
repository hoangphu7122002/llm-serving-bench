"""The numbers the scaling policy works with."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PoolState:
    pool: str
    replicas_target: int  # what we asked the backend for
    replicas_ready: int  # containers that answer (cold start ~4 min, so this lags the target)
    in_flight: int
    capacity: int  # ready replicas x max in flight per replica
    queue_depth: int
    oldest_wait_s: float
    quiet_for_s: float  # time with an empty queue and little traffic
    refused: int = 0  # requests turned away for lack of a slot just now (a pool at 0 replicas shows no load)


@dataclass(frozen=True)
class ScaleRules:
    min_replicas: int
    max_replicas: int
    max_inflight_per_replica: int
    up_wait_s: float = 5.0  # the oldest ticket waited this long: add a replica
    up_load_fraction: float = 0.7
    down_quiet_s: float = 600.0
    step: int = 1


@dataclass(frozen=True)
class ScaleDecision:
    target: int
    reason: str
