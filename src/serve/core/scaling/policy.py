"""When to add or remove replicas of a pool.

The signal ('overload' / 'idle') comes from an alert that already carries the 'for 60 s' hysteresis
(Alertmanager), so the policy has no timers of its own.
"""

from __future__ import annotations

from serve.core.scaling.rules import PoolState, ScaleDecision, ScaleRules


class ScalingPolicy:
    def __init__(self, rules: ScaleRules):
        self.rules = rules

    def capacity_for(self, replicas_ready: int) -> int:
        """Slots the dispatcher may grant, for READY replicas only: a starting one takes no traffic."""
        return replicas_ready * self.rules.max_inflight_per_replica

    def decide(self, state: PoolState, signal: str) -> ScaleDecision:
        r, cur = self.rules, state.replicas_target
        if signal == "overload":
            if state.replicas_ready < cur:
                return ScaleDecision(cur, "a replica is still starting")  # do not stack starts
            loaded = state.capacity and state.in_flight >= r.up_load_fraction * state.capacity
            if loaded or state.refused or state.oldest_wait_s >= r.up_wait_s:
                return ScaleDecision(min(r.max_replicas, cur + r.step), "overload")
            return ScaleDecision(cur, "alert without load")
        if signal == "idle":
            if state.queue_depth == 0 and state.quiet_for_s >= r.down_quiet_s:
                return ScaleDecision(max(r.min_replicas, cur - r.step), "idle")
            return ScaleDecision(cur, "not quiet long enough")
        raise ValueError(f"unknown signal {signal!r}")
