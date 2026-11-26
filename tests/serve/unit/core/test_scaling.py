import pytest

from serve.core.scaling.policy import ScalingPolicy
from serve.core.scaling.rules import PoolState, ScaleRules

RULES = ScaleRules(min_replicas=1, max_replicas=4, max_inflight_per_replica=32)


def state(**kw):
    base = dict(pool="p", replicas_target=2, replicas_ready=2, in_flight=0, capacity=64,
                queue_depth=0, oldest_wait_s=0.0, quiet_for_s=0.0)  # fmt: skip
    return PoolState(**{**base, **kw})


def test_capacity_counts_ready_replicas_only():
    assert ScalingPolicy(RULES).capacity_for(3) == 96


def test_overload_adds_a_replica_when_loaded_or_waiting():
    p = ScalingPolicy(RULES)
    assert p.decide(state(in_flight=50), "overload").target == 3
    assert p.decide(state(oldest_wait_s=6), "overload").target == 3
    assert p.decide(state(), "overload").target == 2  # an alert with no load behind it


def test_overload_does_not_stack_starts_and_respects_max():
    p = ScalingPolicy(RULES)
    assert p.decide(state(replicas_target=3, replicas_ready=2, in_flight=60), "overload").target == 3
    assert (
        p.decide(state(replicas_target=4, replicas_ready=4, in_flight=120, capacity=128), "overload").target
        == 4
    )


def test_idle_removes_one_only_after_a_quiet_period_and_never_below_min():
    p = ScalingPolicy(RULES)
    assert p.decide(state(quiet_for_s=700), "idle").target == 1
    assert p.decide(state(quiet_for_s=100), "idle").target == 2
    assert p.decide(state(replicas_target=1, replicas_ready=1, quiet_for_s=700), "idle").target == 1
    assert p.decide(state(queue_depth=2, quiet_for_s=700), "idle").target == 2


def test_unknown_signal():
    with pytest.raises(ValueError):
        ScalingPolicy(RULES).decide(state(), "boom")
