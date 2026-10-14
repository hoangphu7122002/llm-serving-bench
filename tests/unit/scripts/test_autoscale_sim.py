"""autoscale_sim: target state, spike = a few violating minutes, night = 1 replica, scale-down only after DOWN_MIN."""

from script_loader import load_script

sim = load_script("analysis/autoscale_sim")


def test_target_state_scales_up_at_70_percent_of_the_edge():
    assert sim.target_state(100) == 1
    assert sim.target_state(0.7 * 225) == 1
    assert sim.target_state(0.7 * 225 + 1) == 2
    assert sim.target_state(0.7 * 640 + 1) == 4
    assert sim.target_state(5000) == 4  # nothing above 4 replicas


def test_flat_night_load_stays_on_one_replica_at_the_one_gpu_price():
    r = sim.simulate([50.0] * 1440)
    assert r.max_replicas == 1 and r.violating_min == 0
    assert abs(r.cost - sim.static_cost(1)) < 1e-9


def test_spike_costs_a_few_violating_minutes_but_far_less_than_static_four():
    r = sim.simulate(sim.profile_spike())
    assert 0 < r.violating_min <= 6 and r.max_replicas == 4
    assert r.cost < 0.5 * sim.static_cost(4)


def test_scale_down_waits_for_down_min_minutes():
    users = [1200.0] * 30 + [50.0] * 5  # 5 low minutes < DOWN_MIN: still 4 replicas billed
    r = sim.simulate(users, start_state=4)
    assert abs(r.cost - 4 * 35 / 60 * sim.PRICE_GPU_H) < 1e-9
