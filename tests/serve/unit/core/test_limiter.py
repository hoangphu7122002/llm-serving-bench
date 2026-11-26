from serve.core.ratelimit.limiter import FairShareLimiter

W = {"sales": 1.0, "support": 1.0, "ops": 2.0}


def limiter(capacity=100):
    return FairShareLimiter(capacity, W)


def test_idle_capacity_is_borrowed():
    assert limiter().decide("sales", {"sales": 60}).allowed  # 60 > fair share 25, but nobody else is using it


def test_hard_cap_applies_even_when_idle():
    d = limiter().decide("sales", {"sales": 75})  # fair share 25, cap 3x = 75
    assert not d.allowed and d.reason == "hard cap" and d.retry_after_s > 0


def test_contended_fleet_holds_each_department_to_its_share():
    usage = {"sales": 40, "support": 30, "ops": 30}  # 100 used = full
    assert not limiter().decide("sales", usage).allowed  # sales share of the 3 active = 100 * 1/4 = 25
    assert (
        not limiter().decide("ops", {"sales": 25, "support": 20, "ops": 55}).allowed
    )  # ops share = 100*2/4 = 50
    assert limiter().decide("support", {"sales": 30, "support": 10, "ops": 60}).allowed  # under its share


def test_weight_override_changes_the_share():
    low = FairShareLimiter(100, {"a": 1.0, "b": 1.0})
    usage = {"a": 30, "b": 70}  # the fleet is full and b is over its half
    assert not low.decide("b", usage).allowed
    assert low.decide("b", usage, weight=5.0).allowed  # a heavier key gets a bigger share (100 * 5/6)
