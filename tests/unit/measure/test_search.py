"""Capacity search: the largest number of users U whose SLO attainment stays above the pass ratio."""

from measure.domain.search import CapacitySearch


class FakeSystem:
    """Attainment falls off a cliff above `capacity` users; counts real measurements."""

    def __init__(self, capacity: dict[str, int]):
        self.capacity = capacity
        self.measured: list[int] = []

    def measure(self, users: int) -> dict[str, float]:
        self.measured.append(users)
        return {tier: 1.0 if users <= cap else 0.5 for tier, cap in self.capacity.items()}


def test_finds_the_largest_passing_number_of_users():
    sys = FakeSystem({"standard": 37})
    assert CapacitySearch(sys.measure, pass_ratio=0.9, start=8, max_users=1024).max_users("standard") == 37


def test_large_capacities_are_found_to_within_the_relative_tolerance_with_few_measurements():
    # each measurement costs GPU minutes: "about 300" (−5 %) is enough, exact 300 is not worth 3 more runs
    sys = FakeSystem({"standard": 300})
    found = CapacitySearch(sys.measure, pass_ratio=0.9, start=8, max_users=1024, rel_tol=0.05).max_users(
        "standard"
    )
    assert 285 <= found <= 300
    assert len(sys.measured) <= 12  # doubling 8→512 (7) + a few bisections


def test_measurements_are_shared_across_slo_tiers():
    sys = FakeSystem({"strict": 12, "standard": 37, "relaxed": 90})
    search = CapacitySearch(sys.measure, pass_ratio=0.9, start=8, max_users=1024, rel_tol=0)
    assert [search.max_users(t) for t in ("strict", "standard", "relaxed")] == [12, 37, 90]
    assert len(sys.measured) == len(set(sys.measured))  # no load level measured twice


def test_zero_when_even_one_user_fails_and_capped_when_everything_passes():
    assert (
        CapacitySearch(FakeSystem({"strict": 0}).measure, 0.9, start=8, max_users=64).max_users("strict") == 0
    )
    assert (
        CapacitySearch(FakeSystem({"relaxed": 10**6}).measure, 0.9, start=8, max_users=64).max_users(
            "relaxed"
        )
        == 64
    )
