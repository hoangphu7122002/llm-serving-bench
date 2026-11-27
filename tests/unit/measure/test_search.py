"""Capacity search: the largest number of users U whose SLO attainment stays above the pass ratio."""

from measure.search import CapacitySearch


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


# ---- known levels, tier filter, deadline stop (find-the-maximum runs) --------------------------------------

import pytest  # noqa: E402

from measure.search import SearchStop, level_estimate_s, stop_before_deadline  # noqa: E402

KNOWN = {450: {"strict": 0.99, "standard": 1.0}, 900: {"strict": 0.95, "standard": 0.99}}


def test_known_levels_are_never_measured_again_and_are_listed_as_reused():
    sys = FakeSystem({"strict": 800, "standard": 3000})
    # known: 1350 passes standard, so the search starts from the cache and goes up
    known = {**KNOWN, 1350: {"strict": 0.88, "standard": 0.98}}
    s = CapacitySearch(sys.measure, 0.9, start=1350, max_users=4096, rel_tol=0.05, known=known)
    found, reason = s.search(["standard"])
    assert reason is None and 2700 <= found["standard"] <= 3000
    assert 1350 not in sys.measured and sys.measured[:2] == [2700, 4096]
    assert s.reused == [450, 900, 1350]
    assert s.known == known  # the input is not mutated by the search


def test_a_skipped_tier_is_not_searched_so_no_probe_at_u1():
    """strict fails at the start: searching it would measure U = 1 and bisect from there (waste)."""
    sys = FakeSystem({"strict": 800, "standard": 3000})
    known = {1350: {"strict": 0.88, "standard": 0.98}}
    s = CapacitySearch(sys.measure, 0.9, start=1350, max_users=4096, known=known)
    s.search(["standard"])
    assert 1 not in sys.measured and all(u >= 1350 for u in sys.measured)
    probe = FakeSystem({"strict": 800, "standard": 3000})
    CapacitySearch(probe.measure, 0.9, start=1350, max_users=4096).search(["strict"])
    assert 675 in probe.measured  # searching the failing tier probes below the start: what the filter avoids


def test_a_failing_start_uses_a_passing_known_level_instead_of_probing_u1():
    sys = FakeSystem({"standard": 1000})
    known = {450: {"standard": 1.0}, 900: {"standard": 1.0}, 1350: {"standard": 0.5}}
    s = CapacitySearch(sys.measure, 0.9, start=1350, max_users=4096, rel_tol=0.05, known=known)
    found, _ = s.search(["standard"])
    assert 950 <= found["standard"] <= 1000
    assert 1 not in sys.measured and min(sys.measured) > 900  # bisects 900..1350 only


def test_default_search_without_known_is_unchanged():
    a, b = FakeSystem({"standard": 37}), FakeSystem({"standard": 37})
    s = CapacitySearch(a.measure, 0.9, start=8, max_users=1024)
    assert s.search(["standard"])[0] == {
        "standard": CapacitySearch(b.measure, 0.9, 8, 1024).max_users("standard")
    }
    assert a.measured == b.measured and s.reused == []


def test_bracket_follows_the_search_and_marks_the_cap():
    sys = FakeSystem({"standard": 300})
    s = CapacitySearch(sys.measure, 0.9, start=100, max_users=1000, rel_tol=0.05)
    found, _ = s.search(["standard"])
    b = s.bracket["standard"]
    assert b["pass"] == found["standard"] and b["fail"] > b["pass"] and b["fail"] - b["pass"] <= 15
    capped = CapacitySearch(FakeSystem({"standard": 10**6}).measure, 0.9, start=100, max_users=400)
    capped.search(["standard"])
    assert capped.bracket["standard"] == {"pass": 400, "fail": None}


class Clock:
    def __init__(self, now: float):
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_deadline_stop_ends_the_search_cleanly_with_the_bracket():
    clock = Clock(0.0)
    sys = FakeSystem({"standard": 3000, "relaxed": 4000})

    def timed(users):  # every level takes 700 s of the fake clock
        clock.now += 700
        return sys.measure(users)

    guarded = stop_before_deadline(timed, deadline=3600.0, margin_s=600.0, level_s=780.0, clock=clock)
    s = CapacitySearch(guarded, 0.9, start=1350, max_users=4096, rel_tol=0.05)
    found, reason = s.search(["standard", "relaxed"])
    # 700 s per level: 4 levels end at 2800 s; the 5th (3049) needs until 3580 > 3600 - 600
    assert reason and "deadline" in reason
    assert sys.measured == [1350, 2700, 4096, 3398]
    assert found == {}  # standard was still bisecting 2700..3398: nothing finished, nothing invented
    assert s.bracket["standard"] == {"pass": 2700, "fail": 3398}
    assert s.bracket["relaxed"] == {"pass": 3398, "fail": 4096}  # not reached: read off the cached levels


def test_cached_levels_pass_the_deadline_guard_and_no_deadline_never_stops():
    clock = Clock(10_000.0)
    never_new = stop_before_deadline(
        lambda u: {"standard": 1.0},
        deadline=10_100.0,
        margin_s=600,
        level_s=700,
        is_new=lambda u: False,
        clock=clock,
    )
    assert never_new(5) == {"standard": 1.0}
    new = stop_before_deadline(lambda u: {"standard": 1.0}, 10_100.0, 600, 700, clock=clock)
    with pytest.raises(SearchStop):
        new(5)
    assert stop_before_deadline(lambda u: {"standard": 1.0}, None, 600, 700, clock=clock)(5)


def test_level_estimate_is_the_window_plus_warmup_plus_drain():
    assert level_estimate_s({"measure_s": 600}) == 780
    assert level_estimate_s({"measure_s": 600, "warmup_s": 60}) == 810


def test_below_start_false_a_failing_start_ends_the_tier_without_probing_lower():
    sys = FakeSystem({"standard": 30})
    s = CapacitySearch(sys.measure, pass_ratio=0.9, start=50, max_users=1600, probe_below=False)
    assert s.max_users("standard") == 0 and sys.measured == [50]
    assert s.bracket["standard"] == {"pass": None, "fail": 50}


def test_below_start_false_changes_nothing_when_the_start_passes():
    a, b = FakeSystem({"standard": 230}), FakeSystem({"standard": 230})
    found = CapacitySearch(a.measure, 0.9, start=50, max_users=1600, rel_tol=0.25).max_users("standard")
    same = CapacitySearch(b.measure, 0.9, start=50, max_users=1600, rel_tol=0.25, probe_below=False)
    assert same.max_users("standard") == found and a.measured == b.measured


def test_a_failing_start_halves_down_instead_of_probing_one_user():
    # 40c (2026-11-27): start 1434 failed, the search measured U = 1; one user sent nothing in 600 s
    # (think time), attainment 0, capacity "0". Halving keeps every probe at a load that sends requests.
    sys = FakeSystem({"standard": 1000})
    found = CapacitySearch(sys.measure, 0.9, start=1434, max_users=4096, rel_tol=0.1).max_users("standard")
    assert sys.measured[:2] == [1434, 717] and 1 not in sys.measured
    assert 900 <= found <= 1000
