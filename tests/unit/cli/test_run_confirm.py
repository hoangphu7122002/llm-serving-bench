"""The confirm record of a find-the-maximum run: a second sample of each final passing U, reported only."""

from cli.run import _confirm
from measure.domain.search import CapacitySearch, SearchStop


def _search(results):
    s = CapacitySearch(lambda u: results[u], 0.9)
    s.results.update(results)
    return s


def test_confirm_records_both_samples_and_whether_the_second_agrees():
    s = _search({1700: {"standard": 0.91, "relaxed": 1.0}, 4096: {"standard": 0.5, "relaxed": 0.95}})
    second = {1700: {"standard": 0.87, "relaxed": 1.0}, 4096: {"standard": 0.4, "relaxed": 0.96}}
    asked = []

    def measure(u):
        asked.append(u)
        return second[u]

    out = _confirm(s, {"standard": 1700, "relaxed": 4096}, 0.9, measure)
    assert out["standard"] == {"U": 1700, "attainment": 0.87, "first": 0.91, "agrees": False}
    assert out["relaxed"] == {"U": 4096, "attainment": 0.96, "first": 0.95, "agrees": True}
    assert asked == [1700, 4096]
    assert s.results[1700]["standard"] == 0.91  # the search result is not touched


def test_one_level_serves_two_tiers_a_zero_tier_is_skipped_and_a_stop_is_recorded():
    s = _search({2700: {"standard": 0.92, "relaxed": 0.99}})
    asked = []

    def measure(u):
        asked.append(u)
        return {"standard": 0.93, "relaxed": 0.99}

    out = _confirm(s, {"standard": 2700, "relaxed": 2700, "strict": 0}, 0.9, measure)
    assert asked == [2700] and set(out) == {"standard", "relaxed"}

    def no_time(u):
        raise SearchStop("deadline: 2 min left")

    late = _confirm(s, {"standard": 2700}, 0.9, no_time)
    assert late == {"standard": {"U": 2700, "skipped": "deadline: 2 min left"}}
