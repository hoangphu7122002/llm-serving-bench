"""Repeats of fixed levels: file names and run order (src/measure/domain/repeats.py)."""

import pytest

from measure.domain.repeats import parse_rep_stem, rep_stem, repeat_jobs, repeat_users, summary_rows


def test_stem_round_trip_and_base_levels_are_not_repeats():
    assert rep_stem(2, 260) == "rep2_U=260"
    assert parse_rep_stem("rep2_U=260") == (2, 260)
    for other in ("U=260", "confirm_U=260", "rep2_U=260.answers", "rep_U=260", "gpu_U=260"):
        assert parse_rep_stem(other) is None


def test_jobs_run_levels_ascending_and_seeds_in_order():
    assert repeat_jobs([560, 260, 260], [1, 2, 3]) == [
        (260, 1),
        (260, 2),
        (260, 3),
        (560, 1),
        (560, 2),
        (560, 3),
    ]


@pytest.mark.parametrize("seeds", [[], [1, 1]])
def test_jobs_need_distinct_seeds(seeds):
    with pytest.raises(ValueError):
        repeat_jobs([100], seeds)


def test_summary_is_the_mean_per_level():
    lv = lambda u, s, a, n: {  # noqa: E731
        "users": u, "seed": s, "n": n, "n_failed": 0, "total_tps": 100.0 + s, "attainment": {"standard": a}
    }  # fmt: skip
    rows = summary_rows([lv(560, 1, 0.8, 10), lv(260, 1, 0.9, 10), lv(260, 2, 0.94, 20)], ["standard"])
    assert [r["users"] for r in rows] == [260, 560] and rows[0]["repeats"] == 2 and rows[1]["repeats"] == 1
    assert rows[0]["attainment_standard"] == pytest.approx(0.92) and rows[0]["n"] == 15


def test_repeat_users_is_the_highest_level_whose_mean_passes():
    atts = {
        400: [{"standard": 0.95, "relaxed": 0.99}, {"standard": 0.91, "relaxed": 0.98}],
        520: [{"standard": 0.85, "relaxed": 0.97}, {"standard": 0.90, "relaxed": 0.95}],
    }
    assert repeat_users(atts, ["standard", "relaxed"], 0.90) == {"standard": 400, "relaxed": 520}


def test_repeat_users_skips_a_level_cut_at_its_first_repeat():
    # SearchStop at the first seed of U 800: rep_atts[800] exists but is empty (was ZeroDivisionError)
    atts = {520: [{"standard": 0.95}], 800: []}
    assert repeat_users(atts, ["standard"], 0.90) == {"standard": 520}
    assert repeat_users({800: []}, ["standard"], 0.90) == {"standard": 0}
