import pytest

from measure.domain.little import capacity_rows, users_by_little


def test_users_by_little_hand_numbers():
    # C=10 in flight, R=5 s, Z=45 s → each user sends every 50 s → 10·50/5 = 100 users
    assert users_by_little(10, 5.0, 45.0) == pytest.approx(100.0)
    assert users_by_little(10, 5.0, 0.0) == pytest.approx(10.0)  # no think time: users = C


def test_zero_capacity_gives_zero_users_and_bad_r_is_rejected():
    assert users_by_little(0, 0.0, 100.0) == 0.0
    with pytest.raises(ValueError):
        users_by_little(3, 0.0, 100.0)


def test_capacity_rows_per_tier_with_sensitivity():
    rows = capacity_rows({"strict": 0, "standard": 4}, {"standard": 2.0}, z_mean_s=350.0, z_median_s=100.0)
    strict, standard = rows
    assert (strict.c_max, strict.r_mean_s, strict.users_mean_z) == (0, None, 0.0)
    assert standard.users_mean_z == pytest.approx(4 * 352 / 2)
    assert standard.users_median_z == pytest.approx(4 * 102 / 2)
