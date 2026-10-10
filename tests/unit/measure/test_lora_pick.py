import random
from collections import Counter

import pytest

from measure.domain.users import pick_adapter


def _share(dist: str, n: int = 4, draws: int = 20000) -> list[float]:
    rng = random.Random(1)
    c = Counter(pick_adapter(rng, n, dist) for _ in range(draws))
    return [c[f"a{i}"] / draws for i in range(n)]


def test_no_lora_gives_none():
    assert pick_adapter(random.Random(0), 0, "zipf") is None


def test_names_in_range():
    rng = random.Random(0)
    names = {pick_adapter(rng, 5, d) for d in ("zipf", "uniform") for _ in range(500)}
    assert names <= {f"a{i}" for i in range(5)}


def test_deterministic_per_seed():
    a = [pick_adapter(random.Random(7), 8, "zipf") for _ in range(3)]
    assert a == [pick_adapter(random.Random(7), 8, "zipf") for _ in range(3)]


def test_uniform_is_flat():
    assert _share("uniform") == pytest.approx([0.25] * 4, abs=0.02)


def test_zipf_is_skewed():
    assert _share("zipf") == pytest.approx([0.48, 0.24, 0.16, 0.12], abs=0.02)


def test_bad_dist_raises():
    with pytest.raises(ValueError):
        pick_adapter(random.Random(0), 4, "pareto")
