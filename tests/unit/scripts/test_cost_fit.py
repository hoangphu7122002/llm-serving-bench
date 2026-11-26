"""cost_fit: least squares, bootstrap, concurrency, ceiling, roofline, cost arithmetic (pure helpers)."""

import random

import pytest
import yaml
from script_loader import SCRIPTS, load_script

cf = load_script("analysis/cost_fit")


def test_ols_recovers_exact_line():
    xs = [100.0, 500.0, 1000.0, 4000.0]
    a, b = cf.ols(xs, [60 + 0.2 * x for x in xs])
    assert a == pytest.approx(60) and b == pytest.approx(0.2)


def test_ols_constant_x_is_not_identifiable():
    with pytest.raises(ValueError):
        cf.ols([1000.0] * 5, [1.0, 2.0, 3.0, 4.0, 5.0])


def test_bootstrap_interval_contains_truth_and_is_seeded():
    rng = random.Random(1)
    xs = [rng.uniform(100, 6000) for _ in range(200)]
    ys = [70 + 0.12 * x + rng.gauss(0, 20) for x in xs]
    (alo, ahi), (blo, bhi) = cf.bootstrap_ols(xs, ys, reps=300, seed=0)
    assert alo < 70 < ahi and blo < 0.12 < bhi
    assert cf.bootstrap_ols(xs, ys, reps=300, seed=0) == ((alo, ahi), (blo, bhi))


def test_ttft_and_tpot_in_ms():
    assert cf.ttft_ms(10.0, [10.25, 10.3]) == pytest.approx(250)
    assert cf.tpot_ms([0.0, 0.02, 0.04, 0.06]) == pytest.approx(20)


def test_mean_concurrency_counts_overlap_including_self():
    # A alone for 1 s, then A and B together for 1 s -> A sees 1.5; B (1 s, fully inside A) sees 2
    conc = cf.mean_concurrency([(0.0, 2.0), (1.0, 2.0)])
    assert conc == pytest.approx([1.5, 2.0])
    assert cf.mean_concurrency([(0.0, 0.0)]) == [1.0]


def test_ceiling_matches_note12_prefill_alone_row():
    # note 12 section 3: prefill alone fills the GPU at about 897 users (0.197 ms/token, 2004 tok)
    c = cf.ceiling(0.197, turn_s=2.45, edge=225)
    assert c["users"] == pytest.approx(897, abs=3)
    assert c["busy_at_edge"] == pytest.approx(0.25, abs=0.01)
    assert c["ceiling_over_edge"] == pytest.approx(897 / 225, abs=0.05)


def test_roofline_flop_and_bytes_of_qwen3_4b():
    hw = yaml.safe_load((SCRIPTS.parent / "configs" / "hardware.yaml").read_text())["L4"]
    r = cf.roofline(hw)
    assert r["flop_2p"] == pytest.approx(8.04e9, rel=0.001)
    assert r["kv_bytes_tok_fp8"] == 73_728  # 2 x 36 layers x 8 kv heads x 128, 1 byte (note 12 section 5)
    assert r["fp8_decode_floor_ms"] == pytest.approx(13.9, abs=0.1)  # note 12: paper FP8 idle TPOT 13.8 ms
    assert r["fp8_prefill_compute_ms_tok"] == pytest.approx(0.0332, abs=0.0005)  # note 12: 0.033 ms
    assert r["fp8_chunk_floor_ms_tok"] > r["fp8_prefill_compute_ms_tok"]  # 256 tokens: weight read dominates


def test_cost_rows_reproduce_step_164():
    rows = {r["layout"]: r for r in cf.cost_rows()}
    assert round(rows["1 x L4 (SGLang FP8)"]["users_per_usd_h"]) == 281
    assert round(rows["2 x L4 length-aware"]["users_per_usd_h"]) == 400
    assert round(rows["4 x L4 2 long + 2 short"]["users_per_usd_h"]) == 375
