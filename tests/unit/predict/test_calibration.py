"""Calibration: empty-server measurements -> prefill efficiency and fixed decode overhead."""

import pytest

from predict.domain.calibration import decode_overhead_from_tpot, prefill_eff_from_slope, slope_through_origin
from predict.domain.capacity import decode_step_s, prefill_s
from predict.domain.hardware import GPU
from predict.domain.model_spec import ModelSpec

L4 = GPU(name="L4", mem_bytes=24e9, bw_bytes_s=300e9, flops_bf16=121e12, flops_fp8=242e12)
FP8_4B = ModelSpec(params=4_022_468_096, layers=36, kv_heads=8, head_dim=128, weight_bytes=1, kv_bytes=1)


def test_slope_through_origin_is_seconds_per_token():
    assert slope_through_origin([1000, 2000, 4000], [0.2, 0.4, 0.8]) == pytest.approx(2e-4)
    with pytest.raises(ValueError):
        slope_through_origin([], [])


def test_prefill_efficiency_is_roofline_speed_over_measured_speed():
    roofline = 2 * 4_022_468_096 / 242e12  # s per token at peak FP8
    assert prefill_eff_from_slope(FP8_4B, L4, 4 * roofline) == pytest.approx(0.25)


def test_calibrated_prefill_reproduces_the_measured_slope():
    eff = prefill_eff_from_slope(FP8_4B, L4, 0.2e-3)
    assert prefill_s(FP8_4B, L4.calibrated(eff), 4096) == pytest.approx(0.2e-3 * 4096)


def test_decode_overhead_is_the_tpot_the_roofline_misses():
    roof = decode_step_s(FP8_4B, L4, batch=1, ctx=1500)
    assert decode_overhead_from_tpot(FP8_4B, L4, tpot_s=roof + 0.008, ctx=1500) == pytest.approx(0.008)
    # an already calibrated GPU does not count its own overhead twice
    cal = L4.calibrated(0.2, 0.05)
    assert decode_overhead_from_tpot(FP8_4B, cal, tpot_s=roof + 0.008, ctx=1500) == pytest.approx(0.008)
