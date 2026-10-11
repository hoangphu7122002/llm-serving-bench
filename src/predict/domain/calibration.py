"""Turn two empty-server measurements into the two numbers the paper model lacks (note 12).

    prefill speed  (ms per prompt token, slope of TTFT over prompt length)  -> prefill efficiency
    decode speed   (TPOT of a request alone on the server)                  -> fixed decode overhead

Both are measured on ONE GPU, then reused unchanged on another one: the out-of-sample test.
"""

from __future__ import annotations

from predict.domain.capacity import decode_step_s, prefill_s
from predict.domain.hardware import GPU
from predict.domain.model_spec import ModelSpec


def slope_through_origin(x: list[float], y: list[float]) -> float:
    """Least-squares b of y = b·x (no intercept): TTFT seconds per prompt token from (in_tok, ttft) pairs."""
    if not x or len(x) != len(y):
        raise ValueError("need equal-length, non-empty samples")
    return sum(a * b for a, b in zip(x, y, strict=True)) / sum(a * a for a in x)


def prefill_eff_from_slope(model: ModelSpec, gpu: GPU, s_per_token: float) -> float:
    """Share of the datasheet FLOP/s prefill reached: roofline s/token over the measured s/token."""
    roofline = prefill_s(model, gpu.calibrated(1.0, gpu.decode_overhead_s), in_tok=10_000) / 10_000
    return roofline / s_per_token


def decode_overhead_from_tpot(model: ModelSpec, gpu: GPU, tpot_s: float, ctx: int) -> float:
    """Fixed seconds per decode step the roofline misses: TPOT of a lone request minus the roofline step."""
    return tpot_s - decode_step_s(model, gpu.calibrated(gpu.prefill_eff, 0.0), batch=1, ctx=ctx)
