"""Engine simulator: chunked prefill, head-of-line queueing, decode interference."""

import math

import pytest

from predict.domain.capacity import decode_step_s, prefill_s
from predict.domain.engine_sim import SimRequest, attainment, simulate
from predict.domain.hardware import GPU
from predict.domain.model_spec import ModelSpec
from shared.types import SLO

GPU_ = GPU(name="X", mem_bytes=24e9, bw_bytes_s=300e9, flops_bf16=121e12, flops_fp8=242e12).calibrated(
    0.2, 0.008
)
MODEL = ModelSpec(params=4_022_468_096, layers=36, kv_heads=8, head_dim=128, weight_bytes=1, kv_bytes=1)


def test_a_lone_request_gets_the_chunked_prefill_time_then_pure_decode_steps():
    (r,) = simulate([SimRequest(0.0, 512, 11)], MODEL, GPU_, chunk=256)
    assert r.ttft_s == pytest.approx(2 * prefill_s(MODEL, GPU_, 256))  # two chunks of 256
    ctx = 513 + 4.5  # ten decode steps; the context grows 513 -> 522 tokens
    assert r.tpot_s == pytest.approx(decode_step_s(MODEL, GPU_, 1, ctx), rel=1e-3)


def test_a_one_token_answer_has_no_tpot():
    (r,) = simulate([SimRequest(0.0, 100, 1)], MODEL, GPU_)
    assert math.isnan(r.tpot_s) and r.ttft_s > 0


def test_a_request_waits_behind_a_long_prompt_that_arrived_first():
    alone = simulate([SimRequest(0.0, 100, 2)], MODEL, GPU_)[0].ttft_s
    behind = simulate([SimRequest(0.0, 8000, 2), SimRequest(0.001, 100, 2)], MODEL, GPU_)[1].ttft_s
    assert behind > 20 * alone  # ~8000 tokens of prefill ahead of it


def test_a_prefill_chunk_slows_the_decode_of_a_running_request():
    quiet = simulate([SimRequest(0.0, 100, 50)], MODEL, GPU_)[0].tpot_s
    busy = simulate([SimRequest(0.0, 100, 50), SimRequest(0.2, 8000, 2)], MODEL, GPU_)[0].tpot_s
    assert busy > 1.5 * quiet


def test_idle_gaps_are_skipped():
    a, b = simulate([SimRequest(0.0, 100, 5), SimRequest(1000.0, 100, 5)], MODEL, GPU_)
    assert a.ttft_s == pytest.approx(b.ttft_s)


def test_attainment_counts_requests_meeting_both_limits_with_a_per_class_ttft():
    reqs = [SimRequest(0.0, 100, 5, "chat"), SimRequest(100.0, 3000, 5, "rag")]
    res = simulate(reqs, MODEL, GPU_)
    tight = SLO("t", ttft_s=0.1, tpot_s=1.0, ttft_by_class=(("rag", 10.0),))
    assert res[0].ttft_s < 0.1 < res[1].ttft_s
    assert attainment(reqs, res, tight) == 1.0  # rag gets a looser TTFT
    assert attainment(reqs, res, SLO("u", ttft_s=0.1, tpot_s=1.0)) == 0.5
