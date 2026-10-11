"""Paper model: how much KV fits, how fast prefill/decode run, how many users that means."""

import pytest

from predict.domain.capacity import (
    decode_step_s,
    kv_capacity_tokens,
    max_concurrency,
    predict_users,
    prefill_s,
    users_from_concurrency,
)
from predict.domain.hardware import GPU
from predict.domain.model_spec import ModelSpec
from shared.types import SLO

L4 = GPU(name="L4", mem_bytes=24e9, bw_bytes_s=300e9, flops_bf16=121e12, flops_fp8=242e12)
QWEN3_4B = ModelSpec(params=4_022_468_096, layers=36, kv_heads=8, head_dim=128)


def test_kv_capacity_is_memory_left_after_weights_divided_by_kv_per_token():
    # 24 GB × 0.9 − 8.045 GB weights = 13.555 GB → / 147 456 B per token
    assert kv_capacity_tokens(QWEN3_4B, L4, mem_fraction=0.9) == 91_926


def test_no_kv_capacity_when_weights_do_not_fit():
    big = ModelSpec(params=15_000_000_000, layers=40, kv_heads=8, head_dim=128)  # 30 GB in bf16
    assert kv_capacity_tokens(big, L4, mem_fraction=0.9) == 0


def test_single_request_decode_step_is_bound_by_reading_the_weights():
    # 8.045 GB of weights / 300 GB/s ≈ 26.8 ms per token (the ~37 tok/s ceiling)
    assert decode_step_s(QWEN3_4B, L4, batch=1, ctx=0) == pytest.approx(8.045e9 / 300e9, rel=1e-3)


def test_decode_step_also_reads_every_request_kv_cache():
    # batch 32 × 2048 tokens × 147 456 B = 9.66 GB of KV on top of the weights
    expected = (QWEN3_4B.weight_bytes_total + 32 * 2048 * 147_456) / 300e9
    assert decode_step_s(QWEN3_4B, L4, batch=32, ctx=2048) == pytest.approx(expected)


def test_long_prefill_is_compute_bound():
    # 2 FLOPs per parameter per token: 2 × 4.02e9 × 4096 / 121 TFLOP/s ≈ 272 ms
    assert prefill_s(QWEN3_4B, L4, in_tok=4096) == pytest.approx(2 * 4_022_468_096 * 4096 / 121e12)


def test_fp8_weights_halve_bytes_and_use_fp8_tensor_cores():
    fp8 = ModelSpec(params=4_022_468_096, layers=36, kv_heads=8, head_dim=128, weight_bytes=1)
    assert decode_step_s(fp8, L4, batch=1, ctx=0) == pytest.approx(
        decode_step_s(QWEN3_4B, L4, batch=1, ctx=0) / 2
    )
    assert prefill_s(fp8, L4, in_tok=4096) == pytest.approx(prefill_s(QWEN3_4B, L4, in_tok=4096) / 2)


STRICT = SLO(name="strict", ttft_s=0.5, tpot_s=0.030)
STANDARD = SLO(name="standard", ttft_s=1.0, tpot_s=0.050)
RELAXED = SLO(name="relaxed", ttft_s=2.0, tpot_s=0.100)


def test_bf16_concurrency_is_limited_by_the_tpot_budget():
    # average live context 1000 + 250/2 = 1125 tokens; step ≤ 50 ms
    # → (15 GB − 8.045 GB) / (1125 × 147 456 B) = 41.9
    c = max_concurrency(QWEN3_4B, L4, STANDARD, in_tok=1000, out_tok=250, mem_fraction=0.9)
    assert (c.requests, c.limited_by) == (41, "tpot")
    assert max_concurrency(QWEN3_4B, L4, STRICT, in_tok=1000, out_tok=250, mem_fraction=0.9).requests == 5


def test_fp8_at_relaxed_slo_runs_out_of_kv_memory_first():
    fp8 = ModelSpec(params=4_022_468_096, layers=36, kv_heads=8, head_dim=128, weight_bytes=1, kv_bytes=1)
    # KV: (21.6 GB − 4.02 GB) / 73 728 B = 238 440 tokens; each request may grow to 1250 tokens → 190
    c = max_concurrency(fp8, L4, RELAXED, in_tok=1000, out_tok=250, mem_fraction=0.9)
    assert (c.requests, c.limited_by) == (190, "kv")


def test_no_concurrency_when_a_single_prefill_already_misses_ttft():
    # 2 × 4.02e9 × 8192 / 121e12 ≈ 545 ms > 500 ms strict TTFT
    c = max_concurrency(QWEN3_4B, L4, STRICT, in_tok=8192, out_tok=100, mem_fraction=0.9)
    assert (c.requests, c.limited_by) == (0, "ttft")


def test_littles_law_turns_busy_requests_into_users_who_mostly_read_and_think():
    # each user is busy 10 s out of every 40 s → 30 in-flight requests serve 120 users
    assert users_from_concurrency(concurrency=30, busy_s=10.0, think_s=30.0) == pytest.approx(120.0)


def test_predicted_users_for_qwen3_4b_on_one_l4_at_standard_slo():
    p = predict_users(QWEN3_4B, L4, STANDARD, in_tok=1000, out_tok=250, think_s=30.0, mem_fraction=0.9)
    # C = 41; decode step at C ≈ 49.5 ms; R = prefill 66 ms + 250 × 49.5 ms ≈ 12.45 s
    assert p.concurrency.requests == 41
    assert p.busy_s == pytest.approx(12.45, abs=0.02)
    assert p.users == pytest.approx(41 * (12.45 + 30) / 12.45, rel=2e-3)  # ≈ 140 users


MOE = ModelSpec(
    params=30_532_122_624,
    layers=48,
    kv_heads=4,
    head_dim=128,
    weight_bytes=1,
    hidden=2048,
    experts=128,
    experts_per_tok=8,
    expert_params=48 * 128 * 3 * 2048 * 768,
)
L4_PCIE = GPU("L4", 24e9, 300e9, 121e12, 242e12, interconnect_bytes_s=25e9, collective_latency_s=15e-6)


def test_moe_decode_is_fast_at_batch_1_and_slows_as_more_experts_are_touched():
    one, sixteen, thirty_two = (decode_step_s(MOE, L4_PCIE, b, 1500, tp=2) for b in (1, 16, 32))
    assert one < 0.010 < sixteen < thirty_two  # ~6 ms → ~35 ms → ~46 ms on 2 × L4
    # batch 1 reads (1.54 + 28.99/16) GB over 2 GPUs at 300 GB/s, + 2 all-reduces × 48 layers
    assert abs(one - (MOE.weight_bytes_read(1) / 2 / 300e9 + 2 * 48 * 15e-6)) < 0.001


def test_tensor_parallel_halves_the_read_and_adds_all_reduce():
    dense = ModelSpec(params=4_022_468_096, layers=36, kv_heads=8, head_dim=128, hidden=2560)
    tp1, tp2 = decode_step_s(dense, L4_PCIE, 8, 1500), decode_step_s(dense, L4_PCIE, 8, 1500, tp=2)
    assert tp2 < tp1 and tp2 > tp1 / 2  # faster, but not 2× (all-reduce over PCIe)


def test_kv_capacity_counts_every_gpu_with_tp():
    expected = int((2 * 24e9 * 0.9 - MOE.weight_bytes_total) // (96 * 1024))
    assert kv_capacity_tokens(MOE, L4_PCIE, 0.9, tp=2) == expected


def test_calibrated_gpu_slows_prefill_and_adds_a_fixed_decode_overhead():
    slow = L4.calibrated(prefill_eff=0.25, decode_overhead_s=0.008)
    assert prefill_s(QWEN3_4B, slow, in_tok=4096) == pytest.approx(4 * prefill_s(QWEN3_4B, L4, in_tok=4096))
    assert decode_step_s(QWEN3_4B, slow, batch=1, ctx=0) == pytest.approx(
        decode_step_s(QWEN3_4B, L4, batch=1, ctx=0) + 0.008
    )
    assert L4.prefill_eff == 1.0 and L4.decode_overhead_s == 0.0  # the datasheet GPU is untouched
