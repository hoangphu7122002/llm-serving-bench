"""src/ops/box/allreduce_bench.py (plan l40s-box-tp2-pcie, 40i): the message sizes cover SGLang's
TP=2 decode and prefill all-reduces of Qwen3-4B, bandwidth follows the nccl-tests definitions, the CSV
row is complete. Pure helpers only (torch is imported inside main(), not needed here)."""

import csv
import io

import pytest
from script_loader import load_ops

ar = load_ops("box/allreduce_bench")
HIDDEN, BF16 = 2560, 2


def test_sizes_cover_the_decode_and_prefill_all_reduces_and_the_8k_to_64m_sweep():
    sizes = ar.message_sizes(hidden=HIDDEN, dtype_bytes=BF16)
    by_bytes = {s["bytes"]: s["label"] for s in sizes}
    for b in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        assert b * HIDDEN * BF16 in by_bytes  # one decode step at batch b: [b, hidden] bf16
        assert f"decode_b{b}" in by_bytes[b * HIDDEN * BF16]
    assert "prefill_c2048" in by_bytes[2048 * HIDDEN * BF16]
    assert "prefill_c256" in by_bytes[256 * HIDDEN * BF16]  # the plan's chunked-prefill-size
    assert min(by_bytes) <= 8 * 1024 and max(by_bytes) == 64 * 1024 * 1024
    assert [s["bytes"] for s in sizes] == sorted(by_bytes)  # ascending, each size once
    assert all(s["bytes"] % BF16 == 0 for s in sizes)


def test_a_size_that_is_both_a_sweep_point_and_a_decode_size_keeps_both_labels():
    sizes = ar.message_sizes(hidden=2048, dtype_bytes=2, batches=(2,), chunks=())
    labels = {s["bytes"]: s["label"] for s in sizes}
    assert labels[8192] == "decode_b2+sweep"


def test_bandwidth_uses_the_nccl_tests_definitions():
    # 64 MiB in 10 ms on 2 ranks: algbw = bytes / t, busbw = algbw * 2 (n - 1) / n (= algbw for n = 2)
    alg, bus = ar.bandwidth_gbps(64 * 1024 * 1024, 0.010, world=2)
    assert alg == pytest.approx(6.7108864) and bus == pytest.approx(alg)
    assert ar.bandwidth_gbps(1000, 1e-6, world=4)[1] == pytest.approx(1.0 * 1.5)


def test_iterations_shrink_with_size_within_bounds():
    small, big = ar.iterations(8 * 1024), ar.iterations(64 * 1024 * 1024)
    assert small > big and ar.MIN_ITERS <= big and small <= ar.MAX_ITERS


def test_decode_step_cost_is_two_all_reduces_per_layer():
    # Qwen3-4B: 36 layers, one all-reduce after attention o_proj and one after the MLP down_proj
    assert ar.decode_step_ms(lat_us=50.0, layers=36) == pytest.approx(72 * 0.050)


def test_csv_rows_carry_every_column():
    buf = io.StringIO()
    w = ar.csv_writer(buf)
    w.writerow(
        ar.row("eager", {"label": "decode_b1", "bytes": 5120}, lat_us=40.0, world=2, iters=500, layers=36)
    )
    buf.seek(0)
    (r,) = list(csv.DictReader(buf))
    assert set(r) == set(ar.COLUMNS)
    assert r["mode"] == "eager" and r["label"] == "decode_b1" and int(r["numel"]) == 2560
    assert float(r["decode_step_ms"]) == pytest.approx(72 * 0.040)
    assert ar.row("eager", {"label": "sweep", "bytes": 8192}, 40.0, 2, 500, 36)["decode_step_ms"] == ""
