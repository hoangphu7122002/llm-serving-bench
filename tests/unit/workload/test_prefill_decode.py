"""F3 step 3: per-token cost, shares and dominant phase on hand-made numbers (no network)."""

import polars as pl
import pytest

from predict.domain.hardware import GPU
from predict.domain.model_spec import ModelSpec
from workload.analysis.s3_prefill_decode.adapters import HOUR, class_summary, hourly_sums, with_shares
from workload.analysis.s3_prefill_decode.domain import dominant, prefill_share, token_cost

MODEL = ModelSpec(params=4_000_000_000, layers=36, kv_heads=8, head_dim=128)
GPU_ = GPU("t", mem_bytes=24e9, bw_bytes_s=300e9, flops_bf16=121e12, flops_fp8=242e12)


def test_token_cost_prefill_is_compute_bound_and_decode_is_memory_bound():
    c = token_cost(MODEL, GPU_, in_tok=2000, out_tok=100, batch=16)
    assert c.prefill_s_per_tok == pytest.approx(2 * 4e9 / 121e12)  # FLOPs ÷ peak
    assert c.decode_s_per_tok > 10 * c.prefill_s_per_tok  # a decode token costs far more GPU time


def test_prefill_share_and_dominant():
    assert prefill_share(3, 1) == 0.75 and prefill_share(0, 0) == 0.0
    assert dominant(0.75) == "prefill" and dominant(0.5) == "decode"


LF = pl.LazyFrame(
    {
        "ts": [0.0, 10.0, 3600.0, 90000.0],  # hours 0, 0, 1, 1 (25 h → 1)
        "source": ["azure-conv"] * 4,
        "in_tok": [100, 100, 3000, 50],
        "out_tok": [10, 10, 20, 50],
    }
)


def test_hourly_sums_group_by_class_and_hour_of_day():
    s = hourly_sums(LF).sort("class", HOUR)
    assert s.select("class", HOUR, "prompt_tokens", "output_tokens").rows() == [
        ("chat", 0, 200, 20),
        ("chat", 1, 50, 50),
        ("rag", 1, 3000, 20),
    ]


def test_token_share_vs_time_share_differ_because_decode_tokens_cost_more():
    costs = pl.DataFrame(
        {"class": ["chat", "rag"], "prefill_s_per_tok": [1e-4] * 2, "decode_s_per_tok": [5e-2] * 2}
    )
    df = with_shares(hourly_sums(LF), costs)
    r = df.filter(pl.col("class") == "rag").row(0, named=True)
    assert r["prefill_token_share"] > 0.99 and r["prefill_time_share"] < 0.6
    summ = class_summary(df)
    assert summ["token_dominant"].to_list() == ["prefill", "prefill"]
    assert summ["time_dominant"].to_list() == ["decode", "decode"]


def test_hourly_sums_cover_every_request():
    assert hourly_sums(LF)["requests"].sum() == 4
