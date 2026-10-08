"""F3 step 0: every trace source becomes the same table (workloads.domain.trace_schema)."""

import polars as pl

from workloads.adapters.traces import normalize
from workloads.domain.trace_schema import COLUMNS, is_valid

AZURE = """TIMESTAMP,ContextTokens,GeneratedTokens
2024-05-10 00:00:00.500000+00:00,2162,5
2024-05-10 13:00:01.000000+00:00,76,15
2024-05-11 00:00:02.000000+00:00,300,0
"""

BURST = """Timestamp,Session ID,Elapsed time,Model,Request tokens,Response tokens,Total tokens,Log Type
5.0,s-1,43,GPT-4,906,446,1352,Conversation log
80.0,s-1,10,GPT-4,1400,120,1520,Conversation log
90.0,,2,ChatGPT,50,0,50,API log
95.0,,3,ChatGPT,60,20,80,API log
"""


def _norm(tmp_path, source, text):
    p = tmp_path / f"{source}.csv"
    p.write_text(text)
    return normalize(source, p).collect()


def test_validity_rule_drops_empty_prompts_and_failed_requests():
    assert is_valid(10, 5)
    assert not is_valid(10, 0)  # BurstGPT failure
    assert not is_valid(0, 5)


def test_azure_rows_become_the_common_schema(tmp_path):
    df = _norm(tmp_path, "azure-code", AZURE)
    assert tuple(df.columns) == COLUMNS
    assert df["source"].to_list() == ["azure-code"] * 2  # the out_tok == 0 row is dropped
    assert df["kind"].to_list() == ["code", "code"]
    # ts = seconds since 00:00 of the first day → time of day survives (13:00:01 → 46801 s)
    assert df["ts"].to_list() == [0.5, 46801.0]
    assert df["in_tok"].to_list() == [2162, 76] and df["out_tok"].to_list() == [5, 15]
    assert df["session_id"].null_count() == 2 and df["elapsed_s"].null_count() == 2


def test_azure_conv_is_labelled_conv(tmp_path):
    assert _norm(tmp_path, "azure-conv", AZURE)["kind"].unique().to_list() == ["conv"]


def test_burstgpt_keeps_sessions_and_elapsed_time(tmp_path):
    df = _norm(tmp_path, "burstgpt", BURST)
    assert tuple(df.columns) == COLUMNS
    assert df["kind"].to_list() == ["conv", "conv", "api"]  # failed API row dropped
    assert df["session_id"].to_list() == ["s-1", "s-1", None]
    assert df["elapsed_s"].to_list() == [43.0, 10.0, 3.0]
    assert df["ts"].to_list() == [5.0, 80.0, 95.0]
    # think time of the session's 2nd turn = 80 − (5 + 43) = 32 s — what step 6 will compute
    assert df["ts"][1] - (df["ts"][0] + df["elapsed_s"][0]) == 32.0


def test_dtypes_are_fixed_across_sources(tmp_path):
    a = _norm(tmp_path, "azure-conv", AZURE)
    b = _norm(tmp_path, "burstgpt", BURST)
    assert a.schema == b.schema  # so pl.concat works without casting
    assert pl.concat([a, b]).height == 5


def test_burstgpt_part_starting_later_is_shifted_to_day_0_keeping_time_of_day(tmp_path):
    # BurstGPT_3 starts on day 225 of the dataset: 225 days + 5 s
    late = BURST.replace("\n5.0,", "\n19440005.0,").replace("\n80.0,", "\n19440080.0,")
    late = late.replace("\n90.0,", "\n19440090.0,").replace("\n95.0,", "\n19440095.0,")
    assert _norm(tmp_path, "burstgpt", late)["ts"].to_list() == [5.0, 80.0, 95.0]
