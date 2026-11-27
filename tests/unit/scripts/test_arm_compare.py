"""scripts/analysis/arm_compare.py: one table per engine-args arm of a dynamo-matrix run (box sessions 41*).
Pure helpers on literal inputs; one end-to-end read of a tiny fake run dir (json + parquet + server.log)."""

import json

import polars as pl
import pytest
from script_loader import load_script

cmp = load_script("analysis/arm_compare")

SGLANG_LOG = (
    "[2026-11-27 04:55:01] max_total_num_tokens=154343, chunked_prefill_size=256\n"
    "[2026-11-27 04:55:01] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 154343, K size: 5\n"
)
VLLM_LOG = (
    "INFO 11-27 04:00:00 [kv_cache_utils.py:1] GPU KV cache size: 201,680 tokens, Maximum concurrency 6.15x\n"
)
TRT_LOG = "[TRT-LLM] [I] [MemUsageChange] Allocated 26.73 GiB for max tokens in paged KV cache (389376).\n"


@pytest.mark.parametrize(
    "text, tokens, dtype",
    [(SGLANG_LOG, 154343, "torch.float8_e4m3fn"), (VLLM_LOG, 201680, None), (TRT_LOG, 389376, None)],
)
def test_kv_pool_reads_each_engines_own_log_line(text, tokens, dtype):
    pool = cmp.kv_pool(text)
    assert pool["tokens"] == tokens and pool["dtype"] == dtype


def test_kv_pool_takes_the_last_allocation_and_none_without_one():
    twice = SGLANG_LOG + SGLANG_LOG.replace("154343", "52311").replace("float8_e4m3fn", "bfloat16")
    assert cmp.kv_pool(twice) == {"tokens": 52311, "dtype": "torch.bfloat16"}
    assert cmp.kv_pool("nothing here\n") is None


def test_tail_stats_share_above_the_limit_and_per_prompt_bin():
    in_tok = [500, 600, 1500, 2000, 5000]
    tpot = [0.020, 0.030, 0.040, 0.060, 0.100]
    t = cmp.tail_stats(in_tok, tpot)
    assert t["n"] == 5 and t["share_slow"] == pytest.approx(2 / 5)
    assert t["p50_ms"] == pytest.approx(40.0)
    assert t["p90_ms"] == pytest.approx(84.0)  # linear between 60 and 100 ms
    bins = t["bins"]
    assert list(bins) == ["<1k", "1-3k", ">=3k"]
    assert bins["<1k"]["n"] == 2 and bins["<1k"]["share_slow"] == 0.0
    assert bins["1-3k"]["share_slow"] == pytest.approx(0.5)
    assert bins[">=3k"] == {"n": 1, "p90_ms": pytest.approx(100.0), "share_slow": 1.0}


def test_tail_stats_of_an_empty_bin_is_none():
    t = cmp.tail_stats([100], [0.02])
    assert t["bins"][">=3k"] is None and t["bins"]["<1k"]["n"] == 1


def test_level_key_reads_plain_and_repeat_level_names():
    assert cmp.level_key("U=1350.json", {"seed": 0}) == (1350, 0)
    assert cmp.level_key("rep2_U=1434.json", {}) == (1434, 2)
    assert cmp.level_key("confirm_U=1350.json", {}) is None
    assert cmp.level_key("smi_U=1350.json", {}) is None


def lv(arm, users, seed, standard, hit=None, tail=None):
    return {
        "arm": arm,
        "users": users,
        "seed": seed,
        "attainment": {"strict": standard - 0.1, "standard": standard, "relaxed": 1.0},
        "n": 100,
        "n_failed": 0,
        "prefix_hit": hit,
        "tail": tail,
    }


def test_aggregate_means_over_seeds_and_delta_against_the_base_arm():
    levels = [
        lv("on", 1350, 1, 0.80, 0.15),
        lv("on", 1350, 2, 0.90, 0.17),
        lv("off", 1350, 1, 0.70, 0.0),
        lv("off", 1350, 2, 0.72, 0.0),
    ]
    rows = cmp.aggregate(levels, arms=["on", "off"])
    assert [(r["arm"], r["users"]) for r in rows] == [("on", 1350), ("off", 1350)]
    on, off = rows
    assert on["seeds"] == 2 and on["standard"][0] == pytest.approx(0.85)
    assert on["standard"][1] == pytest.approx(0.0707, abs=1e-3)
    assert on["prefix_hit"][0] == pytest.approx(0.16)
    assert on["d_standard"] is None  # the base arm
    assert off["d_standard"] == pytest.approx(0.71 - 0.85)


def test_render_shows_every_arm_the_pool_and_dashes_for_missing_data():
    levels = [lv("mnt512", 450, 0, 0.99), lv("mnt2048", 450, 0, 0.98)]
    rows = cmp.aggregate(levels, arms=["mnt2048", "mnt512"])
    md = cmp.render(rows, pools={"mnt2048": {"tokens": 389376, "dtype": None}, "mnt512": None}, title="t")
    assert "| mnt2048 | 389376 |" in md and "| mnt512 | - |" in md
    assert "Δ standard vs mnt2048" in md
    assert md.count("| 450 |") >= 2


def test_collect_reads_a_run_dir_with_parquet_and_server_log(tmp_path):
    for arm, gap in (("a", 0.02), ("b", 0.08)):
        d = tmp_path / f"validate-{arm}" / "levels"
        d.mkdir(parents=True)
        (d.parent / "server.log").write_text(SGLANG_LOG)
        (d / "U=10.json").write_text(
            json.dumps(
                {
                    "users": 10,
                    "seed": 0,
                    "attainment": {"strict": 0.5, "standard": 0.9, "relaxed": 1.0},
                    "n": 2,
                    "n_failed": 0,
                    "prefix_hit": 0.1,
                }
            )
        )
        pl.DataFrame(
            {
                "t_send": [0.0, 0.0],
                "token_times": [[1.0, 1.0 + gap, 1.0 + 2 * gap], [1.0, 1.0 + gap]],
                "status": ["ok", "ok"],
                "in_tok": [500, 4000],
            }
        ).write_parquet(d / "U=10.parquet")
    levels, pools = cmp.collect(tmp_path)
    assert sorted(lv["arm"] for lv in levels) == ["a", "b"] and pools["a"]["tokens"] == 154343
    b = next(lv for lv in levels if lv["arm"] == "b")
    assert b["tail"]["share_slow"] == 1.0 and b["tail"]["p90_ms"] == pytest.approx(80.0)
    out = tmp_path / "report" / "arm-compare.md"
    assert cmp.main([str(tmp_path), "--arms", "b,a", "--out", str(out)]) == 0
    text = out.read_text()
    assert text.index("| b |") < text.index("| a |")  # run order from --arms, not alphabetical
