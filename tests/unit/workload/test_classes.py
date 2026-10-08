"""F3 step 2: class rule, k-means and agreement on hand-made rows."""

import numpy as np
import polars as pl
import pytest

from workload.analysis.s2_classes.adapters import class_expr, length_table, sensitivity, shares
from workload.analysis.s2_classes.domain import agreement, classify, kmeans

LF = pl.LazyFrame(
    {
        "source": ["azure-code", "azure-conv", "azure-conv", "azure-conv", "burstgpt"],
        "in_tok": [3000, 3000, 3000, 500, 1500],
        "out_tok": [50, 50, 500, 50, 10],
    }
)


def test_rule():
    assert classify("azure-code", 10, 10) == "code"
    assert classify("azure-conv", 2048, 100) == "rag"
    assert classify("azure-conv", 2047, 100) == "chat"
    assert classify("azure-conv", 3000, 101) == "chat"


def test_expr_matches_rule():
    df = LF.with_columns(class_expr()).collect()
    expect = [classify(s, i, o) for s, i, o in zip(df["source"], df["in_tok"], df["out_tok"], strict=True)]
    assert df["class"].to_list() == expect


def test_shares_sum_to_one_per_source():
    sh = shares(LF)
    assert set(sh["source"]) == {"azure-code", "azure-conv", "burstgpt", "all"}
    for s, tot in sh.group_by("source").agg(pl.col("share").sum()).iter_rows():
        assert tot == pytest.approx(1.0), s


def test_sensitivity_threshold_moves_rag():
    s = sensitivity(LF)
    assert s["prompt_threshold"].to_list() == [1024, 2048, 4096]
    assert s["rag"].to_list()[0] > s["rag"].to_list()[2]


def test_length_table_per_class():
    t = length_table(LF)
    assert t["class"].to_list() == ["chat", "code", "rag"]


def test_kmeans_separates_blobs_and_agreement_ignores_label_order():
    rng = np.random.default_rng(1)
    centers = np.array([[0, 0], [10, 0], [0, 10]])
    truth = np.repeat([0, 1, 2], 100)
    x = centers[truth] + rng.normal(0, 0.3, (300, 2))
    labels = kmeans(x, 3, seed=0)
    assert agreement(labels, truth) == 1.0
    assert agreement((truth + 1) % 3, truth) == 1.0
