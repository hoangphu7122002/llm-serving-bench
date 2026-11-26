"""The official GSM8K test split (openai/gsm8k, MIT), downloaded once and cached under data/raw/."""

from __future__ import annotations

import random
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet"
CACHE = Path(__file__).resolve().parents[2] / "data" / "raw" / "gsm8k_test.parquet"


def load_questions(n: int, seed: int = 0) -> list[dict]:
    """A fixed random sample of n test problems: [{"question", "answer"}]."""
    import polars as pl

    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, CACHE)
    rows = pl.read_parquet(CACHE).select("question", "answer").to_dicts()
    return random.Random(seed).sample(rows, min(n, len(rows)))
