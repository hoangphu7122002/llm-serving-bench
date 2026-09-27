"""Build the prompt corpora for the three request classes from public datasets.

    make corpus   (= PYTHONPATH=src uv run python -m workloads.adapters.corpus)
    → data/corpus/{chat,rag,code,code_instructions}.jsonl

Sources (see src/workloads/README.md for versions and licenses):
  chat  ← ShareGPT V3 user turns (also reused by the trace analysis, step 5)
  rag   ← English Wikipedia 20231101 articles, random windows from random shards (read lazily over HTTP)
  code  ← codeparrot-clean-valid Python files with MIT / Apache / BSD licenses, random windows
Diversity: every class is sampled from many random positions, never "the first N rows" (which would
bias topics, e.g. low Wikipedia page ids).
  code_instructions ← CodeAlpaca-20k instructions
Outputs are git-ignored and re-created by this script.
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
HF = "https://huggingface.co/datasets"
SOURCES = {
    "sharegpt": f"{HF}/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/"
    "ShareGPT_V3_unfiltered_cleaned_split.json",
    "wikipedia": f"{HF}/wikimedia/wikipedia/resolve/main/20231101.en/train-{{shard:05d}}-of-00041.parquet",
    "codeparrot": "https://huggingface.co/api/datasets/codeparrot/codeparrot-clean-valid/parquet/default/train/0.parquet",
    "codealpaca": f"{HF}/sahil2801/CodeAlpaca-20k/resolve/main/code_alpaca_20k.json",
}
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc"}
MIN_CODE_LINES = 20
WIKI_SHARDS = 6  # random shards out of 41
WINDOWS_PER_SOURCE = 4  # random windows per shard
WINDOW = 500  # rows per window


def sharegpt_user_turns(record: dict) -> list[str]:
    return [
        t["value"].strip()
        for t in record.get("conversations", [])
        if t.get("from") == "human" and t["value"].strip()
    ]


def is_permissive_code(row: dict) -> bool:
    return row.get("license") in PERMISSIVE and row["content"].count("\n") >= MIN_CODE_LINES


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url} → {dest}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def _write(name: str, texts: list[str]) -> None:
    out = DATA_DIR / "corpus" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for t in texts:
            f.write(json.dumps({"text": t}) + "\n")
    print(f"{name}: {len(texts)} texts, {sum(map(len, texts)) / 1e6:.1f} M chars → {out}")


def build(n_per_class: int, seed: int) -> None:
    import polars as pl

    rng = random.Random(seed)

    records = json.loads(_download(SOURCES["sharegpt"], DATA_DIR / "raw" / "sharegpt_v3.json").read_text())
    turns = [t for r in records for t in sharegpt_user_turns(r)]
    _write("chat", rng.sample(turns, min(n_per_class, len(turns))))

    long_articles: list[str] = []
    for shard in rng.sample(range(41), WIKI_SHARDS):
        lf = pl.scan_parquet(SOURCES["wikipedia"].format(shard=shard)).select("text")
        rows = lf.select(pl.len()).collect().item()
        for _ in range(WINDOWS_PER_SOURCE):
            window = lf.slice(rng.randrange(rows - WINDOW), WINDOW).collect()["text"].to_list()
            long_articles += [t for t in window if len(t) > 8_000]  # ≥ ~2k tokens each
    _write("rag", rng.sample(long_articles, min(n_per_class, len(long_articles))))

    lf = pl.scan_parquet(SOURCES["codeparrot"]).select("content", "license")
    rows = lf.select(pl.len()).collect().item()
    files: list[str] = []
    for _ in range(WINDOWS_PER_SOURCE * WIKI_SHARDS):
        window = lf.slice(rng.randrange(rows - WINDOW), WINDOW).collect()
        files += [r["content"] for r in window.iter_rows(named=True) if is_permissive_code(r)]
    _write("code", rng.sample(files, min(n_per_class, len(files))))

    alpaca = json.loads(
        _download(SOURCES["codealpaca"], DATA_DIR / "raw" / "code_alpaca_20k.json").read_text()
    )
    _write("code_instructions", rng.sample([a["instruction"] for a in alpaca], min(n_per_class, len(alpaca))))


def load_corpus(corpus_dir: Path = DATA_DIR / "corpus") -> dict[str, list[str]]:
    return {
        p.stem: [json.loads(line)["text"] for line in p.read_text().splitlines()]
        for p in sorted(corpus_dir.glob("*.jsonl"))
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000, help="texts per class")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.n, a.seed)
