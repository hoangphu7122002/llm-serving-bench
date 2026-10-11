"""Quality pack end to end: two fake engines (reference + noisy candidate) → pack → score → table."""

import json
import sys
from pathlib import Path

from fake_corpus import write_corpus

from cli.quality import main
from measure.adapters.engine import Engine
from quality.adapters.pack import read_raw

FAKE_ENGINE = str(Path(__file__).parents[2] / "fakes" / "fake_engine.py")


def engine(tmp_path: Path, name: str, noise: float) -> Engine:
    preset = {
        "kind": "custom",
        "health": "/health",
        "command": [sys.executable, FAKE_ENGINE, "--port", "{port}", "--quality-noise", str(noise)],
    }
    return Engine(preset, python=sys.executable, model_path="-", port=0, log_path=tmp_path / f"{name}.log")


def test_pack_then_score_ranks_the_noisy_engine_below_the_reference(tmp_path):
    corpus, raw = tmp_path / "corpus", tmp_path / "raw"
    write_corpus(corpus, n_per_class=120)
    with engine(tmp_path, "ref", 0.0) as ref, engine(tmp_path, "cand", 0.4) as cand:
        ref.wait_ready(timeout_s=10)
        cand.wait_ready(timeout_s=10)
        for label, eng in (("bf16", ref), ("int4", cand)):
            main(["pack", "--url", eng.base_url, "--label", label, "--out", str(raw / f"{label}.jsonl"),
                  "--n", "6", "--concurrency", "4", "--corpus-dir", str(corpus)])  # fmt: skip

    meta, rows = read_raw(raw / "bf16.jsonl")
    assert meta["label"] == "bf16" and meta["n"] == 6 and meta["n_tasks"] == len(rows) > 30
    assert not [r for r in rows if "error" in r]

    main(["score", "--raw-dir", str(raw), "--reference", "bf16", "--out", str(raw / "quality.md"),
          "--corpus-dir", str(corpus)])  # fmt: skip
    q = json.loads((raw / "quality.json").read_text())
    assert list(q["labels"]) == ["bf16", "int4"] and q["n"] == 6 and q["seed"] == 0
    ref_s, cand_s = q["labels"]["bf16"], q["labels"]["int4"]
    assert ref_s["needle"] == 100.0 and ref_s["quote"] == 100.0 and ref_s["chat_agree"] == 100.0
    assert cand_s["needle"] < 100.0 and cand_s["quote"] < 100.0 and cand_s["chat_agree"] <= 100.0
    for klass in ("chat", "rag", "code"):
        assert (
            cand_s[f"{klass}_acc"] < ref_s[f"{klass}_acc"] and cand_s[f"{klass}_ppl"] > ref_s[f"{klass}_ppl"]
        )
    assert cand_s["instr_valid"] < ref_s["instr_valid"] == 100.0
    md = (raw / "quality.md").read_text()
    assert "| bf16 |" in md and "| int4 |" in md and "**int4** vs bf16" in md


def test_vllm_api_gives_the_same_rows_as_sglang_on_the_same_answers(tmp_path):
    """The fake engine answers /generate (SGLang) and /v1/completions (vLLM) alike: same rows."""
    corpus, raw = tmp_path / "corpus", tmp_path / "raw"
    write_corpus(corpus, n_per_class=120)
    with engine(tmp_path, "e", 0.3) as eng:
        eng.wait_ready(timeout_s=10)
        for label, api in (("sg", "sglang"), ("vl", "vllm")):
            out = str(raw / f"{label}.jsonl")
            main(["pack", "--url", eng.base_url, "--label", label, "--api", api, "--out", out,
                  "--n", "6", "--concurrency", "4", "--corpus-dir", str(corpus)])  # fmt: skip
    (sg_meta, sg), (vl_meta, vl) = read_raw(raw / "sg.jsonl"), read_raw(raw / "vl.jsonl")
    assert "api" not in sg_meta and vl_meta["api"] == "vllm"  # SGLang raw files keep their format
    assert not [r for r in sg + vl if "error" in r]
    assert any("lm" in r for r in sg) and any(r["kind"] == "code_line" for r in sg)
    assert sg == vl
