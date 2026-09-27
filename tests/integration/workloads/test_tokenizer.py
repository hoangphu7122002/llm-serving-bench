"""Integration: token-exact prompts with the real Qwen3 tokenizer (downloaded from the Hub)."""

import random
from pathlib import Path

import pytest

from workloads.domain.prompts import PromptBuilder


def test_exact_length_holds_with_the_real_qwen3_tokenizer():
    """Decode → re-encode can merge tokens at the cut; the builder must still hit n."""
    from workloads.adapters.tokenizer import load_tokenizer

    try:
        tok = load_tokenizer("Qwen/Qwen3-4B-Instruct-2507")
    except Exception as e:  # offline
        pytest.skip(f"tokenizer not available: {e}")
    text = Path(__file__).read_text() * 200  # any real mixed text/code will do
    corpus = {"chat": [text], "rag": [text], "code": [text], "code_instructions": ["Explain this code."]}
    b = PromptBuilder(tok, corpus)
    rng = random.Random(0)
    for kind in ("chat", "rag", "code"):
        for n in (37, 512, 4000):
            assert len(tok.encode(b.message(kind, n_tok=n, rng=rng))) == n, (kind, n)
