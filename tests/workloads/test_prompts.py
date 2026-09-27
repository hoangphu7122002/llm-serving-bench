"""Token-exact prompts from real text, one template per request class (chat / rag / code)."""

import random

from workloads.prompts import PromptBuilder


class WordTokenizer:
    """Fake tokenizer for behaviour tests: one token per whitespace-separated word."""

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.words: list[str] = []

    def encode(self, text: str) -> list[int]:
        ids = []
        for w in text.split():
            if w not in self.vocab:
                self.vocab[w] = len(self.words)
                self.words.append(w)
            ids.append(self.vocab[w])
        return ids

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.words[i] for i in ids)


CORPUS = {
    "chat": [" ".join(f"chat{i}" for i in range(5000))],
    "rag": [" ".join(f"wiki{i}" for i in range(5000))],
    "code": [" ".join(f"code{i}" for i in range(5000))],
    "code_instructions": ["Refactor this function to be faster."],
}


def builder():
    tok = WordTokenizer()
    return PromptBuilder(tok, CORPUS), tok


def test_chat_message_has_exactly_the_requested_tokens_of_real_chat_text():
    b, tok = builder()
    text = b.message("chat", n_tok=300, rng=random.Random(0))
    assert len(tok.encode(text)) == 300
    assert all(w.startswith("chat") for w in text.split())


def test_rag_message_wraps_a_document_and_a_question_and_still_has_exactly_n_tokens():
    b, tok = builder()
    text = b.message("rag", n_tok=2000, rng=random.Random(0))
    assert len(tok.encode(text)) == 2000
    assert "<document>" in text and "</document>" in text and "Question:" in text
    doc = text.split("<document>")[1].split("</document>")[0]
    assert all(w.startswith("wiki") for w in doc.split())


def test_code_message_is_an_instruction_plus_a_fenced_code_block_with_exactly_n_tokens():
    b, tok = builder()
    text = b.message("code", n_tok=600, rng=random.Random(0))
    assert len(tok.encode(text)) == 600
    assert text.startswith("Refactor this function to be faster.")
    assert "```python" in text and text.rstrip().endswith("```")


def test_different_messages_do_not_share_an_accidental_prefix():
    # otherwise prefix caching would look better than it is
    b, tok = builder()
    rng = random.Random(0)
    heads = {tuple(tok.encode(b.message("chat", n_tok=200, rng=rng))[:20]) for _ in range(50)}
    assert len(heads) == 50


def test_exact_length_holds_with_the_real_qwen3_tokenizer():
    """Integration: decode → re-encode can merge tokens at the cut; the builder must still hit n."""
    import pytest

    from workloads.prompts import load_tokenizer

    try:
        tok = load_tokenizer("Qwen/Qwen3-4B-Instruct-2507")
    except Exception as e:  # offline
        pytest.skip(f"tokenizer not available: {e}")
    text = open(__file__).read() * 50  # any real mixed text/code will do
    corpus = {"chat": [text], "rag": [text], "code": [text], "code_instructions": ["Explain this code."]}
    b = PromptBuilder(tok, corpus)
    rng = random.Random(0)
    for kind in ("chat", "rag", "code"):
        for n in (37, 512, 4000):
            assert len(tok.encode(b.message(kind, n_tok=n, rng=rng))) == n, (kind, n)
