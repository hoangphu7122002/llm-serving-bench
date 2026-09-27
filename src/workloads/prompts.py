"""Build user messages of an exact token length from real text, one template per request class.

Real text (not random token ids) matters: prefix-cache hits and speculative-decoding acceptance
depend on content (Inference Engineering §4.5). Corpora: chat ← ShareGPT user turns,
rag ← Wikipedia articles, code ← permissively licensed Python files + CodeAlpaca instructions.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Protocol

RAG_QUESTIONS = (
    "Summarize the key points of the document.",
    "What are the main facts stated in the document?",
    "Explain the most important event described in the document.",
    "List the people or organizations mentioned and their roles.",
)
TEMPLATES = {  # "{body}" is filled with corpus text sized so the whole message hits n_tok
    "chat": "{body}",
    "rag": "Answer using only the document below.\n\n<document>\n{body}\n</document>\n\nQuestion: {question}",
    "code": "{instruction}\n\n```python\n{body}\n```",
}


MAX_FIXUPS = 4
MAX_SHIFTS = 16


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


class PromptBuilder:
    def __init__(self, tokenizer: Tokenizer, corpus: Mapping[str, Sequence[str]]):
        self._tok = tokenizer
        self._corpus = corpus
        self._streams: dict[str, list[int]] = {}

    def _stream(self, kind: str) -> list[int]:
        """All texts of one corpus as a single token stream (built once)."""
        if kind not in self._streams:
            self._streams[kind] = self._tok.encode("\n\n".join(self._corpus[kind]))
        return self._streams[kind]

    def _body(self, kind: str, start: int, n_tok: int) -> str:
        return self._tok.decode(self._stream(kind)[start : start + n_tok])

    def message(self, kind: str, n_tok: int, rng: random.Random) -> str:
        """A `kind` message of exactly n_tok tokens: template text + corpus body sized to fill the rest.

        Decoding a token slice and re-encoding it next to template text can shift the count by a token
        or two at the seams, so the body length is corrected until the whole message measures n_tok.
        """
        fields = {"question": rng.choice(RAG_QUESTIONS)}
        if kind == "code":
            fields["instruction"] = rng.choice(self._corpus["code_instructions"])
        template = TEMPLATES[kind]
        stream = self._stream(kind)
        start = rng.randrange(max(1, len(stream) - n_tok))  # random offset → no shared accidental prefix
        first_guess = max(1, n_tok - len(self._tok.encode(template.format(body="", **fields))))
        for shift in range(MAX_SHIFTS):  # some lengths are unreachable from one start: a +1 body step
            body_len = first_guess  # can add 2 tokens at a seam, so move the start and try again
            for _ in range(MAX_FIXUPS):
                text = template.format(body=self._body(kind, start + shift, body_len), **fields)
                diff = n_tok - len(self._tok.encode(text))
                if diff == 0:
                    return text
                body_len = max(1, body_len + diff)
        raise ValueError(f"could not build a {kind} message of exactly {n_tok} tokens")


class HFTokenizer:
    """The model's own tokenizer (tokenizer.json from the Hub), without special tokens."""

    def __init__(self, hf_tokenizer):
        self._t = hf_tokenizer

    def encode(self, text: str) -> list[int]:
        return self._t.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._t.decode(ids)


def load_tokenizer(hf_id: str) -> HFTokenizer:
    from tokenizers import Tokenizer as _HF

    return HFTokenizer(_HF.from_pretrained(hf_id))
