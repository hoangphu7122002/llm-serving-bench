"""The model's own tokenizer, loaded from the Hugging Face Hub (tokenizer.json only, no torch)."""

from __future__ import annotations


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
