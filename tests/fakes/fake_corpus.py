"""A small synthetic prompt corpus with the shape of data/corpus/ (chat · rag · code · code_instructions).

Random made-up words make every long word unique, so quote tasks always find a word; code files parse.
"""

import json
import random
import string
from pathlib import Path


def _word(rng: random.Random, lo: int = 3, hi: int = 11) -> str:
    return "".join(rng.choices(string.ascii_lowercase, k=rng.randint(lo, hi)))


def _sentence(rng: random.Random) -> str:
    words = [_word(rng) for _ in range(rng.randint(10, 22))]
    return words[0].capitalize() + " " + " ".join(words[1:]) + "."


def _article(rng: random.Random, chars: int) -> str:
    paragraphs = []
    while sum(map(len, paragraphs)) < chars:
        paragraphs.append(" ".join(_sentence(rng) for _ in range(rng.randint(3, 6))))
    return "\n\n".join(paragraphs)


def _python_file(rng: random.Random) -> str:
    lines = ["import math", ""]
    for i in range(rng.randint(12, 20)):
        lines += [f"value_{i} = {rng.randint(1, 99)} * {rng.randint(1, 99)}", ""]
        lines += [f"def func_{i}(x):", f"    y = x + value_{i}", "    return math.sqrt(abs(y))", ""]
    return "\n".join(lines)


def make_corpus(n_per_class: int = 100, seed: int = 0) -> dict[str, list[str]]:
    rng = random.Random(seed)
    return {
        "chat": [" ".join(_sentence(rng) for _ in range(rng.randint(1, 3))) for _ in range(n_per_class)],
        "rag": [_article(rng, rng.randint(21000, 24000)) for _ in range(n_per_class)],
        "code": [_python_file(rng) for _ in range(n_per_class)],
        "code_instructions": [f"Write a function that {_sentence(rng).lower()}" for _ in range(n_per_class)],
    }


def write_corpus(corpus_dir: Path, n_per_class: int = 100, seed: int = 0) -> dict[str, list[str]]:
    corpus = make_corpus(n_per_class, seed)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for name, texts in corpus.items():
        (corpus_dir / f"{name}.jsonl").write_text("".join(json.dumps({"text": t}) + "\n" for t in texts))
    return corpus
