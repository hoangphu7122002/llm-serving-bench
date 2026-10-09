"""Per-class quality tasks built from the held-out corpus, and their scorers (pure: no I/O, no HTTP).

Every task has a ground truth taken from the data itself, so a quantized engine can be scored, not only
compared with bf16:

    class  task        input                                       truth                  metric
    all    lm          real text (chat / rag / code)               the next token in it   next-token acc., PPL
    chat   chat        a held-out user message                     bf16's greedy answer   agreement with bf16
    rag    needle      a Wikipedia window + "The secret code is X" X                      found %
    rag    quote       a Wikipedia window + "quote the sentence    that sentence          quoted %
                       containing <word>"
    code   code_line   the first k lines of a real Python file     line k+1 of the file   exact %, valid %
    code   code_instr  a held-out CodeAlpaca instruction           parses as Python       valid %
"""

from __future__ import annotations

import ast
import math
import random
import re
import warnings
from dataclasses import dataclass, field

LM_CHARS = 1500  # ~400 tokens per text: enough positions, cheap prefill
DOC_CHARS = (6000, 20000)  # rag windows ~1.5k–5k tokens (the rag class prompt is ~3.3k)
CHAT_CHARS = 2000


@dataclass(frozen=True)
class Task:
    kind: str  # lm · chat · needle · quote · code_line · code_instr
    klass: str  # chat · rag · code
    id: str
    prompt: str  # chat message, or raw text for lm / code_line
    truth: str = ""  # expected answer (needle code, quoted sentence, next code line)
    max_tokens: int = 64
    extra: dict = field(default_factory=dict)


def build_tasks(corpus: dict[str, list[str]], n: int = 50, seed: int = 0) -> list[Task]:
    """Tasks from the held-out corpus (load_corpus(part="eval")); deterministic for a given corpus + seed."""
    rng = random.Random(seed)
    tasks: list[Task] = []
    for klass in ("chat", "rag", "code"):
        for i, text in enumerate(_pick(corpus.get(klass, []), n, rng)):
            tasks.append(Task("lm", klass, f"lm-{klass}-{i}", text[:LM_CHARS], max_tokens=1))
    for i, text in enumerate(_pick(corpus.get("chat", []), n, rng)):
        tasks.append(Task("chat", "chat", f"chat-{i}", text[:CHAT_CHARS], max_tokens=128))
    docs = _pick([d for d in corpus.get("rag", []) if len(d) >= DOC_CHARS[0]], n, rng)
    for i, doc in enumerate(docs):
        tasks.append(_needle(f"needle-{i}", doc, rng))
        quote = _quote(f"quote-{i}", doc, rng)
        if quote:
            tasks.append(quote)
    files = [f for f in corpus.get("code", []) if _parses(f) and len(f.splitlines()) >= 30]
    for i, src in enumerate(_pick(files, 2 * n, rng)):
        line = _code_line(f"code-line-{i}", src, rng)
        if line:
            tasks.append(line)
    for i, instr in enumerate(_pick(corpus.get("code_instructions", []), n, rng)):
        prompt = f"{instr}\nAnswer with Python code only, in one ```python block."
        tasks.append(Task("code_instr", "code", f"code-instr-{i}", prompt, max_tokens=256))
    return tasks


def _pick(items: list[str], n: int, rng: random.Random) -> list[str]:
    return rng.sample(items, min(n, len(items)))


def _needle(task_id: str, doc: str, rng: random.Random) -> Task:
    code = f"{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(1, 9)}-{rng.randint(100, 999)}"
    body = doc[: rng.randint(*DOC_CHARS)]
    dot = body.rfind(". ", 0, int(len(body) * rng.uniform(0.1, 0.9)))
    cut = dot + 2 if dot >= 0 else 0  # at a sentence boundary (or the start if there is none)
    body = f"{body[:cut]}The secret code is {code}. {body[cut:]}"
    prompt = (
        "Answer using only the document below.\n\n<document>\n"
        f"{body}\n</document>\n\nQuestion: What is the secret code in the document? Reply with the code only."
    )
    return Task("needle", "rag", task_id, prompt, truth=code, max_tokens=16)


def _quote(task_id: str, doc: str, rng: random.Random) -> Task | None:
    body = doc[: rng.randint(*DOC_CHARS)]  # the last piece may be cut mid-sentence: never the truth
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body)[:-1] if 60 <= len(s.strip()) <= 220]
    rng.shuffle(sentences)
    for sentence in sentences:
        words = sorted(set(re.findall(r"[A-Za-z]{7,}", sentence)), key=len, reverse=True)
        for word in words:
            if len(re.findall(rf"\b{word}\b", body)) == 1:  # the word points at exactly one sentence
                prompt = (
                    "Answer using only the document below.\n\n<document>\n"
                    f"{body}\n</document>\n\nQuestion: Quote, word for word, the sentence of the document "
                    f'that contains the word "{word}". Reply with that sentence only.'
                )
                return Task("quote", "rag", task_id, prompt, truth=sentence, max_tokens=96)
    return None


def _code_line(task_id: str, src: str, rng: random.Random) -> Task | None:
    lines = src.splitlines()
    candidates = [k for k in range(20, min(len(lines), 80)) if lines[k].strip() and len(lines[k].strip()) > 8]
    if not candidates:
        return None
    k = rng.choice(candidates)
    prompt = "\n".join(lines[:k]) + "\n"
    return Task(
        "code_line", "code", task_id, prompt, truth=lines[k], max_tokens=48, extra={"k": k, "src": src}
    )


def _parses(src: str) -> bool:
    try:
        with warnings.catch_warnings():  # old files: "invalid escape sequence" warnings are not errors
            warnings.simplefilter("ignore")
            ast.parse(src)
        return True
    except (SyntaxError, ValueError):
        return False


# ── scorers ──────────────────────────────────────────────────────────────────────────────────────────────


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().strip("\"'`").lower()


def needle_found(answer: str, code: str) -> bool:
    return code.lower() in answer.lower()


def quoted(answer: str, sentence: str) -> bool:
    a, s = _norm(answer), _norm(sentence)
    return s in a or rouge_l(a, s) >= 0.9


def code_line_exact(prediction: str, truth: str) -> bool:
    return prediction.split("\n")[0].strip() == truth.strip()


def code_line_valid(prediction: str, src: str, k: int) -> bool:
    """The file still parses with line k replaced by the prediction (keeps the original indentation rules)."""
    lines = src.splitlines()
    return _parses("\n".join([*lines[:k], prediction.split("\n")[0], *lines[k + 1 :]]))


def code_block_valid(answer: str) -> bool:
    m = re.search(r"```(?:python)?\n(.*?)(?:```|$)", answer, re.S)
    return _parses(m.group(1) if m else answer)


def lm_stats(token_logprobs: list[float | None], top1_hits: list[bool]) -> dict[str, float]:
    """From the prompt logprobs: number of scored positions, summed logprob, next-token hits."""
    pairs = [(lp, hit) for lp, hit in zip(token_logprobs, top1_hits, strict=True) if lp is not None]
    return {"n": len(pairs), "sum_logprob": sum(lp for lp, _ in pairs), "hits": sum(hit for _, hit in pairs)}


def perplexity(n: int, sum_logprob: float) -> float:
    return math.exp(-sum_logprob / n) if n else float("nan")


def rouge_l(a: str, b: str) -> float:
    """F-measure of the longest common subsequence of words (0–1)."""
    x, y = a.split(), b.split()
    if not x or not y:
        return 0.0
    prev = [0] * (len(y) + 1)
    for xi in x:
        cur = [0]
        for j, yj in enumerate(y):
            cur.append(prev[j] + 1 if xi == yj else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(x), lcs / len(y)
    return 2 * p * r / (p + r)


def first_divergence(a: str, b: str) -> int:
    """Index of the first differing word (len of the shorter one if one is a prefix of the other)."""
    x, y = a.split(), b.split()
    for i, (u, v) in enumerate(zip(x, y, strict=False)):
        if u != v:
            return i
    return min(len(x), len(y))


def repetitive(answer: str, n: int = 4, threshold: float = 0.5) -> bool:
    """Degenerate loop: fewer than `threshold` of the word n-grams are distinct."""
    words = answer.split()
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(grams) >= 8 and len(set(grams)) / len(grams) < threshold
