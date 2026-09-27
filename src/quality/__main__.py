"""Quality guardrail for configurations that change numerics (FP8 weights, FP8 KV, LoRA).

    python -m quality kl --reference http://127.0.0.1:30000 --candidate http://127.0.0.1:30001 --out r.json
    python -m quality kl --reference URL --candidate URL      # same URL twice → the run-to-run noise floor
    python -m quality gsm8k --url URL --n 250 --out g.json

kl: greedy continuations of real prompts (chat / rag / code corpus) with top-k logprobs from both servers,
compared up to the first diverging token → top-1 agreement and mean KL. gsm8k: exact-match accuracy.
Both engines must already be running (bench/run.py starts them in experiments).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

import httpx

from quality.adapters.logprobs import greedy_positions
from quality.domain.compare import Comparison, aggregate, compare_sequences
from quality.domain.gsm8k import gold_answer, is_correct, prompt_for


async def run_kl(
    ref: httpx.AsyncClient, cand: httpx.AsyncClient, model: str, prompts: list[str], n_tokens: int, top_k: int
) -> Comparison:
    comps = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        r, c = await asyncio.gather(
            greedy_positions(ref, model, msgs, n_tokens, top_k),
            greedy_positions(cand, model, msgs, n_tokens, top_k),
        )
        comps.append(compare_sequences(r, c))
    return aggregate(comps)


async def run_gsm8k(
    http: httpx.AsyncClient, model: str, questions: list[dict], max_tokens: int, concurrency: int = 16
) -> tuple[float, list[dict]]:
    sem = asyncio.Semaphore(concurrency)

    async def one(q):
        async with sem:
            body = {
                "model": model,
                "messages": [{"role": "user", "content": prompt_for(q["question"])}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            }
            resp = await http.post("/v1/chat/completions", json=body, timeout=600)
            resp.raise_for_status()
            out = resp.json()["choices"][0]["message"]["content"]
            gold = gold_answer(q["answer"])
            return {"question": q["question"], "gold": gold, "output": out, "correct": is_correct(out, gold)}

    rows = await asyncio.gather(*(one(q) for q in questions))
    return sum(r["correct"] for r in rows) / len(rows), list(rows)


def _kl_prompts(n: int, seed: int, max_chars: int = 2000) -> list[str]:
    """Real text from each class corpus, truncated — content matters here, exact token length doesn't."""
    from workloads.adapters.corpus import load_corpus

    corpus, rng = load_corpus(), random.Random(seed)
    kinds = [k for k in ("chat", "rag", "code") if k in corpus]
    return [rng.choice(corpus[kinds[i % len(kinds)]])[:max_chars] for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kl", help="tier 2: logprob agreement with the reference")
    k.add_argument("--reference", required=True)
    k.add_argument("--candidate", required=True)
    k.add_argument("--n-prompts", type=int, default=200)
    k.add_argument("--tokens", type=int, default=32)
    k.add_argument("--top-k", type=int, default=5)
    g = sub.add_parser("gsm8k", help="tier 3: GSM8K accuracy")
    g.add_argument("--url", required=True)
    g.add_argument("--n", type=int, default=250)
    g.add_argument("--max-tokens", type=int, default=512)
    for p in (k, g):
        p.add_argument("--model", default="default")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", type=Path)
    a = ap.parse_args()

    async def go():
        if a.cmd == "kl":
            async with (
                httpx.AsyncClient(base_url=a.reference) as ref,
                httpx.AsyncClient(base_url=a.candidate) as c,
            ):
                r = await run_kl(ref, c, a.model, _kl_prompts(a.n_prompts, a.seed), a.tokens, a.top_k)
            return {"check": "kl", **r.__dict__}
        from quality.adapters.gsm8k_data import load_questions

        async with httpx.AsyncClient(base_url=a.url) as http:
            acc, rows = await run_gsm8k(http, a.model, load_questions(a.n, a.seed), a.max_tokens)
        return {"check": "gsm8k", "accuracy": acc, "n": len(rows), "rows": rows}

    result = asyncio.run(go())
    summary = {k: v for k, v in result.items() if k != "rows"}
    print(json.dumps(summary, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
