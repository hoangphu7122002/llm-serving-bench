"""Quality guardrail for configurations that change numerics (FP8 weights, FP8 KV, LoRA).

    make quality ARGS="kl --reference http://127.0.0.1:30000 --candidate http://127.0.0.1:30001 --out r.json"
    make quality ARGS="kl --reference URL --candidate URL"   # same URL twice → run-to-run noise floor
    make quality ARGS="gsm8k --url URL --n 250 --out g.json"
    make quality ARGS="pack --url URL --label fp8 --out results/q/fp8.jsonl"         # GPU side: raw answers
    make quality ARGS="pack --url URL --label vllm-fp8 --api vllm --out results/q/vllm-fp8.jsonl"  # vLLM
    make quality ARGS="score --raw-dir results/q --reference bf16 --out results/q/quality.md"   # CPU side

kl: greedy continuations of real prompts (chat / rag / code corpus) with top-k logprobs from both servers,
compared up to the first diverging token → top-1 agreement and mean KL. gsm8k: exact-match accuracy.
pack: the per-class quality pack (quality.domain.tasks) on the held-out corpus → one raw .jsonl per engine.
score: rebuilds the same tasks, scores every <raw-dir>/*.jsonl → quality.json + quality.md (one row per
label, deltas vs the reference). Metrics and thresholds: docs/ops/quality-pack.md.
The engines must already be running (cli/run.py starts them in experiments).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
from datetime import UTC, datetime
from pathlib import Path

import httpx

from quality.adapters.logprobs import greedy_positions
from quality.domain.compare import Comparison, aggregate, compare_sequences
from quality.domain.gsm8k import gold_answer, is_correct, prompt_for
from quality.domain.score import markdown, score_all
from quality.domain.tasks import Task, build_tasks
from workload.corpus.adapters import DATA_DIR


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
    from workload.corpus.adapters import load_corpus

    corpus, rng = load_corpus(part="eval"), random.Random(seed)
    kinds = [k for k in ("chat", "rag", "code") if k in corpus]
    return [rng.choice(corpus[kinds[i % len(kinds)]])[:max_chars] for i in range(n)]


def _tasks(corpus_dir: Path, n: int, seed: int) -> list[Task]:
    from workload.corpus.adapters import load_corpus

    return build_tasks(load_corpus(corpus_dir, part="eval"), n, seed)


def pack(
    url: str,
    label: str,
    out: Path,
    n: int,
    seed: int,
    concurrency: int,
    model: str,
    corpus_dir: Path,
    api: str = "sglang",
):
    """GPU side: run every task against one engine and keep the raw answers (no scoring here).
    api = how lm / code_line reach the engine: sglang (/generate, default) or vllm (/v1/completions)."""
    from quality.adapters.pack import run_pack, write_raw

    tasks = _tasks(corpus_dir, n, seed)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    rows = asyncio.run(run_pack(url, tasks, concurrency, model, api=api))
    meta = {"label": label, "n": n, "seed": seed, "url": url, "n_tasks": len(tasks), "started_at": started}
    if api != "sglang":  # SGLang raw files keep their exact format
        meta["api"] = api
    write_raw(rows, out, meta)
    return {"label": label, "n_tasks": len(tasks), "errors": sum("error" in r for r in rows), "out": str(out)}


def _no_nan(x):
    if isinstance(x, dict):
        return {k: _no_nan(v) for k, v in x.items()}
    return None if isinstance(x, float) and math.isnan(x) else x


def score(
    raw_dir: Path, reference: str, out: Path, n: int | None, seed: int | None, corpus_dir: Path
) -> dict:
    """CPU side: rebuild the tasks (same corpus part, n, seed), score every raw file, write .json + .md."""
    from quality.adapters.pack import read_raw

    runs, metas = {}, []
    for path in sorted(raw_dir.glob("*.jsonl")):
        meta, rows = read_raw(path)
        runs[meta.get("label", path.stem)] = rows
        metas.append(meta)
    if not runs:
        raise SystemExit(f"no raw .jsonl files in {raw_dir}")
    if len({(m["n"], m["seed"]) for m in metas}) > 1:
        raise SystemExit(
            f"raw files were built with different n / seed: {[(m['n'], m['seed']) for m in metas]}"
        )
    n = metas[0]["n"] if n is None else n
    seed = metas[0]["seed"] if seed is None else seed
    scores = score_all(_tasks(corpus_dir, n, seed), runs, reference)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = markdown(scores, reference)
    title = f"# Quality pack — n={n}, seed={seed}, reference={reference}\n\n"
    out.write_text(title + table + "\nMetrics and thresholds: docs/ops/quality-pack.md\n")
    summary = {"n": n, "seed": seed, "reference": reference, "labels": _no_nan(scores)}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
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
    pk = sub.add_parser("pack", help="quality pack, GPU side: raw answers of one engine → .jsonl")
    pk.add_argument("--url", required=True)
    pk.add_argument("--label", required=True, help="engine name in the table, e.g. bf16 / fp8 / int4")
    pk.add_argument("--n", type=int, default=50, help="tasks per kind")
    pk.add_argument("--concurrency", type=int, default=16)
    pk.add_argument("--api", choices=["sglang", "vllm"], default="sglang", help="lm / code_line endpoints")
    sc = sub.add_parser("score", help="quality pack, CPU side: score <raw-dir>/*.jsonl → quality.md + .json")
    sc.add_argument("--raw-dir", type=Path, required=True)
    sc.add_argument("--reference", default="bf16", help="label the others are compared with")
    sc.add_argument("--n", type=int, help="default: from the raw files")
    sc.add_argument("--seed", type=int, help="default: from the raw files")
    sc.add_argument("--out", type=Path, required=True, help="quality.md (quality.json is written next to it)")
    for p in (k, g, pk):
        p.add_argument("--model", default="default")
        p.add_argument("--seed", type=int, default=0)
    for p in (k, g):
        p.add_argument("--out", type=Path)
    pk.add_argument("--out", type=Path, required=True, help="raw answers, .jsonl")
    for p in (pk, sc):
        p.add_argument("--corpus-dir", type=Path, default=DATA_DIR / "corpus", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    if a.cmd == "pack":
        r = pack(a.url, a.label, a.out, a.n, a.seed, a.concurrency, a.model, a.corpus_dir, a.api)
        print(json.dumps(r, indent=2))
        return
    if a.cmd == "score":
        score(a.raw_dir, a.reference, a.out, a.n, a.seed, a.corpus_dir)
        print(a.out.read_text())
        return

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
