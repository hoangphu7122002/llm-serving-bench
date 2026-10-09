"""Run the quality tasks against one running engine and keep the raw answers (GPU side of the quality pack).

    lm         POST /generate  prompt logprobs (top-1 per position)   → n, summed logprob, next-token hits
    code_line  POST /generate  greedy raw completion, stops at "\\n"  → the predicted line
    others     POST /v1/chat/completions  greedy, natural end         → the answer text

SGLang's /generate returns meta_info.input_token_logprobs = [[logprob, token_id, text], …] (the first
position has logprob None) and input_top_logprobs = [[[logprob, token_id, text], …] | None, …].
Scoring happens later on a CPU (quality.domain.tasks, cli.quality score).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from quality.domain.tasks import Task, lm_stats


async def _generate(http: httpx.AsyncClient, text: str, params: dict, logprobs: bool = False) -> dict:
    body: dict = {"text": text, "sampling_params": {"temperature": 0, **params}}
    if logprobs:
        body |= {"return_logprob": True, "logprob_start_len": 0, "top_logprobs_num": 1}
    resp = await http.post("/generate", json=body, timeout=600)
    resp.raise_for_status()
    return resp.json()


async def _chat(http: httpx.AsyncClient, model: str, prompt: str, max_tokens: int) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    resp = await http.post("/v1/chat/completions", json=body, timeout=600)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"] or ""


async def run_task(http: httpx.AsyncClient, task: Task, model: str = "default") -> dict:
    row: dict = {"id": task.id, "kind": task.kind, "klass": task.klass}
    try:
        if task.kind == "lm":
            meta = (await _generate(http, task.prompt, {"max_new_tokens": 1}, logprobs=True))["meta_info"]
            tokens, tops = meta["input_token_logprobs"], meta["input_top_logprobs"]
            hits = [bool(top) and top[0][1] == tok[1] for tok, top in zip(tokens, tops, strict=True)]
            row["lm"] = lm_stats([tok[0] for tok in tokens], hits)
        elif task.kind == "code_line":
            out = await _generate(http, task.prompt, {"max_new_tokens": task.max_tokens, "stop": ["\n"]})
            row["answer"] = out["text"]
        else:
            row["answer"] = await _chat(http, model, task.prompt, task.max_tokens)
    except Exception as e:  # one bad task must not lose the others
        row["error"] = f"{type(e).__name__}: {e}"[:300]
    return row


LM_CONCURRENCY = (
    2  # prompt logprobs materialize vocab-sized rows per position: 16 at once OOMed bf16 on an L4
)


async def run_pack(
    base_url: str,
    tasks: list[Task],
    concurrency: int = 16,
    model: str = "default",
    lm_concurrency: int = LM_CONCURRENCY,
) -> list[dict]:
    sem, lm_sem = asyncio.Semaphore(concurrency), asyncio.Semaphore(lm_concurrency)
    async with httpx.AsyncClient(base_url=base_url, timeout=600) as http:

        async def one(t: Task) -> dict:
            async with lm_sem if t.kind == "lm" else sem:
                return await run_task(http, t, model)

        return await asyncio.gather(*(one(t) for t in tasks))


def write_raw(rows: list[dict], path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"meta": meta})] + [json.dumps(r) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def read_raw(path: Path) -> tuple[dict, list[dict]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows[0]["meta"], rows[1:]
