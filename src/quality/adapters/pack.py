"""Run the quality tasks against one running engine and keep the raw answers (GPU side of the quality pack).

    lm         POST /generate  prompt logprobs (top-1 per position)   → n, summed logprob, next-token hits
    code_line  POST /generate  greedy raw completion, stops at "\\n"  → the predicted line
    others     POST /v1/chat/completions  greedy, natural end         → the answer text

SGLang's /generate returns meta_info.input_token_logprobs = [[logprob, token_id, text], …] (the first
position has logprob None) and input_top_logprobs = [[[logprob, token_id, text], …] | None, …].
Scoring happens later on a CPU (quality.domain.tasks, cli.quality score).

api="vllm" (vLLM has no /generate): the same two tasks go to POST /v1/completions — lm with
`prompt_logprobs: 1` and max_tokens 1 (choices[0].prompt_logprobs = [None, {token_id: {logprob, rank,
decoded_token}}, …]: each dict holds the real prompt token and, when it is not the top-1, the top-1 too),
code_line with `stop: ["\\n"]` (choices[0].text). Same row format: the scorer cannot tell the engines apart.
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


async def _complete(http: httpx.AsyncClient, model: str, prompt: str, params: dict) -> dict:
    """vLLM's raw completion (no chat template): the first choice."""
    body = {"model": model, "prompt": prompt, "temperature": 0, **params}
    resp = await http.post("/v1/completions", json=body, timeout=600)
    resp.raise_for_status()
    return resp.json()["choices"][0]


def vllm_prompt_stats(prompt_logprobs: list | None) -> dict[str, float]:
    """lm row from vLLM's `prompt_logprobs` (top-1 requested): the real token is the entry with the highest
    rank (when it is the top-1 it is the only entry, rank 1); a hit = its rank is 1; position 0 is None."""
    if not prompt_logprobs:
        raise RuntimeError("the engine returned no prompt_logprobs (is this a vLLM /v1/completions server?)")
    logprobs: list[float | None] = []
    hits: list[bool] = []
    for entry in prompt_logprobs:
        if not entry:
            logprobs.append(None)
            hits.append(False)
            continue
        real = max(entry.values(), key=lambda t: t["rank"])
        logprobs.append(real["logprob"])
        hits.append(real["rank"] == 1)
    return lm_stats(logprobs, hits)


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


APIS = ("sglang", "vllm")  # how lm / code_line reach the engine (chat kinds are OpenAI chat on both)


async def run_task(http: httpx.AsyncClient, task: Task, model: str = "default", api: str = "sglang") -> dict:
    row: dict = {"id": task.id, "kind": task.kind, "klass": task.klass}
    try:
        if api == "vllm" and task.kind == "lm":
            choice = await _complete(http, model, task.prompt, {"max_tokens": 1, "prompt_logprobs": 1})
            row["lm"] = vllm_prompt_stats(choice.get("prompt_logprobs"))
        elif api == "vllm" and task.kind == "code_line":
            choice = await _complete(
                http, model, task.prompt, {"max_tokens": task.max_tokens, "stop": ["\n"]}
            )
            row["answer"] = choice["text"]
        elif task.kind == "lm":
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
    api: str = "sglang",
) -> list[dict]:
    if api not in APIS:
        raise ValueError(f"unknown api {api!r} (one of {APIS})")
    sem, lm_sem = asyncio.Semaphore(concurrency), asyncio.Semaphore(lm_concurrency)
    async with httpx.AsyncClient(base_url=base_url, timeout=600) as http:

        async def one(t: Task) -> dict:
            async with lm_sem if t.kind == "lm" else sem:
                return await run_task(http, t, model, api)

        return await asyncio.gather(*(one(t) for t in tasks))


def write_raw(rows: list[dict], path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"meta": meta})] + [json.dumps(r) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def read_raw(path: Path) -> tuple[dict, list[dict]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows[0]["meta"], rows[1:]
