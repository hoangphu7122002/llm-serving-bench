"""Greedy continuation with top-k logprobs via the OpenAI chat API (SGLang, vLLM, TRT-LLM all serve it)."""

from __future__ import annotations

import httpx

from quality.domain.compare import Position


async def greedy_positions(
    http: httpx.AsyncClient, model: str, messages: list[dict], n_tokens: int, top_k: int
) -> list[Position]:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": n_tokens,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": top_k,
    }
    resp = await http.post("/v1/chat/completions", json=body, timeout=300)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["logprobs"]["content"]
    return [
        Position(token=c["token"], top={t["token"]: t["logprob"] for t in c["top_logprobs"]}) for c in content
    ]
