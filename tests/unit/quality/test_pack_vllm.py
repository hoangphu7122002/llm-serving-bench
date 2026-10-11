"""Quality pack on vLLM (api="vllm"): /v1/completions bodies, prompt_logprobs parsing; SGLang as before."""

import asyncio
import json

import httpx
import pytest

from quality.adapters.pack import run_pack, run_task, vllm_prompt_stats
from quality.domain.tasks import Task


def task(kind: str, **kw) -> Task:
    return Task(**{"id": "t0", "kind": kind, "klass": "code", "prompt": "a b c", "max_tokens": 16, **kw})


def run(handler, t: Task, **kw) -> dict:
    async def go():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://fake") as http:
            return await run_task(http, t, **kw)

    return asyncio.run(go())


# position 0 None; "b" is the top-1 (alone, rank 1); "c" is not (rank 5), the top-1 "x" rides along
PROMPT_LOGPROBS = [
    None,
    {"11": {"logprob": -0.5, "rank": 1, "decoded_token": "b"}},
    {
        "12": {"logprob": -3.0, "rank": 5, "decoded_token": "c"},
        "99": {"logprob": -0.1, "rank": 1, "decoded_token": "x"},
    },
]


def test_vllm_prompt_stats_takes_the_real_token_as_the_highest_rank():
    assert vllm_prompt_stats(PROMPT_LOGPROBS) == {"n": 2, "sum_logprob": -3.5, "hits": 1}


def test_vllm_prompt_stats_rejects_a_server_without_prompt_logprobs():
    for missing in (None, []):
        with pytest.raises(RuntimeError, match="prompt_logprobs"):
            vllm_prompt_stats(missing)


def test_vllm_lm_task_asks_completions_for_prompt_logprobs_and_one_token():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.url.path, json.loads(req.content)))
        return httpx.Response(200, json={"choices": [{"text": "", "prompt_logprobs": PROMPT_LOGPROBS}]})

    row = run(handler, task("lm", klass="chat"), model="default", api="vllm")
    assert seen == [
        (
            "/v1/completions",
            {"model": "default", "prompt": "a b c", "temperature": 0, "max_tokens": 1, "prompt_logprobs": 1},
        )
    ]
    assert row["lm"] == {"n": 2, "sum_logprob": -3.5, "hits": 1} and "error" not in row


def test_vllm_code_line_task_stops_at_newline_on_completions():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.url.path, json.loads(req.content)))
        return httpx.Response(200, json={"choices": [{"text": "x = 1"}]})

    row = run(handler, task("code_line", max_tokens=24), api="vllm")
    assert seen[0][0] == "/v1/completions"
    assert seen[0][1] == {
        "model": "default",
        "prompt": "a b c",
        "temperature": 0,
        "max_tokens": 24,
        "stop": ["\n"],
    }
    assert row["answer"] == "x = 1"


def test_sglang_bodies_are_unchanged_by_default():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.url.path, json.loads(req.content)))
        if req.url.path == "/generate" and seen[-1][1].get("return_logprob"):
            meta = {
                "input_token_logprobs": [[None, 1, "a"], [-1.0, 2, "b"]],
                "input_top_logprobs": [None, [[-1.0, 2, "b"]]],
            }
            return httpx.Response(200, json={"text": "", "meta_info": meta})
        return httpx.Response(200, json={"text": "x = 1"})

    lm = run(handler, task("lm", klass="chat"))
    line = run(handler, task("code_line", max_tokens=24))
    assert seen[0] == (
        "/generate",
        {
            "text": "a b c",
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
            "return_logprob": True,
            "logprob_start_len": 0,
            "top_logprobs_num": 1,
        },
    )
    assert seen[1] == (
        "/generate",
        {"text": "a b c", "sampling_params": {"temperature": 0, "max_new_tokens": 24, "stop": ["\n"]}},
    )
    assert lm["lm"] == {"n": 1, "sum_logprob": -1.0, "hits": 1} and line["answer"] == "x = 1"


def test_chat_kinds_use_chat_completions_on_both_apis():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    for api in ("sglang", "vllm"):
        assert run(handler, task("needle", klass="rag"), api=api)["answer"] == "hi"
    assert seen == ["/v1/chat/completions"] * 2


def test_a_failed_request_is_an_error_row_not_a_crash():
    row = run(lambda req: httpx.Response(500), task("lm", klass="chat"), api="vllm")
    assert "error" in row and "lm" not in row


def test_run_pack_rejects_an_unknown_api():
    with pytest.raises(ValueError, match="api"):
        asyncio.run(run_pack("http://x", [], api="trt"))
