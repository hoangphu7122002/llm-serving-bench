"""The quality checks end to end against fake servers."""

import asyncio
import json
import re

import httpx

from quality.__main__ import run_gsm8k, run_kl


def logprob_server(shift: float):
    """Greedy picks 'a' then 'b'; `shift` moves probability away from the chosen token."""

    def handle(request):
        top = lambda tok: [{"token": tok, "logprob": -0.1 - shift}, {"token": "z", "logprob": -2.5}]  # noqa: E731
        content = [{"token": t, "logprob": -0.1, "top_logprobs": top(t)} for t in ("a", "b")]
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ab"}, "logprobs": {"content": content}}]}
        )

    return httpx.MockTransport(handle)


def kl(ref_shift, cand_shift):
    async def go():
        async with (
            httpx.AsyncClient(transport=logprob_server(ref_shift), base_url="http://r") as ref,
            httpx.AsyncClient(transport=logprob_server(cand_shift), base_url="http://c") as cand,
        ):
            return await run_kl(ref, cand, model="m", prompts=["p1", "p2", "p3"], n_tokens=2, top_k=2)

    return asyncio.run(go())


def test_kl_of_a_server_against_itself_is_zero_and_agreement_is_full():
    r = kl(0.0, 0.0)
    assert r.top1_agree == 1.0 and r.mean_kl < 1e-9 and r.compared == 6


def test_kl_grows_when_the_candidate_shifts_its_distribution():
    assert kl(0.0, 0.5).mean_kl > kl(0.0, 0.1).mean_kl > 0


def test_gsm8k_accuracy_is_the_share_of_exact_final_answers():
    def handle(request):
        q = json.loads(request.content)["messages"][0]["content"]
        n = int(re.search(r"(\d+) plus", q).group(1))
        answer = n + 1 if n != 3 else 99  # wrong on one of three questions
        return httpx.Response(200, json={"choices": [{"message": {"content": f"...\n#### {answer}"}}]})

    questions = [{"question": f"What is {n} plus 1?", "answer": f"...#### {n + 1}"} for n in (1, 2, 3)]

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://x") as http:
            return await run_gsm8k(http, model="m", questions=questions, max_tokens=64, concurrency=2)

    acc, rows = asyncio.run(go())
    assert acc == 2 / 3 and len(rows) == 3
