"""Reading greedy continuations with top-k logprobs from an OpenAI-compatible server."""

import asyncio
import json

import httpx
import pytest

from quality.adapters.logprobs import greedy_positions


def fake_server(seen: list):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        content = [
            {
                "token": "Hel",
                "logprob": -0.1,
                "top_logprobs": [{"token": "Hel", "logprob": -0.1}, {"token": "Hi", "logprob": -2.5}],
            },
            {"token": "lo", "logprob": -0.05, "top_logprobs": [{"token": "lo", "logprob": -0.05}]},
        ]
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Hello"}, "logprobs": {"content": content}}]}
        )

    return httpx.MockTransport(handle)


def test_greedy_positions_parse_chosen_tokens_and_their_top_k():
    seen = []

    async def go():
        async with httpx.AsyncClient(transport=fake_server(seen), base_url="http://fake") as http:
            return await greedy_positions(
                http, model="m", messages=[{"role": "user", "content": "hi"}], n_tokens=2, top_k=5
            )

    positions = asyncio.run(go())
    assert [p.token for p in positions] == ["Hel", "lo"]
    assert positions[0].top == {"Hel": -0.1, "Hi": -2.5}
    req = seen[0]
    assert (req["temperature"], req["logprobs"], req["top_logprobs"], req["max_tokens"]) == (0.0, True, 5, 2)
    assert req.get("stream") is not True


def test_server_error_raises_with_the_status():
    async def go():
        t = httpx.MockTransport(lambda r: httpx.Response(500, json={"error": "x"}))
        async with httpx.AsyncClient(transport=t, base_url="http://fake") as http:
            await greedy_positions(http, model="m", messages=[], n_tokens=1, top_k=1)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(go())
