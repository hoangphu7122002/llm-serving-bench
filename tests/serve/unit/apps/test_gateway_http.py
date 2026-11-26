"""The HTTP face end to end: FastAPI app + core service + in-memory adapters + the fake pool."""

import asyncio
import json

import httpx
import pytest

from serve.apps.gateway.config import ConfigError, GatewayConfig
from serve.apps.gateway.entrypoint import build

RAW = {
    "queue_timeout_s": 0.3,
    "status_after_s": 0.05,
    "state": {"backend": "memory"},
    "keys": {"sk-test": {"department": "sales", "status_frames": True}, "sk-plain": {"department": "ops"}},
    "routes": {"llm": {"pool_short": "short", "pool_long": "long"}},
    "pools": {
        "short": {"url": "http://x", "max_in_flight": 4},
        "long": {"url": "http://y", "max_in_flight": 0},
    },
}
BODY = {"model": "llm", "stream": True, "max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]}


def call(path="/v1/chat/completions", key="sk-test", body=BODY, headers=None):
    app = build(GatewayConfig.from_dict(RAW), fake=True).build()

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            return await c.post(
                path, json=body, headers={"authorization": f"Bearer {key}", **(headers or {})}
            )

    return asyncio.run(go())


def test_streams_an_sse_answer():
    r = call()
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.text.count("data: ") == 3 and r.text.endswith("[DONE]\n\n")


def test_errors_are_openai_shaped_with_retry_after():
    assert call(key="bad").status_code == 401
    assert call(body={**BODY, "model": "zzz"}).status_code == 404
    long_body = {**BODY, "messages": [{"role": "user", "content": "x" * 20000}]}
    r = call(key="sk-plain", body=long_body)  # goes to the long pool, which has no slots
    assert r.status_code == 503 and "Retry-After" in r.headers and r.json()["error"]["code"] == 503


def test_opted_in_key_gets_status_events_and_an_in_stream_error_when_the_wait_ends():
    long_body = {**BODY, "messages": [{"role": "user", "content": "x" * 20000}]}
    r = call(body=long_body)
    assert r.status_code == 200 and "event: status" in r.text
    assert json.loads(r.text.split("data: ")[-2].split("\n")[0])["choices"][0]["finish_reason"] == "error"


def test_health_and_metrics():
    http = build(GatewayConfig.from_dict(RAW), fake=True)

    async def go():
        await http.startup()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=http.build()), base_url="http://t"
        ) as c:
            await c.post("/v1/chat/completions", json=BODY, headers={"authorization": "Bearer sk-test"})
            return (await c.get("/health")).json(), (await c.get("/metrics")).text

    health, metrics = asyncio.run(go())
    assert health == {"ok": True}
    assert "requests_total 1" in metrics and 'slo_attainment{pool="short",tier="standard"}' in metrics


def test_config_has_no_defaults_for_what_the_operator_must_decide():
    for missing in ("keys", "routes", "pools"):
        with pytest.raises(ConfigError):
            GatewayConfig.from_dict({k: v for k, v in RAW.items() if k != missing})
    bad = {**RAW, "routes": {"llm": {"pool_short": "nope"}}}
    with pytest.raises(ConfigError, match="not in 'pools'"):
        GatewayConfig.from_dict(bad)


def test_state_backend_has_no_default_and_redis_needs_a_url():
    no_state = {k: v for k, v in RAW.items() if k != "state"}
    with pytest.raises(ConfigError, match="state"):
        GatewayConfig.from_dict(no_state)
    with pytest.raises(ConfigError, match="redis_url"):
        GatewayConfig.from_dict({**RAW, "state": {"backend": "redis"}})
    with pytest.raises(ConfigError, match="backend"):
        GatewayConfig.from_dict({**RAW, "state": {"backend": "etcd"}})


def test_the_gateway_runs_on_the_redis_backend_with_prometheus_metrics():
    import fakeredis

    raw = {**RAW, "state": {"backend": "redis", "redis_url": "redis://unused"}, "telemetry": "prometheus"}
    http = build(GatewayConfig.from_dict(raw), fake=True, redis_client=fakeredis.FakeAsyncRedis())

    async def go():
        await http.startup()  # writes the slots of the config into Redis
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=http.build()), base_url="http://t"
        ) as c:
            r = await c.post("/v1/chat/completions", json=BODY, headers={"authorization": "Bearer sk-test"})
            return r, (await c.get("/metrics")).text

    r, metrics = asyncio.run(go())
    assert r.status_code == 200 and r.text.count("data: ") == 3
    assert 'gateway_requests_total{department="sales",pool="short",status="200"} 1.0' in metrics
    assert 'pool_in_flight{pool="short"} 0' in metrics
