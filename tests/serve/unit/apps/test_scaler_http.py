import asyncio

import httpx
import pytest

from serve.adapters.memory.admission import InMemoryAdmission
from serve.adapters.memory.scaler import InMemoryScaler
from serve.adapters.system_clock import SystemClock
from serve.apps.scaler.config import ConfigError, ScalerConfig
from serve.apps.scaler.entrypoint import build

RAW = {
    "platform": "memory",
    "state": {"backend": "memory"},
    "pools": {"llm": {"min_replicas": 1, "max_replicas": 3, "max_inflight_per_replica": 8}},
}


def alert(pool="llm", signal="overload", status="firing"):
    return {"status": status, "labels": {"pool": pool, "signal": signal}}


def post(payload, scaler=None):
    scaler = scaler or InMemoryScaler()
    scaler.ready["llm"] = 1
    http = build(ScalerConfig.from_dict(RAW), InMemoryAdmission(SystemClock()), scaler)
    app = http.build()

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            r = await c.post("/alerts", json=payload)
            return r.status_code, r.json(), (await c.get("/health")).json()

    return asyncio.run(go()), scaler


def test_webhook_applies_a_firing_alert_and_ignores_resolved_and_unknown_ones():
    # no load behind the alert: the policy holds, but the answer says why
    (code, body, health), _ = post(
        {"alerts": [alert(), alert(status="resolved"), alert(pool="nope"), alert(signal="weird")]}
    )
    assert code == 200 and health == {"ok": True}
    r = body["results"]
    assert r[0]["reason"] == "alert without load" and r[0]["applied"] is False
    assert r[1]["ignored"] == "not firing"
    assert "unknown" in r[2]["ignored"] and "unknown" in r[3]["ignored"]


def test_config_requires_what_an_operator_must_decide():
    for drop in ("platform", "pools", "state"):
        with pytest.raises(ConfigError):
            ScalerConfig.from_dict({k: v for k, v in RAW.items() if k != drop})
    bad = {**RAW, "pools": {"llm": {"min_replicas": 1, "max_replicas": 3}}}
    with pytest.raises(ConfigError, match="max_inflight_per_replica"):
        ScalerConfig.from_dict(bad)
    with pytest.raises(ConfigError, match="app/function"):
        ScalerConfig.from_dict(
            {**RAW, "platform": "modal", "pools": {"llm": {**RAW["pools"]["llm"], "target": "x"}}}
        )
    with pytest.raises(ConfigError, match="redis_url"):
        ScalerConfig.from_dict({**RAW, "state": {"backend": "redis"}})


def test_example_config_loads():
    c = ScalerConfig.from_file("configs/serve/scaler.example.yaml")
    assert c.platform == "modal" and set(c.pools) == {"llm-short", "llm-long", "embed"} and c.windows


def test_dynamo_state_needs_a_table_and_keeps_the_rest_for_the_adapter():
    with pytest.raises(ConfigError, match="state.table"):
        ScalerConfig.from_dict({**RAW, "state": {"backend": "dynamo"}})
    cfg = ScalerConfig.from_dict(
        {**RAW, "state": {"backend": "dynamo", "table": "llmep-admission", "region_name": "ap-southeast-1"}}
    )
    assert (
        cfg.dynamo == {"table": "llmep-admission", "region_name": "ap-southeast-1"} and cfg.redis_url is None
    )
