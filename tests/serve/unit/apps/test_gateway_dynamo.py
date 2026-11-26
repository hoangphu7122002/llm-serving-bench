"""The serverless gateway: state.backend 'dynamo', no waiting queue (queue_timeout_s 0): a full pool answers
503 + Retry-After at once and the refusal is counted for the scaler. moto stands in for DynamoDB."""

import asyncio

import boto3
import httpx
import pytest
from moto import mock_aws

from serve.adapters.dynamo_admission import DynamoAdmission
from serve.apps.gateway.config import ConfigError, GatewayConfig
from serve.apps.gateway.entrypoint import build
from serve.core.ports.clock import Clock

RAW = {
    "queue_timeout_s": 0,
    "state": {"backend": "dynamo", "table": "llmep-admission", "region_name": "ap-southeast-1"},
    "keys": {"sk-test": {"department": "sales"}},
    "routes": {"llm": {"pool_short": "short", "pool_long": "long"}},
    "pools": {
        "short": {"url": "http://x", "max_in_flight": 4},
        "long": {"url": "http://y", "max_in_flight": 0},
    },
}
BODY = {"model": "llm", "stream": True, "max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]}
LONG = {**BODY, "messages": [{"role": "user", "content": "x" * 20000}]}


@pytest.fixture
def table():
    with mock_aws():
        db = boto3.resource("dynamodb", region_name="ap-southeast-1")
        db.create_table(
            TableName="llmep-admission",
            KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        yield db.Table("llmep-admission")


class Wall(Clock):
    def now(self) -> float:
        import time

        return time.time()


def test_a_slot_is_served_and_a_full_pool_is_refused_at_once_and_counted(table):
    http = build(GatewayConfig.from_dict(RAW), fake=True)

    async def go():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=http.build()), base_url="http://t"
        ) as c:
            await http.startup()  # capacity from the config: short 4, long 0
            h = {"authorization": "Bearer sk-test"}
            ok = await c.post("/v1/chat/completions", json=BODY, headers=h)
            full = await c.post("/v1/chat/completions", json=LONG, headers=h)
            return ok, full

    ok, full = asyncio.run(go())
    assert ok.status_code == 200 and ok.text.endswith("[DONE]\n\n")
    assert full.status_code == 503 and "Retry-After" in full.headers
    refused = asyncio.run(DynamoAdmission(Wall(), table=table).refused_since("long", 120))
    assert refused >= 1


def test_dynamo_state_needs_a_table():
    with pytest.raises(ConfigError, match="state.table"):
        GatewayConfig.from_dict({**RAW, "state": {"backend": "dynamo"}})
    cfg = GatewayConfig.from_dict({**RAW, "state": {**RAW["state"], "capacity_owner": "scaler"}})
    assert cfg.state.dynamo["table"] == "llmep-admission" and cfg.state.capacity_owner == "scaler"
