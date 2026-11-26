"""Scale from zero with no waiting queue: a gateway refuses at capacity 0, the scheduled scaler starts a
replica, the next look opens the slots. Everything shared goes through one DynamoDB table (moto)."""

import asyncio

import boto3
import pytest
from moto import mock_aws

from serve.adapters.dynamo_admission import DynamoAdmission
from serve.adapters.memory.scaler import InMemoryScaler
from serve.apps.scaler.config import ScalerConfig
from serve.apps.scaler.entrypoint import build_service, run_tick
from serve.core.admission.ticket import Priority, Ticket
from serve.core.ports.clock import Clock

RAW = {
    "platform": "memory",
    "state": {"backend": "dynamo", "table": "llmep-admission", "region_name": "ap-southeast-1"},
    "pools": {"llm": {"min_replicas": 0, "max_replicas": 3, "max_inflight_per_replica": 8}},
}


class Clock0(Clock):
    def __init__(self):
        self.t = 1_000_000.0

    def now(self) -> float:
        return self.t


@pytest.fixture
def aws():
    with mock_aws():
        db = boto3.resource("dynamodb", region_name="ap-southeast-1")
        db.create_table(
            TableName="llmep-admission",
            KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        yield db.Table("llmep-admission")


def test_a_refused_request_starts_the_pool_and_the_next_look_opens_the_slots(aws):
    clock, platform = Clock0(), InMemoryScaler()
    gateway = DynamoAdmission(clock, table=aws)

    def process():  # every look is a new process: a new service over the same table
        svc = build_service(ScalerConfig.from_dict(RAW), DynamoAdmission(clock, table=aws), platform)
        svc.clock = clock
        return svc

    async def go():
        t = Ticket("a", "llm", Priority.CHAT, "d", clock.now(), clock.now() + 30)
        assert not await gateway.acquire(t)  # pool at 0: refused, and counted
        out = await run_tick(ScalerConfig.from_dict(RAW), process())
        assert platform.target["llm"] == 1 and any(o.applied for o in out)
        platform.ready["llm"] = 1  # the replica answers
        clock.t += 15
        await run_tick(ScalerConfig.from_dict(RAW), process())
        return await gateway.acquire(t)

    assert asyncio.run(go())
