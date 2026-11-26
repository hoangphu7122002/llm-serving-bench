"""DynamoScalerState against moto: saved values come back per pool, in the DynamoAdmission table."""

import asyncio

import boto3
import pytest
from fake_clock import FakeClock
from moto import mock_aws

from serve.adapters.dynamo_admission import DynamoAdmission
from serve.adapters.dynamo_scaler_state import DynamoScalerState


@pytest.fixture
def table():
    with mock_aws():
        db = boto3.resource("dynamodb", region_name="us-east-1")
        db.create_table(
            TableName="llmep-admission",
            KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        yield db.Table("llmep-admission")


def test_save_and_load_per_pool_and_empty_when_unknown(table):
    s = DynamoScalerState(table)

    async def go():
        assert await s.load("p") == {}
        await s.save("p", {"target": 2, "changed_at": 1_000_000.5, "started": 1})
        await s.save("q", {"target": 1})
        return await s.load("p"), await s.load("q")

    p, q = asyncio.run(go())
    assert p == {"target": 2, "changed_at": 1_000_000.5, "started": 1} and q == {"target": 1}


def test_a_save_replaces_the_old_values_and_leaves_the_slot_ledger_alone(table):
    s, adm = DynamoScalerState(table), DynamoAdmission(FakeClock(1.0), table=table)

    async def go():
        await adm.set_capacity("p", 3)
        await s.save("p", {"target": 2, "overload_since": 5.0})
        await s.save("p", {"target": 3})
        return await s.load("p"), (await adm.stats("p")).capacity

    assert asyncio.run(go()) == ({"target": 3}, 3)
