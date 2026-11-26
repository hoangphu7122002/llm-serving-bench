"""Scaler memory in DynamoDB: one item `scaler#<pool>`, so a scheduled scaler (a new process every minute)
keeps its cooldowns and hysteresis. Vendor: AWS (boto3). It can share the table of DynamoAdmission: the
keys do not overlap."""

from __future__ import annotations

import asyncio
from decimal import Decimal


class DynamoScalerState:
    def __init__(self, table=None, table_name: str = "llmep-admission", **resource_kwargs):
        if table is None:
            import boto3  # noqa: PLC0415

            table = boto3.resource("dynamodb", **resource_kwargs).Table(table_name)
        self.table = table

    @staticmethod
    def _key(pool: str) -> dict:
        return {"pk": f"scaler#{pool}"}

    async def load(self, pool: str) -> dict[str, float]:
        item = (await asyncio.to_thread(self.table.get_item, Key=self._key(pool), ConsistentRead=True)).get(
            "Item", {}
        )
        return {k: float(v) for k, v in item.items() if k != "pk"}

    async def save(self, pool: str, state: dict[str, float]) -> None:
        item = {**self._key(pool), **{k: Decimal(str(v)) for k, v in state.items()}}
        await asyncio.to_thread(self.table.put_item, Item=item)
