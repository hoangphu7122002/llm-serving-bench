"""Per-department usage over a sliding window in DynamoDB, shared by all gateway copies. Vendor: AWS (boto3).

One item per department and second (`usage#<dept>#<second>`, cost added with ADD, dropped by TTL); the set of
departments is one item. A snapshot reads the window's seconds of every department in batches.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from decimal import Decimal

_DEPTS = {"pk": "usage#depts"}


class DynamoUsageStore:
    def __init__(self, table=None, table_name: str = "llmep-admission", window_s: float = 60.0, **kw):
        if table is None:
            import boto3  # noqa: PLC0415

            table = boto3.resource("dynamodb", **kw).Table(table_name)
        self.table, self.window_s = table, window_s

    async def add(self, department: str, cost: float, now: float) -> None:
        def write() -> None:
            self.table.update_item(
                Key=_DEPTS, UpdateExpression="ADD depts :d", ExpressionAttributeValues={":d": {department}}
            )
            self.table.update_item(
                Key={"pk": f"usage#{department}#{int(now)}"},
                UpdateExpression="ADD cost :c SET expires_at = :ttl",
                ExpressionAttributeValues={":c": Decimal(str(cost)), ":ttl": int(now + self.window_s) + 60},
            )

        await asyncio.to_thread(write)

    async def snapshot(self, now: float) -> dict[str, float]:
        def read() -> dict[str, float]:
            depts = self.table.get_item(Key=_DEPTS, ConsistentRead=True).get("Item", {}).get("depts", set())
            first, last = int(now - self.window_s) + 1, int(now)  # seconds in (now - window, now]
            keys = [{"pk": f"usage#{d}#{s}"} for d in sorted(depts) for s in range(first, last + 1)]
            out: dict[str, float] = defaultdict(float)
            client, name = self.table.meta.client, self.table.name
            for i in range(0, len(keys), 100):
                todo = {name: {"Keys": keys[i : i + 100], "ConsistentRead": True}}
                while todo:
                    resp = client.batch_get_item(RequestItems=todo)
                    for item in resp["Responses"].get(name, []):
                        out[item["pk"].split("#")[1]] += float(item["cost"])
                    todo = resp.get("UnprocessedKeys") or {}
            return dict(out)

        return await asyncio.to_thread(read)
