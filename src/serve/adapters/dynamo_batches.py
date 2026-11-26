"""Batch state in DynamoDB: one item per batch, one small item per finished task. Vendor: AWS (boto3).

Serverless replacement of RedisBatchStore. `transition` and `claim_stale` are conditional updates. `record`
is one transaction: the finished-task item (must not exist yet) and the counter bump succeed or fail
together, so a redelivered task counts as nothing. A non-terminal batch carries the attribute `active`;
`list_active` scans for it (the table holds batch jobs, not requests, so it stays small).
"""

from __future__ import annotations

import json
import random
import time
from decimal import Decimal

from serve.core.batch.lifecycle import BatchStatus
from serve.core.batch.model import Batch
from serve.core.ports.clock import Clock

_RETRIES = 12
_TERMINAL = {BatchStatus.COMPLETED, BatchStatus.FAILED, BatchStatus.EXPIRED, BatchStatus.CANCELLED}


def _num(v: float) -> Decimal:
    return Decimal(str(v))


class DynamoBatchStore:
    def __init__(
        self,
        clock: Clock,
        table=None,
        table_name: str = "llmep-batches",
        ttl_s: int = 14 * 24 * 3600,
        **resource_kwargs,
    ):
        if table is None:
            import boto3  # noqa: PLC0415

            table = boto3.resource("dynamodb", **resource_kwargs).Table(table_name)
        self.table, self.clock, self.ttl_s = table, clock, ttl_s  # a batch is kept 14 days, then TTL drops it

    @staticmethod
    def _key(batch_id: str) -> dict:
        return {"pk": f"batch#{batch_id}"}

    @staticmethod
    def _failed(e, *codes: str) -> bool:
        return e.response["Error"]["Code"] in codes

    async def put(self, batch: Batch) -> None:
        import asyncio  # noqa: PLC0415

        now = self.clock.now()
        item = {
            **self._key(batch.id),
            "id": batch.id, "owner": batch.owner, "input_file_id": batch.input_file_id,
            "endpoint": batch.endpoint, "status": batch.status.value, "created_at": _num(batch.created_at),
            "expires_at": _num(batch.expires_at), "total": batch.total, "completed": batch.completed,
            "failed": batch.failed, "output_file_id": batch.output_file_id or "",
            "error_file_id": batch.error_file_id or "", "updated_at": _num(now),
            "errors": json.dumps(list(batch.errors)), "metadata": json.dumps(batch.metadata),
            "ttl": int(now) + self.ttl_s,
        }  # fmt: skip
        if batch.status not in _TERMINAL:
            item["active"] = "1"
        await asyncio.to_thread(self.table.put_item, Item=item)

    async def get(self, batch_id: str) -> Batch | None:
        import asyncio  # noqa: PLC0415

        item = (
            await asyncio.to_thread(self.table.get_item, Key=self._key(batch_id), ConsistentRead=True)
        ).get("Item")
        return None if item is None else self._batch(item)

    @staticmethod
    def _batch(d: dict) -> Batch:
        return Batch(
            id=d["id"], owner=d["owner"], input_file_id=d["input_file_id"], endpoint=d["endpoint"],
            status=BatchStatus(d["status"]), created_at=float(d["created_at"]),
            expires_at=float(d["expires_at"]),
            total=int(d["total"]), completed=int(d["completed"]), failed=int(d["failed"]),
            output_file_id=d["output_file_id"] or None, error_file_id=d["error_file_id"] or None,
            errors=tuple(json.loads(d["errors"])), metadata=json.loads(d["metadata"]),
            updated_at=float(d["updated_at"]),
        )  # fmt: skip

    def _conditional(self, batch_id: str, **kw) -> bool:
        from botocore.exceptions import ClientError  # noqa: PLC0415

        try:
            self.table.update_item(Key=self._key(batch_id), **kw)
        except ClientError as e:
            if self._failed(e, "ConditionalCheckFailedException"):
                return False
            raise
        return True

    async def transition(self, batch_id: str, old: BatchStatus, new: BatchStatus) -> bool:
        import asyncio  # noqa: PLC0415

        update = "SET #s = :new, updated_at = :now" + (" REMOVE active" if new in _TERMINAL else "")
        return await asyncio.to_thread(
            self._conditional,
            batch_id,
            UpdateExpression=update,
            ConditionExpression="#s = :old",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={":old": old.value, ":new": new.value, ":now": _num(self.clock.now())},
        )

    async def record(self, batch_id: str, task_id: int, ok: bool) -> Batch:
        import asyncio  # noqa: PLC0415

        await asyncio.to_thread(self._record, batch_id, task_id, "completed" if ok else "failed")
        return await self.get(batch_id)

    def _record(self, batch_id: str, task_id: int, field: str) -> None:
        from botocore.exceptions import ClientError  # noqa: PLC0415

        now = self.clock.now()
        ttl = int(now) + self.ttl_s
        for attempt in range(_RETRIES):
            try:
                self.table.meta.client.transact_write_items(
                    TransactItems=[
                        {
                            "Put": {
                                "TableName": self.table.name,
                                "Item": {
                                    "pk": f"done#{batch_id}#{task_id}",
                                    "ttl": ttl,
                                },  # fmt: skip
                                "ConditionExpression": "attribute_not_exists(pk)",
                            }
                        },
                        {
                            "Update": {
                                "TableName": self.table.name,
                                "Key": {"pk": self._key(batch_id)["pk"]},
                                "UpdateExpression": f"ADD {field} :one SET updated_at = :now",
                                "ExpressionAttributeValues": {":one": 1, ":now": _num(now)},
                            }
                        },
                    ]
                )
            except ClientError as e:
                if not self._failed(e, "TransactionCanceledException"):
                    raise
                reasons = e.response.get("CancellationReasons", [])
                if reasons and reasons[0].get("Code") == "ConditionalCheckFailed":
                    return  # the done item exists: a redelivered task counts as nothing
                # else another copy touched the batch at the same moment: back off a little, try again
                time.sleep(random.uniform(0, 0.02 * (attempt + 1)))
            else:
                return
        raise RuntimeError(f"batch store: too much contention on batch {batch_id}")

    async def set_outputs(self, batch_id: str, output_file_id: str | None, error_file_id: str | None) -> None:
        import asyncio  # noqa: PLC0415

        await asyncio.to_thread(
            self.table.update_item,
            Key=self._key(batch_id),
            UpdateExpression="SET output_file_id = :o, error_file_id = :e",
            ExpressionAttributeValues={":o": output_file_id or "", ":e": error_file_id or ""},
        )

    async def list_active(self) -> list[Batch]:
        import asyncio  # noqa: PLC0415

        def scan() -> list[Batch]:
            out, args = [], {"FilterExpression": "attribute_exists(active)", "ConsistentRead": True}
            while True:
                page = self.table.scan(**args)
                out += [self._batch(i) for i in page["Items"]]
                if "LastEvaluatedKey" not in page:
                    return out
                args["ExclusiveStartKey"] = page["LastEvaluatedKey"]

        return await asyncio.to_thread(scan)

    async def claim_stale(self, batch_id: str, status: BatchStatus, older_than_s: float) -> bool:
        import asyncio  # noqa: PLC0415

        now = self.clock.now()
        return await asyncio.to_thread(
            self._conditional,
            batch_id,
            UpdateExpression="SET updated_at = :now",
            ConditionExpression="#s = :st AND updated_at <= :cutoff",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={
                ":st": status.value,
                ":now": _num(now),
                ":cutoff": _num(now - older_than_s),
            },
        )
