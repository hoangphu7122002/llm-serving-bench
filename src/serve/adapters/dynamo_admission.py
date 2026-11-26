"""Slots of every pool, one DynamoDB item per pool, shared by all gateway copies. Vendor: AWS (boto3).

Serverless variant of the Admission port: no waiting queue. `acquire` either takes a slot now or says False;
`wait` re-tries for at most `timeout_s` (the gateway sets the queue wait to ~0, so a full pool answers 503 at
once and the caller retries). Chat before batch comes from `batch_reserve`: a batch ticket needs a free slot
beyond that reserve. Arrival order and priority among waiters are NOT kept; the queue cases of the Admission
contract do not apply, the slot cases do (tests/contract/test_dynamo_admission.py).

One item per pool: {pk: "pool#<pool>", capacity, version, leases: {ticket id: expiry}}. Every change is a
compare-and-set on `version`, so concurrent copies never grant more than `capacity`. A refusal is counted per
minute (`refused_since`): with no queue and no replica there is no load to see, so the scaler needs it.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

from serve.core.admission.stats import PoolStats
from serve.core.admission.ticket import Priority, Ticket
from serve.core.ports import Clock

_RETRIES = 12


class DynamoAdmission:
    def __init__(
        self,
        clock: Clock,
        table=None,
        table_name: str = "llmep-admission",
        lease_ttl_s: float = 120.0,
        batch_reserve: int = 0,
        poll_s: float = 0.25,
        **resource_kwargs,
    ):
        if table is None:
            import boto3  # noqa: PLC0415

            table = boto3.resource("dynamodb", **resource_kwargs).Table(table_name)
        self.table, self.clock = table, clock
        self.lease_ttl_s, self.batch_reserve, self.poll_s = lease_ttl_s, batch_reserve, poll_s

    # --- storage -------------------------------------------------------------------------------------------

    @staticmethod
    def _key(pool: str) -> dict:
        return {"pk": f"pool#{pool}"}

    def _read(self, pool: str) -> dict | None:
        item = self.table.get_item(Key=self._key(pool), ConsistentRead=True).get("Item")
        if item is None:
            return None
        return {
            "capacity": int(item["capacity"]),
            "version": int(item["version"]),
            "leases": {k: float(v) for k, v in item["leases"].items()},
        }

    def _write(self, pool: str, old: dict | None, capacity: int, leases: dict[str, float]) -> bool:
        """Compare-and-set. False: another copy wrote first."""
        from botocore.exceptions import ClientError  # noqa: PLC0415

        item = {
            **self._key(pool),
            "capacity": capacity,
            "version": 1 if old is None else old["version"] + 1,
            "leases": {k: Decimal(str(v)) for k, v in leases.items()},
        }
        args = (
            {"ConditionExpression": "attribute_not_exists(pk)"}
            if old is None
            else {
                "ConditionExpression": "version = :v",
                "ExpressionAttributeValues": {":v": old["version"]},
            }
        )
        try:
            self.table.put_item(Item=item, **args)
        except ClientError as e:
            if e.response["Error"]["Code"] == "ConditionalCheckFailedException":
                return False
            raise
        return True

    def _change(self, pool: str, fn):
        """Read, `fn(capacity, live, now)` -> (new leases or None, new capacity, result), compare-and-set."""
        for _ in range(_RETRIES):
            old, now = self._read(pool), self.clock.now()
            capacity = old["capacity"] if old else 0
            live = {k: v for k, v in (old["leases"] if old else {}).items() if v > now}
            leases, new_capacity, result = fn(capacity, live, now)
            if leases is None or self._write(pool, old, new_capacity, leases):
                return result
        raise RuntimeError(f"admission: too much contention on pool {pool}")

    # --- Admission port ------------------------------------------------------------------------------------

    async def acquire(self, ticket: Ticket) -> bool:
        granted = await self._try(ticket)
        if not granted:
            await asyncio.to_thread(self._count_refusal, ticket.pool)
        return granted

    async def _try(self, ticket: Ticket) -> bool:
        def take(capacity, live, now):
            if ticket.id in live:
                return None, capacity, True
            limit = capacity - (self.batch_reserve if ticket.priority == Priority.BATCH else 0)
            if len(live) >= limit:
                return None, capacity, False
            return {**live, ticket.id: now + self.lease_ttl_s}, capacity, True

        return await asyncio.to_thread(self._change, ticket.pool, take)

    async def wait(self, ticket: Ticket, timeout_s: float) -> bool:
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout_s
        while True:
            if await self._try(ticket):
                return True
            left = end - loop.time()
            if left <= 0:
                return False
            await asyncio.sleep(min(self.poll_s, left))

    async def renew(self, ticket: Ticket) -> None:
        def extend(capacity, live, now):
            if ticket.id not in live:
                return None, capacity, None
            return {**live, ticket.id: now + self.lease_ttl_s}, capacity, None

        await asyncio.to_thread(self._change, ticket.pool, extend)

    async def release(self, ticket: Ticket) -> None:
        def drop(capacity, live, now):
            if ticket.id not in live:
                return None, capacity, None
            return {k: v for k, v in live.items() if k != ticket.id}, capacity, None

        await asyncio.to_thread(self._change, ticket.pool, drop)

    async def cancel(self, ticket: Ticket) -> None:
        await self.release(ticket)  # nobody waits in a queue: leaving is giving the slot back

    async def set_capacity(self, pool: str, slots: int) -> None:
        await asyncio.to_thread(self._change, pool, lambda capacity, live, now: (live, slots, None))

    def _count_refusal(self, pool: str) -> None:
        """One more request refused for lack of a slot, in this minute's bucket (expires by TTL)."""
        now = self.clock.now()
        self.table.update_item(
            Key={"pk": f"refused#{pool}#{int(now // 60)}"},
            UpdateExpression="ADD n :one SET expires_at = :ttl",
            ExpressionAttributeValues={":one": 1, ":ttl": int(now) + 3600},
        )

    async def refused_since(self, pool: str, window_s: float) -> int:
        """Requests refused in the last `window_s`: the scale-from-zero signal (a pool at 0 shows no load)."""

        def read() -> int:
            now, total = self.clock.now(), 0
            for minute in range(int((now - window_s) // 60), int(now // 60) + 1):
                item = self.table.get_item(Key={"pk": f"refused#{pool}#{minute}"}, ConsistentRead=True)
                total += int(item.get("Item", {}).get("n", 0))
            return total

        return await asyncio.to_thread(read)

    async def stats(self, pool: str) -> PoolStats:
        def read(capacity, live, now):
            return None, capacity, PoolStats(len(live), capacity, 0, 0.0)

        return await asyncio.to_thread(self._change, pool, read)
