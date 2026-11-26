"""Batch state in Redis: one hash per batch, a set of finished task ids, Lua for the two atomic moves.
Vendor: Redis (redis-py)."""

from __future__ import annotations

import json

from serve.core.batch.lifecycle import BatchStatus
from serve.core.batch.model import Batch
from serve.core.ports.clock import Clock

_TRANSITION = """
if redis.call('HGET', KEYS[1], 'status') == ARGV[1] then
  redis.call('HSET', KEYS[1], 'status', ARGV[2], 'updated_at', ARGV[3])
  return 1
end
return 0
"""

_RECORD = """
if redis.call('SADD', KEYS[2], ARGV[1]) == 1 then
  redis.call('HINCRBY', KEYS[1], ARGV[2], 1)
  redis.call('HSET', KEYS[1], 'updated_at', ARGV[3])
end
return 1
"""

_CLAIM = """
if redis.call('HGET', KEYS[1], 'status') == ARGV[1]
   and tonumber(ARGV[2]) - tonumber(redis.call('HGET', KEYS[1], 'updated_at')) >= tonumber(ARGV[3]) then
  redis.call('HSET', KEYS[1], 'updated_at', ARGV[2])
  return 1
end
return 0
"""

_ACTIVE = "batches:active"  # ids of batches that may still change; terminal ones are dropped when listed
_TERMINAL = {BatchStatus.COMPLETED, BatchStatus.FAILED, BatchStatus.EXPIRED, BatchStatus.CANCELLED}


class RedisBatchStore:
    def __init__(self, redis, clock: Clock, ttl_s: int = 14 * 24 * 3600):
        self.r, self.clock, self.ttl_s = redis, clock, ttl_s  # a batch is kept 14 days, then Redis drops it
        self._transition = redis.register_script(_TRANSITION)
        self._record = redis.register_script(_RECORD)
        self._claim = redis.register_script(_CLAIM)

    @classmethod
    def from_url(cls, url: str, clock: Clock) -> RedisBatchStore:
        import redis.asyncio as aioredis  # noqa: PLC0415

        return cls(aioredis.Redis.from_url(url), clock)

    @staticmethod
    def _key(batch_id: str) -> str:
        return f"batch:{batch_id}"

    async def put(self, batch: Batch) -> None:
        key = self._key(batch.id)
        await self.r.delete(key, key + ":done")
        await self.r.hset(
            key,
            mapping={
                "id": batch.id, "owner": batch.owner, "input_file_id": batch.input_file_id,
                "endpoint": batch.endpoint, "status": batch.status.value, "created_at": batch.created_at,
                "expires_at": batch.expires_at, "total": batch.total, "completed": batch.completed,
                "failed": batch.failed, "output_file_id": batch.output_file_id or "",
                "error_file_id": batch.error_file_id or "", "updated_at": self.clock.now(),
                "errors": json.dumps(list(batch.errors)), "metadata": json.dumps(batch.metadata),
            },
        )  # fmt: skip
        await self.r.expire(key, self.ttl_s)
        await self.r.sadd(_ACTIVE, batch.id)

    async def get(self, batch_id: str) -> Batch | None:
        h = await self.r.hgetall(self._key(batch_id))
        if not h:
            return None
        d = {k.decode(): v.decode() for k, v in h.items()}
        return Batch(
            id=d["id"], owner=d["owner"], input_file_id=d["input_file_id"], endpoint=d["endpoint"],
            status=BatchStatus(d["status"]), created_at=float(d["created_at"]),
            expires_at=float(d["expires_at"]),
            total=int(d["total"]), completed=int(d["completed"]), failed=int(d["failed"]),
            output_file_id=d["output_file_id"] or None, error_file_id=d["error_file_id"] or None,
            errors=tuple(json.loads(d["errors"])), metadata=json.loads(d["metadata"]),
            updated_at=float(d["updated_at"]),
        )  # fmt: skip

    async def transition(self, batch_id: str, old: BatchStatus, new: BatchStatus) -> bool:
        return bool(
            await self._transition(keys=[self._key(batch_id)], args=[old.value, new.value, self.clock.now()])
        )

    async def record(self, batch_id: str, task_id: int, ok: bool) -> Batch:
        key = self._key(batch_id)
        await self._record(
            keys=[key, key + ":done"], args=[task_id, "completed" if ok else "failed", self.clock.now()]
        )
        return await self.get(batch_id)

    async def set_outputs(self, batch_id: str, output_file_id: str | None, error_file_id: str | None) -> None:
        await self.r.hset(
            self._key(batch_id),
            mapping={"output_file_id": output_file_id or "", "error_file_id": error_file_id or ""},
        )

    async def list_active(self) -> list[Batch]:
        out = []
        for raw in await self.r.smembers(_ACTIVE):
            batch = await self.get(raw.decode())
            if batch is None or batch.status in _TERMINAL:
                await self.r.srem(_ACTIVE, raw)
            else:
                out.append(batch)
        return out

    async def claim_stale(self, batch_id: str, status: BatchStatus, older_than_s: float) -> bool:
        return bool(
            await self._claim(keys=[self._key(batch_id)], args=[status.value, self.clock.now(), older_than_s])
        )
