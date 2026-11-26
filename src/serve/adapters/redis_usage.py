"""Per-department usage over a sliding window in Redis, shared by all gateway copies. Vendor: Redis."""

from __future__ import annotations

import uuid
from collections import defaultdict


class RedisUsageStore:
    def __init__(self, redis, window_s: float = 60.0):
        self.redis, self.window_s = redis, window_s

    @classmethod
    def from_url(cls, url: str, window_s: float = 60.0) -> RedisUsageStore:
        import redis.asyncio  # noqa: PLC0415

        return cls(redis.asyncio.Redis.from_url(url), window_s)

    async def add(self, department: str, cost: float, now: float) -> None:
        await self.redis.sadd("usage:depts", department)
        await self.redis.zadd(f"usage:{department}", {f"{uuid.uuid4().hex}:{cost}": now})
        await self.redis.expire(f"usage:{department}", int(self.window_s) * 2)

    async def snapshot(self, now: float) -> dict[str, float]:
        out: dict[str, float] = defaultdict(float)
        for raw in await self.redis.smembers("usage:depts"):
            dept = raw.decode() if isinstance(raw, bytes) else raw
            key = f"usage:{dept}"
            await self.redis.zremrangebyscore(key, "-inf", now - self.window_s)
            for member in await self.redis.zrange(key, 0, -1):
                m = member.decode() if isinstance(member, bytes) else member
                out[dept] += float(m.rsplit(":", 1)[1])
        return dict(out)
