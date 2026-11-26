"""Slots and queue of every pool in Redis, shared by all gateway copies. Vendor: Redis (and ElastiCache).

The rules are those of `core/admission/ledger.py` (SlotLedger); each operation is ONE Lua script, so it is
atomic between gateway copies. The contract tests (tests/contract) run the same cases against this adapter and
the in-memory one.

Keys per pool P:
  adm:P:cap    string  slots
  adm:P:lease  zset    id -> lease expiry
  adm:P:wait   zset    id -> priority * 1e11 + enqueued_at   (chat before batch, then arrival order)
  adm:P:dl     zset    id -> deadline
  adm:P:enq    zset    id -> enqueued_at                      (the oldest wait)
A grant pushes onto the list `adm:grant:<ticket id>`, which the waiting copy blocks on (BLPOP).
All copies need synchronised clocks (NTP): times come from the caller, not from Redis.
Single-node Redis only: the grant lists are not declared as KEYS (a cluster would need hash tags).
"""

from __future__ import annotations

from serve.core.admission.stats import PoolStats
from serve.core.admission.ticket import Ticket
from serve.core.ports import Clock

_PRELUDE = """
local P = ARGV[1]
local cap_k, lease_k, wait_k, dl_k, enq_k = 'adm:'..P..':cap', 'adm:'..P..':lease', 'adm:'..P..':wait', 'adm:'..P..':dl', 'adm:'..P..':enq'
local now = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])
local function reap()
  for _, id in ipairs(redis.call('ZRANGEBYSCORE', dl_k, '-inf', now)) do
    redis.call('ZREM', wait_k, id); redis.call('ZREM', dl_k, id); redis.call('ZREM', enq_k, id)
  end
  for _, id in ipairs(redis.call('ZRANGEBYSCORE', lease_k, '-inf', now)) do redis.call('ZREM', lease_k, id) end
end
local function grant()
  local cap = tonumber(redis.call('GET', cap_k) or '0')
  while redis.call('ZCARD', lease_k) < cap do
    local first = redis.call('ZRANGE', wait_k, 0, 0)
    if #first == 0 then break end
    local id = first[1]
    redis.call('ZREM', wait_k, id); redis.call('ZREM', dl_k, id); redis.call('ZREM', enq_k, id)
    redis.call('ZADD', lease_k, now + ttl, id)
    redis.call('LPUSH', 'adm:grant:'..id, '1'); redis.call('EXPIRE', 'adm:grant:'..id, 3600)
  end
end
"""
_ACQUIRE = (
    _PRELUDE
    + """
reap(); grant()
local id, score, deadline, enq = ARGV[4], tonumber(ARGV[5]), tonumber(ARGV[6]), tonumber(ARGV[7])
local cap = tonumber(redis.call('GET', cap_k) or '0')
if redis.call('ZCARD', lease_k) < cap and redis.call('ZCARD', wait_k) == 0 then
  redis.call('ZADD', lease_k, now + ttl, id)
  return 1
end
redis.call('ZADD', wait_k, score, id); redis.call('ZADD', dl_k, deadline, id); redis.call('ZADD', enq_k, enq, id)
return 0
"""
)
_RELEASE = (
    _PRELUDE
    + """
redis.call('ZREM', lease_k, ARGV[4]); reap(); grant(); return 1
"""
)
_CANCEL = (
    _PRELUDE
    + """
local id = ARGV[4]
redis.call('ZREM', wait_k, id); redis.call('ZREM', dl_k, id); redis.call('ZREM', enq_k, id); redis.call('ZREM', lease_k, id)
reap(); grant(); return 1
"""
)
_RENEW = (
    _PRELUDE
    + """
if redis.call('ZSCORE', lease_k, ARGV[4]) then redis.call('ZADD', lease_k, now + ttl, ARGV[4]) end
return 1
"""
)
_SET_CAPACITY = (
    _PRELUDE
    + """
redis.call('SET', cap_k, ARGV[4]); reap(); grant(); return 1
"""
)
_STATS = (
    _PRELUDE
    + """
reap(); grant()
local oldest = redis.call('ZRANGE', enq_k, 0, 0, 'WITHSCORES')
return {redis.call('ZCARD', lease_k), tonumber(redis.call('GET', cap_k) or '0'), redis.call('ZCARD', wait_k), oldest[2] or '-1'}
"""
)


class RedisAdmission:
    def __init__(self, redis, clock: Clock, lease_ttl_s: float = 120.0):
        """`redis` is a redis.asyncio.Redis (or a compatible fake)."""
        self.redis, self.clock, self.ttl = redis, clock, lease_ttl_s
        self._acquire, self._release, self._cancel = (
            redis.register_script(s) for s in (_ACQUIRE, _RELEASE, _CANCEL)
        )
        self._renew, self._set_capacity, self._stats = (
            redis.register_script(s) for s in (_RENEW, _SET_CAPACITY, _STATS)
        )

    @classmethod
    def from_url(cls, url: str, clock: Clock, lease_ttl_s: float = 120.0) -> RedisAdmission:
        import redis.asyncio  # noqa: PLC0415 (the SDK is imported here and nowhere else)

        return cls(redis.asyncio.Redis.from_url(url), clock, lease_ttl_s)

    def _args(self, pool: str, *extra) -> list:
        return [pool, self.clock.now(), self.ttl, *extra]

    async def acquire(self, t: Ticket) -> bool:
        score = int(t.priority) * 1e11 + t.enqueued_at
        return bool(await self._acquire(args=self._args(t.pool, t.id, score, t.deadline, t.enqueued_at)))

    async def wait(self, t: Ticket, timeout_s: float) -> bool:
        got = await self.redis.blpop(f"adm:grant:{t.id}", timeout=max(timeout_s, 0.001))
        return got is not None

    async def renew(self, t: Ticket) -> None:
        await self._renew(args=self._args(t.pool, t.id))

    async def release(self, t: Ticket) -> None:
        await self._release(args=self._args(t.pool, t.id))
        await self.redis.delete(f"adm:grant:{t.id}")

    async def cancel(self, t: Ticket) -> None:
        await self._cancel(args=self._args(t.pool, t.id))
        await self.redis.delete(f"adm:grant:{t.id}")

    async def set_capacity(self, pool: str, slots: int) -> None:
        await self._set_capacity(args=self._args(pool, slots))

    async def stats(self, pool: str) -> PoolStats:
        in_flight, cap, depth, oldest = await self._stats(args=self._args(pool))
        now = self.clock.now()
        return PoolStats(
            int(in_flight), int(cap), int(depth), max(0.0, now - float(oldest)) if float(oldest) >= 0 else 0.0
        )
