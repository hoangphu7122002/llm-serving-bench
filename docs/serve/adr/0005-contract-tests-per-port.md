# ADR-0005: One contract test per port, run against every adapter

**Status:** accepted (2026-10-17).
**Context.** The in-memory adapters make tests and local runs easy; the Redis, SQS and S3 adapters make production
shared. If they behave differently the swap hides bugs. While building the SQS adapter the `TaskQueue.dead_letter`
port turned out to need the task body (SQS cannot read a message by its receipt): a contract test written against
both adapters finds that kind of gap before production does.
**Decision.** `tests/serve/contract/` specifies each port once as a parametrised fixture over its adapters, with the vendor
faked (fakeredis with Lua, moto). `SlotLedger` is the reference of `Admission`; the Redis Lua scripts reproduce it.
**Consequences.** A new adapter joins a fixture and passes the file. Behaviour that only a real service shows (Redis
cluster slots, real SQS visibility timing) stays out of the fakes and is checked in an integration run, not here.
