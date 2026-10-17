# ADR-0002: A stateless gateway with a shared admission queue; a durable queue only for batch

**Status:** accepted (2026-10-17). Design: note 33.
**Context.** Callers expect an OpenAI-style synchronous API. Modal queues silently when over-driven, without priority
or deadline (note 36), so the wait must happen in our queue.
**Decision.** Gateway copies keep no state of their own: rate-limit counters and slot ledgers sit behind the
`UsageStore` and `Admission` ports (Redis in production, in-memory for one copy). A request waits for a slot up to
T = 30 s, then 503 + `Retry-After`. Chat never uses a durable queue (a redelivery would answer twice). The Batch API
uses SQS with a DLQ, behind the `TaskQueue` port, and calls the gateway with `priority = batch`.
**Consequences.** `SlotLedger` is the specification of the dispatcher; the Redis adapter must pass the same tests.
The in-memory adapter is correct for one gateway copy only.
