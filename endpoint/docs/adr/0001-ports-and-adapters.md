# ADR-0001: Ports and adapters; vendor SDKs only in adapters

**Status:** accepted (2026-10-17)
**Context.** GPUs run on Modal today (free credit) and on AWS later; durable queues are SQS, shared state Redis, metrics
Prometheus. The demo must move to another platform without a rewrite.
**Decision.** `core/` holds the rules and small `Protocol` ports and imports nothing outside the standard library.
Every vendor is an adapter implementing a port. A vendor SDK is imported only under `adapters/`; the architecture test
fails otherwise. Composition roots in `apps/` choose the adapters.
**Consequences.** Swapping a vendor is a new adapter and one changed line. Every adapter is tested against a fake of
its SDK. The price: ports must stay small and be designed from the rules' needs, not from one vendor's API.
