# Glossary

| Term | Meaning |
|---|---|
| **Pool** | A set of identical engine replicas serving one model (or one length class of it): `llm-short`, `llm-long`, `embed`, `vlm`. One pool = one URL. |
| **Route** | model name -> pool(s). A model with a long pool is split by prompt length (>= 3000 tokens). |
| **Principal** | The caller after authentication: a department, a weight, an opt-in for SSE status events. |
| **Department** | The unit of fairness. The rate limit shares the fleet between departments. |
| **Fair share** | A department's weighted part of the fleet. Work-conserving: idle capacity is borrowed; above 3x the share it is refused. |
| **Ticket** | One request waiting for, or holding, a slot of a pool (id, pool, priority, deadline). |
| **Slot** | Permission to have one request in flight on a pool. Capacity = ready replicas x max in flight per replica. |
| **Lease** | A slot with an expiry: if the holder dies the slot is taken back. |
| **Slot ledger** | The deterministic class (`SlotLedger`) that grants slots and orders the queue; a shared store must reproduce it. |
| **Admission** | The port in front of the ledger: acquire, wait, release, cancel. |
| **Queue wait (T)** | The longest time a request waits in OUR queue (30 s), then 503 + `Retry-After`. |
| **429 / 503** | 429 = your department used its share. 503 = our capacity is full. Both carry `Retry-After`. |
| **Frame** | What the use case yields: `Rejected`, `Status`, `Data`, `Failed`. The app turns frames into HTTP / SSE. |
| **Port** | A small `Protocol` in `core/ports/` for something outside. |
| **Adapter** | The class that implements a port for a vendor or a technology. The only place a vendor SDK is imported. |
| **Composition root** | The entrypoint that picks the adapters (`apps/*/entrypoint.py`). |
| **TTFT / TPOT** | Time to first token (includes our queue wait) / mean gap between tokens. |
| **Tier** | strict 0.5 s / 30 ms, standard 1 s / 50 ms, relaxed 2 s / 100 ms. A tier holds when 90% of requests meet it. |
| **Attainment** | The share of requests that met a tier over a sliding window, measured at the gateway. |
| **Signal** | `overload` / `idle`: what an alert tells the scaler; the alert already carries the hysteresis. |
| **Batch** | An asynchronous job (file in, file out) with a durable queue, retry, and a dead-letter queue (DLQ). |
| **DLQ** | Where a task goes after its retries; a person inspects it and redrives it. |
| **Cold start** | Time for a new replica to answer (~4 min for an L4 engine); capacity is written only when it is ready. |
