# Structure of llm-endpoint

Three layers, one rule: dependencies point inward. Looking at a path tells you whether a file can change without
a network, a GPU or a vendor account.

```
endpoint/
├── AGENTS.md · CLAUDE.md · README.md · GLOSSARY.md · Makefile · pyproject.toml
├── config/example.yaml            operator config of the gateway (keys, routes, pools; no defaults in code)
├── config/scaler.example.yaml     operator config of the scaler (pools, min/max, schedule)
├── config/batch.example.yaml      operator config of the Batch API and workers (state, SQS, S3, keys)
├── config/prometheus/             rules.yml (PoolOverload / PoolIdle) + rules_test.yml · alertmanager.yml · prometheus.yml
├── docker-compose.yml             `make integration`: Redis + LocalStack · `make stack` (profile stack): the whole endpoint
├── Dockerfile                     one image for every app; the command picks which
├── config/compose/                the stack's configs (gateway, scaler, batch, short-`for:` rules, Prometheus, Alertmanager)
├── config/modal/                  templates of the laptop + Modal run (gateway, scaler, batch) and its Prometheus / Alertmanager
├── scripts/modal_stack.py         `make modal-up`: Redis, LocalStack, Prometheus in Docker, the apps on the host, pool on Modal
├── scripts/modal_check.py         cases A-H against the real pool (needs `make modal-up`)
├── scripts/smoke.py               end to end on the stack: chat, embeddings, batch, overload -> scaler (`make e2e`)
├── deploy/modal/                  pool.py (one SGLang L4 pool, scaler-driven) · down.py (stop every llmep-* app)
├── docs/                          structure.md (this) · adr/NNNN-*.md
├── src/                           PYTHONPATH=src
│   ├── core/                      THE RULES. Standard library only. One folder per concept.
│   │   ├── errors.py              UnknownModel · UpstreamError
│   │   ├── identity/              Principal
│   │   ├── routing/               ModelRoute · Router (model -> pool, long/short by prompt length)
│   │   ├── ratelimit/             FairShareLimiter (work-conserving fair share, hard cap)
│   │   ├── admission/             Ticket · Priority · SlotLedger (slots, queue, leases, expiry)
│   │   ├── slo/                   Tier · AttainmentWindow
│   │   ├── scaling/               PoolState · ScaleRules · ScalingPolicy (overload / idle -> replicas) ·
│   │   │                          ScalerService (alerts + reconcile, cooldowns, capacity) · WarmSchedule (floor before a peak)
│   │   ├── batch/                 BatchService (files, create, get, cancel) · BatchWorker (call gateway, retry, DLQ) ·
│   │   │                          BatchFinalizer (result blobs -> output/errors files) · BatchSweeper (expire, finalize, recover) · BatchFiles · Batch · BatchLifecycle · RetryPolicy
│   │   ├── telemetry/             RequestRecord
│   │   ├── gateway/               the use case: GatewayService · QueueGate · StreamRelay · frames · settings
│   │   └── ports/                 Protocols: Clock · KeyStore · UsageStore · Admission · Upstream · Telemetry ·
│   │                              Scaler · TaskQueue · BlobStore · BatchStore · GatewayClient
│   ├── adapters/                  THE OUTSIDE. Implements ports. The only place a vendor SDK is imported.
│   │   ├── http_upstream.py       any OpenAI-compatible URL (Modal, a VM, Kubernetes): follows Modal's 303
│   │   ├── redis_admission.py     slots + queue shared by all gateway copies (Lua = SlotLedger rules)  [redis]
│   │   ├── redis_usage.py         fair-share usage window shared by all copies                         [redis]
│   │   ├── sqs_tasks.py           durable batch tasks + `<queue>-dlq`                                  [boto3]
│   │   ├── s3_blobs.py            batch files (S3, MinIO, LocalStack)                                  [boto3]
│   │   ├── redis_batches.py       batch status + counts, atomic (Lua), shared by API copies and workers  [redis]
│   │   ├── http_gateway_client.py a worker calls the gateway with a department key and X-Priority: batch
│   │   ├── modal_scaler.py        Modal: min_containers, runner count                                  [modal]
│   │   ├── aws_scaler.py          one Auto Scaling Group per pool                                      [boto3]
│   │   ├── prometheus_telemetry.py counters + TTFT / TPOT / queue-wait histograms                      [prometheus]
│   │   ├── fake_upstream.py       an engine-less pool for dev and tests
│   │   ├── system_clock.py
│   │   └── memory/                keys · usage · admission · telemetry · tasks · blobs · scaler: one process, no I/O
│   └── apps/                      THE ENTRYPOINTS. Choose adapters, start something.
│       ├── gateway/               app.py (HTTP, SSE, lifespan) · sse.py · config.py (state.backend, telemetry) ·
│       │                          entrypoint.py (composition root: memory or redis state, memory or prometheus telemetry)
│       ├── scaler/                app.py (POST /alerts = Alertmanager webhook, /state, reconcile loop) · config.py ·
│       │                          entrypoint.py (platform modal | aws | memory, state memory | redis)
│       ├── fake_engine/           an OpenAI-compatible engine with set TTFT / TPOT (the stack's pool, no GPU)
│       ├── batch_api/             app.py (OpenAI-style /v1/files, /v1/batches, cancel) · entrypoint.py
│       ├── batch_worker/          runner.py (N coroutines pulling tasks) · entrypoint.py
│       └── common/                batch_config.py · batch_wiring.py (state, queue, files chosen once for both apps)
└── tests/
    ├── unit/{core,adapters,apps}/ pure and fast (no network, no vendor)
    ├── contract/                  one spec per port, run against EVERY adapter: Admission (memory, redis) ·
    │                              UsageStore · BatchStore (memory, redis) · TaskQueue (memory, SQS) · BlobStore (memory, S3); vendors are faked
    │                              (fakeredis, moto) and, with `make integration`, real (Redis, LocalStack)
    ├── conftest.py                dummy AWS credentials: a test never reaches a real account
    ├── fakes/                     fake_clock.py
    └── test_architecture.py       enforces the layers and proves the checker rejects violations
```

## Layer rules (enforced)
```
core  ◄──  adapters  ◄──  apps
```
| Layer | May import | Must not import |
|---|---|---|
| `core` | standard library, `core` | any third-party library, `adapters`, `apps` |
| `adapters` | `core`, any library (vendor SDKs live here) | `apps` |
| `apps` | `core`, `adapters`, web / config libraries | vendor SDKs (`modal`, `boto3`, `redis`, ...) |

## One request through the code
```
apps/gateway/app.py  POST /v1/chat/completions  (Bearer key, X-Priority)
  └─ core/gateway/service.py  GatewayService.handle
       KeyStore.lookup ─► Router.pool_for ─► FairShareLimiter.decide ─► QueueGate.enter / wait_slice
       ─► StreamRelay.run ─► Upstream.stream (adapters/http_upstream) ─► frames ─► Telemetry.record
```

## Contract tests
A port is specified once, in `tests/contract/`, and every adapter must pass the same cases. `SlotLedger` is the reference
for `Admission`: the in-memory adapter wraps it and the Redis adapter reproduces it in Lua. A new adapter for a port
is accepted when it joins the parametrised fixture of that port and the whole file passes.

## Adding a vendor
1. Find the port in `core/ports/` it implements (or add a small one, with an ADR if it changes the design).
2. Write `adapters/<vendor>_<thing>.py`; import the SDK there and nowhere else; inject a fake in its unit test.
3. Change one line in the app's `entrypoint.py`. `core/` does not change.
