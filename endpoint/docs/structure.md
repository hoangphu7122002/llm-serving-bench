# Structure of llm-endpoint

Three layers, one rule: dependencies point inward. Looking at a path tells you whether a file can change without
a network, a GPU or a vendor account.

```
endpoint/
├── AGENTS.md · CLAUDE.md · README.md · GLOSSARY.md · Makefile · pyproject.toml
├── config/example.yaml            operator config of the gateway (keys, routes, pools; no defaults in code)
├── docs/                          structure.md (this) · adr/NNNN-*.md
├── src/                           PYTHONPATH=src
│   ├── core/                      THE RULES. Standard library only. One folder per concept.
│   │   ├── errors.py              UnknownModel · UpstreamError
│   │   ├── identity/              Principal
│   │   ├── routing/               ModelRoute · Router (model -> pool, long/short by prompt length)
│   │   ├── ratelimit/             FairShareLimiter (work-conserving fair share, hard cap)
│   │   ├── admission/             Ticket · Priority · SlotLedger (slots, queue, leases, expiry)
│   │   ├── slo/                   Tier · AttainmentWindow
│   │   ├── scaling/               PoolState · ScaleRules · ScalingPolicy (overload / idle -> replicas)
│   │   ├── batch/                 BatchLifecycle (status machine) · RetryPolicy (retry, dead-letter, permanent)
│   │   ├── telemetry/             RequestRecord
│   │   ├── gateway/               the use case: GatewayService · QueueGate · StreamRelay · frames · settings
│   │   └── ports/                 Protocols: Clock · KeyStore · UsageStore · Admission · Upstream · Telemetry ·
│   │                              Scaler · TaskQueue
│   ├── adapters/                  THE OUTSIDE. Implements ports. The only place a vendor SDK is imported.
│   │   ├── http_upstream.py       any OpenAI-compatible URL (Modal, a VM, Kubernetes): follows Modal's 303
│   │   ├── modal_scaler.py        Modal: min_containers, runner count            [vendor: modal]
│   │   ├── fake_upstream.py       an engine-less pool for dev and tests
│   │   ├── system_clock.py
│   │   ├── memory/                keys · usage · admission · telemetry · tasks · scaler: one process, no I/O
│   │   └── (planned)              redis_admission.py (Lua on the SlotLedger rules) · sqs_tasks.py · s3_blobs.py ·
│   │                              aws_scaler.py · prometheus_telemetry.py   [vendors: redis, boto3, prometheus]
│   └── apps/                      THE ENTRYPOINTS. Choose adapters, start something.
│       ├── gateway/               app.py (HTTP, SSE) · sse.py · config.py · entrypoint.py (composition root)
│       └── (planned)              scaler/ (Alertmanager webhook -> ScalingPolicy -> Scaler) · batch_api/ · batch_worker/
└── tests/
    ├── unit/{core,adapters,apps}/ pure and fast (no network, no vendor)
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

## Adding a vendor
1. Find the port in `core/ports/` it implements (or add a small one, with an ADR if it changes the design).
2. Write `adapters/<vendor>_<thing>.py`; import the SDK there and nowhere else; inject a fake in its unit test.
3. Change one line in the app's `entrypoint.py`. `core/` does not change.
