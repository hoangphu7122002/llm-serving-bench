# Structure of the serving endpoint (`src/serve`, llm-endpoint)

Three layers, one rule: dependencies point inward. Looking at a path tells you whether a file can change without
a network, a GPU or a vendor account.

```
llm-serving-bench/                 (only the serving endpoint's parts; the whole repo: docs/reference/structure.md)
├── docs/serve/                    AGENTS.md (rules) · GLOSSARY.md · structure.md (this) · adr/NNNN-*.md
│                                  figures/ (serve-*-{color,bw}.png; src/make_aws_figs.py draws them)
├── configs/serve/example.yaml     operator config of the gateway (keys, routes, pools; no defaults in code)
├── configs/serve/scaler.example.yaml   operator config of the scaler (pools, min/max, schedule)
├── configs/serve/batch.example.yaml    operator config of the Batch API and workers (state, SQS, S3, keys)
├── configs/serve/prometheus/      rules.yml (PoolOverload / PoolIdle) + rules_test.yml · alertmanager.yml · prometheus.yml
├── configs/serve/compose/         the stack's configs (gateway, scaler, batch, short-`for:` rules, Prometheus, Alertmanager)
├── configs/serve/modal/           templates of the laptop + Modal run (gateway, scaler, batch) and its Prometheus / Alertmanager
├── configs/serve/serverless/      the serverless stack on a laptop (DynamoDB Local + LocalStack)
├── docker/Dockerfile.serve        one image for every app; the command picks which; context = repo root
│                                  (+ Dockerfile.serve.dockerignore: only src/serve and configs/serve go in)
├── docker/compose.serve.yml       `make serve-integration`: Redis + LocalStack · `make serve-stack` (profile stack): the whole endpoint
├── docker/compose.serve-serverless.yml   the serverless design on a laptop (scripts/serve/serverless_smoke.py)
├── docker/serve.mk                the serve-* make targets (included by the root Makefile)
├── scripts/serve/modal_stack.py   `make serve-modal-up`: Redis, LocalStack, Prometheus in Docker, the apps on the host, pool on Modal
├── scripts/serve/modal_check.py   cases A-H against the real pool (needs `make serve-modal-up`)
├── scripts/serve/smoke.py         end to end on the stack: chat, embeddings, batch, overload -> scaler (`make serve-e2e`)
├── src/ops/serve/modal/           pool.py (one SGLang L4 pool, scaler-driven) · down.py (stop every llmep-* app)
├── src/ops/serve/aws/             build.py (Lambda zips -> <repo>/build/aws) · lambda/ (run scripts) · terraform/
├── src/serve/                     PYTHONPATH=src; imports are absolute: serve.core · serve.adapters · serve.apps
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
├── tests/serve/                   `make serve-test` (.venv-serve); the root pytest skips it unless SERVE_TESTS=1
│   ├── unit/{core,adapters,apps}/ pure and fast (no network, no vendor)
│   ├── contract/                  one spec per port, run against EVERY adapter: Admission (memory, redis) ·
│   │                              UsageStore · BatchStore (memory, redis) · TaskQueue (memory, SQS) · BlobStore (memory, S3); vendors are faked
│   │                              (fakeredis, moto) and, with `make serve-integration`, real (Redis, LocalStack)
│   ├── conftest.py                dummy AWS credentials: a test never reaches a real account
│   ├── fakes/                     fake_clock.py · fake_gateway.py · batch_env.py · integration.py (on sys.path via conftest.py)
│   └── test_architecture.py       enforces the layers and proves the checker rejects violations
└── src/serve/README.md            what it is + the make commands
```

## Pictures
`docs/serve/figures/serve-<name>-{color,bw}.png`, drawn by `docs/serve/figures/src/make_aws_figs.py`
(`make serve-figs`; style kit `aws_kit.py` + icons next to it). Red dashed "not built" = code or config only.

| Figure | Caption |
|---|---|
| [aws](figures/serve-aws-color.png) | the AWS serverless endpoint (Terraform, 55 `llmep-*` resources) and the Modal pool |
| [stack](figures/serve-stack-color.png) | the containers: `make serve-stack` (fake engine) and `make serve-modal-up` (Modal) |
| [chat](figures/serve-chat-color.png) | one request through `GatewayService`: refusals, queue gate, stream relay, telemetry |
| [batch](figures/serve-batch-color.png) | batch lifecycle on AWS: upload, tasks, worker, retries + DLQ, sweeper |
| [scaling](figures/serve-scaling-color.png) | Prometheus alerts -> scaler (containers); EventBridge tick -> scaler Lambda (AWS) |
| [deploy](figures/serve-deploy-color.png) | the four ways to start it and what runs where |
| [trust](figures/serve-trust-color.png) | keys, tokens, IAM roles, private bucket, where the secrets live |
| [ports](figures/serve-ports-color.png) | ports and their adapters per deployment |

## Layer rules (enforced)
```
core  ◄──  adapters  ◄──  apps
```
| Layer | May import | Must not import |
|---|---|---|
| `serve.core` | standard library, `serve.core` | any third-party library, `serve.adapters`, `serve.apps` |
| `serve.adapters` | `serve.core`, any library (vendor SDKs live here) | `serve.apps` |
| `serve.apps` | `serve.core`, `serve.adapters`, web / config libraries | vendor SDKs (`modal`, `boto3`, `redis`, ...) |

The root `tests/test_architecture.py` adds: the benchmark (`cli`, `measure`, `predict`, ...) never imports `serve`,
`serve` never imports `cli` or `ops`; `src/ops/serve` (deploy code) may import `serve`.

## One request through the code
```
apps/gateway/app.py  POST /v1/chat/completions  (Bearer key, X-Priority)
  └─ core/gateway/service.py  GatewayService.handle
       KeyStore.lookup ─► Router.pool_for ─► FairShareLimiter.decide ─► QueueGate.enter / wait_slice
       ─► StreamRelay.run ─► Upstream.stream (adapters/http_upstream) ─► frames ─► Telemetry.record
```

## Contract tests
A port is specified once, in `tests/serve/contract/`, and every adapter must pass the same cases. `SlotLedger` is the reference
for `Admission`: the in-memory adapter wraps it and the Redis adapter reproduces it in Lua. A new adapter for a port
is accepted when it joins the parametrised fixture of that port and the whole file passes.

## Adding a vendor
1. Find the port in `core/ports/` it implements (or add a small one, with an ADR if it changes the design).
2. Write `adapters/<vendor>_<thing>.py`; import the SDK there and nowhere else; inject a fake in its unit test.
3. Change one line in the app's `entrypoint.py`. `core/` does not change.
