# 33 — System design v2: a stateless OpenAI-style proxy with a shared queue, a Batch API and event-driven scaling (2026-10-16)

Decided with the owner in a discussion after note 30. Extends [note 30](30-system-design-v1.md) (policies, measured numbers, client contract stay valid) and replaces its gateway / controller / queue sections. Diagrams of v1 are in [note 31](31-system-design-diagrams.md).

## 1. Goal and constraints
- Demo for the company: a stateless, OpenAI-style API in front of the model pools, built from **existing open-source tools in Docker Compose plus Modal for the GPUs**, with as little own code as possible.
- GPU = Modal free credit only. AWS (if used) runs software only (CPU). Dev is local: Docker Compose + LocalStack; moving to AWS must be a config change.
- The demo has the full feature set of a production system. The GPU runs of notes 16-29 only measure limits (users per GPU, edges); they do not decide which features exist. A feature that did not pay off on our trace (prefix-aware routing, 18i) stays as a switch, marked "measured: no gain on this trace".

## 2. Architecture
```
 clients (SDK OpenAI)  base_url = https://api.<domain>/v1   Authorization: Bearer <department key>
        │
   ALB / Nginx ──► GATEWAY (N copies, stateless: LiteLLM + small hook)    BATCH API (stateless)
                    1 auth key -> department                               /v1/files /v1/batches
                    2 rate limit (Redis counters)                          S3 + Postgres + SQS
                    3 classify: model, prompt length, priority             BATCH WORKERS -> call the gateway
                    4 enqueue ticket in Redis                               with priority = batch
                    5 wait <= T = 30 s (SSE status: queued)
                    6 slot granted -> call the pool, relay SSE
                    7 measure TTFT / TPOT / queue wait
   REDIS: rate-limit counters, q:{llm-long, llm-short, embed, vlm} (sorted set, chat > batch, deadline),
          inflight:{pool} with lease TTL, capacity:{pool}
   POSTGRES: keys, teams, weights, batches      SQS: batch-tasks (+ batch-dlq), events (+ events-dlq)
   Prometheus -> Alertmanager -> SCALER (idempotent, cooldown) -> ScalerBackend: Modal | Aws | K8s
   Grafana (SLO attainment per tier and class), OpenTelemetry + Tempo (traces)
        │ HTTPS + token (one URL per pool; Modal balances inside a URL)
   Modal (L4): LLM-long, LLM-short (SGLang) | Embedding (vLLM/SGLang) | VLM (vLLM, on demand) | Volume: weights
```
- **Own code is three small pieces**: the gateway hook (enqueue, wait, relay, measure), the scaler, the Modal apps. Everything else is a standard tool.
- Gateway is **stateless**: a gateway that dies loses only the connections it holds; clients retry. State lives in Redis (soft, rebuildable), Postgres (configuration), SQS and S3 (batch only).

## 3. Queues
| Path | Kind | Queues | If it fails |
|---|---|---|---|
| Chat / embedding / VLM (synchronous) | Redis sorted set, shared by all gateways, 2 priorities | 4: `llm-long`, `llm-short`, `embed`, `vlm` | wait over T -> 503 + `Retry-After`; client retries; no DLQ, no replay (the consumer is the client connection) |
| Batch API (asynchronous) | SQS, durable | `batch-tasks` + `batch-dlq` | retry with backoff and jitter up to N = 3-5, then DLQ; alert when DLQ depth > 0; redrive after the cause is fixed |
| Events (usage, SLO, audit) | SQS, off the request path | `events` + `events-dlq` | DLQ and redrive |
- No Kafka: SQS is enough and LocalStack runs it, so the same code runs on AWS.
- Why a shared queue and not one in memory per gateway: with N gateways the order, priority and fairness would only hold per gateway; the queue depth and the age of the oldest ticket are also the scaling signal.
- Chat never uses a durable queue: it adds latency and a redelivery would answer twice.

## 4. Dispatcher (slot control)
The dispatcher does not call Modal. It grants permission to call and counts slots, so N gateways cannot send more than the pool can take.
```
 capacity:{pool} = containers x max_inputs   (written by the scaler)
 ACQUIRE (Lua, atomic): inflight < capacity ? inflight++ -> go : ZADD ticket -> wait
 call the Modal URL directly, relay SSE
 RELEASE: inflight--, pop the first ticket (chat before batch), notify its gateway (pub/sub)
 wait over T -> remove ticket -> 503;  gateway dies -> lease TTL frees the slot
```
- Implemented as a few Lua scripts called by the gateways, not as a separate process. A service is added only if fair share per department needs it.
- Containers still starting (cold start ~4 min, note 32) are not in `capacity` (the scaler writes it when the container answers, note 35), so requests wait in the queue instead of piling onto Modal.

## 5. Batch API (OpenAI style)
- `POST /v1/files` (jsonl), `POST /v1/batches`, `GET /v1/batches/{id}`, `GET /v1/files/{id}/content`. Window 24 h. States: `validating -> in_progress -> finalizing -> completed | failed | expired | cancelled`, with `request_counts`.
- Flow: Batch API validates and writes input to S3 and state to Postgres, splits into tasks on `batch-tasks`. Workers pull, **call the gateway with `priority = batch`** (so batch only uses spare capacity and never pushes chat out), write output / errors to S3.
- At-least-once with ack after the work; tasks idempotent by `custom_id` + `task_id`. Transient errors (429 / 503 / timeout) retry; permanent errors (400, prompt too long) go to `errors.jsonl` at once. Over N tries -> DLQ -> task `failed`.
- Scope of v1: `/v1/chat/completions` and `/v1/embeddings` inside a batch; VLM later. Bulk indexing by the borrowed GPU is a batch of type embeddings.

## 6. Event-driven scaling
- Signals: queue depth and age of the oldest ticket (Redis), in-flight versus capacity, SQS `batch-tasks` depth, health. Rules in Prometheus (`for:` gives hysteresis) -> Alertmanager webhook -> scaler -> `ScalerBackend`.
- Rules come from note 30 (#3): up when in-flight > 70% of the edge for 60 s or queue wait p50 > 5 s; down after 10 min quiet with drain <= 120 s; VLM starts on the first image and stops after 10 min idle (borrow / return the GPU).
- Three layers: (1) Modal's own autoscaling (`target_inputs`, `scaledown_window`), (2) the scaler sets `min_containers` / `max_containers` and writes `capacity`, (3) a schedule warms pools before peak hours and before the demo.
- Cold start is ~4 min, so a reactive rule is late: low thresholds, one warm replica, a schedule. The scaler is idempotent (a repeated alert never scales twice) and scales down slower than up.

## 7. Client contract
- Public address: one base URL; the pool is chosen by model name (`qwen3-4b`, `qwen3-embedding-0.6b`, `qwen3-vl-4b`); long / short is the gateway's decision.
- Fields: `priority` (`chat` default, `batch`), `Idempotency-Key`. Signals: 429 + `Retry-After` (your quota), 503 + `Retry-After` (our capacity), SSE `status: queued | starting` (opt-in per key; note 30 section 4).
- Internal addresses (Modal URLs, Redis, SQS) are never visible to clients; moving a pool from Modal to AWS changes only the four internal URLs.

## 8. Feature set (all present in the demo)
| Feature | Evidence |
|---|---|
| Auth, rate limit, fair share, 429 / 503 | policy; 18n (reject at once is worse) |
| Shared queue with deadline, priority chat > batch, SSE status | 18n |
| Length-aware routing long / short (threshold 3000) | measured: ~2.8x over 1 GPU at 2 GPUs (note 16) |
| Least-loaded inside a group | measured |
| Prefix-aware / session-sticky routing (switch, default off) | 4 x L4 (2 long + 2 short) at U=1500, 1 seed: 0.834 vs 0.838, no gain on this trace (18i); simulation: hit 14 -> 39% (note 20); may pay on a corpus with a large shared prefix |
| Event-driven scaling, warm replica, N+1 | cold start measured (note 32) |
| Embedding shares a GPU / borrows one; VLM on demand | notes 28, 29 |
| Batch API with DLQ and redrive | design only |
| KV offload to host RAM / shared KV pool | simulation only (note 20); future |
| Health, retry, circuit breaker, rolling update, metrics, traces | design only |

## 9. Tools and what is own code
| Need | Tool |
|---|---|
| Gateway: keys, teams, limits, retry, relay | LiteLLM proxy (its priority queue is beta: to verify) |
| Shared queue, slots, counters | Redis + Lua |
| Config, batch state | Postgres |
| Durable queues, DLQ | SQS (LocalStack locally) |
| Files | S3 (LocalStack / MinIO) |
| Metrics, alerts, dashboards, traces | Prometheus, Alertmanager, Grafana, OpenTelemetry, Tempo |
| GPU pools | Modal (`web_server`, `@modal.concurrent`, `min_containers`) |
| Own code | gateway hook, scaler, Modal apps, Batch API + workers, redrive script |

## 10. Compared with the reference systems
| System | Takes | Does not fit this project |
|---|---|---|
| NVIDIA Dynamo | router + planner idea; KV-aware routing | prefill / decode split and KV transfer (PD collapsed on L4: 18k), needs a cluster |
| Ray Serve LLM | per-model autoscaling on queue length, OpenAI ingress | needs a Ray cluster; no fair share, queue deadline or SLO measure |
| vLLM production-stack, llm-d / Gateway API Inference Extension | router in front of replicas, flow control with priority | Kubernetes; chooses by KV load |
| LiteLLM, Envoy AI Gateway | auth, limits, relay, metrics | no queue with deadline, no fair share, no SLO attainment: the three gaps filled by own code |
Sources: NVIDIA Dynamo architecture docs, Ray Serve LLM docs, Modal examples, LiteLLM docs (read 2026-10-16). Class names and versions change between releases: pin versions.

## 11. Not verified (spike before building much; results in [note 35](35-modal-spike-results.md))
Spike 2026-10-17: SSE streams of 30 min work (items 1); a cold request is held and completes if the client follows the 303 sent after ~150 s (item 2); `min_containers` changes take effect at once, the delay is the engine start-up (item 3); a plain URL gives no replica choice (item 4). Items 5 and 6 are still open. S7 ([note 38](38-s7-results.md)): the real engine through Modal has the same TPOT and +0.13 s TTFT (same region) to +0.5 s (cross region); pin the GPU region.
1. Modal web endpoint: longest SSE stream, request timeout, hundreds of parallel connections to one URL.
2. What the client sees when a request arrives at a container that is still starting.
3. How fast `min_containers` can be changed from the SDK.
4. Whether a replica can be chosen on Modal (needed only for prefix-aware routing): `http_server` experimental, one app per replica, or the engine's own router.
5. LiteLLM: priority queue (beta), whether a hook can wait on a Redis ticket and send SSE status frames, metric names.
6. Which LocalStack services are free (SQS, S3, Secrets Manager; ECS / ELB are likely paid: check).

## 12. Build order
1. Docker Compose: LiteLLM + Redis + Postgres + Prometheus + Alertmanager + Grafana + FakeEngine (no GPU, no cost). Load test with the trace mix: queue, fairness, 429 / 503, attainment.
2. Verify the gaps of section 11 one by one; own code only where a tool falls short.
3. Scaler + `ScalerBackend` (Fake, Modal), LocalStack for SQS / S3.
4. Batch API + workers + DLQ redrive.
5. Modal spike, then real pools through the gateway; measure through it and compare with the 225 / 640 / 1200 edges.
6. Software on AWS (CPU) for the demo; `AwsBackend` and region B only described.
