# Fact-check: Chapter 8 system figures and text against the code (CHANGELOG Step 171)

Checked on 2026-10-24 against the serving code (now `src/serve/`, `configs/serve/`, `src/ops/serve/`) in this worktree, not against note 33. "CH" = CHANGELOG. Verdict: ok = matches the source; fixed = the chapter text was changed to match; fig-note = the PNG differs from the code and the LaTeX caption says so (PNGs not regenerated).

## Figures inserted (docs/report/figures/system/*-color.png)

| Label | File | Where | Replaces |
|---|---|---|---|
| fig:ch08-sys-overview | fig-sys-overview | start of chapter, system as built | fig-ch08-architecture (removed from tex) |
| fig:ch08-sys-api | fig-sys-api | 8.2 gateway | fig-ch08-flow-request (removed from tex) |
| fig:ch08-seq-queue | fig-seq-queue | 8.2 slots and queue | new |
| fig:ch08-seq-chat | fig-seq-chat | 8.2 relay | new |
| fig:ch08-seq-vlm | fig-seq-scale-b | 8.3 VLM paragraph | new |
| fig:ch08-seq-embed | fig-seq-embed | 8.3 embedding paragraph | new |
| fig:ch08-seq-scale | fig-seq-scale-a | 8.4 scaler | new (flow-scaler kept) |
| fig:ch08-sys-batch | fig-sys-batch | 8.6 Batch API | fig-ch08-batch (removed from tex) |
| fig:ch08-seq-batch-a | fig-seq-batch-a | 8.6 | new |
| fig:ch08-seq-batch-b | fig-seq-batch-b | 8.6 retries | new |
| fig:ch08-sys-aws | fig-sys-aws | 8.7 AWS | new (fig-ch08-deployment kept: it compares both variants) |
| fig:ch08-seq-failure | fig-seq-failure | 8.9 failures | new (flow-failure kept: it also covers batch tasks) |

## Claims

| # | Claim in text or caption | Source | Verdict |
|---|---|---|---|
| 1 | No LiteLLM; own gateway | `src/serve/core/gateway/`; no LiteLLM import in `src/serve/` | ok (text already said so) |
| 2 | No Postgres; batch state in Redis or DynamoDB | `adapters/redis_batches.py`, `dynamo_batches.py` | ok |
| 3 | AWS: no load balancer, web server, container service or VPC; two Lambda Function URLs | Terraform resource list: 2 x `aws_lambda_function_url` (gateway, batch_api), no `aws_lb`, ECS or VPC resource | fixed (added) |
| 4 | AWS gateway has no queue (T = 0), 90 s wait only for an empty pool | `src/ops/serve/aws/terraform/configs/gateway.yaml.tftpl`: `queue_timeout_s: 0`, `cold_start_timeout_s: 90` | ok |
| 5 | EventBridge runs the scaler once a minute; the sweeper is also scheduled | `lambda.tf`: `aws_cloudwatch_event_rule.every_minute` for sweeper and scaler | ok |
| 6 | EC2 GPU pool on AWS is design only; scaler adapter for Auto Scaling groups exists | `adapters/aws_scaler.py`; no EC2 or ASG resource in Terraform | fixed (added) |
| 7 | Slot wake-up is a Redis list (BLPOP), no pub/sub | `adapters/redis_admission.py` lines 13, 43, 123 | fixed (added) |
| 8 | DynamoDB adapter polls every 0.25 s | `adapters/dynamo_admission.py` `poll_s = 0.25` | ok |
| 9 | SSE statuses are only `queued` and `running`, opt-in per key | `core/gateway/frames.py` line 19; `service.py` lines 83, 91; `identity/principal.py` `status_frames = False` | fixed (added) |
| 10 | Pre-first-byte failure retried once on the same pool URL | `relay.py` loop over `retries + 1` on one `pool`; `settings.py` `upstream_retries: int = 1`; pools are one URL each (`configs/serve/example.yaml`) | fixed (added "same pool URL") |
| 11 | Retry on no status, 429, 503, other 5xx; then 502 / SSE error after first byte | `relay.py` `is_retryable`, `Rejected(502)`, `Failed` | ok |
| 12 | Order in code: 401, 404, 429, then slot (503), relay (502) | `service.py` `handle` | fig-note: fig-sys-api draws fair share (429) before router (404) |
| 13 | TTFT recorded by the gateway includes the queue wait | `service.py`: `ttft = queue_wait + timing.first_s` | ok |
| 14 | Lease 120 s | `redis_admission.py` `lease_ttl_s = 120.0` | ok |
| 15 | Scale-down takes slots away before lowering replicas; no drain | `scaling/service.py` lines 186 to 188 (sync capacity, then `set_replicas` at once) | ok; drain stated as design only |
| 16 | Up rule: oldest ticket waited 5 s, or in-flight >= 70 % for 1 min | `scaling/rules.py` `up_wait_s = 5.0`; `configs/serve/prometheus/rules.yml` (max of `pool_oldest_wait_seconds` > 5) | fig-note: fig-seq-scale-a says "queue wait p50" |
| 17 | Health probe is design only | no probe of replicas in `core/gateway/`; `aws_scaler.py` counts ASG health only | ok (stated in 8.9) |
| 18 | Batch API, worker, sweeper, SQS, DLQ built | `core/batch/`, `apps/batch_api/`, `apps/batch_worker/`, `adapters/sqs_tasks.py`; `storage.tf` `tasks_dlq`; CH steps 128, 131, 150, 151 | ok |
| 19 | Batch retry: 4 attempts, backoff 2 x 2^(n-1) s capped at 60 s, full jitter | `core/batch/retry.py` (`max_attempts=4, base_s=2.0, cap_s=60.0`) | ok |
| 20 | Redrive (DLQ back to queue) design only | no such code in `src/serve/`; `storage.tf` `redrive_policy` only sends crashed messages to the DLQ | ok |
| 21 | DLQ e-mail alarm exists on AWS, not on the laptop stack | `src/ops/serve/aws/terraform/alarms.tf` (`aws_cloudwatch_metric_alarm.dlq` to SNS e-mail); no alert in `configs/serve/prometheus/` for the DLQ | fixed; differs from CH Step 171 and fig-seq-batch-b ("DLQ alert design only"); captions say so |
| 22 | Checks deployed llm-short only; llm-long and embed are routes of the example configuration | `configs/serve/modal/gateway.tmpl.yaml` (llm-short only); `configs/serve/example.yaml` routes | ok |
| 23 | VLM pool measured alone on one L4, no route in the endpoint | note 28 (350 users SGLang, 0.971 ± 0.038 three seeds); CH Step 114; no `vlm` route in `configs/serve` (only a Prometheus rule test) | ok |
| 24 | VLM start on demand, GPU borrow, status `starting` are design only | note 30 decision 6; CH Step 171 | fig-note: fig-seq-scale-b draws `starting` |
| 25 | Embedding rate guard and bulk GPU borrow not built | no guard or borrow in `src/serve/` | fixed (added) |
| 26 | Embedding sharing: kept attainment at 0.2 calls/s (3 seeds), about -0.02 at 1 call/s (1 seed) | note 26; existing 8.3 text | ok; fig-seq-embed text "about 1 call/s" is the one-seed point, the trace mix needs 0.08 to 0.4 calls/s |
| 27 | "load balancer" wording at the 90 s wait | none exists on AWS | fixed ("any proxy put in front") |

## Other chapters

grep of chapters 01 to 10, appendix and abstract for LiteLLM, Postgres, ALB, Nginx, ECS, VPC, starting, pub/sub: only Chapter 8 matched. Its LiteLLM and Postgres mentions describe note 33 and say the code departs from it (kept); "starting" occurs only as plain English (SGLang starting, a replica starting). Chapter 1 contributions (Terraform for AWS: Lambda, DynamoDB, SQS, S3) match the code.

## Not verified

- Terraform "55 resources" was not re-counted (needs `terraform plan`); kept from CH step 142.
- Modal routing of the retry to a container is Modal's behaviour; the text says only that the gateway does not choose one.
