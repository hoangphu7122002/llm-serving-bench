# 42 — AWS serverless endpoint: results of the real-pool cases (2026-10-23)

Written for: the report reader. Status: logic works end to end on AWS; three gates are NOT met. No pass is claimed.

## What ran

The AWS stack (Lambda Function URLs, SQS, DynamoDB, EventBridge scaler) in front of the Modal pool `llmep-llm-short` (L4, 8 slots per replica, at most 4 replicas), driven by `endpoint/scripts/modal_check.py` through the Function URLs. Quota: Lambda concurrent executions raised from 10 to 1000 (confirmed).

| Case | Run | Result |
|---|---|---|
| A cold start | before #211 | PASS: first chat 200 after 28 s |
| D idle to floor | before #211 | PASS |
| B overload 1 to 2 | after #211 | FAIL (gate): capacity 8 to 16 as designed, 200s 71% of 193 (gate 80%) |
| H batch + chat | after #211 | FAIL (gate): 194 of 200 done in the 1800 s limit, 0 failed; chat 200s 100% of 258 |
| D idle to floor | after #211 | FAIL (invariant): capacity reached 0, but 2 samples showed capacity 8 above ready 0 x 8 |

## Why the gates failed

- **B:** the Lambda gateway has `queue_timeout_s 0` (no queue). While capacity was still 8, extra callers got 503 at once. The scale-up itself worked.
- **H:** slow, not wrong. Worker concurrency is 2 and 8 slots are reserved for chat. The batch did not hurt chat (100% 200s).
  > **Correction (2026-11-01, Step 199):** the deployed gateway configuration (Lambda layer `llmep-config-gateway` version 3, created 2026-10-22 01:51 UTC, before this run and still attached) has `batch_reserve: 1` with `max_in_flight: 8` per replica. So 1 of the 8 slots is kept for chat, not 8. Report Ch8 says the same.
- **D:** capacity follows the last replica leaving by 1 to 2 scaler ticks. PR #218 gives the check a 2-sample grace and prints the lag as a number.
- **First capacity ~5 min after a fresh pool deploy:** the deploy invalidated the memory snapshot, so the full cold start took about 291 s. The gateway waits `cold_start_timeout_s` 90 s, then answers 503.

## Scaler timeline (CloudWatch, after #211)

0 to 1 replica within 17 s of the first refusals, then 1 to 2 to 3 under load, back to 0 when idle. Each Modal `set_replicas` took 0.5 to 0.7 s. No timeout, no throttle, no 502 with zero containers.

## Faults found on the way

1. Account limit of 10 concurrent Lambda executions: throttles in gateway, worker and batch-api (fixed by the quota).
2. Stale scaler memory in DynamoDB: after the pool was stopped, the scaler believed a replica was already requested and never scaled up. Fixed in #211 (target re-asserted every 60 s while ready is below target).

## Known limits

- The numbers come from one pool deploy per run; no repeats, so no variance.
- A rerun with a warm snapshot is possible only with spare budget at the end of the project.
