# 34 — Plan: Modal spike for the proxy design (note 33) (2026-10-16)

Goal: before building the gateway, check on Modal the six things note 33 section 11 left open, so the architecture is changed now if Modal does not behave as assumed. Plan only; nothing runs until this PR is merged.

## 1. Budget (read from `modal billing summary`, 2026-10-16)
| Account | Spent this month | Left of $30 |
|---|---|---|
| main | $29.25 | ~$0.75 |
| backup | $28.24 | ~$1.76 |
- Most tests need **no GPU**: a CPU container running a **fake engine** (a small ASGI server that streams SSE with set TTFT / TPOT and a set start-up delay) behaves like a pool for everything Modal controls (URL, timeouts, concurrency, scaling, cold start). CPU cost is a few cents.
- One GPU test (S7, real SGLang on 1 x L4, ~20 min, ~$0.3-0.4) checks the real engine behind the same wrapper. It is the only paid GPU step and runs last, on the account with more credit.
- Estimated total: S1-S6 ~$0.2 (CPU), S7 ~$0.4. Each step has a time cap; the run stops itself. Budget rule of the repo (`accounts.py` picks the account with credit) applies.

## 2. Tests
| # | Question (note 33 section 11) | Method | Pass / what we learn |
|---|---|---|---|
| S1 | Longest SSE stream and request timeout on a Modal web endpoint | fake engine streams 1 token / s for 1, 5, 15, 30 min; client records when and how the stream ends (status, error, reset) | stream survives >= 5 min -> chat is fine; a hard cap X -> gateway must keep requests under X (max_tokens) and report `finish_reason: length` |
| S2 | Hundreds of parallel streams into one URL | 100, 300, 600, 1000 concurrent streams from a client (laptop, then a small CPU container in the same region), `@modal.concurrent(max_inputs=...)` set to 32 / 64 / 128; record errors, 5xx, added latency against a direct call | no errors up to the planned load -> one URL per pool is enough; otherwise more URLs per pool or a lower max_inputs |
| S3 | What the client sees when the request reaches a container that is still starting | fake engine with start-up sleep 240 s (the measured cold start, note 32); `min_containers=0`, send one request; record: held, timed out, or error, and after how long; repeat with `min_containers=1` | held until ready -> proxy only needs the `starting` signal from the scaler; error / timeout at time Y -> proxy must never send to a pool without a ready container |
| S4 | How fast scaling can be changed from the SDK | change `min_containers` / `max_containers` of a deployed function from a script; time until a container exists (CPU fake, start-up 10 s and 240 s) and until it is gone (`scaledown_window` 60 s) | gives the real delay of the scaler loop and the lag between `capacity` and the real containers |
| S5 | Can the gateway pick a replica (only for prefix-aware routing) | fake engine returns its container id; test (a) one URL: distribution of ids over 200 calls, (b) `http_server` experimental, if its docs give any affinity or routing key, (c) one deployed app per replica (several URLs) | (a) shows Modal's own balancing; (b) / (c) tell if prefix-aware needs a different layout or stays a switch that is off on Modal |
| S6 | Auth and latency | proxy-auth token vs bearer; round-trip time laptop -> Modal and (later, in AWS) AWS -> Modal; region pin | adds a number for the TTFT budget |
| S7 | Real engine behind the wrapper (GPU) | SGLang Qwen3-4B FP8 on 1 x L4 behind the same `web_server` + `concurrent(32)`; 60 concurrent chat streams of the benchmark trace through the Modal URL, compare TTFT / TPOT against a direct run of the same engine (note 24a numbers) | Modal's overhead on TTFT / TPOT; check that `max_inputs` = 32 matches the engine's good range |
Out of scope: Redis, LiteLLM, SQS, LocalStack (they run in Docker Compose on the laptop at no cost; see section 4).

## 3. What changes in the architecture, depending on the result
| Result | Change |
|---|---|
| SSE capped below the longest answer | cap `max_tokens` at the gateway and document it; or split long answers |
| One URL fails above N streams | N+1 URLs per pool and a client-side spread in the gateway |
| Cold start request errors | the dispatcher never grants a slot for a pool with `capacity` 0; the gateway sends `status: starting` itself |
| `min_containers` change is slow (> 1 min) | the scaler acts on lower thresholds and a longer warm schedule |
| No replica choice on Modal | prefix-aware routing stays off on Modal; use the engine's own router only in the AWS variant |
| Overhead on TTFT large (> 100 ms) | count it in the budget, re-check the standard-tier edges through the gateway |

## 4. Parallel work with no cost (after this PR)
- Docker Compose with LiteLLM, Redis, Postgres, Prometheus, Alertmanager, Grafana and the fake engine; checks of note 33 section 11 items 5 and 6 (LiteLLM priority queue, a hook that waits on a Redis ticket and sends `status` frames, metric names, LocalStack free services).

## 5. Files and steps
1. This PR: plan only.
2. Next PR (code, merged before any run): `scripts/spike/modal_probe/` with `app.py` (fake engine + variants of `min_containers` / `concurrent` / region), `client.py` (S1-S6 probes with time caps), and a plan YAML or small CLI to run them detached (`.spawn()`), results as light JSON in `results/spike/`. Unit tests for the fake engine and the probes (no Modal).
3. Run S1-S6 on the backup account (CPU), then S7 on the account with more credit; every step stops the app at the end.
4. Results PR: note 35 with the table above filled in, the architecture changes from section 3 applied to note 33, compute-log rows, CHANGELOG.

## 6. Open points
- API names to check in the Modal docs when writing the code (they change between releases): changing the autoscaler of a deployed function, `modal.experimental.http_server`, proxy-auth tokens.
- A laptop client measures a longer path than AWS -> Modal; S2 / S6 are repeated from a small CPU container in the same region.
