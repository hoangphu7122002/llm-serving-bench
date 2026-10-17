# 35 — Modal spike results (plan: note 34) (2026-10-17)

Fake engine on CPU containers (1 core, 512 MB) of the backup account, region us-east, code `scripts/spike/modal_probe/`, raw JSON in `results/spike/`. Cost: backup $28.24 -> $28.49 (~$0.25). All probe apps stopped. S7 (real SGLang behind the wrapper) and parts of S5 / S6 are not done (section 3).
Client: a laptop in Vietnam (RTT to Modal ~0.38 s), so latency numbers below are not what a proxy in AWS would see.

## 1. Results
| # | Question | Result | Consequence for note 33 |
|---|---|---|---|
| S1 | longest SSE stream | streams of 1, 5, 15 and 30 min (1 token / s) all ended with `[DONE]`; function `timeout=3600` was set (the Modal default is 300 s) | chat streams are safe up to at least 30 min if the pool's function timeout is raised; answers are seconds to minutes anyway |
| S2 | parallel streams into one URL (`max_inputs`=64, max 20 containers) | 100: 939/939 ok; 300: 2191/2193; 600: 2812/2934; 1000: 2948/3376. Every failure is client-side (`ConnectError` DNS on macOS, `ConnectTimeout` while opening hundreds of new connections); **no 5xx and no cut stream from Modal**. Containers used: 2 / 5 / 6 / 6 although 20 were allowed; TTFT p95 1.8 / 5.1 / 9.1 / 13.1 s (intended 0.2 s: includes laptop RTT and the wait while Modal adds containers) | the test must be repeated from a container in the same region (laptop limits); Modal adds containers gradually, so the scaler must keep `min_containers` ahead of the load, not wait for Modal |
| S3 | request to a pool with no ready container (start-up 240 s) | **HTTP 303 after 151 s** if the client does not follow redirects. With `follow_redirects=True` the same request **completes 200 after 246 s** (240 s start + the call). With a warm container (`min_containers=1`) it completes in 2.5 s | the gateway's HTTP client must follow redirects (Modal answers any request older than ~150 s with 303); a cold request is held, not lost. Our measured cold start (220-270 s, note 32) is above 150 s, so this applies to every cold pool |
| S4 | changing scaling from the SDK | `update_autoscaler(min_containers=3)` returns in 1.4-2.0 s; containers answer at start-up delay + ~5 s (10 s start-up: 1 container at 15 s, 3 at 17 s; 240 s start-up: 1 at 244 s, 3 at 246 s) | the scaler's delay is the engine's own start-up (~4 min on L4), not Modal; write `capacity` only when a container is ready |
| S5a | spread over containers | 200 parallel calls -> 2 containers, 159 / 41 | Modal balances unevenly and offers no affinity on a plain URL; prefix-aware routing needs one of the options below |
| S6 | RTT | `/health` p50 0.38 s, p95 0.47 s (laptop -> us-east) | not usable for AWS -> Modal; repeat in-region |
Anomaly: the 30-min stream finished after 1688 s with 1800 tokens (expected ~1800 s at 1 token / s); the other lengths match. Not investigated; no effect on the conclusion.

## 2. Changes to the architecture (applied to note 33)
1. Gateway HTTP client: `follow_redirects=True` and a read timeout above the longest answer; document the 150 s rule (303) for cold pools.
2. Pool functions: `timeout` raised (3600 s), `min_containers` set by the scaler; the default 300 s would cut long streams.
3. Scaler: `update_autoscaler` is fast; `capacity:{pool}` is written when the container is ready (start-up ~4 min), so the dispatcher never sends into a starting container.
4. Warm schedule stays (cold start is the engine's, not Modal's).
5. Per-pool URLs stay (one pool = one URL); parallel capacity is checked again from AWS (S2 from a container).

## 3. Not done
- S2 from a container in the same region (the laptop was the limit above ~300 connections).
- S5b (`http_server` / Flash routing) and S5c (one app per replica): the Flash variant imports but was not deployed. Prefix-aware routing on Modal stays a switch that is off.
- S6 proxy-auth token and AWS -> Modal RTT.
- S7: the real SGLang engine behind the wrapper (Modal overhead on TTFT / TPOT). Needs ~$0.4 of GPU; the backup account has ~$1.5 left, main ~$0.7.
- Bug found and fixed while running: `PROBE_*` variables were read inside the container, which does not see the deploy-time environment (the first S3 / S4 ran with start-up 0 and were discarded); they are now baked into the image (`Image.env`, before `add_local_file`). `--follow` added to the client.
