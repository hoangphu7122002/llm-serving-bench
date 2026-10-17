# 36 — Modal spike, second part: in-region probes, scale-down time (2026-10-17)

Follows [note 35](35-modal-spike-results.md). Fake engine on CPU, backup account, region us-east. Probes of S2 / S5 / S6 now run **from a Modal container in the same region** (`remote_client.py`), so the laptop limits of note 35 are gone. The run was cut short when the laptop was shut down: every app was stopped by hand, none was left running (checked: 0 apps, 0 containers). Cost ~$0.4 (backup $28.25 -> $28.65).

## 1. Results
| Probe | Result |
|---|---|
| S6 RTT in region | `GET /health` p50 **0.28 s**, p95 0.63 s; first token with an engine that answers at once (TTFT 0): p50 **0.16 s**, p95 0.75 s. So the entry path of a Modal web endpoint adds ~0.15-0.3 s per request before any engine work |
| S2 parallel streams, in region (`max_inputs`=64, max 20 containers, 30 s per level) | 100: 1005/1005 ok, TTFT p50 0.69 / p95 3.3 s, 11 containers; 300: 1999/2001, 2.5 / 3.1 s, 9; 600: 2419/2422, 5.5 / 6.7 s, 11; 1000: 2413/2420, 10.1 / 11.7 s, 15. Failure rate <= 0.3% (the laptop run showed 13%) |
| S5 spread, in region | 200 calls went to one container (200/0); from the laptop they split 159 / 41. No affinity and no control either way |
| Scale-down (`scaledown_window`) | container gone after the last request: 60 s -> **126 s**, 300 s -> **354 s**, 600 s -> **662 s**, 1200 s -> **1268 s**. So a container lives for the window plus ~55-68 s (the window is accepted up to at least 1200 s) |
| S6 repeated an hour later (normal web endpoint) | `/health` p50 **0.25 s**, first token at TTFT 0: p50 **0.49 s** (first run 0.16 s). The entry overhead is 0.16-0.5 s and varies between runs; plan for the upper end |
| Flash (`@modal.experimental.http_server`) | deploys and gets a `*.modal.direct` URL, but **my minimal variant answered 502** (curl `/health`: 502 after 17 s; the probe got 0 of 60 calls through) while the normal endpoint answered 200 in 1.5 s. Modal marks the decorator deprecated in favour of `@app.server()` (client >= 1.5.1). Under load every call got `503 {"error":"no upstreams available"}` (0 of 6255 ok at 100 streams): the container never registered as an upstream. Not measured: needs the new API and its start-up contract (health check, port) |

## 2. What it means
1. **Modal queues silently.** With more streams than `containers x max_inputs`, TTFT grows with the load (0.7 -> 10 s from 100 to 1000 streams) while Modal adds containers one after another. That queue has no priority and no deadline. The dispatcher must keep in-flight below the ready `capacity` so the wait happens in our queue (chat before batch, deadline T), not inside Modal.
2. **Entry overhead of ~0.15-0.5 s** is part of every request through a normal web endpoint. With a 1 s TTFT target for the standard tier it is 15-30% of the budget. The capacity edges of note 30 (225 / 640 / 1200 users) were measured inside the container and are upper bounds through Modal; S7 (real engine behind the wrapper) is the way to get the through-Modal numbers. Flash / `@app.server()` is the candidate to cut it and still has to be measured.
3. **Idle cost.** A container stays about `scaledown_window` + 1 min after the last request. For the VLM (stop after 10 min idle) set the window to ~540 s so the container is gone at ~10 min (window + ~60 s). For the LLM pools keep `min_containers` >= 1 in working hours (cold start ~4 min, note 35).
4. Prefix-aware routing stays off on Modal (no replica choice, unequal spread).

## 3. Still not measured
- S7: real SGLang behind the wrapper, TTFT / TPOT overhead and the edge through Modal (~$0.4, GPU).
- Flash / `@app.server()`: RTT, load and whether it cuts the entry overhead (the old decorator failed with 502 here).
- S6 with a proxy-auth token (created in the Modal dashboard) and RTT from AWS.
- A batch of repeats: one run each, in one hour of the evening; Modal's latency may vary by time of day.
