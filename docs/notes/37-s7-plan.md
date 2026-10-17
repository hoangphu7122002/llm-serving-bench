# 37 — Plan: S7, the real engine behind a Modal web endpoint (2026-10-17)

Goal: the edges of notes 24 / 30 (225 / 640 / 1200 users) were measured inside the container. Notes 35 / 36 show that a Modal web endpoint adds an entry path of 0.16-0.5 s and that Modal queues silently. S7 measures what that costs a real engine: the **difference in TTFT and TPOT between the engine on localhost and the same engine through the Modal URL**. It is a delta, not a capacity search (a search costs ~$1+; the delta costs ~$0.3-0.4).

## Design
- App `probe-s7` (`scripts/spike/modal_probe/s7_app.py`): 1 x L4, SGLang with the best 1 x L4 config of the benchmark (FP8 + FP8 KV, chunk 256, mixed chunk, flashinfer; note 24a), `modal.web_server`, `max_containers=1`, hard stop `timeout=3000 s`. It reuses the image and Volumes of the benchmark app (the engine is the same binary, the same weights, the same compile caches).
- Probe `s7` in `client.py`: closed loop, N streams in flight for 60 s, requests with a unique head (no prefix-cache hit) and filler of the set size, `temperature 0`; per request TTFT (first content chunk) and TPOT (mean gap between chunks); per level p50 / p95 / failures.
- Mixes: 500 in / 150 out at 8, 24, 48 streams (the chat bulk); 3000 in / 150 out at 4, 12 streams (long prompts). 225 users with 310-420 s think time keep ~2 requests in flight (note 32), so 8-48 streams cover the load of 1 to 20 GPUs worth of users and show where TTFT bends.
- Two runs per level with the same prompts: **direct** (`Engine.direct`, client inside the GPU container, localhost) and **via Modal** (`remote_client.py` from a CPU container in us-east, the public URL). The table of overhead per level is saved in `results/spike/<utc>_s7.json`.
- Driver `s7_run.py`: refuses to start above $29.3 spent on the account, deploys with `min_containers=1`, waits until `/health` answers through the URL (follows the 303 of note 35), runs both probes, **always stops the app** (finally), saves the JSON.

## Budget and risk
- GPU time ~15-20 min (engine start ~4 min with warm caches, 10 level-runs of 60 s direct plus the same via Modal) = ~$0.3-0.4. The backup account has ~$1.2 left, main ~$0.7. If the engine does not start in 900 s the driver stops the app.
- Risks: the benchmark image is large (build on first deploy of this app may take minutes, billed as CPU build time, not GPU); `web_server` keeps the connection of a stream for the whole answer; the GPU may land in a region other than us-east (the direct run reports `MODAL_REGION`).

## Reading the result
- Overhead = via - direct at the same level. The standard tier allows TTFT <= 1 s at p95-mean rules of note 24; if the overhead of TTFT p95 is above ~0.3 s the edges of note 30 must be cut or the pool moved to the new Modal server API; if it is below ~0.1 s the edges stand.
- TPOT overhead should be ~0 (SSE chunks only); a rise means the entry path is throttling streams.

## Steps
1. This PR (stacked on #156: it needs `remote_client.py`): code, tests (6 pass, no Modal), plan.
2. After the merge: `uv run --with modal==1.6.1 --with httpx python scripts/spike/modal_probe/s7_run.py --account backup`, detached; results PR with note 38.
