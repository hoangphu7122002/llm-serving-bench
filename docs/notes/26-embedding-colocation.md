# 26 — Embedding sidecar on the LLM's L4 (plan, nothing run, 2026-10-15)

Owner question: can a small embedding model share ONE L4 with the LLM without hurting it? Note 25 assumed it
("embedding co-located"); this measures it. Vision-language models are out of scope here.

- LLM: Qwen3-4B-Instruct-2507 FP8 + FP8 KV, SGLang, flashinfer, mixed chunk, chunked-prefill-size 256 (the 24a config).
- Sidecar: Qwen3-Embedding-0.6B (`config/models.yaml` key `qwen3-embedding-0.6b`, bf16, ~1.2 GB), a SECOND SGLang
  process on the same GPU with `--is-embedding`, endpoint `/v1/embeddings`.
- Load: the usual closed-loop validate load on the LLM (real think time, 600 s window) + an open-loop Poisson load on
  the sidecar during every level: `rate_per_s` calls, each `input_tokens` = 512 tokens of corpus text (rag documents).

## Success criteria (owner)
1. LLM standard attainment drops <= 0.02 vs the same level without the sidecar. Baseline, NOT re-measured: 24a,
   U=225, 3 seeds: **0.906 ± 0.017** → the bar is a mean >= 0.886.
2. Embedding p95 latency <= 100 ms per call (<= 512 input tokens), in every repeat.

## Plans (both DRAFT, NOT RUN; one engine start each)
| plan | session | rate | U | seeds | cap | cost (estimate) |
|---|---|---|---|---|---|---|
| `one-l4-embed-sidecar` | 25a | 0.2 calls/s (realistic) | 225 | 1, 2, 3 | 1.0 h | ~$0.9 |
| `one-l4-embed-sidecar-stress` | 25b | 20 calls/s (100x) | 225 | 1 | 0.6 h | ~$0.45 |

Realistic rate: U=225 sends ~0.57 LLM requests/s, ~30% are rag → one embedding per rag request ≈ 0.2 calls/s.
Before either run (CPU, ~1 min): `modal run scripts/vendors/modal/app.py::setup --models qwen3-embedding-0.6b`.

## How it works
- Plan param `VALIDATE_SIDECAR` (one object or a list): `{"kind": "embedding", "model": "qwen3-embedding-0.6b",
  "mem_fraction": 0.12, "rate_per_s": 0.2, "input_tokens": 512}` (+ optional `port`, `engine_args`, `limit_p95_ms`).
  Checked on the laptop by `scripts/plan_steps.py sidecar_settings`.
- `cli.run` starts each sidecar (`sglang-default` + `--is-embedding --disable-radix-cache --context-length 2048
  --mem-fraction-static <mem_fraction>`) **before** the LLM engine, waits until healthy, stops it after the LLM.
  Log: `validate/sidecar<i>.server.log`.
- Per level: `validate/levels/sidecar/<stem>.embed.json` (sidecar i > 0: `<stem>.embed<i>.json`): n, n_failed,
  p50 / p95 / p99 ms of the calls sent in the LLM's measurement window, verdict (pass = p95 <= 100 ms and <= 1% failed;
  no-data = no served call). Own folder so the level globs never pick them up.
- The report adds a "Sidecar on the same GPU" table: per level, LLM standard attainment next to the embedding p95.
- Without `VALIDATE_SIDECAR` nothing changes (every earlier plan). Dry run: the fake engine answers `/v1/embeddings`.

## Memory split (L4 ~22.5 GiB usable)
SGLang's `mem-fraction-static` = the share of TOTAL GPU memory for weights + KV pool: after its static allocation a
process leaves (1 − fraction) × total free, counted from the memory free when IT starts. Hence the order: sidecar first.
- Sidecar 0.12: leaves ~19.8 GiB free; ~1.2 GB weights + ~1 GB KV pool (~9k bf16 tokens) + ~1 GB context / runtime.
- LLM 0.75 (started second): KV ≈ 0.75 × 22.5 − ~2.5 (sidecar) − ~4.5 (weights) − ~0.5 (context) ≈ 9 GB (~120k FP8
  tokens); 0.25 × 22.5 ≈ 5.6 GiB stay free for both processes' activations and CUDA graphs.
- The plan step refuses a sidecar without the LLM's own `mem-fraction-static` in `VALIDATE_ENGINE_ARGS`, and a sum of
  fractions > 0.90.
- Started the other way round (LLM first at 0.75), the sidecar would find ~5 GB free and fail at start.

## How to read the result
- Both criteria pass at 0.2/s → co-location is safe at the realistic rate; 25b says how much headroom there is.
- LLM drops > 0.02: two causes are mixed. (a) the smaller KV pool (24a ran with SGLang's default fraction, larger
  pool; check `max_total_num_tokens` in both server.logs), (b) shared SMs (embedding prefill steals compute; shows
  first in TTFT, the strict / standard TTFT bound). If 25b drops much more than 25a, it is (b).
- Embedding p95 > 100 ms at 0.2/s: the sidecar waits behind the LLM's kernels; at 20/s it may also queue on its own
  small pool (sidecar0.server.log: `#queue-req`).

## Assumptions to verify in a 3-minute smoke start on the GPU (not verifiable offline)
- SGLang 0.5.20 serves Qwen3-Embedding-0.6B with `--is-embedding` on `/v1/embeddings` and accepts `{"model": "default",
  "input": "<text>"}`; the record step checks the flags exist (`is-embedding`, `disable-radix-cache`, `context-length`).
- The memory formula above (SGLang `profile_max_num_token`: free after weights − total × (1 − fraction)); two SGLang
  processes coexist on one GPU at 0.12 + 0.75 without OOM.

## Next (owner)
After the embedding result: a third co-located model, a rarely used vision LLM with small traffic, on the same L4.
`VALIDATE_SIDECAR` already takes a list and a `kind`; kind "vlm" is the extension point (`measure/adapters/sidecar.py`
LOADS, `scripts/plan_steps.py` SIDECAR_KINDS), not implemented yet.
