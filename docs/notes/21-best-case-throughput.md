# 21 — Best-case throughput on one L4 (short prompts, no think time)

*2026-10-13 · code + unit tests; run 2026-10-13 as session 20a on Lightning (results at the end). Plan `config/plans/best-case-l4.yaml`.
Code: `src/measure/domain/best_case.py`, `src/measure/adapters/best_case.py`, `src/cli/best_case.py`, `scripts/steps/best-case.sh`.*

## Purpose

A public claim says ~250 output tokens/s on one L4. Our capacity numbers (notes 10-12) use a realistic workload: long prompts,
real think time. This is the opposite corner: the most favourable load an engine can get. If the best case here is far below the
claim, the claim must be about something else (another model size, quantization, batch size). It is an **upper bound**, not capacity.

## Design

```
 C clients ──► closed loop: send ──► stream 256 tokens ──► send the next one AT ONCE (no think time)
 C = 1, 4, 16, 32, 64, 128  ·  prompts 100-200 tokens (real text, uniform per request)  ·  15 s warm-up + 60 s measured
 per engine entry: one engine start, all levels, one after the other  ·  vllm (FP8, triton, 256) then sglang (FP8, chunk 256)
```

- Reuses the harness: `Engine` (start / stop), `stream_chat` (`ignore_eos` + `min_tokens` = every answer has 256 tokens), the prompt
  builder, `metrics.ttft / tpot`, the step / plan / deadline machinery. New: the closed loop (keeps exactly C requests in flight)
  and its per-level statistics.
- Model, sampling and prompts come from the reused config (`VALIDATE_FROM`, as `final-l4-*`). The sglang entry also takes that
  config's flags (flashinfer, FP8 KV); the vllm entry takes its preset (`config/engines/vllm-default.yaml`) + its own flags.
- **A new engine (e.g. TensorRT-LLM) = a new entry in `BEST_CASE.engines`** (`name`, `engine` preset, `engine_args`) + its preset
  in `config/engines/`. The mode only speaks the OpenAI streaming API; it does not change.
- Files: `best-case/<engine>/levels/C=<n>.{json,parquet}` (resumable: a finished level is not run again), `best-case/report.md`,
  `best-case/best-case.json`.

## How to read the result

| column | meaning |
|---|---|
| agg tok/s | output tokens that arrived in the window / window: the number to compare with a public claim |
| per-stream tok/s | agg / C: what each of the C streams gets (TTFT included) |
| decode tok/s | 1 / TPOT p50: the decode rate alone, no prefill wait |
| TTFT, TPOT p50 / p90 | ms, requests sent in the window; TPOT = (last - first token) / (n - 1) |
| ok / failed / short | requests sent in the window; `short` = ok but fewer than 256 streamed chunks (engine stopped early) |

- C = 1 is memory-bound: weights 4 GB (FP8) / 300 GB/s = **~75 tok/s per stream** is the ceiling (KV reads and kernel overhead put the
  measured value below it). Aggregate above ~75 tok/s needs batching: aggregate rises with C while per-stream falls; the
  plateau (where C doubles but aggregate does not) is the engine's best case.
- Compare the **aggregate at the C that matches the claim's setting** (unknown for a public number: ask), not the peak alone.

## Caveats

- Cost ~0.7 h per engine was an estimate; the run took 1274 s for both engines.
- One seed, 60 s per level: noise at low C is small, at C = 128 the first seconds fill the batch (warm-up 15 s should cover it).
- Tokens are counted as streamed chunks (one per token for both engines by default); a server that merges tokens would under-count.
- Short prompts + fixed output + random text are the best case, not what users send; do not quote it as capacity (note 12 does that).
- C = 128 may hit the engine's own max-running-requests: a plateau, not an error.
- The sglang entry inherits the quant-cache winner's flags; the vllm entry does not (it has its own recipe), so the two differ in KV dtype
  handling by preset.

## Results (session 20a, 1 x L4, Lightning, 1 seed)

Prompts 100-200 tokens, 256 output tokens, no think time, 15 s warm-up + 60 s per level, C = 1 / 4 / 16 / 32 / 64 / 128. Both engines had 0 failed requests.
Files: `results/runs/20261013-2312_session20a_best-case-l4` (`best-case/report.md`, `best-case.json`, `levels/C=*.json`; server logs on HF).

```
 aggregate output tok/s     C=1    C=4    C=16   C=32   C=64    C=128
 vLLM                       43.3   168.5  615.5  1103   1811    2570    TPOT p50 23.0 -> 48.4 ms
 SGLang                     46.4   180.4  641.4  1122   865.8   1752.6  TPOT p50 21.4 -> 70.6 ms
```

- **Single stream is 43-46 tok/s**, below the ~75 tok/s memory-bandwidth ceiling above (58-62% of it; KV reads and kernel overhead take the rest).
- **Batching gives far more than the public "~250 tok/s on L4" claim.** vLLM passes 250 between C = 4 (168) and C = 16 (616) and reaches 2570 at C = 128 (still rising, no
  plateau). So the claim is easy to exceed with enough concurrent short requests; it says nothing about capacity for our workload (note 12).
- **SGLang C = 64 and 128 are anomalous.** TPOT jumps from 28 ms (C = 32) to 71-72 ms and the aggregate at C = 64 (866) is below C = 32 (1122); C = 128 recovers
  to 1753 but stays below vLLM. Cause unknown (not investigated; the server log is on HF). Do not read it as SGLang's best case.
- **SGLang `short` counts are 1-25** per level (2 / 1 / 8 / 25 / 14 / 18): some requests stopped before 256 chunks, so its tokens/s may be slightly under-counted
  relative to the full 256. vLLM has 0 short everywhere.
- Limits: 1 seed, 60 s per level, random short prompts: an upper bound, not capacity.
