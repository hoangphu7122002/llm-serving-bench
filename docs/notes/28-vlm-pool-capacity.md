# 28 — VLM pool capacity: how many users sending images does one L4 hold? (plans 27a / 27b, DRAFT, NOT RUN)

Status 2026-10-16: harness + plans only. **Nothing run yet.**

## Question
After 25c the owner moved the VLM off the LLM's GPU: it becomes its own pool. How many simulated users, each sending
image requests, does Qwen3-VL-4B-Instruct-FP8 hold **alone on one L4** at the standard tier, on SGLang (27a) and on
vLLM 0.30.0 (27b)? Same question and method as the text capacity plans, only the requests carry an image.

## Method
- Workload `workloads/specs/vlm-images.yaml`, one class `vlm`: each request = ONE synthetic 1024 x 1024 image
  (~1024 image tokens: 32 px per token; the seeded mosaic of `measure/domain/vlm.py`, new pixels each request = no
  multimodal cache hit) + a 200-token chat-corpus text, 300 streamed answer tokens (ignore_eos). Same lengths as the
  25c sidecar.
- Users: the existing closed loop (`measure/domain/users.py`), unchanged. `ImagePrompts` (vlm.py) wraps the prompt
  builder: for class `vlm` the message content is `[image_url, text]` (OpenAI format, base64 data URL); every other
  class goes to the text builder unchanged. **Single turn** (`turns: 1`): no image history; a follow-up would resend
  the image (another full prefill) and no trace says how often users do that.
- Think time: the assistant-mix trace fit (median 116 s, p90 1567 s, cut at 3600 s; mean ~351 s), so Little's law
  reads like the text plans: U ≈ C x (Z + R) / R.
- SLO: class `vlm` in `config/slo.yaml` gets twice the tier's TTFT, like rag / code (image prefill + vision encoder):
  strict 1 s / 30 ms, **standard 2 s / 50 ms**, relaxed 4 s / 100 ms. Pass rule unchanged (>= 0.90 of all requests).
- Search: `VALIDATE_SEARCH` start 50, max 1600, rel_tol 0.25, standard only: ramp 50, 100, 200, 400, … then bisect.
  New key `"below_start": false`: when `start` fails the search ends at 0 with bracket {pass: None, fail: start}
  instead of probing U = 1 and bisecting below it (note 16 §9.1 lost ~10 min that way). Default stays true.
- New plan param `VALIDATE_WORKLOAD` (a spec path) swaps the reused config's workload (`plan_steps.build_validation`);
  a dry run fixes its think time at 0.2 s and answers at 8 tokens (`plan_steps.py dry-workload`).

## Engines
| | SGLang 0.5.20 (27a) | vLLM 0.30.0 (27b) |
|---|---|---|
| base | 24a best: FP8 checkpoint, FP8 KV, flashinfer, mixed chunk | preset `vllm-default`: FP8 KV, prefix caching on |
| prefill budget | `chunked-prefill-size 2048` | `max-num-batched-tokens 2048` + `linear-backend triton` |
| vision | `mm-attention-backend triton_attn` | `limit-mm-per-prompt.image 1`, `.video 0` |
| length / batch | `context-length 8192`, `max-running-requests 64` | `max-model-len 8192`, `max-num-seqs 64` |
| memory | `mem-fraction-static 0.85` (alone) | `gpu-memory-utilization 0.90` (preset) |

Why 2048, not the text best 256: a 256 budget cuts the ~1.2k-token image prompt into 5 steps, and SGLang runs
multimodal prefill without a CUDA graph (26a: chunk 256 cost -35% prefill and 2x TTFT). One 2048 step stalls running
decodes once, spread over 300 answer tokens in TPOT. Prefix / radix cache stays on in both: every image and text is new,
so it neither helps nor hurts. 26b's `cuda-graph-backend-prefill tc_piecewise` is not used here (unverified; one
1.2k batch per request loses less to the missing graph than 256-token chunks).

## How to read
- `validate/levels/U=<n>.json` `attainment.standard` per level; `metadata.json` `users.standard` = largest passing U
  (within ~25% below the true edge), or `bracket` when the deadline stopped the search (ok-partial).
- `in_tok` in the level parquet counts the TEXT tokens only (200); add ~1024 image tokens per request.
- `client_lag_p99_ms` > 50 ms: the load generator is late (each image is built in its loop, ~10 ms).
- 1 seed: ±0.03 noise near the edge.

## Assumptions to check in the first minutes of the run
- SGLang flags as in the 25c sidecar (ran); mixed chunk with image prefill is unverified (26a ran it text-only).
- vLLM: the dotted `limit-mm-per-prompt.*` form (shared with 26c); the encoder memory profile may use Qwen3-VL's
  largest image: if the start fails on memory / max-model-len, add `mm-processor-kwargs` `{"max_pixels": 1048576}`.

## Run (only after the owner's go; VL weights are already in the backup Volume)
```
python scripts/vendors/modal/cli.py --account backup session --plan one-l4-vlm-capacity-sglang --session 27a --gpu L4 --hours 1.2
python scripts/vendors/modal/cli.py --account backup session --plan one-l4-vlm-capacity-vllm --session 27b --gpu L4 --hours 1.2
```
Cost (estimate): ~13 min per level x 4-5 levels + start ~5-9 min + report ~5 min ≈ 1.0-1.2 h x $1.1/h ≈ $1.1-1.3 each.

## Results (2026-10-16): VLM alone on one L4, image requests, standard tier (TTFT <= 2 s, TPOT <= 50 ms, think time as the trace)
| users | SGLang 27a (client lag p99) | SGLang 27c (2 load workers, lag) | vLLM 27b (lag) |
|---|---|---|---|
| 50 | 0.989 (4 ms) | - | 1.000 (4 ms) |
| 100 | 0.990 (37 ms) | - | 1.000 (36 ms) |
| 200 | 0.995 (55 ms) | - | 1.000 (55 ms) |
| 300 | 0.996 (60 ms) | **0.996** (31 ms) | 1.000 (60 ms) |
| 350 | - | **0.958** (34 ms) | - |
| 400 | 0.648 (61 ms) | **0.756** (33 ms) | 0.719 (63 ms) |
- **Edge on SGLang: 350 users** (0.958 holds, 0.756 at 400, 1 seed, lag p99 31-34 ms with `VALIDATE_WORKERS=2`, below the 50 ms gate). 27a and 27b hit the deadline (`ok-partial`, bracket 300 / 400) and their lag at 200 users and above was 55-63 ms (above the gate: their TTFT is slightly pessimistic). vLLM (27b) holds 300 and fails 400 (0.719): same bracket, no better engine for images. Strict (TTFT <= 1 s) fails from 200 users.
- 350 users = ~0.9-1 image request/s, ~20x the 0.05 request/s assumed for "rare use" (note 26); one GPU would be idle most of the time: supports the on-demand VLM pool.
- Cost (estimate): 27a ~$1.1, 27b ~$1.1, 27c ~$0.9.

## Results (2026-10-16): 3 seeds at the single-seed edges (27d SGLang U=350, 27e vLLM U=300), standard tier
| engine | seed 1 | seed 2 | seed 3 | mean +- sd | mean - sd | client lag p99 |
|---|---|---|---|---|---|---|
| SGLang U=350 (27d) | 0.991 | 0.928 | 0.995 | 0.971 +- 0.038 | **0.933** | 59-64 ms |
| vLLM U=300 (27e) | 1.000 | 1.000 | 1.000 | 1.000 +- 0.000 | **1.000** | 58-60 ms |
- Both pass (>= 0.90 on mean - sd). SGLang 350 is now 3-seed backed; vLLM 300 is solid. Strict stays low (0.02-0.07 SGLang, 0.06-0.14 vLLM): VLM commits to standard / relaxed only.
- The levels differ (350 vs 300): this is not an engine comparison. vLLM's edge lies between 300 (1.000 x 3) and 400 (0.719, 1 seed); not searched. SGLang 400 = 0.756 (27c).
- Lag p99 58-64 ms is above the 50 ms gate (default load workers; 27c used 2): the numbers are slightly pessimistic.
- Cost: ~0.6 h each ~ $0.7 each.

