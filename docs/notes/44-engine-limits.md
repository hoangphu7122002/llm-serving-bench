# 44 - Built-in limits of SGLang and vLLM as we launch them (plan 0.11)

*2026-10-30 · CPU only, no GPU. Read from startup logs and launch commands stored in git. **Only SGLang startup logs are stored**; no vLLM
startup log is in git, so for vLLM the table says "not stored" instead of a number. Raw sources: `results/runs/20261008-2029_session3_backends/**/server.log`,
`results/g2-baseline-qwen3-4b/20260927-151950/server.log`, `results/runs/20261009-0039_session3_fp8-quality/f7-fp8.server.log`,
launch commands `results/runs/20261012-0003_session12{a,b}_*/validate/engine_cmd.txt`.*

Recompute the SGLang limits of every stored log (one line per log):
`git grep -H -o -E "max_total_num_tokens=[0-9]+, chunked_prefill_size=[0-9]+, max_prefill_tokens=[0-9]+, max_running_requests=[0-9]+, context_len=[0-9]+" -- 'results/*server.log'`

## 1. SGLang 0.5.20 on one L4, Qwen3-4B (startup log line `max_total_num_tokens=...` and `server_args=`)

| Limit | Value we get | Where it comes from |
|---|---|---|
| max concurrent sequences | `max_running_requests` = **2048** (not set by us; the engine computes it) | every 4B log; 48 in the EAGLE3 probe, which lowers it itself (`probe/eagle3-2507.server.log`) |
| token budget per prefill batch | `max_prefill_tokens` = **16 384** | all logs |
| chunk (tokens of one prompt per step) | `chunked_prefill_size` = **4096** by default on this 24 GB L4; 512 and 256 where we set them | default in all logs but the chunk-512 probes; final config sets 256 (`engine_cmd.txt` of 12a) |
| context length | `context_len` = **262 144** (model default); 40 960 for the 0.6B of g1 | all 4B logs |
| KV pool, bf16 KV, `mem_fraction_static` 0.684 | **52 311 tokens** (K 3.59 GB + V 3.59 GB) | `capacity-best/server.log`, `validate/server.log`, g2 |
| KV pool, bf16 KV, memory fraction 0.824 (chunk 512 probe) | 74 548 tokens | `probe/flashinfer-chunk512-mixed.server.log` |
| KV pool, FP8 weights + FP8 KV, 0.684, chunk 4096 | **154 342 tokens** | `20261009-0039_session3_fp8-quality/f7-fp8.server.log` |
| KV pool, FP8, chunk 256 (the final config) | 199 770 tokens, **quoted** from a comment in `config/kv_reuse.yaml`; the logs it names (4e, 4h, 4i, 8a) are not in git | secondary source |
| queue length | `max_queued_requests` = **None** (unbounded) | `server_args` of every log |
| schedule policy | `fcfs`, `schedule_conservativeness` 1.0, `page_size` 1, radix cache on (`disable_radix_cache` False) | `server_args` |

What these mean in requests, computed with the mean request of the assistant mix (2004 prompt + 96 answer = 2100 tokens, note 12):
52 311 / 2100 = **25** requests resident at once in the bf16 pool; 154 342 / 2100 = **73** in the FP8 pool; 199 770 / 2100 = 95 at chunk 256.
Every run above has a much smaller number of running requests than 2048 (largest `#running-req` seen in a 4B log: 30 at U 32 of g2, 21 in the validate run at U 214), so **the 2048 limit never binds; the KV pool does**.

## 2. What the engine does when it is full (SGLang logs)

- **Queue:** requests wait, none is refused. `#queue-req` is non-zero while `#running-req` stays far below 2048 (largest values logged: queue 11 and running 21 in the 4B validate run; queue 7 and running 30 in g2; maxima of separate fields, not one moment).
- **Pool full:** the 0.6B run `g1-dev-qwen3-0.6b/20260927-144936` logs `KV cache pool is full. Retract requests.` 4 times (12 times in `20260927-120038`), at `token usage` 0.98: running requests are preempted, their tokens re-queued (`#retracted_reqs: 1`). No stored 4B log shows a retraction.
- **Rejection:** none seen in stored logs; the `503` lines in the logs are `/health` probes answered before the server is ready (`GET /health` during start).
- **Startup failure:** memory fraction 0.85 stopped the server at start (`probe/flashinfer-memfrac085.server.log` has an out-of-memory line, compute log GPU #3a); 0.824 and 0.8 start.

## 3. vLLM 0.30.0 as we launch it (final config, run 12b)

Launch (`engine_cmd.txt`): `--kv-cache-dtype fp8_e4m3 --gpu-memory-utilization 0.9 --max-model-len 32768 --enable-prefix-caching --max-num-batched-tokens 256 --linear-backend triton`.

| Limit | Value | Source |
|---|---|---|
| max-model-len | **32 768** (we set it: the default 262 144 does not fit the L4 pool and vLLM refuses to start) | `config/engines/vllm-default.yaml` |
| token budget per step | **256** (`--max-num-batched-tokens`, set by us; the same number is not the same behaviour as SGLang's chunk 256, Step 167) | `engine_cmd.txt` |
| max sequences (`--max-num-seqs`) | **not set by us; the default value used and the line the engine printed at start are not stored** | missing |
| KV pool tokens and "Maximum concurrency for ... tokens per request" | **not stored** for the 4B final run. Only two vLLM pool sizes are quoted, for other runs: 198 112 and 211 392 tokens (sessions 8b and 14b, comment in `config/kv_reuse.yaml`) | secondary source; raw logs not in git |
| queue / rejection | not stored | missing |

`config/engines/trtllm-default.yaml` has a comment that TRT-LLM `max_batch_size` 256 is "same order as vLLM's default max-num-seqs (unverified for v0.30.0 on L4)": still unverified.

## 4. What to do to close the vLLM gap

One vLLM start on any GPU prints all of it (pool size, "Maximum concurrency", the resolved `max_num_seqs`). The harness already writes `server.log` next to a run; the vLLM runs on the Hub carry theirs: pull the `server.log` of run 12b from the Hub and rerun the `git grep` above with `-e "GPU KV cache size" -e "Maximum concurrency" -e "max_num_seqs"`. No GPU is needed for that.

## Limits of this note

- All stored startup logs are from the early Lightning L4 sessions (SGLang, bf16 mostly); the final FP8 chunk-256 configs and every Modal run have no startup log in git.
- "Largest running requests seen" comes from the `#running-req` field of logged batches, which is sampled every few seconds; the true peak may be higher.
- Retraction counts come from the two 0.6B runs of g1; the 4B pool at U 214-256 never filled in a stored log.
