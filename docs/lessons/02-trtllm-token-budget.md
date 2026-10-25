---
title: "TRT-LLM and the 256-token budget"
description: "We copied a 256-token budget from vLLM into TensorRT-LLM; on one L40S that cost it the standard tier (0.001), and with 2,048 it held 1,518 users."
pubDatetime: 2026-10-25T00:00:00Z
kind: fieldnote
series: field notes
part: 4
project: llm-serving-bench
tags: [tensorrt-llm, l4, l40s, token-budget]
status: draft
---

## 1. Symptom

On one L40S, TensorRT-LLM (TRT-LLM, NVIDIA's serving engine) met our standard latency target for 0.001 of requests at 1,350 and 1,518 users. vLLM and SGLang, on the same GPU with the same request stream, scored 0.985 and 0.982 at 1,350 users. The engine was running: it put out 257 tokens per second with a KV pool of 477,952 tokens, so it met the standard SLO for almost no request. GPU use of 48 % with 0.001 attainment suggested a setting, not a kernel limit.

Contents:

1. Symptom
2. The token budget: one knob, one scheduler step
3. What we expected
4. What happened
5. How to check your own engine
6. Lesson
7. Limits, 8. Reproduce, 9. Sources

## 2. The token budget: one knob, one scheduler step

### 2.1 The knob

A serving engine runs in steps. In each step it feeds the GPU a batch of tokens: one new token for every request that is already generating (decode), plus slices of prompts that are still being read (prefill). The token budget caps the tokens in one step. Every engine has it under a different name:

```bash
# TensorRT-LLM (PyTorch backend)
# --max_num_tokens = per-step budget (decode first, then prompt chunks)
#                    = vLLM max-num-batched-tokens 256 when set to 256
trtllm-serve serve <model> --max_num_tokens 2048 --max_batch_size 256 \
  --extra_llm_api_options opts.yaml
# vLLM
vllm serve <model> --max-num-batched-tokens 256
# SGLang (prefill chunk size; decode is not counted)
python -m sglang.launch_server --model-path <model> --chunked-prefill-size 256
```

```yaml
# opts.yaml for trtllm-serve
enable_chunked_prefill: true   # long prompts are split across steps
kv_cache_config:
  dtype: fp8
  enable_block_reuse: true     # prefix cache
```

In TRT-LLM and vLLM the budget counts decode tokens too. TRT-LLM's docs say decode tokens are scheduled first and prompt chunks fill what is left.

### 2.2 One step, drawn

```python
def schedule_step(running, waiting, budget):
    batch = []
    for req in running:                      # decode first: 1 token each
        batch.append((req, 1))
    left = budget - len(running)
    for req in waiting:                      # then prompt chunks
        if left <= 0:
            break
        chunk = min(left, req.prompt_left)
        batch.append((req, chunk))
        req.prompt_left -= chunk
        left -= chunk
    return batch          # first token only after prompt_left reaches 0
```

```
 one step, budget 256, 56 requests decoding
 +--------+----------------------------------------+
 | 56 dec |  200 tokens of a waiting prompt        |
 +--------+----------------------------------------+
 one step, budget 2,048, same 56 requests decoding
 +--------+--------------------------------------------------- ... ---+
 | 56 dec |  1,992 tokens of a waiting prompt                         |
 +--------+--------------------------------------------------- ... ---+
```

### 2.3 Worked example with round numbers

Assume 56 requests are decoding and one 6,000-token prompt arrives. Assume each step takes 30 ms, the order we later measured for one TRT-LLM step on the L40S. With a budget of 256 the prompt gets 200 tokens per step:

```
 budget 256      step   prompt read      first token?
                   1      200 / 6,000    no
                   2      400 / 6,000    no
                 ...
                  30    6,000 / 6,000    yes   30 steps x 30 ms = 900 ms
 budget 2,048    step   prompt read
                   1    1,992 / 6,000
                   2    3,984 / 6,000
                   3    5,976 / 6,000
                   4    6,000 / 6,000    yes   4 steps
```

So 6,000 / 200 = 30 steps, and 30 x 30 ms = 900 ms of waiting for the first token before any queueing (computed). With 2,048 the same prompt needs 4 steps. A bigger step costs more than 30 ms, and we did not measure by how much, so the 2,048 case is not 4 x 30 ms. The point of the example is the step count: a small budget multiplies the per-step cost by the prompt length.

## 3. What we expected

We gave three engines the "same" settings: FP8 weights, FP8 KV cache, prefix reuse, and 256 as budget or chunk size. On one L4 with 256, vLLM scored standard 0.861 ± 0.045 at 320 users and SGLang 0.886 ± 0.021 at 260 users (3 seeds each). The two levels differ, so these numbers do not rank the engines, and neither passes our edge rule (mean minus sd at least 0.90). They were the baseline the third engine had to beat. We expected the same flag value to put TRT-LLM on the same footing, so that any gap would come from its kernels.

Our standard tier, used for every number below:

| | limit |
|---|---|
| TTFT (time to first token), chat | 1 s |
| TTFT, rag and code (long prompts) | 2 s |
| TPOT (time per output token) | 50 ms |
| a load level passes when | at least 0.90 of requests meet both |

## 4. What happened

### 4.1 The L4 screen

The L4 screen had a gate with two alternative criteria: continue only if TRT-LLM beat vLLM by at least 10 % in standard attainment at the same load, or matched vLLM's attainment with at least 10 % more users. With the budget at 256 it reached 0.667 at 260 users and 0.672 at 320 users, against 0.861 for vLLM at 320. That compares one TRT-LLM seed with a 3-seed vLLM mean, so the gap of about 0.19 is large next to the 0.045 sd but rests on one TRT-LLM run. <!-- calc: 0.861 - 0.672 = 0.19 --> All 523 and 615 requests completed. Relaxed held (0.929 and 0.907); strict did not (0.373 and 0.317). One stream alone ran at 80 ms per token, against about 23 ms for vLLM. We stopped TRT-LLM on the L4 with no capacity search.

### 4.2 How we found the budget on the L40S

Nine days later we gave the engine a second look on one L40S, a GPU of the same Ada generation as the L4. At 1,350 and 1,518 users, still with budget 256, it collapsed to 0.001. We dropped to light load. At 450 and 900 users standard was 0.82 and 0.89, where SGLang and vLLM scored about 1.0. Splitting TTFT by prompt length showed the pattern: median 0.14 s for prompts under 500 tokens and 1.02 s for prompts over 6,000 tokens, at light load.

We changed one flag to `max_num_tokens 2048`. At the same 450 and 900 users, TTFT p90 stayed under 0.6 s for every prompt length, 0.52 s for the longest. Then we reran the original levels with the same request stream the other two engines had used:

| users | TRT-LLM, budget 2,048 | SGLang, chunk 256 | vLLM, budget 256 |
|---|---|---|---|
| 1,350 | 0.950 | 0.982 | 0.985 |
| 1,518 | 0.933 | 0.849 | 0.959 |
| 1,687 | 0.891 | 0.733 | 0.883 |

Standard attainment, one seed per cell, one L40S. Single runs differ by 0.02 to 0.05 from run to run, so at 1,518 and 1,687 users TRT-LLM and vLLM are within noise of each other, and SGLang falls behind both.

### 4.3 The cause

One TRT-LLM step on the L40S took about 30 ms, so a 6,000-token prompt at budget 256 needed about 24 steps before its first token (6,000 / 256, rounded up). That is roughly 0.72 s of prefill on an idle engine (computed: 24 x 30 ms), <!-- calc: 24 * 30 / 1000 = 0.72 --> and decode tokens shrink each slice further under load, as in Section 2.3. The measured 1.02 s median for the longest prompts fits this. In vLLM and SGLang a 256-token step is cheaper. On the same L40S, SGLang's median TPOT, which is roughly one decode step, was 8.8 to 10.7 ms against about 30 ms for one TRT-LLM step (our reading of two measurements, not a profile). <!-- src: report/chapters/04-performance-model.tex --> SGLang's chunk size also caps only the prefill tokens, while the TRT-LLM budget is shared between decode and prefill. So the same number gave different behaviour. The evidence is the TTFT split by prompt length and the 0.52 s after the fix; nobody profiled why one TRT-LLM step costs about 30 ms.

### 4.4 What 2,048 did not fix

At 450 and 900 users with budget 2,048, standard was still 0.79 and 0.96. TPOT p90 was 66 ms against the 50 ms limit, with a median of 29.6 ms. A single stream took 28.6 ms per token, which is slow for an L40S. CPU or per-step overhead is a hypothesis we did not test.

## 5. How to check your own engine

A custom load script is needed for the attainment numbers: it must replay a request stream with many concurrent users and record the arrival time of every streamed token. The two checks below are what we would run first on any new engine.

### 5.1 Single-stream TPOT (smoke test)

One request, 256 output tokens, nothing else running. Any OpenAI-compatible server (vLLM, SGLang, `trtllm-serve`) accepts it:

```python
import time
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
t0, times = time.perf_counter(), []
stream = client.chat.completions.create(
    model="default", stream=True, max_tokens=256,
    messages=[{"role": "user", "content": "Write a long story."}],
    extra_body={"ignore_eos": True},     # force all 256 tokens
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        times.append(time.perf_counter())
ttft = times[0] - t0
tpot = (times[-1] - times[0]) / (len(times) - 1)
print(f"TTFT {ttft*1000:.0f} ms  TPOT {tpot*1000:.1f} ms  chunks {len(times)}")
```

A chunk can carry more than one token, so compare the chunk count with the usage field before trusting the TPOT. If one stream is already above your TPOT limit (50 ms here), no load test can pass.

### 5.2 SLO check per request, and TTFT by prompt length

```python
LIMITS = {"ttft": {"chat": 1.0, "rag": 2.0, "code": 2.0}, "tpot": 0.05}

def tpot(token_times):
    n = len(token_times)
    return None if n < 2 else (token_times[-1] - token_times[0]) / (n - 1)

def meets(r):
    if not r.ok or not r.token_times:
        return False
    ttft = r.token_times[0] - r.t_send
    t = tpot(r.token_times)
    return ttft <= LIMITS["ttft"][r.klass] and (t is None or t <= LIMITS["tpot"])

def attainment(records):                 # failed requests count as misses
    return sum(meets(r) for r in records) / len(records)

def ttft_by_length(records, edges=(500, 2000, 6000)):
    buckets = {}
    for r in records:
        key = next((e for e in edges if r.prompt_tokens < e), "longer")
        buckets.setdefault(key, []).append(r.token_times[0] - r.t_send)
    return {k: sorted(v)[len(v) // 2] for k, v in buckets.items()}   # medians
```

If the median TTFT climbs with prompt length at light load, as 0.14 s against 1.02 s did for us, look at the token budget before the kernels.

## 6. Lesson

A flag with the same name and value in two engines is a different setting when the engines spend their steps differently. Tune the token budget per engine, starting from TTFT by prompt length.

A result measured under a setting later shown wrong needs a label. Our L4 screen ran with the same budget of 256, so the verdict "TRT-LLM on L4 stops" (0.667 and 0.672 standard) rests on the setting that gave 0.001 on the L40S. We now read that verdict as doubtful. A rerun on the L4 at 1,024 and 2,048 is planned and has not run.

## 7. Limits

The budget does not explain the 80 ms single-stream TPOT on the L4. The smoke test measured 80.7 ms per token for one 256-token request with nothing else running, <!-- src: results/runs/20261014-0200_session19b_trtllm-l4-screen/smoke.json --> <!-- calc: 0.08071 * 1000 = 80.7 --> and a lone request leaves a 256 budget almost empty. The number also clashes with the load results: a request passes standard only if its TPOT is at most 50 ms, and 0.667 of requests passed at 260 users, so at least two thirds of them had a TPOT of 50 ms or less. Warm-up and settings are candidates. We do not know.

For the L4 run we kept attainment per class but no TTFT or TPOT split, so we cannot say whether its misses came from prefill or decode. The per-class numbers are mixed. At 260 users, standard for rag (the longest prompts) was 0.492 against 0.739 for chat; <!-- src: results/runs/20261014-0200_session19b_trtllm-l4-screen/report/report.md --> at 320 users rag was 0.622 and code 0.615. <!-- src: results/runs/20261014-0200_session19b_trtllm-l4-screen/report/report.md -->

The raw folders of the L40S runs are not kept in the repository. Our evidence for them is the changelog entry and the report chapter written from those runs, not files we can re-read. Every TRT-LLM number here is one seed, and host KV offload was off in both runs.

## 8. Reproduce

L4 screen (session 19b, about 0.5 GPU hours, about $1.5 estimated):

```bash
python scripts/vendors/modal/cli.py check --engine trtllm
python scripts/vendors/modal/cli.py session --plan trtllm-l4-screen --session 19b --image trtllm --hours 1.5
```

Run id `20261014-0200_session19b_trtllm-l4-screen`. Steps in `steps.txt`: record 61 s and again 14 s (two record entries), smoke 249 s, validate 1,425 s, report 8 s, push 3 s. The engine command in `validate/engine_cmd.txt` shows `--max_num_tokens 256`.

L40S with budget 2,048 (session 30e; plan `config/plans/trtllm-l40s-2048.yaml` sets `max_num_tokens` to 2048; budget 256 runs were 30a and 30c, the 2,048 light-load run 30d):

```bash
python scripts/vendors/modal/cli.py check --engine trtllm --gpu L40S
python scripts/vendors/modal/cli.py session --plan trtllm-l40s-2048 --session 30e --gpu L40S --image trtllm --hours 1.1
```

The 30a to 30e runs cost about $3.5 (estimate, compute log). The $7.95 measured covers 30c to 31c together (Steps 167 and 168), so it is not a cost of 30a. Raw runs are on the project's Hugging Face results repository, not in git.

## 9. Sources

- CHANGELOG Step 80 (L4 screen, stop decision) and Step 167 (L40S runs 30a, 30c, 30d, 30e).
- Note 22 (`docs/notes/22-trtllm.md`), sections 1 and 6 to 8: `max_num_tokens` semantics, gate, MPI fix, screen result. Note 15 for the vLLM and SGLang L4 values.
- `results/runs/20261014-0200_session19b_trtllm-l4-screen/`: `report/report.md` (per-class attainment), `smoke.json` (TPOT 80.7 ms), `validate/engine_cmd.txt` (`--max_num_tokens 256`).
- Report chapter 7, section "TensorRT-LLM: a token budget that was not the same setting"; chapter 5, engines section.
- `docs/ops/compute-log.md`, rows for 19b and 30a to 30e.
- `docs/plan/gpu-optimization-plan.md`, item 1.2 (proposed L4 rerun, not run).
- `config/slo.yaml` (standard tier), `config/engines/trtllm-default.yaml`, `src/measure/domain/metrics.py` (SLO check that Section 5.2 mirrors).

> **Học nhanh**
>
> - Token budget là số token tối đa GPU xử lý trong một bước; TRT-LLM tính cả token decode.
> - Cùng con số 256 không có nghĩa là cùng cách chạy giữa các engine.
> - Trên L40S, budget 256 làm TRT-LLM chỉ đạt 0.001 ở 1,518 người dùng.
> - Đổi budget lên 2,048, TRT-LLM giữ mức standard ở 1,518 người dùng (0.933).
> - Kết luận "dừng TRT-LLM trên L4" (0.667) cũng dùng budget 256, nên chưa chắc đúng.
> - TPOT 80 ms khi chạy một luồng trên L4 vẫn chưa rõ nguyên nhân.

Written with Claude Code. Numbers checked against the runs under Sources.
