---
title: "Anatomy of one L4"
description: "What one 24 GB NVIDIA L4 holds when it serves Qwen3-4B, and why it carries about 225 users on our workload where the first baseline carried 16."
pubDatetime: 2026-10-25T00:00:00Z
kind: series
series: series
part: 3
project: llm-serving-bench
tags: [l4, sglang, qwen3-4b, kv-cache, capacity, fp8]
status: draft
---

## 1. Motivation

One NVIDIA L4 is the unit of this repository: the 2 x L4 and 4 x L4 layouts are built from it, and the cost per user is its hourly price divided by its users. This post collects what the card holds in memory and how many users it carries with Qwen3-4B-Instruct-2507. Two of the user numbers below look comparable and are not; Section 4.3 says why.

| | value | kind of number |
|---|---|---|
| GPU | 24 GB, 300 GB/s, no NVLink | datasheet |
| KV cache per token, bf16 / FP8 | 144 KiB / 72 KiB | computed from the model config |
| Weights in memory, bf16 / FP8 | 7.71 GB (server log) / 4.0 GB <!-- src: report/chapters/05-single-gpu-optimisation.tex --> | measured / modelled |
| KV pool, first bf16 baseline | 52,311 tokens | measured (server log) |
| KV pool, final FP8 configuration | 200,067 tokens | measured (server log, run 24a) |
| KV pool used at 225 users | 11 % at peak, 9 requests running | measured (run 24a) |
| Users, bf16 baseline, synthetic load, think time 30 s | strict 0, standard 16, relaxed 28 | measured, 1 seed |
| Users, final FP8 configuration, assistant mix | strict never, standard about 225, relaxed at least 260 | measured, 3 seeds |

## 2. Memory: where the 24 GB go

### 2.1 One token of cache

Every token a request has seen keeps a key and a value vector in every layer. Qwen3-4B has 36 layers, 8 KV heads and a head size of 128, so one token costs 36 x 8 x 128 x 2 (K and V) x 2 bytes = 147,456 bytes = 144 KiB in bf16 (computed). With an FP8 KV cache the last factor is 1 byte, so 72 KiB. A request of the mean size of our workload, 2,004 prompt and 96 answer tokens, therefore holds 2,100 x 72 KiB, about 155 MB of FP8 cache, or 310 MB in bf16 (computed in report chapter 4).

### 2.2 What the server log says

The first baseline (bf16 weights, bf16 cache, SGLang 0.5.20, 2026-09-27) printed its budget at start:

`results/g2-baseline-qwen3-4b/20260927-151950/server.log:11-12`

```console
Load weight end. ... mem usage=7.71 GB.
KV Cache is allocated. dtype: torch.bfloat16, #tokens: 52311, K size: 3.59 GB, V size: 3.59 GB
```

The log's "GB" is a binary gigabyte: 52,311 tokens x 147,456 bytes = 7.71 x 10^9 bytes <!-- calc: 52311 * 147456 / 10**9 = 7.71 -->, which is 7.18 GiB, the K plus V that the log prints (computed). Note 04 adds that 3.95 GB was still free after CUDA-graph capture. The three logged items add up to 7.71 + 7.18 + 3.95 = 18.84 GiB <!-- calc: 7.71 + 7.18 + 3.95 = 18.84 -->; the card's 24 GB is 22.35 GiB <!-- calc: 24 * 10**9 / 2**30 = 22.35 -->, and the rest, about 3.5 GiB by difference, is not itemised in any log or note we have.

The final configuration (FP8 weights, FP8 KV cache, chunked prefill of 256 tokens) looks different. Report chapter 4 splits the 24 GB as 4.0 GB of FP8 weights (modelled from the parameter count), a pool of 200,067 tokens x 73,728 bytes = 14.8 GB (measured in run 24a), and 5.2 GB for activations, CUDA graphs and the engine's reserve, which we did not break down. Figure 1 draws both, roughly to scale.

```
 one L4, 24 GB        1 char = about 0.5 GB, rough scale
                      0         5         10        15        20      24
                      |---------|---------|---------|---------|-------|
 bf16 baseline        WWWWWWWWWWWWWWWWKKKKKKKKKKKKKKKffffffff?????????
                      weights         KV pool        free    rest
                                      52,311 tokens

 FP8 + FP8 KV         WWWWWWWWKKKKKKKKKKKKKKKKKKKKKKKKKKKKKK??????????
 (run 24a)            weights KV pool                       rest
                              200,067 tokens

 W weights   K KV pool   f free after CUDA-graph capture   ? not itemised
```

*Figure 1. The memory of one L4 in the first baseline and in the final configuration.*

The pool grew from 52,311 to 200,067 tokens, 3.8 times <!-- calc: 200067 / 52311 = 3.8 -->. The feasibility spike shows the steps: FP8 weights (4.30 GB) gave 77,171 tokens, and an FP8 cache on top gave 154,343, exactly twice that and 2.95 times the bf16 pool <!-- src: report/chapters/05-single-gpu-optimisation.tex -->. Run 24a then logged 200,067 with the final flags. The notes do not explain the step from 154,343 to 200,067; the runs differ in platform and engine flags, and nobody compared their logs.

### 2.3 Who decides the split

SGLang sizes the pool from one knob, `mem-fraction-static`. In SGLang 0.5.20 each server process keeps (1 - fraction) of the GPU memory free at its own start (CHANGELOG step 102); weights and KV pool live in the rest. The engine command of run 24a does not set it, so SGLang chose the value, and the notes do not record it; note 04 only says it is low on an L4. Our paper model assumes 90 % of memory for weights and cache and predicts 238,410 tokens, 19 % more than the engine allocated <!-- src: report/chapters/04-performance-model.tex -->.

Turning the knob by hand did not help. In the bf16 probe of session 3, a fraction of 0.8 changed nothing and 0.85 ran out of memory. When three models shared one L4 (run 25c), the language model got 0.60 and a pool of 28.8k tokens, which ran 98 % full.

### 2.4 How full the pool gets

A pool of 200,067 tokens holds 95 requests of the mean size (2,100 tokens). At 225 users the server never ran more than 9 requests at once and used 11 % of the pool at its peak, about 22,000 tokens (run 24a, note 32 as quoted in report chapter 4). With the card to itself, the language model was not short of memory; the pool binds only when the GPU is shared, as in run 25c.

## 3. Time: the budget that does bind

Two latencies decide whether a request counts: the time to the first token (TTFT, mostly prefill of the prompt) and the time per output token (TPOT, decode). Decode reads all weights once per step. At 300 GB/s that takes at least 4 GB / 300 GB/s = 13.3 ms in FP8 and 26.7 ms in bf16 <!-- calc: 8 / 300 * 1000 = 26.7 -->. The measured step of the bf16 baseline with one request was 33.9 ms, about 79 % of the bandwidth floor (note 04). With FP8 weights, one stream of short prompts got 43-46 tok/s against a ceiling of about 75 tok/s (note 21).

Prefill costs about 0.2 ms per prompt token on an L4 (note 15). Sent into an empty server, prompts of under 1k tokens got their first token after 0.05 s at p50, 2-4k prompts after 0.41 s, and prompts of 4k tokens or more after 1.36 s (SGLang, note 11, section C). The standard tier allows 1 s for chat and 2 s for rag and code:

`config/slo.yaml:6-10` (the `vlm` class cut)

```yaml
pass_ratio: 0.90
tiers:
  strict:   {ttft_s: 0.5, tpot_s: 0.030, ttft_by_class: {rag: 1.0, code: 1.0}}
  standard: {ttft_s: 1.0, tpot_s: 0.050, ttft_by_class: {rag: 2.0, code: 2.0}}
  relaxed:  {ttft_s: 2.0, tpot_s: 0.100, ttft_by_class: {rag: 4.0, code: 4.0}}
```

A level passes a tier when at least 90 % of all requests meet both limits; with three seeds, mean minus sd must reach 0.90. A long prompt also delays everyone queued behind it (Figure 2). In the bf16 baseline SGLang put up to 4,096 prompt tokens into one step, so a 1,000-token prompt paused every running decode and the client saw an inter-token gap p99 of about 230 ms against a median of 41 ms (note 04; report chapter 5).

```
 time ──────────────────────────────────────────────────────────►
 decode A   ■■■■■■ ░░░░░░░░░░░░ ■■■■■■■■      ░ = waiting while
 decode B   ■■■■■■ ░░░░░░░░░░░░ ■■■■■■■■        a new prompt
 new prompt        ▓▓▓▓▓▓▓▓▓▓▓▓ ■■■■■■■■        is prefilled (▓)
 short chat        queued ░░░░░░░░░ first token late
```

*Figure 2. One prefill stalls the running decodes and the requests behind it.*

## 4. Users

A "user" here is one closed loop of the load generator: send a turn, wait for the whole streamed answer (response time R), think for a time Z, send the next turn. Little's law links users U to requests in flight C: U = C (R + Z) / R. The think time therefore converts the same GPU into very different user counts.

### 4.1 The first baseline: 16 users

The first baseline ran bf16 on SGLang with Triton attention and PyTorch sampling, on a synthetic load: 1,000 prompt tokens, 250 output tokens, one turn per user, Z = 30 s (note 04). It served 0 users at strict, because one request alone has a TPOT of about 31 ms against a 30 ms limit. It served 16 at standard: 97 % at 16 users and 70 % at 17. The paper model expected 25, 140 and 203.

The relaxed figure appears in two versions. Note 04 reports 30 users. The level file at 30 users scores 0.897, which the note rounded to 90 %; at three decimals it misses the 0.90 rule, and the last passing level is 28 users with 0.948 <!-- src: report/chapters/05-single-gpu-optimisation.tex -->. Report chapter 5 uses 28, and so do we. The standard figure, 16, is the same in both readings (0.966 at 16, 0.699 at 17 <!-- src: report/chapters/05-single-gpu-optimisation.tex -->).

### 4.2 The final configuration: about 225 users

The final configuration is SGLang with FP8 weights, FP8 KV cache, chunked prefill of 256, FlashInfer and mixed chunks. The workload is the assistant mix: multi-turn chat, rag and code with trace-derived lengths, and a think time with a median of 103 s and a mean of 351.5 s. Each level ran 10 minutes.

| U | seeds | strict | standard | relaxed | run |
|---|---|---|---|---|---|
| 225 | 1 | 0.717 | 0.956 | 1.000 | 8a |
| 225 | 3 | 0.647 ± 0.008 | 0.906 ± 0.017 | 0.986 ± 0.012 | 24a |
| 260 | 3 | 0.599 ± 0.009 | 0.886 ± 0.021 | 0.973 ± 0.020 | 12a |
| 560 | 3 | 0.186 ± 0.056 | 0.506 ± 0.149 | 0.804 ± 0.125 | 12a |

At 225 users the standard mean is 0.906, but mean minus sd is 0.889, just under the rule, so we call 225 borderline. At 260 users standard fails with 0.886 ± 0.021. The edge lies between 225 and 260; the planned level at 240 was lost when run 24a was cancelled after its three U=225 seeds. Relaxed holds at 260 and fails at 560. Strict never passes: 0.60 at 260, and 0.752 at 150 users, the lowest level we ran (run 8a).

### 4.3 From 16 to 225 is a change of workload

Before comparing the two numbers: they share the GPU and the model, and almost nothing else. The precision went from bf16 to FP8, the engine flags changed, the prompts went from a fixed 1,000 tokens to a mix with a mean of 2,004, the answers from 250 tokens to a mean of 96, and the mean think time from 30 s to 351.5 s. The think time moves the user count most. At the baseline edge each request in flight stood for 16 / 4.5 = 3.6 users <!-- calc: 16 / 4.5 = 3.6 -->; at the final edge, for about 225 / 2 = 112.

```
 baseline, synthetic   16 users x R 11 s / (11 s + Z 30 s) = 4.3 in flight
                       measured                              4.5 in flight
 final, assistant mix  225 users, Z mean 351.5 s           ~2 in flight
                       measured                             1.7-2.2 in flight
```

*Figure 3. Requests in flight at each edge (Little's law; note 04 and CHANGELOG step 115).*

At its edge the 225-user GPU carried about 2 requests at a time, fewer than the 16-user GPU carried at its edge. A user of the assistant mix waits for the GPU for a small share of each cycle: with the 2.45 s response time of an empty L4, 225 users keep 225 x 2.45 / (2.45 + 351.5) = 1.6 requests in flight on average <!-- src: report/chapters/01-introduction.tex -->. So 225 / 16 = 14 times more users does not mean the L4 got 14 times faster. FP8 and chunked prefill did make each request cheaper, but this pair of runs cannot say by how much.

### 4.4 The missing row: bf16 on the assistant mix

The clean way to split the gain would be bf16 and FP8 on the same assistant mix. We do not have a verified bf16 number. Session 3 ran a capacity search over C with no think time: bf16 passed standard up to C = 3, which Little's law turns into about 201 users (214 with FlashInfer and mixed chunks). That is an estimate. The one run that put real users on bf16, at U = 214, scored 0.416 at standard but did not reach steady state: think times were not truncated and all users started fresh, a measurement bug fixed later (CHANGELOG step 12). It was never re-run. Until it is, any "FP8 gave X more users" claim on this workload rests on Little's law estimates.

## 5. What sets the edge at 225

The pool was 11 % full and the GPU still had throughput to give. At 225 users SGLang produced 52 output tok/s at a mean utilisation of 78 % (note 11, section B), and output grew roughly in proportion to users up to 600 users (154 tok/s, where standard had fallen to 0.521). The best-case run of note 21 is a different setup (prompts of 100-200 tokens, 256 output tokens, no think time, one seed), so it bounds the engine rather than our workload: there SGLang reached 1,122 tok/s at 32 streams.

The misses at the edge are first-token misses. In run 8a at 225 users, 13 of the 15 standard misses were TTFT-only, and 9 of the 15 came from prompts of 4k tokens or more (note 11, section A). In run 24a, standard attainment was 0.92 for prompts under 1k tokens, 0.94 for 1-3k and 0.79 for 3k or more (CHANGELOG step 115). Note 11 also found that when no long prefill was pending, only about 2 % of requests missed even with several in flight, against 16-58 % when one was pending. That link is a correlation; no run isolated it, so the head-of-line reading in Figure 2 is our reading of the evidence.

Strict fails for both reasons at once. The 4k+ prompts (13 % of requests) need 0.83-1.36 s of TTFT on an empty L4, above even the 1.0 s strict limit for rag and code, and under load the TPOT p90 is 32-35 ms against a 30 ms limit (note 11, section C).

At about $1.1 per L4-hour on Modal (an estimate including CPU and memory of the container), 225 users come to about 205 users per $/h (final capacity summary).

## 6. Limits

- The edge rests on 3 seeds at 225 and 260 users, and an sd from 3 seeds is itself uncertain. U=240 was never measured.
- The bf16 baseline is one seed on a synthetic workload with an older load generator, and no verified bf16 result exists on the assistant mix (Section 4.4).
- Every user count depends on the think-time model; no trace records think time, so it is fitted from gaps between requests.
- About 3.5 GiB (bf16) and 5.2 GB (FP8) of the card are not itemised, the automatic memory fraction was not recorded, and the step from 154,343 to 200,067 tokens is unexplained.
- Runs 8a and 12a ran on Lightning, run 24a on Modal; the parity check (TPOT 33.6 against 33.9 ms) covered one request only.

## 7. Reproduce

The final edge (run 24a: 3 seeds at U=225; the plan also lists U=240, which was cut). About 40 minutes of one L4, about $0.7 (estimate, CHANGELOG step 98). Rehearse for free first on the fake engine:

```bash
make dry PLAN=one-l4-edge-seeds SESSION_NO=24a
python scripts/vendors/modal/cli.py session --plan one-l4-edge-seeds --session 24a --gpu L4 --hours 1.6
```

`config/plans/one-l4-edge-seeds.yaml:17-21`

```yaml
params:
  VALIDATE_FROM: results/runs/20261009-1254_session4_quant-cache
  VALIDATE_ENGINE_ARGS: '{"chunked-prefill-size": 256}'
  VALIDATE_REPEATS: '{"levels": [225, 240], "seeds": [1, 2, 3]}'
  VALIDATION_MEASURE_S: 600
```

The bf16 baseline was run with `python -m bench.run config/experiments/g2-baseline-qwen3-4b.yaml`; today's entry point is the line below. The whole session, including a 0.6B warm-up model, took about 98 minutes of L4.

```bash
make run EXP=config/experiments/g2-baseline-qwen3-4b.yaml
make predict ARGS="--model qwen3-4b-fp8 --kv-dtype fp8"       # paper model, CPU only
python scripts/analysis/slo_table.py                            # rebuild the SLO table from levels/*.json, CPU only
```

Run folders: `results/g2-baseline-qwen3-4b/20260927-151950`, `results/runs/20261011-1753_session8a_validate-u-chunk256`, `results/runs/20261012-0003_session12a_final-l4-sglang`, `results/runs/20261014-2347_session24a_one-l4-edge-seeds`, `results/runs/20261008-2029_session3_backends`.

## 8. Sources

- `docs/reports/results-slo-table.md`: rows 3 (U=214), 8a, 12a, 24a.
- `docs/reports/final-capacity-summary.md`: edge per layout, users per $/h.
- Note 04 (`docs/notes/04`): bf16 baseline, KV pool, free memory, in-flight count, diagnosis.
- Note 11 (`docs/notes/11`): misses by type and prompt length, GPU utilisation, strict tier.
- Note 15 (`docs/notes/15`): run 12a with error bars, prefill cost per token.
- Note 21 (`docs/notes/21`): best-case throughput and the single-stream ceiling.
- CHANGELOG steps 6, 7, 12, 98, 102, 103, 108, 115.
- Report chapters 1, 4, 5 and 9: memory budget of run 24a, the 28-user relaxed reading, the bf16 log figures, the price assumption.

> **Học nhanh**
>
> - Một L4 có 24 GB; FP8 weights chiếm khoảng 4 GB.
> - Mỗi token KV tốn 72 KiB (FP8), pool chứa khoảng 200.000 token.
> - Ở 225 users, pool chỉ dùng 11 %: bộ nhớ không phải giới hạn.
> - Giới hạn là thời gian tới token đầu: prompt từ 3k token chỉ đạt 0,79.
> - Baseline bf16 phục vụ 16 users, nhưng với think time 30 s, không so thẳng với 225 được.
> - Chưa có kết quả bf16 đáng tin trên assistant mix (lần chạy U=214 không ổn định).

Written with Claude Code. Numbers checked against the runs under Sources.
