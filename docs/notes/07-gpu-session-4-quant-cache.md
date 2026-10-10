# 07 — GPU sessions #4 and #4c: FP8 doubles the users; INT4 only buys low-latency at low load

*2026-10-09 · `inference-devbox-gcp`, 1×L4, SGLang 0.5.20 · #4 12:54–14:30 + 14:43–15:55 (resumed after an
accidental stop) · #4c 15:55–16:28 (chained on the same L4, self-stopped) · ~3 h 15 L4 ≈ 2.6 credits*
Runs: `results/runs/20261009-1254_session4_quant-cache` (plan quant-cache), `results/runs/20261009-1555_session4c_int4`
(plan int4, lean) · heavy files: HF `hoangphu7122002ai/llm-serving-bench-runs` · notebook: `notebooks/session4_quant_cache/`
Workload `assistant-mix`, greedy, base flags = the session-3 winner (flashinfer attention + sampling, mixed chunk).

```
 #4   preflight ─► quality ─► probe ─► winner ─► capacity ─► validate ─► cache ─► report ─► push
      INT4 ✗ (no chat template) · bf16 quality OOM · winner fp8 · C std 5 · U 498 ✗ · on/off/HiCache
 #4c  preflight ─► quality (bf16 · fp8 · int4-kvfp8) ─► probe (fp8 · int4-kvfp8) ─► report ─► push ─► stop
      INT4 ✓ · NVFP4 KV ✗ (Blackwell only)
```

## 1. Probe — FP8 vs bf16 (#4) and INT4 vs FP8 (#4c)

Share of requests within the standard SLO, exactly C in flight (Z = 0); TPOT p50:

| variant | C = 4 | 8 | 16 | 32 | TPOT p50 C = 4 / 8 | ITL p99 C = 8 |
|---|---|---|---|---|---|---|
| bf16 (#4) | 0.82 | 0.62 | 0.23 | 0.07 | 38 / 45 ms | 456 ms |
| **fp8** (#4) | **0.94** | **0.92** | 0.58 | 0.22 | 24 / 27 ms | 363 ms |
| fp8 (#4c, same day) | 0.92 | 0.91 | 0.60 | 0.21 | 24 / 28 ms | 371 ms |
| fp8-chunk256 (#4) | 0.96 | 0.93 | 0.34 | 0.00 | 25 / 28 ms | **72 ms** |
| int4-kvfp8 (#4c) | 0.94 | 0.92 | 0.55 | 0.21 | **15 / 18 ms** | 458 ms |

Strict tier at C = 4 / 8: bf16 0.11 / 0.09 · fp8 0.67–0.70 / 0.54–0.57 · **int4 0.80 / 0.72**.

```
 C ≤ 8   decode reads the weights: bytes decide  → INT4 (½ of FP8) TPOT −35 %, strict much better
 C ≥ 16  more math per step; INT4 dequantizes (Marlin W4A16), FP8 runs on FP8 tensor cores
         → INT4 loses its edge: TPOT ≈ FP8, tokens/s 250 vs 267 (C 16), 264 vs 305 (C 32)
```

- FP8 re-measured 6 h later on the same L4: within 1–2 points / 0.5 ms → the probe is repeatable.
- Chunk 256 cuts ITL p99 ~5× but TTFT explodes at C ≥ 16 (1.2 s, 6.3 s): a latency knob, not a capacity one.
- INT4 does not raise the standard capacity (both pass up to C ≈ 8); it helps the strict tier at low load.

## 2. Quality — re-scored on CPU (#4c raw + #4 bf16-noise as the floor)

| label | acc chat / rag / code | PPL chat / rag / code | needle | quote | code valid / instr |
|---|---|---|---|---|---|
| bf16 (reference, #4c) | 49.9 / 54.6 / 74.6 | 15.4 / 9.46 / 3.49 | 100 | 76 | 84 / 90 |
| bf16-noise (#4) | ±0.1 pt | ±0.1 % | 100 | 72 | 84 / 90 |
| **fp8** | −0.5 / −0.3 / −0.0 pt | +0.1 / +0.3 / +0.8 % | 100 | 74 | 80 / 86 |
| **int4-kvfp8** | **−1.1 / −1.2 / −1.1 pt** | **+10.9 / +5.3 / +5.3 %** | 100 | 74 | 83 / 86 |

- **FP8 ≈ bf16** on next-token accuracy and perplexity (all three classes).
- **INT4 is measurably worse**: +5–11 % perplexity and −1 pt accuracy everywhere — far outside the noise floor.
- The gate still fails FP8 on `chat_agree` (12 % vs a fixed 60 %); bf16-noise itself only reaches 68 %: one
  token of difference changes the rest of a long greedy answer. → `chat_agree` must be judged against the noise
  floor, not a fixed threshold (follow-up). n = 50 per kind: ±4 pt on code valid = 2 tasks.
- #4's own gate ran against an OOMed bf16 (353 / 400 tasks failed, fixed in PR #51); #4c's ran without a noise
  label (lean plan) — both verdicts are superseded by this table.

## 3. Capacity of FP8 and the validation

Capacity search (C in flight, real mix): standard passes up to C = 5, strict C = 2, relaxed C = 26.
Users by Little's law (Z̄ = 351.5 s):

| tier | C max | users (Little) | session #3 bf16 |
|---|---|---|---|
| strict | 2 | ~219 | 0 |
| standard | 5 | ~498 | ~214 |
| relaxed | 26 | ~1297 | ~556 |

**Validation at U = 498** (real think time, steady state, 15 min, 1197 requests): strict 0.41 · **standard
0.76 ✗** · relaxed 0.91 ✓. Little's law over-predicts the standard tier: with heavy-tailed think times the
number of requests in flight is not steady at C = 5, bursts above it miss the 50 ms TPOT. The real standard
capacity is between ~214 (bf16, #3) and 498 → next: validate at several U (e.g. 300 / 375 / 450).

## 4. Prefix cache and HiCache (U = 498, real think time, 10 min each, 826 requests)

| run | strict | standard | relaxed | prefix hit |
|---|---|---|---|---|
| radix cache on (default) | 0.39 | **0.78** | 0.93 | 14.9 % |
| radix cache off | 0.33 | 0.69 | 0.91 | – |
| HiCache (+ 8 GB host KV) | 0.41 | 0.78 | 0.94 | 14.6 % |

- The prefix cache is worth +9 pt standard even at a 15 % hit rate (few users reach turn 2 in 10 min with Z̄ ≈ 6 min).
- HiCache adds nothing here: the GPU KV pool never filled, so nothing was evicted to host memory.

## 5. What did not run / failed, and why

- INT4 in #4: no `chat_template.jinja` in the download (fixed PR #50) → measured in #4c.
- NVFP4 KV cache: `--kv-cache-dtype=nvfp4 requires Blackwell SM100 or SM120` (SGLang suggests `fp4_mx_block16`,
  untested — one notebook cell). FP4 weights were not tried: same bytes as INT4, dequantized on Ada.
- Accidental Studio stop at 14:30 mid-capacity (a hand-made chain script's EXIT trap) → resumed with the same id;
  ~0.2 credit lost. Fixed for good: `make session PLAN=a,b` (PR #55).

## 6. Conclusions

```
 FP8 (weights + KV)  default: ~2× the users of bf16 per tier, quality ≈ bf16
 INT4 + FP8 KV       only for a strict, low-load deployment; −1 pt acc / +5–11 % PPL, slower than FP8 at C ≥ 16
 prefix cache        keep on (+9 pt standard); HiCache only matters once the KV pool overflows
 Little's law U      an upper bound under bursty think times → validate at several U before quoting users
```

Next: validation at several U for FP8 (find the real standard capacity) · gate `chat_agree` vs the noise floor ·
#4b (L40S, Modal) reusing all quality raw files (`REUSE_FROM`).

## 7. GPU session #4d (plan validate-u): the standard tier is flat in load — prefill stalls, not capacity

*17:01–18:05 (two failed starts first: the laptop watcher died with the Claude session, then a refused `git pull`
ran old code — fixed in PR #61) · ~1 h L4 ≈ 0.85 credit · `results/runs/20261009-1701_session4d_validate-u`*

FP8 winner of #4, real think time, users start mid-think, one engine start, 10 min per level:

| U | n | strict | standard | relaxed |
|---|---|---|---|---|
| 300 | 525 | 0.63 | **0.85** ✗ | 0.92 |
| 375 | 597 | 0.55 | **0.84** ✗ | 0.95 |
| 450 | 711 | 0.50 | **0.82** ✗ | 0.95 |
| 498 (#4) | 1197 | 0.41 | 0.76 ✗ | 0.91 |

Standard barely moves from 300 to 450 users: ~15 % of requests miss it whatever the load. Who misses (U = 300):

```
 TTFT misses ~8 % · TPOT misses ~12 %
 TPOT misses by answer length:  ≤ 5 tok 13 % · 6–20 tok 18 % · 21–100 tok 12 % · > 100 tok 2 %
 61 TPOT misses → 54 have ONE gap > 300 ms between two tokens (median longest gap of > 100-token answers: 601 ms)

 a long RAG / code prompt arrives → its prefill blocks every decode step for 0.3–0.6 s
 10-token answer:  ▪▪▪▪ [600 ms] ▪▪▪▪▪   TPOT = 600 / 9 ≈ 67 ms ✗      300-token answer: ≈ 27 ms ✓ (diluted)
```

- The miss rate is set by prefill stalls hitting short answers, not by how many users share the GPU — so fewer
  users does not fix it, and Little's U (498) is not the binding limit for this tier.
- The mean TPOT of a short answer is dominated by a single stall: read TPOT together with ITL p99 / stall share.
- Fix to test (#4e, plan validate-chunk): `chunked-prefill-size 256` — #4's probe cut ITL p99 ~360 → ~70 ms at
  C 4–8 (TTFT only blew up at C ≥ 16, above the mean C of real users), validated at U = 300 and 450.

## 8. GPU session #4e (plan validate-chunk): chunk 256 removes the stalls but moves the misses to TTFT

*2026-10-09 19:13–19:50 · ~37 min L4 ≈ 0.5 credit · `results/runs/20261009-1913_session4e_validate-chunk`* — #4's
FP8 winner + `chunked-prefill-size 256`, same levels and method as #4d:

| | #4d default chunk, U 300 / 450 | #4e chunk 256, U 300 / 450 |
|---|---|---|
| standard | 0.85 / 0.82 | 0.86 / 0.84 |
| relaxed | 0.92 / 0.95 | 0.93 / 0.98 |
| longest gap per request, p90 | 621 / 617 ms | **96 / 104 ms** |
| TPOT misses | 12 / 13 % | **4 / 5 %** |
| TTFT misses | 8 / 6 % | **13 / 13 %** |
| TTFT p90 | 1.25 / 1.12 s | 1.90 / 1.64 s |

```
 small chunks: a long prompt is prefilled in many slices interleaved with everyone's decode
   → readers no longer stall ✓   → the new long prompt waits longer for its first token ✗
```

- A prefill / decode scheduling trade-off on one GPU, not a capacity limit: what one side wins, the other loses.
- Next (#4f / #4g): chunk 512 and 1024 at U = 450 in one start. Beyond: priority scheduling, or prefill / decode
  disaggregation on two GPUs (#5 / #7) — exactly the interference PD removes.
- The laptop watcher missed the DONE marker (run complete, pushed) and then took the Studio's own stop for a
  stop failure: marker lines are now searched in the whole output, an already stopped Studio is not a failure.


## 9. GPU sessions #4f / #4g (plans validate-chunk512 / 1024): 256 stays the best chunk; still below 90 %

*2026-10-10 10:01–10:30 · ~0.5 h L4 ≈ 0.4 credit, ONE start · `results/runs/20261010-0957_session4f_validate-chunk512`,
`…_session4g_validate-chunk1024`* — #4's FP8 winner + chunk 512 / 1024, U = 450, 10 min each, same method:

| U = 450 | #4d default | #4e chunk 256 | #4f chunk 512 | #4g chunk 1024 |
|---|---|---|---|---|
| standard | 0.82 | **0.84** | 0.80 | 0.82 |
| relaxed | 0.95 | **0.98** | 0.93 | 0.93 |
| longest gap per request, p90 | 617 ms | **104 ms** | 120 ms | 196 ms |
| TPOT misses | 13 % | **5 %** | 13 % | 14 % |
| TTFT misses | 6 % | 13 % | 12 % | 9 % |
| TTFT p90 | 1.12 s | 1.64 s | 1.63 s | 1.33 s |

```
 chunk 512 / 1024: no single big stall any more (only 2–3 of ~100 TPOT misses have a gap > 300 ms) …
   … but every chunk step slows the decode batch by ~100–200 ms, and a long prompt needs several steps
   10-token answer:  ▪▪ [150] ▪▪ [150] ▪▪ [150] ▪▪   TPOT ≈ 60–75 ms ✗   → misses back to ~13 %, mostly rag / code
 chunk 256: steps short enough for a 50 ms TPOT; the price is TTFT (13 % misses)
```

- Best chunk on one L4 = **256** (standard 0.84). No chunk size reaches 90 % standard at U = 450: one GPU only
  moves the misses between TTFT and TPOT.
- `--enable-mixed-chunk` (prefill and decode in one batch) has been on in every run since session 3 (base flags), so
  it is not a new lever.
- Next (1 L4 first, user choice 2026-10-10): `max-running-requests` caps, speculative decoding, then other engines
  (#6); two-GPU PD (#5) waits.

## 10. GPU sessions #4h / #4i (plans validate-compile / validate-lpm): neither flag helps

*2026-10-10 11:45–12:18, first two plans of ONE start with the LoRA plans (note 08) ·
`results/runs/20261010-1142_session4h_validate-compile`, `…_session4i_validate-lpm`* — #4's FP8 winner + chunk 256,
U = 450, 10 min each:

| U = 450 | #4e chunk 256 | #4h + torch.compile | #4i + schedule-policy lpm |
|---|---|---|---|
| standard | **0.84** | 0.75 | 0.79 |
| TTFT misses / p90 | 13 % / 1.64 s | 22 % / 2.41 s | 17 % / 2.10 s |
| TPOT misses / p50 | 5 % / 27 ms | 10 % / 28 ms | 8 % / 29 ms |
| decode ms / token at 1 · 3 · 6 running (server log) | 21.4 · 29.1 · 39.7 | 21.4 · 28.7 · 44.1 | 19.3 · 28.9 · 43.8 |

```
 torch.compile in SGLang = only the decode CUDA graphs (bs ≤ 32): its fused ops (RMSNorm, SiLU×mul, rotary) are
 switched from hand-written kernels to forward_native (BaseFusedOp._forward_method), Inductor regenerates them in
 Triton, the graph is captured, the switch flipped back. Prefill / mixed batches never run compiled.
   → no faster decode (CUDA graphs already removed launch cost; weight reads dominate), slower at 6 running
 lpm: the queue is mostly empty (p90 2–3) → the order of service barely matters
```

- Drop both flags. torch.compile fits models without hand-written kernels, not Qwen3 in SGLang.
- ⚠ Every no-LoRA run of 2026-10-10 (#4f 0.80, #4g 0.82, #4h, #4i) sits below #4e (0.84) and sends ~740 requests vs
  710: part of the gap may be run-to-run spread. Next session re-measures chunk 256 as a same-day control.
