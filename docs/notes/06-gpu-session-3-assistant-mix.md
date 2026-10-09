# 06 — GPU session #3: on the real request mix, the L4 is decode-bandwidth-bound; backends barely matter

*2026-10-08 · `inference-devbox-gcp`, 1×L4, SGLang 0.5.20 · #3a 18:45–19:33 (aborted, ~0.7 credits) ·
#3b 20:29–23:41 (+ FP8 extension, ~2.6 credits)* · Runs: `results/runs/20261008-1845_session3_backends` (#3a),
`results/runs/20261008-2029_session3_backends` (#3b, report: `report/report.md`)
Workload: `assistant-mix` (F3: chat 76.6 / rag 13.4 / code 10 % of requests), sampling T=0.7 / top-p 0.8 / top-k 20.
SLO (standard): TTFT ≤ 1 s (rag / code 2 s), TPOT ≤ 50 ms, ≥ 90 % of requests.

```
 #3a  probe ──► memfrac 0.85 OOM ──► whole session aborted          fix: a failed variant no longer ends the probe
 #3b  probe (5 variants × C 1/4/8/16) ─► winner ─► FP8 quality ✗ ─► capacity baseline + best ─► validation ✗
      + extension: winner re-run with the fixed rule ─► FP8 quality ✗ (2nd OOM) ─► stop
```

## 1. Probe: no backend fixes the load curve

Share of requests meeting the standard SLO (Z = 0, exactly C in flight):

| variant | C = 1* | 4 | 8 | 16 | TPOT p50 at C = 16 | ITL p99 at C = 16 |
|---|---|---|---|---|---|---|
| triton-pytorch (baseline) | 0.88 | 0.84 | 0.66 | 0.23 | 64 ms | 765 ms |
| flashinfer-mixed | 0.84 | **0.85** | **0.70** | **0.31** | 59 ms | 691 ms |
| flashinfer-chunk512-mixed | 0.84 | 0.80 | 0.60 | 0.29 | 68 ms | **162 ms** |
| flashinfer-memfrac080 | 0.84 | **0.86** | 0.64 | 0.25 | 62 ms | 713 ms |
| eagle3-2507 | 0.91 | 0.51 | 0.20 | 0.08 | 105 ms | 834 ms |

\* C = 1 has only 24–44 requests in the 180 s window: ± one request = ± 4 points (see §4).

- TPOT p50 at C = 1 is **33.9 ms for every variant**; at C = 16 it is 59–68 ms. The run-#1 prediction "FlashInfer
  fixes the TPOT growth" is **refuted**.
- chunk512 + mixed keeps the token rhythm smooth (ITL p99 162 vs ~700 ms) but does not change attainment.
- EAGLE3 is harmful here: slower at C = 1 (41 vs 34 ms) and the worst under load (the draft model competes for the
  same bandwidth and memory).

## 2. Why requests miss the SLO: TPOT, not TTFT

209 requests at C = 4 (baseline capacity run): TTFT met by 95–97 % of every class, TPOT by only 77–90 %.

```
 every decode step reads all bf16 weights:  8 GB ÷ 300 GB/s ≈ 27 ms   (floor; measured 34 ms at C = 1)
 standard TPOT limit 50 ms → only ~16 ms of headroom
 a rag / code prompt (~3000 tokens, ~0.5 s prefill) joins the batch → every running request stalls
 short answers spread that stall over few tokens → TPOT > 50 ms
```

- **strict (TPOT ≤ 30 ms) is impossible in bf16**: the floor is above the limit.
- The lever is the bytes read per step: **FP8 weights** (8 → 4 GB, TPOT ≈ 17–20 ms predicted; `make predict` for
  qwen3-4b-fp8: standard 227 users vs 140). Chunked prefill attacks the stall, not the floor.

## 3. Capacity in C and users (Little's law, Z̄ = 351.5 s)

| config | strict | standard | relaxed |
|---|---|---|---|
| baseline (triton-pytorch) | C 0 | **C 3**, R 5.3 s → **~201 users** | C 11 → ~471 |
| best (flashinfer-mixed) | C 0 | **C 3**, R 5.0 s → **~214 users** | C 12 → ~556 (+18 %) |

Each level ≥ 300 requests over 300 s. The probe's C = 1 "failure" (0.84–0.88) was sampling noise: with 51
requests the baseline meets 0.96 at C = 1.

## 4. What went wrong, and the fixes (PRs #29, #31, #32)

| Problem | Effect | Fix |
|---|---|---|
| winner scored C = 1 with 24–44 requests | eagle3 "won" on 40/44 | #29: levels below the probe's `min_requests` are not scored → winner flashinfer-mixed |
| F7 ran two engines on one L4 (0.42 each) | try 1: eagle3 draft left no KV memory; try 2: the bf16 engine took 11.2 GB first, the FP8 engine had no KV room | #29: no speculative decoding in F7; #32: one GPU per engine when 2+ are visible (Modal L4:2) |
| validation at U = 214 met 0.42 | 0.92 req/s vs 0.60 expected; mean C 6.1 vs ~4 | #31 (below) |
| validation "hung" after its level | the capacity search went on below the failing U | #31: `search.fixed` |

Validation was not in steady state:

```
 spec think time: lognormal(103, 1032) UNtruncated → mean 532 s (max 303 718 s)
 trace think time: gaps > 3600 s dropped (a new visit) → mean 351.5 s   ← what Little used
 start: everyone "fresh" (uniform over the mean Z), 30 s warm-up, 900 s window
   → short thinkers cycle many times before long thinkers return → transient overload
 fix: lognormal(116, 1567) truncated at 3600 s (median 104 · p90 1033 · mean 352 = trace)
      + users start mid-think (residual of the length-biased Z) + one fixed level
```

Even in steady state C fluctuates (p90 ≈ 2× the mean in this run): users must be sized with headroom above
Little's mean. To be re-measured with the fixed validation.

## 5. Platform: Modal

Same engine on Modal (`scripts/vendors/modal/app.py`, PR #30): pinned SGLang venv = the Studio freeze.
Baseline probe parity: TPOT p50 33.6 vs 33.9 ms (C = 1), 41.1 vs 41.1 ms (C = 4), tok/s 85.9 vs 85.8 → results
from both platforms can be combined. Rule: 1×L4 on Lightning (0.79 credits/h), multi-GPU on Modal
($30/month credit, 2×L4 ≈ $1.9/h vs 2.37).

## 6. FP8

Quality ran on Modal 2×L4 (one engine per GPU, PR #32; `results/runs/20261009-0039_session3_fp8-quality`):

| bf16 flashinfer-mixed vs | mean KL | top-1 agreement |
|---|---|---|
| FP8 weights + FP8 KV | 0.027 | 95.4 % |
| itself (re-query, "noise") | 0 | 100 % |

- ~5 of 100 next-token first choices change. The gate said "not within noise", but its floor is meaningless: the
  same deterministic engine always agrees with itself, so the threshold collapses to 0.005 and any change fails.
- Fix (next PR): the floor = two harmless bf16 configs (triton vs flashinfer attention), plus a side-by-side look
  at ~50 full answers.
- FP8 capacity: started on Modal, stopped after ~3 min to save credit → GPU session #4 on Lightning (1×L4 is
  cheaper there: 0.79/h vs ~$1.1/h).

## Next

1. FP8 (+ chunk512): quality, then capacity — the only lever left for strict / standard on one L4.
2. Re-run validation with the steady-state fix; size users with headroom.
3. GPU #4 (F9 prefix cache, F15, F21a) uses the FP8 winner if quality holds.
