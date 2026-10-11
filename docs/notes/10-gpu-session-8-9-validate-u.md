# 10 — Sessions #8a/#8b (Lightning L4) and #9a/#9b/#9c (Modal L40S): where is capacity?

*2026-10-11 · runs `results/runs/20261011-1753_session8{a,b}_*` (L4), `20261011-1815_session9{a,b,c}_*` (L40S) ·
10 min per level, real think time, 0 failed requests everywhere.*

std = standard SLO (TTFT 1.0 s, rag/code 2.0 s; TPOT 50 ms), relaxed and strict = the other two tiers.

## 1. L4 (Lightning): SGLang FP8 chunk 256 vs vLLM triton 256

```
        --- standard ---   --- relaxed ---   --- strict ---    TTFT p90
   U    SGL     vLLM       SGL     vLLM      SGL     vLLM      SGL      vLLM
  150   0.898   0.901      0.952   0.949     0.752   0.724     1.36 s   1.37 s
  225   0.956   0.953      1.000   1.000     0.717   0.665     1.23 s   1.21 s
  300   0.860*  0.912      0.931*  0.988     0.587*  0.575     1.90 s*  1.46 s
  450   0.842*  0.825**    0.982*  0.915**   0.459*  0.435**   1.64 s*  (7b)
  600   0.521   0.706      0.872   0.935     0.198   0.229     2.74 s   2.14 s
  750   0.140   0.367      0.327   0.574     0.045   0.092     13.6 s   7.50 s
  900   0.009   0.037      0.042   0.111     0.001   0.006     40.3 s   14.3 s
  * SGLang U 300/450 = run 4e, 2026-10-09 (other day)    ** vLLM U 450 = run 7b, same day as 4k-4n
```

Key facts:
- Standard has a knee between U 225 (0.956 / 0.953) and U 300 (0.86* / 0.912).
- standard >= 0.90 capacity (linear interpolation): ~U 260 SGLang, ~U 320 vLLM.
- relaxed >= 0.90 capacity: ~U 560 SGLang, ~U 615 vLLM.
- Strict never reaches 0.90 (best 0.752 at U 150).
- vLLM degrades much more gracefully past capacity: U 600 std 0.71 vs 0.52, relaxed 0.94 vs 0.87;
  U 750 TTFT p90 7.5 s vs 13.6 s.

Caveats:
- ~+-2 pt noise; only 294-1421 requests per level.
- U 150 (0.898) below U 225 (0.956) is probably noise, not a real effect.
- SGLang U 300 and 450 are from 2026-10-09 (4e), not the same day.

## 2. L40S (Modal, 46 GB, driver 610, same image / venvs)

```
        SGLang chunk 256 (9a)    vLLM triton 256 (9b)     SGLang default (9c)
   U    std    relaxed  strict   std    relaxed  strict   std    relaxed  strict
  450   1.000  1.000    0.988    1.000  1.000    0.983    1.000  1.000    0.989
  900   0.999  1.000    0.956    0.998  1.000    0.945    0.991  0.999    0.973
 1350   0.982  1.000    0.886    0.985  1.000    0.881    -      -        -

 TPOT p50:  9a 8.8-10.7 ms · 9b 11.3-13.4 ms · 9c 9.7-10.3 ms     (L4: 22-27 ms)
 TTFT p90 at U 1350: 0.69 s (9a) / 0.68 s (9b)
```

- Capacity is ABOVE U 1350: the limit was not reached (standard still 0.98).
- Engines equal. Chunking matters little on L40S: default has better TTFT / strict, chunk 256 has better TPOT tail
  (default U 900: TPOT miss 0.8%, TPOT p90 16.9 ms vs 13.1 ms).
- Next: adaptive max-capacity search (separate PR).

## 3. Users per $/h (rough interpolation, not a measurement)

```
 L4   Lightning ~$0.79/h   standard>=0.90 ~U 260 / ~U 320  ->  ~330 (SGLang) / ~400 (vLLM) users per $/h
 L40S Modal     ~$2.3/h    standard held at U 1350         ->  >= ~590 users per $/h (lower bound)
```

## 4. Ops and cost (approx)

- Lightning: chain + deadman tmux verified live. Chain script ends with 300 s, then `Studio().stop()`; deadman
  sleeps 12240 s. Studio stopped itself, no laptop involved (user was away).
- Modal: 3 detached containers in parallel (`modal run --detach`). First launch used tight `--hours` (0.9 / 1.0 / 0.6):
  `deadline_guard` (600 s margin before SESSION_DEADLINE) would have cut the last level of 9c. Stopped after ~8 min
  (~$0.8 lost), relaunched with 2.5 / 2.5 / 2.0 h.
- Containers end when `run_plan.sh` ends; the timeout is only a cap. `timeout --signal=INT` has no `-k` and the
  function timeout is 24 h, so a hung run could burn up to 24 h: possible hardening PR.
- Cost: Lightning L4 ~2.4 h (Studio 17:53 to ~20:21 local) ~ 1.9 credits; Modal ~1.8 h L40S ~ $4.2 + $0.8 aborted ~ $5.
