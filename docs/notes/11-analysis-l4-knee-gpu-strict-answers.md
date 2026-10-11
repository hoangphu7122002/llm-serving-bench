# 11 — Analysis of sessions #8/#9 (CPU only): the L4 knee, GPU picture, strict tier, answers, traces

*2026-10-11 · no new measurement: re-reads the level files of runs 8a/8b (L4), 9a/9b/9c (L40S), 4e (L4 SGLang U 300/450).
Scripts: `scripts/analysis/` (`l4_knee.py`, `levels.py`, `answers_compare.sh`) · numbers: `results/analysis/report/`.*

std = standard SLO (TTFT 1.0 s, rag/code 2.0 s, TPOT 50 ms). A "miss" = TTFT or TPOT over the limit. In-flight at send =
other requests of the level sent earlier and not finished. "Long prefill pending" = a request with >= 3k prompt tokens sent
earlier whose first token has not arrived yet. n is small (294-710 requests): 1 request = 0.14-0.34 pt.

## A. The knee on one L4 (standard)

```
 level (misses)        chat  code  rag   TTFT-only / TPOT-only / both    with long prefill pending   without
 8a SGL  U150   30      16     7    7        26 /  2 /  2                  25 of 43 (58 %)             5 of 251 (2 %)
 8b vLLM U150   29      17     7    5        27 /  1 /  1                  24 of 45 (53 %)             5 of 249 (2 %)
 8a SGL  U225   15      12     0    3        13 /  1 /  1                   7 of 45 (16 %)             8 of 298 (3 %)
 8b vLLM U225   16      13     0    3        15 /  1 /  0                   9 of 47 (19 %)             7 of 296 (2 %)
 8b vLLM U300   44      34     4    6        39 /  5 /  0                  36 of 94 (38 %)             8 of 407 (2 %)
 4e SGL  U300   73      44    13   16        54 /  6 / 13                  63 of 125 (50 %)           10 of 398 (3 %)
 4e SGL  U450  112      68    17   27        79 / 20 / 13                  81 of 194 (42 %)           31 of 516 (6 %)
```

- Misses are TTFT, not TPOT: 74-94 % of misses at U <= 300 are TTFT-only. TPOT starts to matter at U 450 (33 of 112).
- Per class the rate is similar (4-20 %); chat gives the most misses only because it is 60 % of requests. The 4k+ token prompts
  (13-17 % of requests) miss 13-45 %, the others 1-14 %.
- Queue alone is not the cause: with no long prefill pending, miss is ~2 % even with >= 3 requests in flight
  (vLLM U300: 2.2 %; SGLang U300: 2.9 %). With a long prefill pending it is 16-58 %. Reading: a 4-8k prompt prefill takes
  ~1-1.4 s on an empty L4 (section C) and short requests wait behind it (head-of-line). At U 450 the queue also bites (6 % without a long one).
- At U225 the own prompt dominates: 9 of 15 (SGLang) / 8 of 16 (vLLM) misses are 4k+ prompts.
- U150 vs U225 (0.898 < 0.956) is sample, not load: 25 of the 30 / 29 misses at U150 are the SAME requests in both engines (13 of 15-16 at
  U225) and they sit in a burst (median 5 in flight, `results/analysis/report/common.txt`). The 7 code misses are mostly medium prompts (median 1.2k) that arrived in that burst.
- Correction to the earlier hand count: vLLM U300 has 44 misses (not 49), 34 of them chat (32 chat TTFT).

## B. GPU and queue picture

```
 L4        U   tok/s   util mean   in-flight p90   TTFT p50 1st half / 2nd half    std      (power 71-72 W of 72 W from U 225)
 SGLang  150     45     70 %          4            0.37 / 0.25 s                  0.898
         225     52     78 %          4            0.35 / 0.31                    0.956
         600    154     95 %         14            0.82 / 1.38  <- grows          0.521
         750    180     94 %         35            5.4 / 4.2                      0.140
         900    189     93 %         85            23.5 / 32.7  <- queue explodes 0.009
 vLLM    300     83     87 %          6            0.40 / 0.35                    0.912
         600    155     95 %         11            0.68 / 0.90                    0.706
         900    228     96 %         40            9.5 / 5.8                      0.037
 L40S 9a 450    115     72 %          3            0.08 / 0.08                    1.000
         900    255     91 %          6            0.14 / 0.12                    0.999
        1350    364     94 %          9            0.22 / 0.21                    0.982     (9b vLLM: 115 / 254 / 363 tok/s)
```

- GPU "util" (share of time a kernel runs) and power do NOT show the knee: util p50 is 92-100 % already at U150 and the L4 sits at its 72 W cap from U225.
  Use tokens/s and in-flight instead.
- The standard knee (U ~260-320) comes BEFORE the GPU is full. tokens/s is still linear (~0.26-0.30 tok/s per user) up to U600;
  SGLang flattens at ~190 tok/s (U750-900), vLLM at ~228. Std capacity is set by the TTFT tail of long prompts, not by throughput.
- L4 saturation = tokens/s flat + in-flight grows without bound (U900: 70-85 requests in flight, TTFT p50 23-33 s, still rising in the 2nd half).
- L40S U1350: 40 misses (SGLang) / 32 (vLLM), ALL chat TTFT, 0 TPOT. Decode has 2.6x room (TPOT p99 19 ms vs 50 ms limit). TTFT p90 0.34 -> 0.49 -> 0.69 s
  (U 450/900/1350), p99 0.62 -> 0.86 -> 1.24 s; tokens/s still linear (0.26-0.28 per user); power p50 297 W of 350 W cap, util mean 94 %.
- Headroom, rough guess (not measured): the TTFT p90 grows +0.15 then +0.20 s per 450 users; a 1.0 s tail is reached around U 2000 if it keeps accelerating
  mildly (+-30 %). The adaptive search (note 10, PR "adaptive-capacity") will measure it; client lag must be checked there.

## C. Strict tier on the L4 (TTFT 0.5 s, rag/code 1.0 s, TPOT 30 ms)

```
                        U150 SGL   U150 vLLM   U225 SGL   U225 vLLM
 strict attainment       0.752      0.724       0.717      0.665
 misses TTFT-only/TPOT-only/both  36/12/25   39/20/22    50/29/18   53/39/23
 TPOT p50 / p90 (ms)    22.3/34.8  24.3/31.9   22.3/33.0  24.5/33.6      limit 30
 requests with TPOT>30  12.6 %     14.3 %      13.7 %     18.1 %
 strict if only TPOT counted 0.874  0.857       0.863      0.819
 miss % by class (SGL U150): chat 20, code 30, rag 36  (chat TTFT misses 32 of 186, code 11 of 44, rag 18 of 64)

 sent into an EMPTY server (inflight 0), SGL U150:  prompt   <1k     1-2k    2-4k    >=4k      TTFT p50 (s)
                                                              0.05    0.26    0.41    1.36      (vLLM: 0.08 0.27 0.45 1.32)
                                                    TPOT p50 21-25 ms for all
```

- Both parts miss. TTFT is the larger part (TTFT-only 36-53 > TPOT-only 12-39), but TPOT alone already caps strict at 0.82-0.87 (< 0.90): p50 is 22-25 ms
  (inside 30 ms) and p90 is 32-35 ms (batching under load).
- Every class misses (20-42 %), rag/code most.
- Alone on an empty L4: short and medium prompts are fine (TTFT 0.05-0.5 s, TPOT 21-25 ms); 4k+ prompts need 0.83-1.36 s p50, over even the 1.0 s rag/code limit.
- Plain statement: strict >= 0.90 is out of reach on one L4 for this model and this mix at U >= 150 (best 0.75). Cause 1: the 4k+ prompts (13 %) cannot pass
  strict even alone. Cause 2: TPOT p90 > 30 ms under any load. Not measured: chat-only or U < 150 (could pass at very low load; the lowest level run is U150).
  Strict needs a faster GPU (L40S: 0.95-0.99 at U 450-900, note 10) or a looser tier.

## D. Answers across engines (`cli.answers`, ROUGE-L >= 0.8; `scripts/analysis/answers_compare.sh`)

```
 agree % with SGLang chunk 256 (same prompt_sha)      all     chat    code    rag
 L4   vLLM, U 150-900 (5 levels)                    52.4-54.6 31.7-36.7 63.6-77.0 66.7-75.4
 L40S SGLang DEFAULT chunking U450 / U900            60.6 / 57.5  45.1 / 39.2  82.0 / 75.8  76.8 / 79.2   <- noise floor (same engine)
 L40S vLLM, U450 / U900                              53.4 / 53.1  35.8 / 34.6  74.0 / 73.6  72.8 / 72.0

 repetitive %:  SGLang 0-0.9 (chat 0.3-1.4, code/rag 0)    vLLM 0-0.3 (chat <= 0.5)      valid %: SGLang 97.7-100, vLLM 99.5-100
 canary prompts identical across load levels:  vLLM 100 % (all runs)   SGLang L4 35-86 %, L40S 43-71 %
```

- Reproduces the earlier numbers. Chat agrees least (open answers; only 60-70 % of chat prompts are comparable: multi-turn history differs).
- Same engine, only the chunking changed: 57-61 % agree. So 53 % for vLLM is 4-7 pt below the noise floor: small, not conclusive.
- SGLang is NOT deterministic under load (greedy, but batch-dependent): the canary changes with the level. vLLM is (100 %). So part of the "disagreement" is SGLang noise.
- Agreement is NOT quality: two different answers can both be right. Quality needs the ground-truth quality pack (separate GPU run).
- vLLM has slightly fewer repetitive/invalid answers (0-0.5 % vs 0.2-1.4 %): too small to conclude.

## E. Traces vs our load

```
 class   source              in p50   in p90   out p50  out p90      traces: results/traces/class_lengths.csv (50 M requests, already local)
 chat    traces               588     2668      43       353
         our load (all lvls)  855     3105      46       395          turn 0 only: 581 (= trace); turn 1: 932, turn 2: 1291, turn 4+: 2731 (history grows)
 code    traces              1930     6251       8        43
         our load            1779     5939       8        48
 rag     traces              3348     6004      15        61
         our load            3304     5755      16        60
```

- Our load matches the traces per class (spec check: `results/traces/validation.csv`, KS 0.05-0.22). Output lengths match within 10 %.
- Only difference: chat prompts are longer (855 vs 588) because our closed-loop users send multi-turn chats and the history is part of the prompt;
  first turns equal the trace (581 vs 588). Not a bias to fix: it is the real conversation shape.
- Max prompt 8.2k tokens (the traces have a longer tail, e.g. burstgpt p99.9 = 13.6k; why our spec stops near 8k is not checked here).

## Not verified / limits

- Level files are not in git (heavy): numbers can be re-made from run dirs with the scripts above; 4e is a different day (U300/450).
- "Long prefill pending" is a correlation, not an intervention: no run isolates it. In-flight and long-pending are linked (both rise in bursts).
- L40S headroom is an extrapolation. Strict at U < 150 and chat-only strict were not run.
