# 15 — Sessions #12a/#12b (Lightning L4): final 1xL4 capacity with error bars, and the vLLM quality pack (#11a)

*2026-10-12 · Plans `final-l4-sglang` / `final-l4-vllm` (PR #87), `quality-vllm` (PR #85). Numbers copied from each run's
`report/report.md` ("Attainment per tier", "Attainment per class"); light files in `results/runs/20261012-0003_session12{a,b}_*`
and `results/runs/20261011-2250_session11a_quality-vllm`. Heavy level files are on HF (see `HF.txt`).*

std = standard SLO (TTFT 1.0 s, rag/code 2.0 s, TPOT 50 ms); relaxed 2.0 / 4.0 s / 100 ms; strict 0.5 / 1.0 s / 30 ms.
Attainment = share of ALL requests inside the tier's SLO. One Lightning L4, FP8 weights + FP8 KV, chunked prefill 256,
real think time, 10-min levels, 3 seeds (1, 2, 3 = three other request streams). vLLM 0.30.0 with `--linear-backend triton`.
Rule: an edge HOLDS at a level when mean - sd >= 0.90 (sample sd, n - 1).

## 1. Result

```
 SGLang FP8 + chunk 256                 U     strict           standard         relaxed
                                      260   0.599 +- 0.009   0.886 +- 0.021   0.973 +- 0.020
                                            fails            fails            HOLDS
                                      560   0.186 +- 0.056   0.506 +- 0.149   0.804 +- 0.125
                                            fails            fails            fails

 vLLM 0.30.0 triton, budget 256         U     strict           standard         relaxed
                                      320   0.535 +- 0.069   0.861 +- 0.045   0.961 +- 0.039
                                            fails            fails            HOLDS
                                      615   0.169 +- 0.085   0.565 +- 0.144   0.802 +- 0.101
                                            fails            fails            fails
```

- Requests per level-run: 413-527 (SGLang U 260), 882-1017 (U 560), 484-630 (vLLM U 320), 899-1095 (U 615).
- Min / max over the seeds, standard tier: SGLang U 260 0.861-0.898; vLLM U 320 0.811-0.898.
- The U 560 / 615 levels are noisy (sd 0.10-0.15): seed 3 is far better than seeds 1-2 in both engines (standard 0.68 / 0.73 vs 0.40-0.50).
- Client lag p99 stayed 2-41 ms, so the load generator is not the limit.

## 2. What it means

- **Standard:** the single-run values from the rough search (SGLang 260, vLLM 320) were slightly optimistic. At exactly those U the 3-seed mean is
  0.886 / 0.861 (< 0.90) and one seed of each engine is at 0.86 / 0.81. So the true standard capacity is somewhat LOWER than 260 / 320.
  How much lower was NOT measured (no level below 260 / 320); that is inference.
- **Relaxed:** holds at 260 / 320 (mean - sd = 0.953 / 0.922). The previous edges 560 / 615 are NOT held under mean - sd
  (0.679 / 0.701, means 0.804 / 0.802). The relaxed edge is somewhere between 260 and 560 (320 and 615), not found.
- **Strict:** fails at every level measured, and was not searched downward. Why it may be unreachable for long prompts on one L4:
  L4 prefill is ~0.2 ms/token, so a prompt of 2.5k tokens or more costs >= 0.5 s alone, which is the strict TTFT limit, before any queueing.
  Decode TPOT of 21-25 ms leaves only 5-9 ms margin against the 30 ms limit. Per class at U 260 (SGLang): chat 0.642, code 0.618, rag 0.463
  (rag = longest prompts, lowest); same order on vLLM at U 320 (0.570 / 0.561 / 0.415).
  The user decided not to measure more here. Options for later: a downward search for strict, or read strict per class (chat only).
- SGLang vs vLLM: at their own edge levels they are the same within noise (std 0.886 +- 0.021 vs 0.861 +- 0.045). The U values differ (260 vs 320) so
  this table does not say which engine has more capacity; the sd overlap says the 320 vs 260 gap is not proven at 3 seeds.

## 3. Per class (standard tier, mean +- sd)

```
              chat            rag             code
 SGLang 260   0.869 +- 0.019  0.906 +- 0.056  0.914 +- 0.038
 SGLang 560   0.494 +- 0.148  0.493 +- 0.163  0.564 +- 0.152
 vLLM   320   0.842 +- 0.029  0.875 +- 0.092  0.907 +- 0.044
 vLLM   615   0.538 +- 0.171  0.574 +- 0.089  0.641 +- 0.137
```

Chat is the lowest class at the edge level in both engines (0.869 / 0.842); the classes overlap within sd, so no class is clearly the bottleneck for standard.
At relaxed U 260 / 320 all three classes are 0.96-0.98.

## 4. Quality pack, vLLM FP8 (#11a)

Only `vllm-fp8` was measured (244 s); bf16, bf16-noise and fp8 (SGLang) are reused raw files of sessions 4 / 4c (same n = 50, seed 0; earlier configs not saved,
flags unverified). **Gate: PASS for vllm-fp8** (and for fp8, bf16-noise).

```
 vs bf16                        vllm-fp8    SGLang fp8   bf16-noise
 chat acc                       +0.1 pt     -0.5 pt      -0.0 pt
 chat PPL                       -0.2 %      +0.1 %       -0.0 %
 rag acc / PPL                  -0.2 pt / +0.4 %   -0.3 pt / +0.3 %
 rag quote                      -8.0 pt     -2.0 pt      -4.0 pt     (gate tolerance widened to 8.5 pt by the noise floor)
 code acc / PPL                 -0.3 pt / +0.9 %   -0.0 pt / +0.8 %
 code line exact / valid        -2.0 / -3.0 pt     -1.0 / -4.0 pt
 code instr valid               -2.0 pt     -4.0 pt      +0.0 pt
 repetitive / errors            0 / 0       0 / 0        0 / 0
```

rag quote -8.0 pt is at the edge of the widened tolerance (8.5 pt; 50 samples), so it is noise-level but the closest number to failing. chat agree (12 / 20 %) is info only.

## 5. Limits

- 3 seeds only, so sd itself is uncertain (n - 1 = 2).
- 2 levels per engine, no intermediate level: edges are bracketed (260-560, 320-615), not located.
- Standard capacity below 260 / 320 and strict capacity at any U were not measured.
- Quality: one vLLM config, n = 50 per class, reused references from two older sessions.
