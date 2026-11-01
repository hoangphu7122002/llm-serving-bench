# 12 — Paper model vs what we measured (RQ2): 10-20x too optimistic; two calibrated numbers + a queue explain it

*2026-10-11 · CPU only, no new measurement: the paper model (`src/predict`, `make predict`) against runs 8a/8b (L4) and 9a/9b/9c (L40S)
(notes 04, 06, 07, 10, 11). Code: `src/predict/domain/{calibration,engine_sim}.py`, `scripts/analysis/predict_vs_measured.py` ·
numbers: `results/analysis/predict/{make-predict,calibration,replay,users,scale}.txt`.*

Workload = the assistant-mix as it was sent: mean prompt 2004 tokens, mean answer 96, think Z = 351.5 s, standard SLO (TTFT 1 s, rag/code 2 s, TPOT 50 ms).
Measured users = highest U with >= 0.90 of requests inside the tier, real think time (note 10).

## 1. The paper model, run as it is

```
 users (Little's law)          strict   standard   relaxed      C at standard / limit
 L4   bf16   (make predict)       355      1 620     2 243        22 / tpot
 L4   FP8    (make predict)     3 907      5 301     5 933        72 / tpot
 L40S bf16                      7 156      8 497     8 497       113 / kv
 L40S FP8                      17 661     19 087    19 087       253 / kv
 --prefill-eff 0.169 --decode-overhead-ms 7.8 (new flags, §3):  L4 FP8 1 854 / 3 918 / 5 141 · L40S FP8 11 790 / 15 493 / 16 194
```

- `make predict ARGS="--model qwen3-4b-fp8 --kv-dtype fp8 --gpu L40S --in-tok 2004 --out-tok 96 --think-s 351.5"`. L40S was already in `config/hardware.yaml`
  (864 GB/s, 733 / 362 TFLOPS, 48 GB): no entry added. The model has NO chunked-prefill term: chunk 256 enters only through the measured prefill speed (§3).

## 2. Predicted vs measured

```
 users                     strict          standard         relaxed          paper / measured (standard)
 L4 FP8   paper            3 907           5 301            5 933
          measured SGL/vLLM  < 150          ~260 / ~320      ~560 / ~615       20x / 17x     (relaxed 11x / 10x)
 L40S FP8 paper           17 661          19 087           19 087
          measured         ~1 260 (interp.)  > 1 350 (0.98)   > 1 350 (1.00)    >= 14x        (strict ~14x)
 L4 bf16, Z = 30 s (note 04)  paper 25 / 140 / 203 vs measured 0 / 16 / 30      9x / 7x       (synthetic 1000x250)
 L4 bf16, mix, C search (note 06)  paper C 3 / 22 / 43 vs measured C 0 / 3 / 12   7x / 4x      (no validated U exists for bf16 mix)
 L4 FP8, mix, C search (note 07)   paper C 32 / 72 / 113 vs measured C 2 / 5 / 26  16x / 14x / 4x
```
> **Correction (2026-11-01, Step 197):** the measured relaxed baseline is 28 users, not 30 (U=30 is 0.897 < 0.90, note 04 correction); relaxed ratio 203/28 = 7.3x, still about 7x.

```
 per token / step            paper       measured          paper is
 L4   FP8  idle TPOT          13.8 ms     21.6 ms           1.6x too fast       (bf16: 27.4 vs 33.9 ms: 1.2x)
 L4   FP8  prefill            0.033 ms    0.197 ms (chunk 256)   5.9x too fast   (= 17 % of FP8 peak)
 L40S FP8  idle TPOT           4.8 ms     9.9-12.1 ms       2.1-2.5x too fast
 L40S FP8  prefill            0.011 ms    0.063 ms          5.7x too fast       (= 17 %)
```

- The paper model is optimistic in every cell, never pessimistic. Order is right (strict < standard < relaxed, L40S >> L4) but the size is 10-20x off.
- Idle TPOT (batch 1) is the closest number; prefill speed is the worst per-step number. Both ratios are the same on both GPUs (prefill 5.7-5.9x).

## 3. Why: two missing numbers, then a queue

```
 L4 FP8, standard, users      P0 paper (datasheet, Little)              5301
                              + prefill 17 % of peak, +7.8 ms per step  3918   Little's law still says C = 57
                              prefill alone fills the GPU (rho = 1)      897   = Z / mean prefill time = 354.5 s / (2004 tok x 0.197 ms)
                              + head-of-line wait + chunk interleave     159   (simulator, §4)       measured 260-320
```

- Decode terms barely matter for standard: simulator on L4, standard users: datasheet speed + queue 1 919 · only prefill efficiency 160 · only decode overhead
  1 894 · both 159. The fixed ~7.8 ms/step (idle TPOT 13.8 -> 21.6 ms) moves strict (3 907 -> 1 854 by Little) but not the standard knee.
- The term that explains the gap is prefill: a 2k-token prompt takes ~0.4 s on the L4, so prefill, not decode, is the bottleneck.
  Little's law counts only decoding requests; it never charges the GPU for the prefill every request needs.
- Standard fails far below rho = 1: at U 260 prefill is only ~29 % busy, but one 4-8k prompt (1-1.6 s on the L4) blocks everyone behind it (note 11 §A)
  and every 256-token chunk also stretches the decode steps of all running requests (TPOT p50 22 -> 39 -> 53 ms at U 150 -> 600 -> 750).
- Not in the paper model and not added: burstiness (replaying the real arrivals reproduces the U150 < U225 dip: sim 0.850 < 0.921, measured 0.898 < 0.956,
  so that dip is bursts, as note 11 said), prefix cache (~15 % of prompt tokens in note 07; with 15 % less prefill the L4 standard knee goes 159 -> 377: the
  knee is a cliff, +-15 % prefill speed = 2x users), per-request decode cost (a ~1 ms/request term was tried in a scratch sweep: better at U 150, too pessimistic from U 600; left out).

## 4. The out-of-sample test (calibrate on the L4, predict the L40S, nothing refitted)

Calibration = two numbers from requests that met an empty L4 (run 8a, 167 requests): prefill 0.197 ms/token -> efficiency 0.169; TPOT p50 21.6 ms vs
roofline 13.8 -> +7.8 ms per step. Extra check on the same L4: bf16 batch-1 TPOT predicted 35.2 vs measured 33.9 ms (+4 %).
> **Note (2026-11-01, Step 197):** the 0.197 ms/token is a slope over all 167 idle requests of 8a; `predict_vs_measured.py` does not filter by turn while the radix cache was on, so it may mix first and later turns like the run 3 fit (note 43 correction). Not checked: the per-request file is on HF only.
> **Checked (2026-11-01, Step 198):** of the 167 idle requests, 124 are first turns (0.216 ms/token) and 43 later turns (0.052). The 0.197 is kept (within 10 %). At 0.216: calibrated Little 3 890 (not 3 918), simulator L4 standard 130 (not 159), L40S 1 694 (not 1 906), L40S prefill predicted 0.0713 (+13 %, not +3 %). `scripts/analysis/calib_first_turn.py`, `results/analysis/predict/calibration-first-turn.txt`.

```
 L40S, same two numbers          measured         predicted    error
 prefill ms/token  SGLang 256     0.0634           0.0651       +3 %
                   vLLM 256       0.0629           0.0651       +3 %           (SGLang DEFAULT chunking: 0.0414, +57 %: bigger chunks are more efficient)
 idle TPOT ms      SGLang 256     9.9              12.6         +27 %
                   vLLM 256       12.1             12.6         +4 %           (the 7.8 ms is host / launch cost: it does not transfer exactly)
 replay of the measured arrivals (calibrated simulator), 3 levels x 2 engines:
   attainment sim vs meas, strict / standard / relaxed: within 1.5 pt everywhere (U 1350 SGLang 0.885/0.983/1.0 vs 0.886/0.982/1.0)
   TTFT p90 sim vs meas: 0.34/0.34, 0.48/0.49, 0.66/0.69 s (SGLang)      TPOT p50: 12.9-15.1 vs 8.8-10.7 ms (+30-45 %, the overhead again)
 capacity from Poisson arrivals:  strict 1 278 (measured crossing ~1 260, interpolated 0.956 @900, 0.886 @1350) · standard 1 906 · relaxed 2 181 (measured: both > 1 350)
```

- Verdict: PASS for TTFT / attainment / capacity side (the L40S numbers are predicted to within a few points), PARTIAL for TPOT (+4 to +27 % idle).
  The paper model alone was 14x off on the same L40S users; the calibrated simulator is consistent with all three tiers.
- The same simulator on the L4 is NOT as good: standard 159 vs measured 260 / 320 (0.5-0.6x), relaxed 511 vs 560 / 615 (0.8-0.9x), strict < 50 vs < 150.
  Replay: standard 5 pt low at U <= 300 (vLLM U300 0.814 vs 0.912), right at U 600, too optimistic past saturation (U 900: TTFT p90 14-19 s vs 14-40 s).
  Likely causes (not isolated): the prefix cache (above), a linear TTFT model (empty-L4 intercept is -28 ms), FIFO order, Poisson vs closed-loop arrivals.
- The simulator was calibrated on 2 numbers only; no level of any run was used to fit it.

## 5. Model-size scaling (PREDICTION, NOT MEASURED; 4B on L4 and L40S is the only measured anchor)

FP8 weights + FP8 KV, chunk 256, calibration of §4 (MoE efficiency unknown, assumed equal), simulator standard users, workload as above. KV = 73 728 B / token for 4B and 8B
(36 layers x 8 KV heads x 128), 81 920 for 14B (40 layers), 131 072 for 32B (64 layers); 30B-A3B 48 layers x 4 KV heads (cached config).

```
 model          GPU    weights GB  fits   idle TPOT ms  prefill ms/tok  4k prompt s  standard users       reading
 4B   (measured) L4        4.0     yes       21.4          0.197          0.81          158              (measured ~260-320)
 4B             L40S       4.0     yes       12.5          0.065          0.27         1 819             (measured > 1 350)
 8B             L4         8.2     yes       35.3          0.401          1.64          none (<50)        prompts > ~5k tokens exceed the 2 s limit alone
 8B             L40S       8.2     yes       17.4          0.133          0.54          680
 14B            L4        14.8     yes       57.3          0.724          2.96          0                  idle TPOT already > 50 ms
 14B            L40S      14.8     yes       25.0          0.239          0.98          81
 32B            L4        32.8     NO        -             -              -             -                  weights > 24 GB
 32B            L40S      32.8     yes       45.9          0.530          2.17          none (<50)         4k prompt > 2 s alone
 30B-A3B (MoE)  L4        30.5     NO        -             -              -             -                  needs TP = 2 (not simulated)
 30B-A3B (MoE)  L40S      30.5     yes       11.7          0.138          0.22          620                weight read per 256-token chunk, ~35 ms
```

- Rule of thumb from the table: on the L40S users fall 2.7x from 4B to 8B and ~8x more to 14B (1 819 -> 680 -> 81), TPOT is fine until the weights approach 50 ms x BW
  (L4: 14B fails, L40S: 32B just passes), and the 2 s rag/code TTFT limit is the next wall (32B: 4k prompt alone 2.2 s).
- MoE: decode is as cheap as a 4B (11.7 ms) but prefill reads all experts per chunk; standard users 620 (similar to 8B). Expert routing is assumed uniform (upper bound).

## Not verified / limits

- 8B / 14B / 32B architecture numbers (layers, KV heads, head dim, hidden, parameter counts 8.19 / 14.77 / 32.76 B) are from the official model cards, NOT in the repo
  or the HF cache (no download here): assumption. The 4B and 30B-A3B configs are the cached ones.
- Calibration comes from SGLang FP8 chunk 256 on an idle L4 (167 requests); the 7.8 ms overhead does not transfer exactly (L40S idle TPOT +4 to +27 %).
- Simulator: Poisson arrivals (not the closed-loop users), FIFO, no KV limit, no prefix cache, no `max-running`, one engine (TP 1). Past saturation it is optimistic.
- Measured users are interpolations on 294-2204 requests per level (+-2 pt); L40S "measured" is a lower bound (no level fell below 0.90 for standard / relaxed).
- bf16 on the mix has no validated-U run (only the C search of note 06, which note 07 shows over-predicts); vLLM was not simulated separately from SGLang.
- Scaling rows above 4B use a prefill efficiency measured on 4B; bigger matrices are probably more efficient, so those standard-user numbers are likely LOW.
