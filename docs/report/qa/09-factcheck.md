# Chapter 9 fact-check (2026-10-23)

Sources: `docs/reports/final-capacity-summary.md` (FCS), `results-slo-table.md` (SLO), `autoscale-sim.md`, notes 06, 10, 12, 14, 15, 16, 21, 22, 38, 39, CHANGELOG step 152, `docs/report/figures/data/ch09-*.csv` (recomputed from level files), `workloads/specs/assistant-mix*.yaml`, `docs/ops/runbook-gpu-session*.md`, `scripts/vendors/modal/app.py`. Cross-chapter: Ch1, 3, 5 (this branch), Ch4 (report-ch04b), Ch6 (report-ch06b), Ch8 (report-ch08b).

| Claim | Source | Result |
|---|---|---|
| 1xL4 standard 225 borderline, 0.906 ± 0.017, mean-sd 0.889; fails 260 (0.886 ± 0.021) | FCS, SLO 24a, 12a | ok |
| 2xL4 640 (0.931 ± 0.014) → 800 (0.894 ± 0.009); 4xL4 1,200 (0.924 ± 0.006, 18g+18m pooled) → 1,500 (0.838, 1 seed) | FCS, SLO, ch09-per-seed.csv | ok (pooled sd 0.0061) |
| Relaxed: 1xL4 260 (0.973 ± 0.020) → 560 (0.804 ± 0.125); 4e 450 0.982 single; 2xL4 800 → 1,100 (0.844, 1 run) | SLO | ok |
| 4xL4 relaxed 1,800 (0.930, 1 run) → 2,400 (0.787) | SLO 18h | ok, kept; text now says 1 run and that FCS lists 1,500 (0.925, also 1 run) |
| "1,500 as 3-seed-safe relaxed figure" (coordinator note) | SLO 18h/18i | **not 3 seeds**: 1,500 is a single run. Highest 3-seed relaxed level is 1,200 (0.970; 0.976 ± 0.003). Text states this |
| Per GPU 225/320/300; per USD 205/291/273; relaxed 236/364/409 | arithmetic at 1.1 USD | ok (FCS rounds to ~290/~270; Ch8b table shows 291/273) |
| Brackets 225-260, 320-400, 300-375 per GPU | FCS | ok |
| Price 1.1 USD/L4-h all-in, 0.80 GPU only (0.000222 USD/s); L40S 2.3 / 1.95 | runbook-modal table, note 39 | ok; labelled assumed |
| Host scales 4 CPU + 16 GiB per GPU, so 1.1 per GPU on 2 and 4 L4 | app.py `cpu=CPU*n`; note 16 §5 (~2.2 USD/h for 2xL4) | **fixed** (text said only 2xL4 used 8 cores; now cites app.py for all) |
| Evidence table: requests per seed 323-422, 413-527, 1,034-1,100, 1,267-1,348, 1,900-2,039; 2,627; 2,371; lag p99 6.8/15.2/12.5/16.2/11.5/14.3/37.9 | ch09-per-seed.csv, SLO | ok (16.2 at 800 is 15f; 43.6 is the 15c single run) |
| Tier-curve readings: 0.842→0.506 (1xL4 450→560); 0.709 at 1,100 2xL4; 0.636 at 2,400 4xL4; strict best 0.770 at 800 4xL4 | SLO | ok |
| L40S: 1,434 / 1,602 standard; fails 1,518 / 1,687; strict 900 (0.956, 0.945) → 1,350 (0.886, 0.881); relaxed 1,687 → 2,025; 623 / 697 per USD; 3.0x / 2.3x | SLO, ch09-l40s.csv | ok |
| L40S prefill 0.0634 vs 0.197 ms/token = 3.1x; stopped by hand after ~1 h | Ch4b, note 14 | ok |
| Per-class 260 users: chat 0.869, rag 0.906, code 0.914; 2xL4 640: 0.935/0.911/0.937; 4xL4 1,200: 0.925/0.898/0.949; 800 rag 0.835 ± 0.042 | note 15 §3, ch09-class.csv | ok |
| Strict per class "rag 0.38-0.51, chat 0.60-0.73, code 0.56-0.67 across the three layouts" | ch09-class.csv | **fixed**: ranges mixed in the 800-user level not in the figure; now 0.46-0.51 / 0.64-0.73 / 0.62-0.67 at the plotted levels |
| Rag first-prompt median 3,354, p90 5,996; 1 s / 0.197 ms = 5,076 tokens | assistant-mix.yaml | ok (Ch3 gives p90 5,991 trace / 5,992 spec: Ch3 to check) |
| "Edge of two L4 is set by rag" | one level, 3 seeds | **softened** to "we read" |
| Gateway run: U 4/8/16/32, standard 0.73/0.83/0.83/0.87, relaxed 1.00/1.00/0.96/1.00, strict 0.02-0.09, TTFT p50 0.45-0.47, p95 1.26-1.35, TPOT 34-37, 22-158 requests, peak 7 of 8 slots, mean C 2.4 | CHANGELOG 152 | ok |
| C modelled 0.3/0.7/1.3/2.6 (R 1.8, Z 20) | Eq. ch01-little | ok |
| Direct bf16: TTFT p50 0.12-0.16, p95 1.30-1.64, TPOT 33-40; 51-209 requests | ch09-direct-bf16.csv, SLO session 3 | ok |
| +0.31 s shift: 0.961/0.945/0.917 → 0.882/0.891/0.857 | ch09-direct-bf16.csv | ok (modelled) |
| U=4 point "1.8 standard errors (0.085)" | own computation | **fixed**: SE inconsistent with any stated p; replaced with binomial P(X ≤ 16 \| n=22, p=0.88) = 0.04; 4×120/21.8 (was /22) |
| Entry overhead 0.13 s same region, "0.2 to 0.5 s" cross region | note 38 data 0.30/0.43/0.49; Ch8b | **fixed** to 0.30-0.49 s (matches Ch8; note 38 summary says 0.2-0.5) |
| Pool not pinned to a region | Ch8b §gateway (CHANGELOG 132) | ok |
| 8 slots hold 1,156 users at Z = 351.5 s | 8×353.95/2.45; 2.45 s from Ch1 §1.2 | ok, now cites Ch1 and notes CHANGELOG's ~90 users is at Z = 20 s |
| "scaler's slot trigger fires late" | Ch8b says reading, untested | **fixed**: marked as reading, untested |
| Capacity search through Modal ~1 USD/level | note 38 | ok |
| Cost table (all-in/GPU, standard/relaxed, 5 layouts) | 100·n·p/U | ok, all 20 cells recomputed |
| 1,000 users: 5 L4 5.5 USD (0.55/100); 4xL4 4.4 (0.44); 2×(2xL4) 1,280 modelled | arithmetic | ok |
| 3.67 and 5.83 USD per 1,000 user-hours | Ch8b §cost, autoscale-sim | ok; 5.83 now labelled modelled |
| Tokens/s at edge 57/164/321, L40S 371; USD/M 5.32/3.72/3.80/1.72; best case 1,122 → 0.27; 5 % | ch09-edge-rates.csv, note 21 | ok |
| Mac 62.7 tok/s, 3.89 USD/M, 0.878 USD/h, 41 users → 2.14 USD/100 users, 4.4x | note 39, Ch8b | ok (Ch8b once says "about 40") |
| Price sensitivity 281/400/375 at 0.80; +38 %; marketplace 0.32-0.34; factor 3.3 | runbook-gpu-session.md | ok |
| U(Z) table: 21/67/383, 60/191/1,089, 112/359/2,041, 133/429/2,439; req/s 0.62/1.77/3.32/3.95 | Eq. ch09-think, edge-rates.csv | ok (modelled) |
| R = 3 s "the wait that note 12 adds" | note 12: cycle 354.5 s | **fixed** wording; cites Ch5 §model |
| Prefix cache "8 points" in think-time paragraph | SLO 4/cache-on vs off | **fixed** to 8.2 (Ch1 says 9: Ch1 to check) |
| Mix table: class means 1,126/3,760/2,511 prompt, 114/23/23 output; GPU time 449/458/475; 390/791/536; 229/217 users | ch03-pd-shares/costs.csv, spec shares | ok (modelled); added note that the mean prompt counts first turns (vs 2,004) |
| Ch4 simulator factor 2.4 for 15 % less prefill | note 12 (159 → 377) | ok, labelled modelled |
| Tier/pass-line: 1.2-2.5x, ≥1.25, ≥1.5; at 0.85: 300/400/300 per GPU; at 0.80: 450/400/450; +25-33 % | SLO, script output | ok |
| Paper model 5,301 / 19,087; simulator 159 / 1,906; ratios 24/17/18/13; 0.7 and 1.3; 318 and 636; 2.0x, 1.9x, 1.4 | note 12, Ch4b | ok |
| "1.4 is the gain Ch6 attributes to routing" | Ch6b §replicas: round robin passes 520 | **fixed**: now a reading, untested; cites round robin result |
| TP=2: 0.880 at 400, 0.641 at 800, paper 2.3x; PD 45 %/124 %, collapse 520-800 | SLO 15b, Ch6b | ok |
| Strict L40S 1,278 vs 900-1,350 | Ch4b §oos | ok |
| Ladder 201/214/498; 0.757, 0.850; +2.5 (0.842 vs 0.817); +8.2 (0.777 vs 0.695); 2.2x, 2.3x, +42 % | notes 06, 07, SLO | ok |
| bf16 validation 214 users 0.416 not steady state | note 06 §4 | ok |
| Ablation bars (all 19) | ch09-ablation.csv vs SLO | ok; caption **fixed** (it said labels state 3-seed references; only one label does) |
| TRT-LLM: gate +10 %, 0.667/0.672, 80 vs 23 ms, 1.5 USD | note 22 | ok; "gate failed by 19 points" **fixed** to "18.9 points below vLLM" |
| PD 2P+2D: 2,416 of 2,629; 84 % busy (1,500×5.7×0.197/2) | SLO 18k, Ch6b §pd | ok; 5.7 tokens/s/user now explained |
| Sticky 0.834 vs 0.838, 39.4 % vs 14.1 %; admission 14.9 %, 0.751; MoE 0.669 at 160 | SLO, Ch6b | ok |
| Seeds at 225: 0.889/0.923/0.907; 520: 0.902-0.956 | ch09-per-seed.csv | ok |
| Interpolated 260 / 320 (note 10) | note 10 | ok |
| Lightning 8a/12a, Modal 24a; TPOT 33.6 vs 33.9 | note 15, Ch5 setup table | ok |
| Lag "43.6 ms at 800 users ... those two levels may be pessimistic" | SLO 15c vs 15f | **fixed**: 3-seed 800 had 16.2 ms; only the 1,100 single run (58.8 ms) is flagged |
| Prompts at most ~8,000 tokens | spec max 7,954 | ok |
| Summary: "chunked prefill helped" | +2.5, inside 5-point noise | **fixed** (within noise) |
| Summary: relaxed "up to at least" | 1,800 is one run | **fixed** |

## For the coordinator (not edited here)

- FCS lists ~290 / ~270 users per USD; Ch8b table and Ch9 use 291 / 273 (exact division). Ch8b does not show 290/270.
- Ch3: rag p90 5,991 / 5,992 vs 5,996 in `assistant-mix.yaml`.
- Ch1 L96: prefix cache "9 points at about 15 %" vs 8.2 at 14.9 % (Ch5, Ch9).
- Ch8b L244: Mac "about 40 users" vs 41 elsewhere in Ch8b.
- Note 38 summary says cross-region +0.2 to +0.5 s; its data (and Ch8b, Ch9) are 0.30-0.49 s.

> Reprice (2026-10-23): every price-dependent number in this file (1.1 USD/h, users per USD/h, USD per 100 users, scaling-simulation costs, "27 % lower") is superseded by `reprice.md`; the base is now 0.80 USD per L4-hour, GPU only.

## Step 195 update (2026-11-01): length-wait, soak, power cap, TensorRT-LLM row

"LW" = `results/analysis/report/length-wait.md` (CHANGELOG step 188); "C190/C191" = CHANGELOG steps 190 and 191.

| # | claim (short) | value in text | source | verdict |
|---|---|---|---|---|
| 1 | Table wait, counts and rates | all cells (12a 260/560, 12b 320/615, 32a/32b 320, 33a/33b 520) | LW rows "pending >=3k" and "no >=3k pending" | ok |
| 2 | share of TTFT misses behind a pending prompt | 80, 91, 87, 92, 78, 82, 85, 85 % | n x rate per group (our arithmetic) | ok; CONFLICT: step 188 says "about 50-70 %"; the counts give 78-92 %, text says so and uses the counts |
| 3 | ratio pending / not pending | 9 to 22 times | 0.730/0.080 = 9.1 ... 0.398/0.018 = 22.1 | ok |
| 4 | short prompts | 7.9 % (<1k) vs 18.4 % (>=3k) at 12a U=260 | LW | ok |
| 5 | L40S | 0.051 vs 0.001, 9a U=1350 | LW (engine column "?"; 9a = SGLang L40S per results-slo-table) | ok |
| 6 | offload hit by bucket and miss behind pending | 0.314->0.454, 0.324->0.489, 0.127->0.191; 0.388->0.398, 0.490->0.462 | LW | ok |
| 7 | engines of the runs | 12a SGLang, 12b/32/33 vLLM, 32b/33b with 64 GiB host tier | PLAN.txt of runs 32/33; Ch5, Ch7 | ok |
| 8 | 24a missing | never pushed to HF | LW "Runs that could not be computed"; step 188 | ok |
| 9 | soak 34b | standard 0.923, strict 0.695, relaxed 0.983; 2,053 requests ok; TTFT p90 1.77/1.17/0.91/1.10/1.36/1.19 s; VRAM 23.42 -> 23.52 GB; clock 1,503 vs 2,040 MHz; cap 3,061 of 3,608 (85 %); power 64.9 W mean, 76.4 W max | 34b light report; C190 | ok |
| 10 | stored power of earlier runs | 66-72 W mean, p90 73 W (12a, 12b, 32a/b, 33a/b) | C190 "Power across stored runs" | ok; clocks not recorded before step 187, said so |
| 11 | 34c telemetry | 50/96/99 % busy; cap 25/89/94 %; clock 1,822/1,639/1,541 MHz | C191 | ok |
| 12 | failed table, TensorRT-LLM 2,048 row | -13.4 (0.772 - 0.906), -11.7 (0.789 - 0.906); 18.5-19.5 % | 34a/34c; 24a; CHANGELOG step 192 | ok; row not in the ablation figure, text says so |
| 13 | summary additions | 78-92 %; no drift at 200 users, one seed | rows 2 and 9 | ok |
