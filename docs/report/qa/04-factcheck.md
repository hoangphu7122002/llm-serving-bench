# Fact-check: docs/report/chapters/04-performance-model.tex

Recomputed from `config/hardware.yaml`, `config/models.yaml`, the cached `config.json` of Qwen3-4B-Instruct-2507 and Qwen3-30B-A3B-Instruct-2507 (`~/.cache/llm-serving-bench/hf`, via `src/shared/hf.py`) and the formulas of `src/predict/domain/{capacity,model_spec,engine_sim,calibration}.py`; simulator outputs are parsed, not re-run (the level parquets are on HF). "HW" = hardware.yaml, "MS" = models.yaml + config.json, "MP" = `results/analysis/predict/make-predict.txt`, "CAL" = `calibration.txt`, "USR" = `users.txt`, "RP" = `replay.txt`, "SC" = `scale.txt`, "SLO" = `docs/reports/results-slo-table.md`, "N04/N07/N10/N11/N12/N14/N20/N26/N32" = docs/notes, "SCR" = `scripts/analysis/predict_vs_measured.py`, "FIG" = `docs/report/figures/src/ch04_figs.py` and `docs/report/figures/data/ch04-*.csv`.

| # | claim (short) | value in text | source | verdict |
|---|---|---|---|---|
| 1 | L4: 24 GB, 300 GB/s, 121 / 242 TFLOPS dense | table | HW; NVIDIA L4 datasheet halves the sparse 242 / 485 | ok |
| 2 | L40S: 48 GB, 864 GB/s, 362 / 733 TFLOPS dense | table | HW | ok |
| 3 | ridge L4 403 / 807, L40S 419 / 848 FLOP/B | table, text | 121e12/300e9 = 403.3; 242/0.3 = 806.7; 362/0.864 = 419.0; 733/0.864 = 848.4 | ok |
| 4 | "about 400 FLOP per byte before the L4 can use its arithmetic fully" | text | true for bf16 only (FP8 807) | fixed ("bf16 arithmetic") |
| 5 | Qwen3-4B 4.02e9 params, "model card" | input table | MS: 4,022,468,096 from safetensors metadata (models.yaml comment) | fixed (source) |
| 6 | 36 layers, 32 query heads, 8 KV heads, head dim 128 | text | cached config.json | ok |
| 7 | 2 FLOP/param/token -> 8.04e9 FLOP; weights 8.04 GB bf16, 4.02 GB FP8 | text | 2 x 4.0225e9 | ok |
| 8 | decode intensity ~1 (bf16), ~2 (FP8) FLOP/B for one request | text | 2P / (2P) and 2P / P | ok |
| 9 | weight read 26.8 ms bf16, 13.4 ms FP8 | text | 8.045e9/3e11 = 26.82 ms; 13.41 ms | ok |
| 10 | t_dec = max((W + Bck)/BW, 2PB/F) + delta | Eq. 3 | capacity.decode_step_s (dense) | ok; symbol clash B (bandwidth vs batch), P (speed vs params); fixed (BW, S(I)) |
| 11 | KV of one request at c = 2,052: 151 MB, 0.50 ms | text | 2052 x 73,728 = 151.29 MB; /300 GB/s = 0.504 ms | ok |
| 12 | step 29.5 ms at B = 32, 49.7 ms at B = 72 | text | 13.41 + 0.5043 B; MP strict TPOT 29.5 | ok |
| 13 | batch intensity bound 2P/(ck) = 53, "a fifteenth of the ridge" | text | 8.045e9 / 1.5129e8 = 53.2; 807 / 53.2 = 15.2 | ok |
| 14 | attention FLOP 4·L·n_q·d·c = 1.2e9 at c = 2,052, 15 %; attention 8 FLOP per KV byte | text (new) | 4 x 36 x 32 x 128 x 2052 = 1.210e9 / 8.045e9 = 15.0 %; 589,824 / 73,728 = 8.0 | added |
| 15 | prefill intensity 2PT/W; compute-bound at T = 403 for bf16 and FP8 | text | bf16 I = T, ridge 403; FP8 I = 2T, ridge 807 -> T = 403 | ok |
| 16 | 2,004-token prompt 67 ms FP8; 0.0332 ms/token (0.0665 bf16) | text | 8.045e9 / 242e12 = 0.03324 ms; x 2004 = 66.6 ms; MP TTFT 67 ms | ok |
| 17 | chunk 256: max(8.5, 13.4) = 13.4 ms, 0.0524 ms/token, 1.6x | text | 256 x 0.03324 = 8.51; 13.41/256 = 0.0524; /0.0332 = 1.58 | ok |
| 18 | calibrated effective ridge 0.169 x 807 = 136 FLOP/B -> chunk compute-bound above 68 tokens; calibrated model has no chunk-size effect | text (new) | 0.1687 x 806.7 = 136.1; FP8 I = 2T -> T = 68; prefill_s = max(compute/eff, memory) | added (was hidden: the draft said "the measurement points the same way") |
| 19 | measured idle decode 21.6 ms vs roofline 13.8 ms; "64 % of the roof" | fig. caption, FIG label | CAL; 13.77 / 21.6 = 0.64 | ok |
| 20 | prefill 0.197 ms/token = 40.8 TFLOPS = 16.9 % of 242 | text | 8.045e9 / 0.197e-3 = 40.8e12; /242e12 = 16.9 % | ok |
| 21 | KV per token 147,456 B bf16 (144 KiB), 73,728 B FP8 (72 KiB) | Eq. 4, text | 2·36·8·128·2; MP header "144 KiB" / "72 KiB" | ok |
| 22 | KV per token 8B 73,728; 14B 81,920; 32B 131,072; 30B-A3B 49,152 | table | 2·L·h·128 with L = 36/40/64/48, h = 8/8/8/4 | ok |
| 23 | 8B/14B/32B layers, heads, params "not in the repository" | table caption | hard-coded in SCR lines 308-314 from the Qwen model cards, never fetched (N12 last section) | fixed: rows kept, labelled assumed, source named |
| 24 | weights 8.2 / 14.8 / 32.8 / 30.5 GB | table | SCR params 8.19e9 / 14.77e9 / 32.76e9; models.yaml 30.53e9 | ok |
| 25 | mean request 2,100 tokens: 155 MB FP8, 310 MB bf16 | text | 154.8 MB, 309.7 MB | ok |
| 26 | KV pool 199,770 tokens "notes 20 and 32"; run 24a 200,067 | text, fig | N20 line 15: 199,770 (another log); N32 section 4: 200,067 (run 24a); Ch01 uses 200,067 | fixed: 200,067 (N32), 199,770 in a footnote; FIG `POOL_TOKENS` changed |
| 27 | pool = 14.7 GB; rest 5.2 GB | text, fig | 200,067 x 73,728 = 14.75 GB -> "14.8 GB"; 24 - 4.02 - 14.75 = 5.23 GB | fixed (14.7 -> 14.8) |
| 28 | paper pool (0.9 x 24 - 4.02)e9 / 73,728 = 238,410; +19 % | text | 238,410 (SC 4B L4 "KV tok"); 238,410 / 200,067 = 1.19 | ok |
| 29 | pool holds 95 requests measured, 113 on paper | text | 200,067 / 2,100 = 95.3; 238,410 / 2,100 = 113.5; MP C_kv 113 | ok |
| 30 | run 24a at 225 users: max 9 running, 12 waiting, 11 % of the pool, ~22,000 tokens | text, fig | N32 sections 3 and 4; 0.11 x 200,067 = 22,007 | ok |
| 31 | run 25c: pool 28,800 tokens, 98 % used, queue up to 11 | text | N26 results 2026-10-16 | ok |
| 32 | workload 2,004 / 96 "measured on the mix (Chapter 3)" | input table | N12 line 7: means of the requests as sent | fixed (source) |
| 33 | Z = 351.5 s as "measured" | input table | SCR line 39: mean of the spec's truncated lognormal (N06) | fixed (assumed, workload spec) |
| 34 | tier limits 0.5/1/2 s, 30/50/100 ms; rag/code x2 | text | `config/slo.yaml` | ok (cited, not restated) |
| 35 | one request in flight = 74 users "with R near 5 s" | text | 1 + 351.5/5 = 71.3; with R = 4.84 s: 73.6 | fixed (R = 4.84 s) |
| 36 | Little's law re-derived (lambda = U/(R+Z), C = lambda R) | text | already in Ch01 section 1.2 | removed (cited) |
| 37 | C = min(C_tpot, C_kv), C_kv = floor(((mM - W)/k)/(n_in + n_out)); C = 0 if prefill > TTFT; R = t_pre + n_out t_dec(C) | Eq. 5 | capacity.max_concurrency, predict_users | ok |
| 38 | standard L4 FP8: C_tpot = 72 (49.7 ms; 73 -> 50.2 ms), C_kv = 113, R = 4.84 s, U = 5,301 | text | 13.41 + 0.5043 x 73 = 50.22; 0.067 + 96 x 0.0497 = 4.838; 72 x 356.34/4.838 = 5,303 (MP 5,301, unrounded inputs) | ok |
| 39 | Table of predicted users (12 cells, C, limit) | table | MP sections bf16/fp8 L4/L40S | ok |
| 40 | FP8 vs bf16 standard 1,620 -> 5,301 = 3.3x | text | 3.27 | ok |
| 41 | bf16 strict: 26.8 ms floor leaves 3.2 ms -> C = 3 | text | 30 - 26.82 = 3.18; 26.82 + 1.009 B <= 30 -> B = 3 | ok |
| 42 | calibrated bf16 strict fails: prefill 788 ms > 500 ms | text | MP "bf16 L4 calibrated" TTFT 788 ms; 133.2/0.1687 = 790 | ok |
| 43 | L40S 2.9x bandwidth, 2x memory, FP8 standard 3.6x the L4 | text | 864/300 = 2.88; 19,087/5,301 = 3.60 | ok |
| 44 | note 4 baseline: paper 25 / 140 / 203; measured 0 / 16 / 30 | text, table | MP last section; N04 section 2 (17 fails at 70 %, 32 fails at 84 %) | ok; ratios 9 / 7 -> "8 to 9" / "6 to 7" with the failing levels; fixed |
| 45 | section title "17 to 24 times too optimistic" | heading | the range holds only for the L4 standard tier; the table spans 6 to 24 | fixed (title "6 to 24", scope sentence) |
| 46 | L4 standard: "225 (borderline), 260; first single runs gave 260 and 320" | table | 260/320 were interpolations (N10 line 25), not runs; SLO: SGLang 8a 225 pass, 12a 260 fail (3 seeds), 24a 225 0.906 +- 0.017 borderline; vLLM 8b 300 pass (1 seed), 12b 320 fail (3 seeds) | fixed: "SGLang 225 (borderline), 260; vLLM 300, 320" |
| 47 | 17x-24x: 5,301/225 = 23.6, /260 = 20.4, /300 = 17.7, /320 = 16.6 | table | arithmetic | ok ("17 to 24", scope: L4 standard, both engines) |
| 48 | L4 relaxed edge: table "450, 560" vs users.txt "~560" | table | SLO: 4e 450 = 0.982 (1 seed, pass); 12a 560 = 0.804 +- 0.125 (fail); "~560" of N10/USR was a linear interpolation | ok (450 holds, 560 fails); vLLM 600 (8b, pass), 615 (12b, fail) added; ratio 5,933/615 = 9.6 -> "10 to 13"; fixed |
| 49 | L4 strict: no level passes, best 0.752 at 150 | table | SLO 8a | ok |
| 50 | L40S strict "about 1,260 (between 900 and 1,350)", ratio 14 | table | SLO 9a/9b: 900 pass, 1,350 fail; 1,260 is linear interpolation (N10/N12) | fixed: bracket 900, 1,350, ratio 13 to 20; 1,260 marked interpolated in the L40S table |
| 51 | L40S standard SGLang 1,434 / 1,518; vLLM 1,602 / 1,687; ratio 11 to 13 | table | SLO 10a, 10b; N14 section 2; 19,087/1,687 = 11.3, /1,434 = 13.3 | ok |
| 52 | L40S relaxed 1,687 / 2,025 both engines; 9 to 11 | table | SLO; 19,087/2,025 = 9.4, /1,687 = 11.3 | ok |
| 53 | L40S edges: note 12 ">1,350" vs note 14 brackets | text | N12 written before 10a/10b; N14 found the brackets | ok (both cited, N14 used) |
| 54 | capacity search passed up to C = 5; Little -> 498 users; 0.76 at 498 | text | N07 section 3 | ok (source corrected from "note 12, section 2" to note 7) |
| 55 | "Little's law overstates U because the SLO is missed in the bursts above the average" | text | N07's reading; N11 says misses at 225 are mostly own long prompts | fixed: replaced by the measured in-flight numbers (N32), no burst mechanism claimed |
| 56 | 1.7-2.2 in flight at 225 users | text | N32 section 3 | ok |
| 57 | idle TPOT FP8 L4 13.8 vs 21.6 (1.6x); bf16 27.4 vs 33.9 (1.2x) | table | CAL; 21.6/13.8 = 1.57; 26.82 + 1125 x 147,456/3e11 = 27.37; 33.9/27.37 = 1.24 | ok |
| 58 | prefill L4 0.033 vs 0.197 (5.9x) | table | 0.197/0.03324 = 5.93 | ok |
| 59 | L40S idle TPOT 4.8 vs 9.9-12.1 (2.1-2.5x) | table | 4.655 + 0.127 = 4.78; 9.9/4.78 = 2.07, 12.1/4.78 = 2.53 | ok |
| 60 | L40S prefill 0.011 vs 0.063 "5.7x" | table, text | 0.0634 / 0.01097 = 5.78 | fixed (5.8) |
| 61 | chunk gap 0.197/0.0524 = 3.8x | text | 3.76 | ok |
| 62 | 167 idle requests of run 8a; slope through origin; eff 0.169; TPOT p50 21.6 at ctx ~1,486 -> delta 7.8 ms | text | CAL section A; calibration.py | ok |
| 63 | bf16 check: predicted 35.2 ms, measured 33.9 ms | text | CAL; 27.37 + 7.8 = 35.17 | ok ("4 % lower" dropped; it is 3.7 %) |
| 64 | calibrated Little: strict 1,854, standard 3,918 (C = 57), relaxed 5,141 | text, fig | MP fp8 L4 calibrated; USR P1 5,141 (MP 5,140) | ok |
| 65 | 3,918 = 15 to 17x the SGLang edge | text | 3,918/260 = 15.1, /225 = 17.4 | ok |
| 66 | prefill per request 2,004 x 0.197 = 395 ms; cycle 354.5 s (Z + 3 s, SCR CYCLE_S); GPU full of prefill at 897 users; 29 % at 260 | text | 394.8 ms; 354.5/0.3948 = 897.9 (USR P1b 897); 260 x 0.3948/354.5 = 0.290 | ok (898 -> 897 to match USR) |
| 67 | simulator: FIFO, chunk 256, chunk time = calibrated prefill + riders' KV reads, pure decode step otherwise; no KV limit, no prefix cache, no max-running, TP 1 | text, fig | engine_sim.py docstring and loop | ok; note: mixed iterations do not pay delta (code); ok (text says "calibrated prefill time plus KV reads") |
| 68 | Poisson rate U/(Z + 3 s); two seeds of 1,800 s, first 300 s dropped; doubling then bisection | text | SCR lines 40, 92-132 (horizon 1800, warm 300; USR header "2 x 1500 s" = kept window) | ok |
| 69 | ablation 1,919/6,388; 160/1,931; 1,894/6,362; 159/1,906; 377/2,294 | table | USR section E | ok |
| 70 | eff 0.20 = 15 % less prefill; 2.4x (159 -> 377) | text | 0.169/0.85 = 0.199; 377/159 = 2.37 | ok |
| 71 | prefix-cache hit ~15 % | text | N07 section 4 (14.9 %) | ok (section added) |
| 72 | "plus or minus 15 % prefill speed = 2x users" (N12) / "a speed known to 15 % gives a factor of two" | text | only the cheaper side was simulated (USR section E, last row) | fixed: one-sided statement, both places |
| 73 | prompt 4,000-8,000 tokens = 0.8-1.6 s at 0.197 ms | text | 0.79-1.58 s | ok |
| 74 | measured TPOT p50 22 / 39 / 53 ms at 150 / 600 / 750; simulator 23 / 40 / 54 ms | text | RP L4 SGLang: 22.3/38.5/52.8 meas, 22.9/39.6/53.5 sim | ok (sim values added) |
| 75 | 74-94 % of misses TTFT-only at U <= 300; long prefill pending (>= 3k tokens) 16-58 % vs 2-6 % | text | N11 section A (lines 7, 13-27) | ok; N11 line 123 calls it a correlation; fixed ("correlation", not "measurement agrees") |
| 76 | replay: 150 vs 225: measured 0.898 < 0.956, replay 0.850 < 0.921 | text | RP; SLO 8a | ok |
| 77 | L4 replay mean abs error 6.3 points over 33 points, max 38 (relaxed, 900) | text | FIG prints mean 0.0632, max 0.382, n = 33 | ok |
| 78 | vLLM 300 standard replay 0.814 vs 0.912 | text | RP | ok |
| 79 | L4 simulator standard 159 vs 225-320: 1.4 to 2x pessimistic | text | 225/159 = 1.42; 320/159 = 2.01; brackets now per engine | ok (wording) |
| 80 | L4 simulator relaxed 511 inside 450-560 | text (new) | USR P2 | added |
| 81 | empty-L4 TTFT intercept -28 ms | text | N12 section 4 line 88 | ok |
| 82 | L40S: 2.9x bandwidth, 3.0x FP8 peak | text | 2.88; 733/242 = 3.03 | ok |
| 83 | L40S prefill predicted 0.0651 vs 0.0634 / 0.0629 (+3 %); 9c 0.0414 (+57 %) | table | CAL section B; 0.01097/0.1687 = 0.0650 | ok; text said 9c "prefilled 57 % faster" in a draft of this revision; fixed ("model overstates the time by 57 %") |
| 84 | L40S idle TPOT predicted 12.6 vs 9.9 / 12.1 (+27 / +4 %) | table | CAL; 4.78 + 7.8 = 12.58 | ok |
| 85 | TTFT p90 SGLang 0.34/0.48/0.66 vs 0.34/0.49/0.69 | table | RP L40S SGLang | ok |
| 86 | 18 L40S cells within 1.5 points | table, text | FIG: L40S max 0.015, n = 18 | ok |
| 87 | replay TPOT p50 on L40S "+30-45 %" (N12) | text (new) | RP: SGLang 12.9/8.8 = +47 %, 13.9/9.3 = +49 %, 15.1/10.7 = +41 %; vLLM +12 to +15 % | fixed (N12's range was loose; omitted in the draft) |
| 88 | L40S strict 1,278 vs ~1,260 (+1 %) | table | USR P2; 1,278/1,260 = 1.014 | ok (1,260 labelled interpolated) |
| 89 | standard 1,906: +13 to +33 %; relaxed 2,181: +8 to +29 % | table, text | 1,906/1,687 = 1.13, /1,434 = 1.33; 2,181/2,025 = 1.08, /1,687 = 1.29 | ok |
| 90 | 0.0651 ms/token = 15,400 tokens/s; SGLang 9,800-10,400; vLLM 12,300-13,200; offered 10,500 at 2,025 -> 9,900 at 1,906; 64 % | text | 1/0.0651e-3 = 15,361; N14 section 3; 10,500 x 1,906/2,025 = 9,883; 9,883/15,361 = 64 % | ok |
| 91 | "fits the reading that the 7.8 ms is a host and launch cost" | text | not profiled | fixed (marked as our suspicion, untested) |
| 92 | weight bound 0.05 x 300 = 15 GB (L4), 0.05 x 864 = 43 GB (L40S) | text | 15.0, 43.2 | ok |
| 93 | 14B L4 idle TPOT 57 ms; 32B L40S 46 ms; 32B 4k prompt 2.2 s | text | SC: 57.3, 45.9, 2.17 | ok |
| 94 | L40S users 1,819 -> 680 (2.7x) -> 81 ("about 8") | text | SC; 2.68; 680/81 = 8.4 | ok (8.4) |
| 95 | MoE idle TPOT 11.7 ms "as fast as a 4B" | text | SC: 11.7 vs 4B L40S 12.5 | ok |
| 96 | MoE chunk of 256 reads all 30.5 GB, 35 ms on L40S; 620 users | text | touched = 1 - (15/16)^256 ~ 1; 30.53e9/864e9 = 35.3 ms; SC | ok |
| 97 | scaling panel (b) "prefill of a 4,096-token prompt alone", MoE 0.22 s | figure | SC "TTFT 4k" = prefill_s(m, g, 4096), one pass; chunked = 0.138 ms x 4,096 = 0.57 s (dense rows identical) | fixed: FIG uses chunked time (MoE L40S 0.6 s), caption says "in chunks of 256" |
| 98 | scaling caption: 1,819 vs 1,906 because one run's requests, 1,200 s vs two runs, 1,800 s | caption | SCR line 346 (horizon 1,200, warm 200), section_scale uses pool_of(l4) | ok |
| 99 | "user counts of larger models are probably too low" | text | N12 says "probably"; untested | fixed (marked untested) |
| 100 | 30B-A3B: 128 experts, 8 per token, 48 layers, 4 KV heads; 3.35 B active | text | cached config.json; shared 1.54e9 + 28.99e9 x 8/128 = 3.35e9 | ok |
| 101 | "strict tier needs FP8" | text | FP8 strict also fails on one L4 | fixed ("necessary, not sufficient") |
| 102 | datasheet 17-24x, calibrated 15-17x, simulator 1.4-2x low (L4), up to 1.3x high (L40S) | text | rows 47, 65, 79, 89 | ok |
| 103 | Figure calibration (bars for datasheet / measured / calibrated) | figure | duplicated Table 4.6 and the L40S table | removed (CSV kept) |

Figures checked against their CSVs and sources (Read of every PNG): roofline (ridge 403 / 807, stars at 0.37 and 40.8 TFLOPS), decode-prefill (C = 32 / 72 datasheet, 17 / 57 calibrated = MP; KV line at 113; L40S label moved off the legend), kv-memory (now 200,067 tokens, 14.8 GB, 95 requests), paper-vs-measured (= ch04-users.csv and SLO brackets), simulator (= engine_sim.py), replay (= ch04-replay.csv, other runs from ch01-attainment.csv; 10a points = SLO), scaling (= ch04-scale.csv; panel b now chunked).

## Conflicts resolved

- **L40S edges, note 12 vs note 14.** Note 12 had only lower bounds (standard 0.98 at 1,350). Note 14 measured the brackets (SGLang 1,434-1,518, vLLM 1,602-1,687, relaxed 1,687-2,025). The chapter uses note 14 and says that note 12 predates it.
- **L4 relaxed edge 450-560 vs about 560.** "About 560" (note 10, `users.txt`) is a linear interpolation from single runs. The measured bracket is 450 (run 4e, one seed, 0.982) and 560 (run 12a, three seeds, 0.804 ± 0.125, fails). The table keeps 450, 560 and adds vLLM 600, 615.
- **KV pool 199,770 vs 200,067.** 200,067 is in note 32, section 4 (run 24a), and in Chapter 1; 199,770 is in note 20 from another log of the same configuration (0.15 % apart). The text and figure use 200,067; a footnote names 199,770.
- **"Plus or minus 15 %".** Only the cheaper direction was simulated (`users.txt`, section E). Both places now say that the factor 2.4 is for 15 % less prefill time and that the other direction was not simulated.
- **17-24x scope.** It is the standard tier of one L4 (5,301 against 225-320 across both engines). The section title now says 6 to 24 (all rows of the table) and the text states the scope of 17 to 24.
- **8B / 14B / 32B model-card numbers.** They are in the repository, but only as hard-coded values in `scripts/analysis/predict_vs_measured.py` (lines 308-314), taken from the Qwen model cards and never checked against a fetched `config.json`. The rows are kept and labelled "assumed" with this source; 4B and 30B-A3B come from the cached configs.

## Step 195 update (2026-11-01): fit, ceiling, engine limits, power cap

Checked against the repo on 2026-11-01. "CF" = `results/analysis/report/cost-fit.txt`; "FP" = `docs/report/figures/data/ch04-fit-params.csv` (written by `docs/report/figures/src/nov_figs.py` from the run 3 parquet files, recomputed in this pass); N43/N44 = notes 43/44.

| # | claim (short) | value in text | source | verdict |
|---|---|---|---|---|
| 1 | pooled TTFT fit (Step 186) | a 61 [17, 109], b 0.127 [0.099, 0.154], n 538; a 73 [33, 112], b 0.115 [0.090, 0.139], n 554 | CF section 1; FP rows "all" (same values) | ok |
| 2 | TPOT fit | c 34.1 / 33.5 ms; d 3.24 / 3.26 ms per sequence; synthetic d 1.16 | CF section 1 | ok ("3.2 ms", "1.2 ms") |
| 3 | decode bandwidth | 246 GB/s = 82 % (bf16), 193 GB/s = 64 % (FP8) | N43 section 3 | ok (modelled bytes / measured time, said so) |
| 4 | split by turn (new) | first: 0.231 [0.218, 0.250] n 250, 0.206 [0.196, 0.224] n 259; a 43 [-2, 87], 61 [26, 89]; later: a 122 [108, 138], 124 [111, 138], b 0.008, 0.009 | FP (bootstrap 2000, seed 0, cost_fit.bootstrap_ols) | ok, recomputed; 0.21751 rounds to 0.218 |
| 5 | share of bf16 peak | 52 / 58 % pooled; 29 / 32 % first turns | 0.0665 / b (CF section 3 bf16 floor) | ok |
| 6 | later turns flat "because the radix cache holds the history" | reading | parquet has no cached-token column; SGLang radix on by default (N44 section 1) | marked "our reading" |
| 7 | ceilings | 897 (0.197), 1,397, 1,545 (pooled), 768, 859 (first turns); prefill share at 225 users 15 to 29 % | CF section 2; FP users_ceiling, busy_at_225 (0.293, 0.262) | ok (modelled) |
| 8 | engine limits | max_running_requests 2048, max_prefill_tokens 16,384, chunk 4096, pools 52,311 (25 requests) and 154,342 (73), largest running 30 at U 32 (g2), queue unbounded, retraction only in 0.6B logs; vLLM not stored | N44 sections 1 to 3 | ok |
| 9 | power cap | clock 1,503 of 2,040 MHz (74 %), cap flag 85 % of samples; 0.169 / 0.737 = 23 % | CHANGELOG step 190; our arithmetic | ok; "peak scales with clock" stated as an assumption |

Conflict found: note 43 section 2 reads the pooled bf16 fit (52-58 % of the bf16 peak) as "part of the gap is the 256-token chunk". The same files split by turn show the pooled slope mixes cached later turns (flat at about 122 ms); first turns run at 29-32 % of the bf16 peak. The report gives both and does not use the note's reading. Note 43 is not edited here.
Not checked: whether the 167 idle requests of run 8a behind 0.197 ms/token mix first and later turns (no per-request file of 8a in git).
