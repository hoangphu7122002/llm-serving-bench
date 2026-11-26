# Fact-check: docs/report/chapters/05-single-gpu-optimisation.tex

Checked against docs/notes (04-12, 14, 15, 21, 22, 40), docs/results (final-capacity-summary, results-slo-table), docs/plan/roadmap.md, docs/ADR/0004, configs/*.yaml, docs/CHANGELOG.md, results/** (levels JSON, capacity.json, probe.parquet via ch05 CSVs, server logs, smoke.json, metadata.json). Figure data: docs/report/figures/data/ch05-*.csv re-compared with the SLO table and run files; all 11 PNGs opened and read. "SLO" = results-slo-table.md, "CAP" = final-capacity-summary.md, "N04" = note 04, etc., "CSV" = docs/report/figures/data. Derived numbers recomputed by hand.

## Conflicts resolved (which source decides)

| conflict | decision | deciding source |
|---|---|---|
| standard edge 225 vs 260 / 320 | headline = about 225, borderline (0.906 +- 0.017, mean - sd 0.889 is just under the rule); 260 / 320 are single-seed rough values and fail with 3 seeds (0.886, 0.861); 240 was cut | CAP edge table; CHANGELOG step 98; SLO rows 24a, 12a, 12b |
| relaxed edge | holds at 260 (SGLang) / 320 (vLLM) by mean - sd (0.953 / 0.922); 560 / 615 fail (0.679 / 0.701); true edge between, not located | N15 section 2; SLO |
| TensorRT-LLM dropped (2026-10-11) vs run 2026-10-14 | it was run (smoke 2026-10-13, screen 19b 2026-10-14), gate failed, then stopped; roadmap lines 11, 27, 119, 159, 172, 262 are stale. Meta sentence about the roadmap removed from the chapter | N22 sections 7-8; results/runs/20261014-0200_session19b_trtllm-l4-screen (smoke.json, SLO rows 19b) |
| prefix cache +9 vs 8.2 points | text uses 8.2 (0.777 - 0.695), "8 points" elsewhere; note 07's +9 is from rounded 0.78 - 0.69 | results/runs/20261009-1254_session4_quant-cache/report/report.md; SLO rows 4/cache-on, cache-off |
| note 04 KV pool "3.95 GB left for KV" | 3.95 GB is free memory after CUDA-graph capture; pool = 52,311 tokens, K and V 3.59 GB each | server logs of spike base-4b and session 3 probe (lines "KV Cache is allocated", "avail mem=3.95 GB") |
| tier-rule wording ("p90" in GLOSSARY / config comments) | rule = request-level share >= 0.90 (pass_ratio), 3 seeds: mean - sd >= 0.90; sentence about the glossary replaced by "not the 90th percentile of a latency" | configs/slo.yaml; SLO header |
| relaxed baseline edge 30 users (N04) | 28: U=30 scores 0.897 (< 0.90), U=28 scores 0.948 | results/g2-baseline-qwen3-4b/20260927-151950/levels |
| think time median 104 / p90 1,033 / mean 352 (N06) | 103 / 1,032 / 351.5 | configs/workloads/assistant-mix.yaml comment; capacity.json z_mean 351.502; chapter 3 |

## Claims

| # | claim | value in text | source | verdict |
|---|---|---|---|---|
| 1 | first baseline users strict / standard / relaxed | 0 / 16 / 30 | N04 section 2; levels JSON | fixed (0 / 16 / 28; 4 places incl. summary, heading, table, figure label) |
| 2 | final: standard about 225, relaxed 260 ok / 560 fail, strict never | text | CAP; N15 | ok (wording "just under the rule" added) |
| 3 | paper model 17 to 24 times too optimistic | 17-24 | N12 section 2: 5,301 / 320, / 260, / 225 | ok (16.6, 20.4, 23.6) |
| 4 | L4 24 GB, 300 GB/s, 121 / 242 TFLOPS, PCIe 25 GB/s; L40S 864; H100 3,350 | table, text | configs/hardware.yaml | ok |
| 5 | weight floor 8 GB / 300 = 26.7 ms; 4 GB = 13.3 ms | text | arithmetic | ok |
| 6 | Lightning 0.79 credits/h; Modal for L40S and TRT-LLM | table | N06 section 5; metadata.json (24a also platform modal) | fixed (24a added to the Modal list) |
| 7 | parity TPOT p50 33.6 vs 33.9 / 41.1 vs 41.1 | table | N06 section 5 | ok |
| 8 | model: 36 layers, 8 KV heads, head 128; 8 GB bf16 / 4 GB FP8, block-wise E4M3 | table | N12 section 5; models.yaml | ok |
| 9 | SGLang 0.5.20, vLLM 0.30.0, TRT-LLM 1.3.0rc29, Python 3.12, CUDA 13.0 | table | N04, N09, trtllm-versions.txt, metadata (3.12.13), env.txt (CUDA 13.0.2) | ok |
| 10 | weights 7.71 GB, pool 52,311 tokens, K / V 3.59 GB | text | server log base-4b | ok |
| 11 | bytes per token 36x8x128x2x2 = 147,456 = 144 KiB; FP8 73,728 | text | arithmetic | ok |
| 12 | pool 52,311 -> 77,171 (weights FP8, 4.30 GB) -> 154,343; ratio 2.95; 104,622 = 2 x 52,311 | text | logs weights-fp8-4b, fp8-full-4b; 154,343 / 52,311 = 2.951 | ok |
| 13 | 3.95 GB is free memory after graph capture, not the pool | footnote | logs | ok (resolves N04) |
| 14 | TTFT / TPOT / ITL definitions | text | metrics.py, N04 | ok |
| 15 | tier table 0.5 / 1 / 2 s, rag-code x2, TPOT 30 / 50 / 100 ms | table | configs/slo.yaml | ok |
| 16 | 50 ms = 20 tok/s; 30 ms = 33 tok/s | text | arithmetic | ok |
| 17 | pass rule: attainment >= 0.90 of all requests | text | slo.yaml pass_ratio | ok (glossary sentence replaced) |
| 18 | mix 76.6 / 13.4 / 10 %; turns median 2 p90 9; think truncated 3,600 s | text | N06 header; spec yaml | ok |
| 19 | think median 104 / p90 1,033 / mean 352 | text | spec comment, capacity.json | fixed (103 / 1,032 / 351.5) |
| 20 | synthetic 1,000 in / 250 out, Z = 30 s | text | N04 | ok |
| 21 | harness fix: 30 / 56 / 68 -> 104 / 136 / 176 (0.6B) | text | N04 section 1 (strict / standard / relaxed) | ok |
| 22 | warm-up 30 s, window >= 600 s, stationary start | text | config.resolved.yaml of 12a (30, 600, max 900, true) | ok |
| 23 | users back off after a failed turn | text | users.py failure_backoff_s | ok |
| 24 | worked example C=3, R=5.33, Z=351.5 -> 200.9; 67 users per request; 1.5 % | text | capacity.json R=5.3278 -> 200.93; 5.33/356.8 = 1.49 % | ok |
| 25 | probe: C = 1, 4, 8, 16 (later 32), 1-3 min; 24 to 44 requests at C=1 = 2 to 4 points | text | probe.parquet n; 1/44, 1/24 | ok |
| 26 | capacity search "at least 300 requests per level" | text | CSV n = 51 (C=1) to 340 | fixed ("300 s per level, 51 to 340 requests") |
| 27 | validation: 10 min, 300 to 1,400 requests | text | SLO n 294-1,421 | ok |
| 28 | seeds 1, 2, 3; rule mean - sd (n-1) >= 0.90 | text | SLO header | ok |
| 29 | seeds of one level differ 2 to 5 points | text | N15 section 1: SGLang 260 0.861-0.898, vLLM 320 0.811-0.898 | fixed (up to 4 and 9 points) |
| 30 | SGLang runs of 2026-10-10 about 5 points lower | text | N09 section 5 | ok |
| 31 | 163 rows in the SLO table | text | 164 table lines incl. header | ok |
| 32 | quality tiers; tier 3 (GSM8K) dropped 2026-10-09, CHANGELOG step 15 | text | roadmap line 78; CHANGELOG step 15 ("no GSM8K") | ok |
| 33 | quality pack: 50 tasks per kind, seed 0, thresholds 1 pt / 3 % / 2-3 pt, noise floor widening | text | quality-pack.md | ok |
| 34 | chat agree 68 % between two bf16 runs | footnote | N07 section 2; CSV | ok |
| 35 | baseline table, 6 rows x 3 tiers | table | CSV / levels JSON (N04 rounds to 2 decimals) | fixed (3 decimals, row U=28 added; 0.97 / 0.70 text -> 0.966 / 0.699) |
| 36 | paper model 25 / 140 / 203 | table | N04 section 2 | ok |
| 37 | worked example: 116 requests in 300 s, cycle 41 s, R about 11 s, C = 4.3 (4.5), TPOT 44 ms, roofline 33 ms | text | N04 sections 2-3 | ok |
| 38 | strict impossible in bf16: TPOT 31 to 34 ms | text | N04; probe 33.9 | ok |
| 39 | standard 9 times below paper (16 vs 140) | text | 8.75 | ok |
| 40 | TPOT p50 33.8 -> 60.8 ms, ITL p99 35 -> 243 ms, C 0.2 -> 11.0 | text | N04 section 3 | ok |
| 41 | step time 33.9, 37.2, 44.3, 53.9, 47.9, 61.7 ms at 1, 4, 8, 12, 16, 29 | text, fp8 fig (b) | N04 section 3; CSV step-time | ok |
| 42 | floor 26.8 ms, 79 % of bandwidth | text | N04 (26.8 incl. KV); 26.7 / 33.9 = 79 % | fixed (26.7, consistent with the equation) |
| 43 | +27.8 ms over 28 extra requests, 1 ms each; KV reads 0.49 ms per 1,000 tokens | text | arithmetic: 1,000 x 147,456 / 300e9 = 0.49 ms | ok |
| 44 | "sampling over 151,000 tokens ... prime suspect" | text | N04 (hypothesis, worded as such) | ok |
| 45 | default chunk 4,096; 1,112 prefill batches; ITL p99 about 230 ms vs median 41 ms; C about 5 vs 11-12 | text | N04; log chunked_prefill_size=4096 | ok |
| 46 | mix capacity search: 0.917 (C=3), 0.789 (C=4), 0.942 (11), 0.849 (12), strict 0.137 | text | CSV capacity-c | ok |
| 47 | users 0 / 201 / 471; 11 x (8.40 + 351.5) / 8.40 = 471 | text | capacity.json | ok |
| 48 | at C=4 TTFT met by 95-97 %, TPOT by 77-90 %, 209 requests; 16 ms headroom | text | N06 section 2 | ok |
| 49 | 3,000-token prompt about 0.5 s prefill | text | N06 (0.59 s at 0.197 ms/token) | ok (approximate) |
| 50 | split: chat 2 %, rag 42 %, code 64 % before first token at C=1 | text, fig split (a) | CSV split: 2.5, 42.3, 63.7 % | ok |
| 51 | ADR-0004 file name | footnote | docs/ADR/0004-optimization-order-after-baseline-diagnosis.md | fixed (name) |
| 52 | overview table verdicts | table | N06-N11 | ok; FP8 row "about 2x users" -> "about 2x the capacity estimate" (fixed) |
| 53 | ladder: 201 -> 214 -> 498 estimates | text, fig ladder (a) | capacity.json x3 | ok |
| 54 | FP8 E4M3 "4 bits exponent, 3 mantissa"; scale per 128 x 128 block | text | Micikevicius 2022; N22 section 1 | ok; claim "cannot cover the range with one scale" removed (not textbook-safe); E5M2 sentence added (gradients in training) |
| 55 | 242 vs 121 TFLOPS; weight-only FP8 does not speed prefill | text | hardware.yaml; textbook (prefill compute-bound) | ok |
| 56 | FP8 step 33.9 -> 21.6 ms (20.8 spike), -36 % | text | N12; spike report 20.8; (21.6 - 33.9)/33.9 = -36.3 % | ok |
| 57 | "about 8 ms per step engine cost independent of weights" | text | N12 +7.8 ms; bf16 gap 33.9 - 27.4 = 6.5 | fixed (gap stated, no causal claim) |
| 58 | probe: TPOT p50 24 / 27 vs 38 / 45 ms; attainment 0.94 / 0.92 vs 0.82 / 0.62 at C = 4 / 8 | text | CSV probe session 4 | ok |
| 59 | capacity table rows (C, users) | table | capacity.json x3: 0/0, 3/201, 11/471; 3/214, 12/556; 2/219, 5/498, 26/1,297 | ok |
| 60 | worked FP8: 5 x (3.57 + 351.5)/3.57 = 497 (498); 498/214 = 2.3; strict C=2 219 | text | capacity.json R 3.5666 | ok |
| 61 | probe caption: 24 to 195 requests, EAGLE3 C=1 44 requests, others 24-25 | caption | CSV probe | ok |
| 62 | validation at 498: 900 s, 1,197 requests, 0.757 / 0.41 / 0.91 | text | N07 section 3; SLO row 4 (0.757, 0.406, 0.911) | ok |
| 63 | 300 / 375 / 450 -> 0.850 / 0.838 / 0.817 | text | SLO 4d | ok |
| 64 | 61 TPOT misses, 54 with a gap > 300 ms; median longest gap 601 ms; 600/9 = 67 ms; about 27 ms | text | N07 section 7 | ok |
| 65 | 498 is 2.2 times the final result | text | 498/225 = 2.21 | ok |
| 66 | KV: 144 -> 72 KiB; 0.49 ms; spike TPOT 20.8 vs 21.0 | text | arithmetic; spike report | ok |
| 67 | KV usage < 6 % (vLLM 7a), L40S <= 12 % | text | N09 section 3; N14 section 3 | ok |
| 68 | "benefit of FP8 KV mostly bandwidth and head-room" | text | no measurement (spike: KV traffic invisible) | fixed (now: not visible in these tests, expected at longer context) |
| 69 | quality table, 5 rows x 9 columns | table | CSV quality (all cells re-rounded) | ok |
| 70 | FP8 accuracy -0.5 to +0.1, PPL -0.2 to +0.9 %, needle 100 | text | CSV: -0.52 .. +0.15; -0.20 .. +0.89 % | ok |
| 71 | vLLM quote -8 points = 4 of 50 tasks; widened tolerance 8.5 | text | N15 section 4 | ok |
| 72 | INT4 -1.1 to -1.2 points, +5 to +11 % PPL; 17.1 / 15.4 = 1.11 (+10.9 %) | text | CSV: -1.08/-1.19/-1.08; +10.9/+5.3/+5.3 | ok |
| 73 | first check KL 0.027, top-1 95.4 % | text | N06 section 6 | ok |
| 74 | chat agree 12-20 % FP8, 68 % bf16 pair | text | CSV | ok |
| 75 | INT4: TPOT 15 / 18 vs 24 / 27 ms; strict 0.80 / 0.72 vs 0.68 / 0.55; tps 250 / 264 vs 267 / 305; both pass to C about 8; NVFP4 KV needs Blackwell | text | CSV probe 4c, N07 sections 1, 5 | ok |
| 76 | default SGLang chunk 4,096 tokens | text | server log | ok |
| 77 | chunked prefill description ("one piece per step together with decode steps") | text | Sarathi; SGLang mixed-chunk flag | fixed (chunk = between decode steps; mixed chunk = same pass, as figure) |
| 78 | stall estimates 50 / 101 / 202 / 807 ms at 0.197 ms/token; 8 steps for 2,004 tokens | text | arithmetic; N12 | ok; "consistent with stalls seen" -> default is an upper estimate (L40S default chunks 35 % cheaper per token) |
| 79 | prefill 0.197 ms/token calibrated on 167 requests | text | N12 section 4 | ok |
| 80 | U=450, four chunks: relaxed 0.951 / 0.982 / 0.934 / 0.931; TTFT p90 1.12 / 1.64 / 1.63 / 1.33 | text | SLO; N07 section 9 | ok |
| 81 | chunk fig: standard 0.817 / 0.842 / 0.799 / 0.818; gap 617 / 104 / 120 / 196; TPOT miss 12.9 / 4.6 / 13.0 / 14.0; TTFT miss 6.5 / 13.0 / 12.0 / 9.0 | fig chunk, CSV | SLO; N07/N09 | ok |
| 82 | 617 -> 104 ms; 12.9 / 4.6 = 2.8; TTFT misses 6.5 -> 13.0 | text | arithmetic | ok |
| 83 | chunks 512 / 1,024 "keep most of the TTFT cost" | text | TTFT misses 12.0 / 9.0 vs 13.0 | fixed (numbers stated) |
| 84 | 0.842 - 0.817 = 2.5 points | text | arithmetic | ok |
| 85 | L40S prefill 0.0414 vs 0.0634 ms/token "57 % more" | text | 0.0634 / 0.0414 = +53 % (N12's 57 % compares the prediction 0.0651 with 0.0414) | fixed (53 %) |
| 86 | probe: chunk 256 ITL p99 363 -> 72 ms (C=8); TTFT p50 1.2 / 6.3 s at C = 16 / 32 | footnote | CSV probe 4 | ok |
| 87 | backends: TPOT 33.9 at C=1, 59-68 at C=16; attainment rows; memfrac 0.8; 0.85 OOM; chunk512 ITL 162 vs about 700 | text | CSV probe 3b; N06 | ok |
| 88 | FlashInfer variant 214 vs 201 (+6 %), 556 vs 471 (+18 %) | text | 214.46/200.93 = +6.7 %; +18.0 % | fixed (+7 %) |
| 89 | torch.compile: 44.1 vs 39.7 ms at 6 running; 0.746; lpm 0.785; queue p90 2-3 | text | N07 section 10 | ok |
| 90 | torch.compile mechanism (decode graphs only, CUDA graphs already removed launch cost) | text | N07 section 10 (sourced, from code reading) | ok (note-sourced) |
| 91 | lpm = longest cached prefix first | text | SGLang schedule policy (textbook) | ok |
| 92 | prefix cache: radix tree (SGLang), hashed blocks (vLLM), LRU eviction | text | SGLang / vLLM papers | ok |
| 93 | 16,014 cached tokens in a repeated 16k prompt | text | spike prefix-report.log, report.json | ok |
| 94 | 90.4 %, 899 / 797 / 102 | text | chapter 3 | ok |
| 95 | prefix table: 0.393 / 0.777 / 0.932 / 14.9 %, 216 ms; off 0.327 / 0.695 / 0.912, 359 ms; HiCache 0.414 / 0.782 / 0.939 / 14.6 %, 226 ms; 826 requests; 8 GB host | table | session 4 report.md; SLO | ok |
| 96 | 8.2 points; 359 -> 216 ms = -40 % | text | 0.777 - 0.695; -39.8 % | ok |
| 97 | why the cache lifts 8 points ("long histories ... cause misses") | text | no direct source | fixed (marked as our reading) |
| 98 | vLLM hit 13-14 % (7a, 7b) | text | N09 sections 1, 7 | ok |
| 99 | "few users reach a second turn in 10 min" (Z about 6 min) | text | N07 section 4 | ok |
| 100 | HiCache adds nothing, pool never filled | text | N07 section 4 | ok |
| 101 | speculative decoding definition; verification in one pass | text | Leviathan 2023 | ok (textbook) |
| 102 | EAGLE3: draft head on hidden states; 3 steps, 4 draft tokens; SGLang-format draft for 2507 | text | g3-probe-v2.yaml (steps 3, topk 1, 4 tokens); N04 | ok |
| 103 | "three tokens cost one step" | text | ignores draft cost | fixed |
| 104 | EAGLE3 TPOT 41.2 vs 33.9 (+22 %); 0.51 / 0.20 / 0.08 vs 0.85 / 0.70 / 0.31; TPOT 105 vs 59 at C=16 | text | CSV probe | ok |
| 105 | C=1 "difference of one or two requests" | text | 0.91 (44) vs 0.84 (25) is within +-4 points of one request | fixed (wording) |
| 106 | why it should not help (spare arithmetic needed; competing draft) | text | textbook + N06 | ok |
| 107 | n-gram: first request 122 s on 0.6B | text | spike report.json ttft_ms 122,169 | ok |
| 108 | MTP not an option (no MTP head) | text | ADR-0004 | ok |
| 109 | L4 58 SMs; green contexts; 5 failures 4j-4n and their causes (gpu_id, -0.099, OOM 22.01/22.03 GiB, IndexError with 4 and 3 groups); stopped 2026-10-11 | text | N09 sections 2, 8 | ok ("patched ... after run 4j" fixed, patch came with PR #74) |
| 110 | vLLM: 0.607 vs 0.842; Marlin warning text; sm89 fallback; TTFT misses 32 %; triton backend 0.825; budget 512 0.780 | text | N09 sections 3, 7 | ok (kernel order is "from source reading, not re-checked", stated) |
| 111 | vLLM budget counts decode tokens | text | N09 section 3 | ok |
| 112 | engine facts table (idle TPOT 21-23 / 23-25 / 80 ms; start-up 1-2 min / about 7 min; users 260 / 320 / not reached) | table | CSV ttft-length, best-case; smoke.json tpot 80.7 ms; N09, N14 | ok |
| 113 | TRT-LLM start-up 221 s | table | 19b smoke.json ready_s 224.8 (221 s is the 19a smoke) | fixed (225 s) |
| 114 | TRT-LLM per-tensor FP8 on sm89 in the docs; block-FP8 unclear; prefix block reuse on | table | N22 section 1 | ok |
| 115 | SGLang vs vLLM: edges 260 / 320, relaxed 560 / 615, 0.956 / 0.953 at 225; U=600 0.71 vs 0.52; TTFT p90 750: 7.5 vs 13.6 s | text | N10 section 1; SLO | ok |
| 116 | 3-seed: 0.886 +- 0.021, 0.861 +- 0.045 | text | SLO | ok |
| 117 | vLLM TPOT misses 0.8 vs 4.6 %, TTFT 16.9 vs 13.0 % | text | N09 section 7 | ok |
| 118 | ROUGE-L agreement 52-55 % vs 58-61 %, 4 to 7 points; canary 35-86 % vs 100 % | text | N11 section D | ok |
| 119 | L40S: 0.982 / 0.985 at 1,350; TPOT p50 8.8-13.4 vs 22-27 ms; edges about 1,450 / 1,650; 10,000 / 13,000 tokens/s; TTFT p90 28.8 s at 2,025; KV <= 12 %; stopped after about 60 min | text | N10 section 2; N14 sections 1-3 | ok |
| 120 | L40S 2.9 x price, 5.2-5.6 x users | text | N14 section 2 (L40S Modal $2.3 vs L4 Lightning $0.79) | fixed (price basis stated; Modal-L4 basis would give about 2.1 x) |
| 121 | best case: 43-46 tok/s = 58-62 % of 75; 169-180 at C=4; 616-641 at C=16; vLLM 2,570; SGLang 1,122 -> 866 -> 1,753; short 1-25 | text | N21; CSV best-case | ok |
| 122 | TRT screen: gate +10 %; Modal, 1 seed, 2 levels; 0.667 / 0.672; strict 0.373 / 0.317; relaxed 0.929 / 0.907; n 523 / 615, 0 failed; 19-22 points below references; TPOT 80 vs 23 ms | text | N22 sections 6-8; SLO 19b | ok |
| 123 | OpenMPI ob1 + TCP fix | text | N22 section 7 | ok |
| 124 | "roadmap still says dropped on 2026-10-11" | text | repository inconsistency, not report content | removed (replaced by dates of the trial) |
| 125 | vLLM "gives deterministic answers under load" | text | only the canary test (100 %) | fixed (worded as the canary result) |
| 126 | SGLang start-up 1-2 min vs vLLM 7-9 min | text | spike ready 65-80 s; N09, N14 | ok |
| 127 | final command line (flashinfer, mixed chunk, fp8_e4m3 KV, chunk 256) | text | engine_cmd.txt of 12a and 24a | ok |
| 128 | final table (7 rows) | table | SLO rows 8a, 24a, 12a, 12b | ok (bold = mean - sd >= 0.90 verified per cell) |
| 129 | worked 0.906 - 0.017 = 0.889; 0.886 - 0.021 = 0.865; 0.973 - 0.020 = 0.953 | text | arithmetic | ok |
| 130 | chat lowest at the edge (0.869 / 0.842) vs 0.88-0.91 | text | N15 section 3 | ok |
| 131 | relaxed 0.953 / 0.922 hold; 0.679 / 0.701 fail | text | arithmetic from SLO | ok |
| 132 | strict never; best 0.752 at U=150; 2,500-token prompt >= 0.5 s; 4k+ prompt TTFT 0.83-1.36 s; 13 % / 29 % of mix; TPOT p90 32-35; <= 0.87; per class 0.642 / 0.618 / 0.463 | text | N11 section C; N15 section 2; CAP | ok |
| 133 | 74-94 % TTFT-only; 16-58 % vs about 2 %; 2.9 % | text | N11 section A | ok |
| 134 | TTFT empty server 0.05-0.09 s (<1k) to 0.83-1.36 s (>=4k) | text, fig split (b) | CSV ttft-length | ok |
| 135 | utilisation "92 to 100 % at U=150" | text | N11 section B: util p50 (mean is 70 %) | fixed ("median") |
| 136 | 72 W cap from U=225; tok/s 0.26-0.30 per user; plateau 190 / 228; "70 to 85 requests in flight" | text | N11 section B (p90 in flight: SGLang 85, vLLM 40 at U=900) | fixed (per engine) |
| 137 | steps in users (16, 201, 214, 498, 0.757, 225); no validated bf16 mix value (U=214 gave 0.42, not steady) | text | N06 section 3-4; N07 | ok |
| 138 | $1.1 per GPU-hour Modal L4; 225 / 1.1 = 205; N10 330-400 users per $/h at $0.79 | text | CAP; N10 section 3 (260 / 0.79 = 329, 320 / 0.79 = 405) | ok |
| 139 | paper model table 3,907 / 5,301 / 5,933; 3,918; 897; 159 | table | N12 sections 1, 3 | ok |
| 140 | ratios 20 / 17 (24), 11 / 10; worked 20.4, 16.6, 23.6; synthetic 9 | table, text | 5,301 / 260 etc.; 5,933 / 560 = 10.6, / 615 = 9.6 | ok |
| 141 | 0.197 vs 0.033 ms (5.9 x, 17 %); 2 x 4e9 / 242e12 = 0.033 ms; TPOT 21.6 vs 13.8 = 1.6 x | text | N12 section 2 | ok |
| 142 | 2,004 x 0.197 = 0.39 s; 354.5 / 0.395 = 897 | text | arithmetic | ok |
| 143 | simulator 159 = 0.5-0.6 x measured; L40S prefill 0.0651 vs 0.0634 (+3 %); within 1.5 points; knee 159 -> 377 | text | N12 sections 3, 4 | ok |
| 144 | "What did not help" list (33.9 ms, 22 %, 6 to 10 points, FP4, HiCache, vLLM Marlin, TRT, PD mux) | text | rows above | ok |
| 145 | pattern (i): "decode step is set by memory traffic of the model" | text | contradicts per-request overhead of effect (a) | fixed (stated as measured: 79 % of the bandwidth limit) |
| 146 | summary bullets | text | rows above | ok (0 / 16 / 28 fixed) |
| 147 | limits: "standard edge between 225 and 260 ... may be below 225" | text | CAP "open" line | fixed (edge at most about 225) |
| 148 | all ref / cite keys, 11 figures exist | n/a | pdf build: 0 errors, no undefined references, no Overfull | ok |

## Figures (PNG opened and compared with CSV / script)

| figure | check | verdict |
|---|---|---|
| method | boxes match definitions (tiers, 0.90, mean - sd, x2 TTFT for rag / code) | ok |
| baseline | (a) CSV capacity-c; (b) CSV baseline-synthetic; annotation said "relaxed 30" and pointed at U=17 | fixed (28, arrow at U=16) |
| ladder | (a) 201 / 214 / 498; (b) points and error bars = SLO rows 4, 4d, 8a, 4e, 12a, 24a; label overlapped an error bar | ok (label moved) |
| probe | all curves equal CSV probe; EAGLE3 C=1 0.91; chunk256 C=32 = 0 | ok |
| fp8 | (a) 27.4 / 13.8 / 33.9 / 21.6; (b) step times equal N04 / N07 | ok |
| quality | bars equal CSV deltas (INT4 +10.9 %, vLLM quote -8); gate line drawn at -3 for quote while caption states the 8.5 widening | ok |
| stall | schematic, (b) interleaved, (c) one pass; matches the corrected text | ok |
| chunk | four panels equal CSV u450-variants | ok |
| split | 2 / 42 / 64 % at C=1, 2 / 29 / 30 % at C=16; (b) equal CSV ttft-length | ok |
| engines | (a) SLO rows incl. TRT 0.667 / 0.672; (b) N10 p90; (c) N21; (d) L40S rows (U=2,700 invalid levels outside the axis) | ok |
| heatmap | cells equal SLO; showed 2 decimals and bold for mean >= 0.90 (0.906 +- 0.017 looked like a pass; 0.898 looked like 0.90) | fixed (3 decimals, bold = passes the rule, caption updated) |

## Fixed
- Relaxed baseline edge 30 -> 28 users (0.897 at U=30), table with 3 decimals and U=28 row, text, summary, figure label.
- Think time 104 / 1,033 / 352 -> 103 / 1,032 / 351.5.
- Platform list: run 24a was on Modal. TRT-LLM start-up 221 -> 225 s.
- Seed spread "2 to 5 points" -> up to 4 (SGLang) and 9 (vLLM) points; capacity search "at least 300 requests" -> 51 to 340.
- L40S prefill penalty 57 % -> 53 %; FlashInfer gain +6 % -> +7 %; floor 26.8 -> 26.7 ms.
- L40S price ratio now states its price basis; utilisation "median"; in-flight per engine.
- Mechanism claims softened or marked as our reading: E4M3 one-scale statement, engine cost "independent of weights", FP8 KV benefit, why the prefix cache helps, stall estimates vs default, "three tokens cost one step", EAGLE3 C=1 gap, "deterministic under load", pattern (i).
- Added E5M2 sentence; chunked prefill (between decode steps) vs mixed chunk (same pass) separated.
- ADR file name; roadmap meta sentence; glossary meta sentence; "standard edge" wording in intro and limits; heatmap caption.

## Removed
- "The roadmap still says dropped on 2026-10-11 ..." (repository inconsistency, not for the reader).
- "The repository glossary words this as p90 ..." (same).

## Needs human check
- docs/plan/roadmap.md still says TensorRT-LLM "dropped 2026-10-11" (lines 11, 27, 119, 159, 172, 262) although it was run on 2026-10-13/14; also ADR-0004, docs/GLOSSARY.md ("all at p90") and note 04 ("30 users", "3.95 GB left for KV") carry the old wording. The chapter now follows results and notes 22 / 15.
- Relaxed baseline 28 vs 30 users: other documents (slides, note 04, ADR-0004) quote 30.
- Tier-3 quality benchmark (GSM8K): chapter says dropped 2026-10-09 (CHANGELOG step 15 says "no GSM8K" in F19); roadmap line 78 still lists it.
- vLLM block-FP8 kernel order (sm90 only before Marlin) is from source reading in note 09, never re-checked; stated as such in the chapter.
- Quality-pack "FP8, SGLang" row: notes do not say explicitly whether the FP8 label covers FP8 weights plus FP8 KV (assumed, as in the session-4 winner).
- Sessions 4 / 4c / 11a quality raw files: bf16 references are reused from two sessions with unverified flags (N15 section 4).

## Revision after the audit (2026-10-23, see audit-ch05.md)

New or changed numbers and statements; every row re-checked against its source.

| # | claim (revised text) | value | source | verdict |
|---|---|---|---|---|
| 149 | share of requests with prompts of 4,000+ tokens | 13 to 17 % (was "about 13 %") | N11 section A ("4k+ token prompts (13-17 % of requests)") | changed |
| 150 | share with 3,000+ tokens | 24 % of 1,120 requests, run 24a (was "29 %", unsourced in CAP) | N32 section 2 via chapter 3 table (266 of 1,120) | changed |
| 151 | empty-server TTFT p50 of 4,000+ token prompts vs the 1.0 s rag/code limit | 0.83 to 1.36 s, "near or above" (was "above even") | CSV ttft-length: 0.85 / 0.83 at U=225, 1.36 / 1.32 at U=150 | changed |
| 152 | TPOT-only cap on strict | 0.82 to 0.87 (was "at most 0.87") | N11 section C: 0.874 / 0.857 / 0.863 / 0.819 | changed |
| 153 | own long prompts among misses at U=225 | 9 of 15 (SGLang), 8 of 16 (vLLM) | N11 section A | new |
| 154 | "long prefill pending" is a correlation | stated | N11, "Not verified / limits" | new |
| 155 | simulator on the L4 vs measured | 159 vs 225 to 320, 0.5 to 0.7 times (was 0.5 to 0.6 vs 260/320) | N12 section 4; 159/225 = 0.71, 159/320 = 0.50 | changed |
| 156 | simulator split: datasheet 1,919, prefill speed only 160, decode overhead only 1,894 | text | N12 section 3 | new |
| 157 | likely causes of the L4 simulator gap, not isolated | prefix cache, linear TTFT, FIFO, Poisson arrivals | N12 section 4 | new |
| 158 | C-search over-estimate cause | "not isolated" (was "bursts that Little's law averages away") | N07 sections 3 vs 7 (flat 0.850 / 0.838 / 0.817); N06 section 4 (in-flight p90 about 2x mean) | changed |
| 159 | 7.8 ms per-step gap | "not profiled" (was "the weight bytes do not explain") | N12 sections 2, 4 | changed |
| 160 | bf16 floor named | 26.7 ms weights only; 27.4 ms with KV (figure fp8) | N12 section 2; arithmetic | clarified |
| 161 | per-request 1 ms per step | sampler suspicion refuted, cause not found | N04 section 3; N06 section 1 | new |
| 162 | torch.compile mechanism | from note 07's code reading | N07 section 10 | wording |
| 163 | INT4 kernel explanation | note 07's attribution, not profiled | N07 section 1 | wording |
| 164 | chunk 512 / 1,024 TPOT misses mostly rag and code | text | N07 section 9 | new |
| 165 | chunk 256 relaxed 0.982 vs default 0.951 | text | SLO 4d, 4e | ok |
| 166 | L40S edges 5.2 to 5.6 times the single-run L4 edges (260, 320) | 1,450/260, 1,650/320 | N14 section 2 | basis stated |
| 167 | load-generator start fix numbers, 1.5 % of time waiting, warm-up 30 s, window 600 s | unchanged | rows 21, 22, 24 | ok |

Removed from the chapter (not results of this chapter, or duplicated):
- Users per dollar (225 / 1.1 = 205; 330-400 per $/h at $0.79) and the L40S price ratio 2.9x: Chapter 9 owns cost (rows 120, 138).
- Table of the tier limits, TTFT/TPOT definitions, Little's-law display, decode-floor equation, KV bytes per token derivation (147,456 B), E4M3/E5M2 bit layout, default-chunk 807 ms estimate, 3.95 GB footnote, 16k-token prefix spike, PD-mux run details beyond the five failure kinds, "163 rows": duplicated teaching or repository detail (rows 4-5, 11, 13, 15-17, 54, 78, 93, 109, 31).
- Table of the baseline levels (same data as Figure baseline (b); paper numbers 25 / 140 / 203 kept in text).
- Figures heatmap and quality: heat map duplicated Table final and Figure engines (a); the quality figure drew the quote gate at -3 while the caption said 8.5. Table quality now states the gates and the widening.

Figures redrawn (`docs/report/figures/src/ch05_figs.py`): method (load generator, 1 × L4, tiers by reference), baseline (users U, 1,000), ladder (single seed open, three seeds filled with error bars, legend and label moved), probe (legends below, plain log ticks), chunk (axis from 0, 3 decimals, 4,096 / 1,024), split ("% before 1st token"), engines (invalid U = 2,700 dropped, label and legend moved, plain ticks). All PNGs opened after redraw; values unchanged (same CSVs).

> Reprice (2026-10-23): every price-dependent number in this file (1.1 USD/h, users per USD/h, USD per 100 users, scaling-simulation costs, "27 % lower") is superseded by `reprice.md`; the base is now 0.80 USD per L4-hour, GPU only.

## Step 195 update (2026-11-01): TensorRT-LLM budget 2,048 on one L4, TPOT tail

Checked on 2026-11-01. "34a/34c/34b" = `results/runs/20261030-{1130,1420,1231}_session34{a,c,b}_*/report/report.md`; "C192" = CHANGELOG step 192.

| # | claim (short) | value in text | source | verdict |
|---|---|---|---|---|
| 1 | setup | Modal, one L4, FP8 + FP8 KV, block reuse, chunked prefill, max_num_tokens 2,048, U 150/225/300, seed 1; 34c same plan and seed, new container; noise label clean | `configs/plans/trtllm/trtllm-l4-b2048.yaml` header; CHANGELOG steps 190, 191 | ok |
| 2 | Table trtllm-l4 | strict 0.583/0.557, 0.511/0.528, 0.432/0.420; standard 0.767/0.768, 0.772/0.789, 0.788/0.776; relaxed 0.927/0.917, 0.935/0.933, 0.949/0.948; requests 288/289, 417/417, 553/553; no failure or reject | 34a, 34c "Every repeat" and tier tables (reject rate 0.000) | ok |
| 3 | SGLang column | 0.898 (8a U150), 0.906 +- 0.017 (24a), 0.860 (4e U300) | `docs/results/results-slo-table.md` rows 8a, 24a, 4e | ok |
| 4 | half busy at 150 | util 50 % (34c) and 88 % (34a) at U150, 99 % at U300 in both | CHANGELOG steps 191 and 190 | ok; the two runs differ at U150 and the text gives both |
| 5 | TPOT tail | TTFT p50 0.36-0.37 vs 0.30 s; TPOT p50 27 vs 23 ms; >50 ms 19.5 / 18.5 vs 1.0 %; 21.6 % at U150; p90 55/71/129 vs 30/31/40 ms | C192 | ok (hand-copied; parquet not in git) |
| 6 | "about a fifth close to the 21-23 % that miss" | 1 - 0.767..0.789 = 0.211..0.233 | 34a/34c | ok, "overlap not counted" stated |
| 7 | 2,048-token chunk takes about 0.4 s | 2,048 x 0.197 ms = 0.403 s | note 12 calibration | ok (modelled) |
| 8 | limits | about 400 vs 2,053 requests; U 225 vs 200; one seed; TTFT shares not reported | C192 "Not done / limits" | ok |
| 9 | length-wait pointer | 39-73 % vs 2-8 % | `results/analysis/report/length-wait.md` pending vs no pending, runs 12a/12b/32a/32b/33a/33b: 0.388-0.730 vs 0.018-0.080 | ok |
| 10 | power cap pointer | cap flag 85 %, clock 1,503 of 2,040 MHz | CHANGELOG step 190 | ok |
| 11 | baseline footnote | note 04 correction gives 28 relaxed users | `results/g2-baseline-qwen3-4b/20260927-151950/levels/U=28.json` 0.948, `U=30.json` 0.897 | ok |
