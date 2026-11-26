# Final audit, group A: Chapters 1, 2, 3, 4

Date: 2026-10-24. Scope: `docs/report/chapters/01-introduction.tex`, `02-background.tex`, `03-workload-trace-analysis.tex`, `04-performance-model.tex`, their figures (`docs/report/figures/src/ch0{1,2,3,4}_figs.py`, 34 PNGs viewed) and this file. Checked against `docs/report/STYLE.md`, `docs/report/qa/audit-ch01-ch03.md`, `audit-ch04.md`, `docs/results/final-capacity-summary.md`, `docs/results/results-slo-table.md`, notes 04, 06, 07, 12, 20, 32, 39, 42, CHANGELOG steps 147 to 168, the level files of `results/g2-baseline-qwen3-4b/20260927-151950/`, and the final text of chapters 5 to 10. No GPU, Modal or AWS command was run.

Final truth used: 1 x L4 standard about 225 (borderline, 0.906 +- 0.017), relaxed 260 (three seeds) with a single-seed pass at 450; bf16 baseline 0 / 16 / 28 users; 2 x L4 640; 4 x L4 1,200; 0.80 USD per L4-hour (GPU only), 281 / 400 / 375 users per USD per hour, 1.1 USD all-in as sensitivity; FP8 2.3 times in the search over requests in flight; prefix cache +8.2 points at 14.9 % hits; chunk 256 inside the 5-point noise; TensorRT-LLM budget-256 failure was a setting (L40S budget 2,048 holds 1,518); HiCache 64 GB gain at one seed; Dynamo router gain from load balance.

## Issues and fixes

| # | Where | Issue | Fix |
|---|---|---|---|
| 1 | ch1 Table `tab:ch01-rq`, RQ3 | Listed chunked prefill of 256 as a gain, although it is inside the 5-point noise band (ch9 ablation); "about twice" for FP8 | FP8 2.3 times in the search over requests in flight; prefix cache 8.2 points at 14.9 %; chunk 256, INT4, speculative decoding within noise or lost; L40S TensorRT-LLM at budget 2,048 holds 1,518 |
| 2 | ch1 RQ1, Q5, Q6 rows | RQ1 gave no number; Q5 omitted the gateway SLO run; Q6 omitted Dynamo and "steady state" for the 20 to 24 % | RQ1: 43.7 % / 75.8 % and code 11 to 51 %; Q5: 0.73 to 0.87 at 4 to 32 users on one bf16 L4; Q6: steady state, one seed, Dynamo load balance |
| 3 | ch1 contribution 3 (ch5) | Prefix cache "9 points at about 15 %" (ch5/ch9: 8.2 at 14.9 %); FP8 "about double"; TensorRT-LLM only as "stopped" | 8.2 at 14.9 %; FP8 214 to 498 (2.3 times, 498 then failed validation); torch.compile -9.6; L4 screen kept, L40S result moved to item 6 |
| 4 | ch1 contribution 6 (ch7) | No 64 GB HiCache run, no TensorRT-LLM L40S, no Dynamo A100 | Added: hit 16.0 to 29.2 %, attainment 0.582 to 0.770 at one seed; budget 2,048 holds 1,518, budget 256 was the setting; router +8.5 to 21 points from load balance (same 5 to 9 % hit rate) |
| 5 | ch1 contribution 7 (ch8) | Cold start "from 291 s" (ch8/ch10: 235 to 291 s); AWS "mixed results" | 235 to 291 s; A and D passed before the scaler fix, three runs missed gates after it |
| 6 | ch1 contribution 8 (ch9) | Mac and Lambda limit attributed to ch9 (they are in ch8, Sections `ch08-mac`, `ch08-deploy`); Mac "29 tokens per second for one request" is the aggregate at C=1 (per-request 31.9, note 39) | Mac and Lambda moved to item 7 with 32 / 63 tokens per second; item 8 rewritten with what ch9 contains and 281 / 400 / 375 users per USD (205 at 1.1 USD) |
| 7 | ch1 edge paragraph and report structure list | Per-dollar values missing; ch7/ch8/ch9 descriptions out of date | Values added; ch7 adds TensorRT-LLM/Dynamo runs, ch8 adds the Mac, ch9 lists class results, sensitivity and ablation |
| 8 | ch1 two `\paragraph` run-ins | "Requests and latency" directly under its subsection heading; "The workload through the four Vs" | Removed; first sentence of the 4V paragraph rewritten |
| 9 | ch1 Figure `fig:ch01-attainment` | Legend covered the 1 x L4 point at 750 users; caption named only the extract script | Legend moved to the empty lower left of the right panel; both scripts named |
| 10 | ch1 Figure `fig:ch01-slo-tiers` | Legend box covered the relaxed-region boundary | Legend placed below the panels |
| 11 | ch2 Table `tab:ch02-engines` | TensorRT-LLM row ended at the failed L4 screen; Dynamo "described" only | L40S budget-2,048 result; Dynamo router run on two A100 |
| 12 | ch2 quantisation and offload paragraphs | FP8 "about doubled the users" cited to ch1; no 64 GB result; 20 to 24 % without "steady state" and cited via ch1 | 2.3 times in the search over requests in flight (ch5); 64 GB result at one seed (ch7); steady state, note 20 |
| 13 | ch2 KV cache section | Re-derived 147,456 / 73,728 and the pool facts (200,067 tokens, 14.8 GB, 95 requests, 9 running, 11 %) that ch4 owns | One sentence each with a pointer to Eq. `ch04-kv` and Section `ch04-kv` |
| 14 | ch2 PD split paragraph | "served 0.000 of the requests"; cited ch1 contributions; implied the PCIe link was the cause | "no request met the standard tier"; cites ch6, and ch7's finding that the single prefill queue mattered more than the link |
| 15 | ch2 Figure `fig:ch02-kv-growth` | Rotated "first token" label ran into the legend | Label moved between the two curves |
| 16 | ch3 arrivals paragraph | Clause chain "if ...; we assume this; the traces do not show it" | Two sentences |
| 17 | ch3 engines paragraph | Self-assessment "The ranking is robust, the decimals are not" | Plain statement of what held in all runs and why the decimals carry less weight |
| 18 | ch3 sessions | Prefix cache re-taught and pointed to ch5 (home is Section `ch02-prefix`); hit rates 13 to 15 % only | Pointer to ch2; added 16 to 23 % after a 20-minute warm-up (ch7 runs 29a/29b), which supports the short-level cause |
| 19 | ch3 limits | Four argued bullets | One paragraph |
| 20 | ch3 figures | "1000", "2048", "1032", "4000" without separators; think-time "mean" label crossed by its line and the red curve; bursts annotation ran past the axes | Separators; labels drawn on the top axis below the curve; annotation in two lines inside the panel |
| 21 | ch4 Table `tab:ch04-gap`, relaxed bf16 row | "30, 32", ratio "6 to 7"; the level files give 0.948 at 28 and 0.897 at 30 (ch5, ch9: 28) | "28, 30", ratio 7; caption cites the level files; section title and text "6 to 24" -> "7 to 24" |
| 22 | ch4 Table `tab:ch04-gap` relaxed L4 row, Figure `fig:ch04-paper-vs-measured`, simulator paragraph | 450 is a single-seed pass; ch5/ch9 give 260 (three seeds) as the relaxed hold | Marked "450 (one seed; 260 with three)"; caption says so; 511 placed between the single-seed pass at 450 and the three-seed failure at 560 |
| 23 | ch4 scaling caption | Explained 1,819 vs 1,906 (L40S) but not 158 vs 159 (L4) | Both explained |
| 24 | ch4 other sizes | "is unknown" | "We did not measure ... and assume" |
| 25 | ch4 Figure `fig:ch04-replay` | Legend of (c) covered an L4 point; "1×L4" spacing; "2000" tick | Legend upper left; "1 × L4"; "2,000" |
| 26 | ch4 three tables | Underfull boxes in p-columns | `\raggedright` columns |

Numbers re-checked and correct: ch1 attainment ladder (8a), pass-rule examples, strict values (0.599 / 0.546 to 0.632 / 0.668), 17.5 to 1 sent-mix ratio (94.6 / 5.4), 205 = 225 / 1.1; ch2 2,285 requests per hour and 2,856 per USD, batching 17 / 14 steps, speculative 2.53 / 1.95 / 1.01; ch3 tables against `results/traces/*.csv` as in `03-factcheck.md`; ch4 ratios 140/16-17, 203/28-30, 5,933/450-560, 17,661/900-1,350, 19,087/1,434-2,025, replay 33 L4 points (mean 6.3, max 38 points) and 18 L40S cells (max 1.5) printed by `ch04_figs.py`. No company name or logo in any of the 34 figures (the page header carries the university logo only).

Build: `make -C docs/report pdf` exit 0, and a private `latexmk -xelatex` copy (the shared build raced with other agents once): 0 errors, 0 undefined references or citations, 0 Overfull and 0 Underfull boxes in chapters 1 to 4. The only sparse pages in pages 28 to 88 are full float pages (pp. 31 and 65), not half-empty.

## Residual items for a human

- The one-L4 relaxed hold is reported two ways across the report: 260 (three seeds, ch5/ch9/ch10) and 450 (single seed, which passes the one-seed rule; ch4 table and figure). Ch4 now marks both; decide whether ch4 should switch to 260 only.
- Ch1 contribution 7 is long (system, AWS, Lambda quota, Mac). It is complete but could be split into two items if the page budget allows.
- The `fig-ch01-capacity.png`, `fig-ch01-memory.png`, `fig-ch01-roofline.png` and `fig-ch03-attainment-by-length.png` files are drawn but not used by any chapter.
- "10 to 14 % more users for vLLM on the L40S" (ch1 item 3) rests on interpolated single runs (ch5: about 1,450 against 1,650); the run-level holds (1,434 against 1,602) give 12 %.
