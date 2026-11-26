# Final audit, group D: whole-report fact-check

Date: 2026-11-01. Worktree `Triton-wt-factcheck`, branch `docs/report-factcheck-final` (from `origin/main` at `e3dcdfe`). No GPU, Modal, AWS or HF call. Four checkers (abstract + Ch1-3, Ch4-5, Ch6-7, Ch8-10 + appendix) traced each number to the repo; the lead merged the results, applied the source corrections and built the PDF.

Sources: CHANGELOG steps (up to 195), `docs/notes/` 04-44, `docs/reports/` (final-capacity-summary, results-slo-table, cost-per-user, autoscale-sim), `results/runs/*/` light reports, level and metadata JSON, `results/analysis/report/` (cost-fit, length-wait, calibration, replay, users, strict), `docs/report/figures/data/*.csv` with `SOURCES.txt` and `figures/src/*.py`, `config/` (slo, models, hardware, plans), `endpoint/` config, the Makefile, and the trace parquet (read-only from the main checkout).

## Totals

| | count |
|---|---|
| numbers and claims checked (estimate per checker) | about 2,300 (abstract 20, Ch1 150, Ch2 110, Ch3 230, Ch4 170, Ch5 200, Ch6 180, Ch7 200, Ch8 190, Ch9 230, Ch10 110, appendix 520) |
| text fixes in the report | 43 (of which 11 add the 0.197 caveat) |
| correction lines added to sources | 11 lines in 6 files |
| items left unverifiable | 19 (listed per chapter) |
| headline numbers wrong anywhere | 0 |

## Known issues (task priority 4)

- **Step 186 pooled fit (52-58 %).** "52 to 58 %" now appears only in Ch4, in the sentence that says the pooled $b$ is not a prefill speed, and the Table ch04-fit and Figure ch04-fit captions label the "all" rows as mixed. Ch4 had used the pooled ceilings (1,397, 1,545) as prefill speeds in the ceiling range; Ch4 and Ch10 now give 768 to 897 users (first turns and the 0.197), Ch9 "about 770 to 900". Correction lines in note 43 and CHANGELOG step 186.
- **Step 188 "50-70 %".** Recomputed from the counts of `length-wait.md`: 79.9, 90.7, 86.6, 92.1, 77.5, 82.2, 84.8, 84.7 % → 78 to 92 %. Ch9 and Ch10 use the counts. Correction line in step 188.
- **0.197 ms/token (run 8a).** `scripts/analysis/predict_vs_measured.py` selects idle requests without a turn filter while the radix cache was on, so the slope may mix turns like run 3; the per-request file is on HF only. Marked at the first use in each of Ch1, 2, 3, 4 (and in `sec:ch04-calib`), 5, 6, 7, 9; Ch4 adds one sentence that the calibrated model, the simulator, its ablation and the ceiling of 897 inherit the caveat; Ch10 names it once in the limits. Note line in note 12 §4.

## Per chapter

### Abstract
- Checked: about 20 numbers (225, 640, 1,200, 281/400/375, 17-24, 0.582 → 0.770, 235-291 s → 14-26 s, 49,063,752).
- Issues: none. No 0.197, no TensorRT-LLM claim.

### Ch1 Introduction
- Checked: about 150; recomputed 0.395 s, 2.45 s, 24/20/17, 2.8, 1.9, 2.3, pass-rule examples, 266/1,120 = 24 %, 205 = 225/1.1.
- Fixes: Figure 1 caption, 0.197 caveat; contribution 6, "(one seed)" after the L40S 1,518 (Step 167).
- Unverifiable: "10 to 14 % more users for vLLM on the L40S" is the interpolated value of step 51; the run-level holds give 12 %. Left (sourced).

### Ch2 Background
- Checked: about 110; recomputed KV bytes per token and request, paging example, batching and chunk steps, 110 tokens per decode step, speculative speed-ups, 2,856 requests per USD.
- Fixes: roofline ridge "403" now says bf16 (807 in FP8), since the sentence compares it with an FP8 intensity (Ch4 table); 0.197 caveat; engines table TensorRT-LLM row was stale after step 195, now gives budget 256 (0.667, 0.672) and 2,048 (0.767-0.789) on one L4 and 1,518 on one L40S (one seed).

### Ch3 Workload
- Checked: about 230; DuckDB on the trace parquet (row count, token totals, shares, 145,651 requests at 7,686 tokens), every class and think-time table cell, hourly ranges, batch shares.
- Fixes: 0.197 caveat.
- Unverifiable: the 13.7 % (rag first prompts below 2,048) and the footnote shares 59.6 / 31.4 %: a re-draw of the spec sampler gives 13.9 / 59.7 / 31.6 %; the draw order is not recorded, gap within sampling noise. "Many of these requests are rag or code": the run logs carry no class, the claim rests on the spec shares.

### Ch4 Performance model
- Checked: about 170, 60 recomputed (roofline, KV, pool, ratios of the gap table, all six fits refitted from `ch04-fit.csv`, ceilings and busy shares, decode bandwidth shares, 74 % clock).
- Fixes: subsection title "7 to 24 times too optimistic" → "overestimates every measured edge" (the 7 is the bf16 relaxed ratio and read like a contradiction of 17-24); factor sentence now "7 to 9 for bf16, 9 to 24 for FP8, 17 to 24 at the standard tier of one L4, 11 to 13 on the L40S"; 0.197 caveat at first use and in `sec:ch04-calib`; inheritance sentence; ceiling range now first-turn speeds (768, 859; 29, 26 % busy) with pooled values named as mixed; "show directly" → "show as a correlation"; Table and Figure ch04-fit captions mark the pooled rows.
- Unverifiable: the turn mix of run 8a (above); note 32 values (1.7-2.2 in flight, peaks 9 and 12) taken from earlier QA.

### Ch5 Single-GPU optimisation
- Checked: about 200; light reports of 34a and 34c (every tier cell), SLO table rows, server logs (weights 7.71 / 4.30 GB, pools 52,311 / 77,171 / 154,343), ratios 20.4 / 16.6 / 23.6.
- Fixes: weight-read floor 26.7 / 13.3 ms (8 / 4 GB) → 26.8 / 13.4 ms (8.04 / 4.02 GB), to match Ch4; 0.197 caveat; Table ch05-model "single runs (interpolated)" (note 10 interpolations); 0.39 s → 0.395 s.
- Unverifiable: TPOT-tail values of step 192 (19.5 / 18.5 / 21.6 %, p90 by length, medians) and the 34c telemetry; request and smi files on HF only, checked against the CHANGELOG and CSV.

### Ch6 Multi-GPU
- Checked: about 180; SLO table rows of sessions 4-24, ch06 CSVs, users per GPU and per USD, prefill busy shares, all-reduce bytes, LoRA ratios.
- Fixes: price marked "assumed"; 0.197 caveat; the "about 15 times too optimistic" of note 16 was against the old edge of 260 and the calibrated model, now "15 to 17 times (calibrated model; Section ch04-calib)"; heatmap text names the two exceptions (1 long + 3 short 0.883 at 200; admission control 0.751).
- Unverifiable: per-replica TTFT (`requests.router.jsonl` not in git), the 16d log values (note 18 only), 237 tok/s and lag values (note 16), the 1.8 ms router delay (laptop, note 16 §4).

### Ch7 KV cache, frameworks, offloading
- Checked: about 200; light reports of 29a/b, 32a/b, 33a/b (every cell), ch07 CSVs, plan files, pool ratios, copy times, memory prices.
- Fixes: "ran TensorRT-LLM twice" → three times (L4 screen, L40S, L4 budget 2,048); 0.197 caveat; −14.8 % → −14.6 % (0.17945 / 0.21014 − 1); SGLang TPOT-tail comparison is "at 200 users"; removed "the GPU pool was about 2 % used, which leaves little to restore" (contradicts the +11.5-point hit gain), replaced by the Step 188 reading marked as untested; "the report uses" → "assumes" for the price.
- Unverifiable: GPU pool 200,084 / host pool 868,056 / token usage ≤ 0.24 (server.log not in git); busy values (parquet on HF); note 41 desk research; 841 tok/s and p90 1,570 s of note 20.

### Ch8 Serving system
- Checked: about 190 (re-verification of `08-factcheck.md` and `08-factcheck-system.md`); unchanged since step 171; no 0.197, no 52-58 %.
- Fix: "8 slots are kept for chat" now says note 42 and that the example configuration keeps one (`endpoint/config/serverless/gateway.yaml`, `example.tfvars`).
- Unverifiable: the deployed `batch_reserve` (tfvars git-ignored); the "55 resources" count (needs `terraform plan`).

### Ch9 Evaluation
- Checked: about 230; miss shares and the 9 to 22 times ratios from `length-wait.md`, cost and think-time tables, binomial 0.041, model factors 24 / 17 / 18 and 13 / 12; soak, telemetry and TPOT-tail values equal steps 190-192.
- Fixes: 0.197 caveat; "only at about 900 users" → "about 770 to 900"; best case "1,122 tokens per second" now "at 32 requests in flight" (note 21); 34b was not the first run with the sampler (34a ran before it, same day); "every one-L4 edge was power-capped" → the runs with stored power were; run 24a has no power file, assumed.
- Unverifiable: soak, telemetry and TPOT-tail raw files (HF only); run 24a has no per-request file.

### Ch10 Discussion and conclusion
- Checked: about 110; RQ answers, price-step table, 0.88 / 0.83 requests per second per GPU, late-run costs (`compute-log.md`).
- Fixes: ceiling "768 to 1,545" → "768 to 897" and the 0.197 limit named once; "the users of one L4" → "the users per L4"; run 24a power cap marked as assumption; the three-seed sentence now also names the relaxed edges of one and two L4.

### Appendix
- Checked: about 520 cells; 10 commits and platforms against `metadata.json` (all `git_dirty: false`), every table cell against the SLO table, mean ± sd recomputed, make targets, glossary against `slo.yaml`, 44 note titles.
- Fixes: L40S caption, the 2,700 level "left out" with its 0.000 values; "the report of the session, where one was written" (24a has none); 29a/29b level files not in git; edges caption names the one-L4 single runs at 300 and 450 that pass relaxed.

### Bibliography
- Every `\cite` key resolves (`sheng2023slora` through `ids=`). No entry changed; the human-check list of `bib-check.md` stays with the student.

## Corrections added to sources (dated 2026-11-01, Step 197)

- `docs/notes/43-prefill-roofline.md` §2: pooled fit mixes turns; first turns 29-32 %; "part of the gap is the 256 chunk" not supported.
- `docs/notes/12-paper-model-vs-measured.md`: §2 relaxed bf16 baseline 28, not 30; §4 the 0.197 was not checked for the turn mix.
- `docs/notes/16-two-gpu-design.md` §3: "~15x" was against 260; 15 to 17 times against 225.
- `docs/reports/final-capacity-summary.md`: 4 x L4 relaxed holds at 1,800 (0.930); price base 0.80 → 281 / 400 / 375.
- `docs/reports/cost-per-user.md`: strict never passes on an L4 layout; one L40S holds it at 900 (1 seed).
- `docs/CHANGELOG.md`: correction lines under steps 169 (GPU pool "2 %"), 186 (52-58 %), 188 (78-92 %), 190 (24a has no power file) and a fix of "7 data files" (8) in step 195.

Not applied (outside the report's sources or not checked here): `docs/ops/runbook-gpu-session-modal.md` 2 / 4 x L4 CPU and RAM rows; note 26 "peak use ~1.4k tokens"; step 141 sweeper interval.

## For the student to decide

1. Pull run 8a's per-request file from HF and refit 0.197 on first turns only; it would settle the caveat that the simulator (159), the ablation, the ceiling (897) and the calibrated 3,918 inherit.
2. Sensitivity price: text says "about 1.1 USD" (205 / 291 / 273); the exact 0.80 + 0.32 = 1.12 gives 201 / 286 / 268.
3. Pass rule wording "three seeds" (appendix): `slo_table.py` applies mean − sd to any run with more than one seed (18m has two).
4. Real `batch_reserve` of the AWS run: 8 (note 42) or 1 (example configuration).
5. Whether Figure ch04-fit (b) should keep the pooled bars (now labelled as mixed in the caption).
6. Ch1 "10 to 14 %" (interpolated, step 51) or "about 12 %" (run-level holds).

## Resolved (2026-11-01, Step 198, branch `docs/report-decisions`)

The student approved one resolution per item; each was applied as follows.

1. **0.197 refit on first turns: checked, kept.** Run 8a's level files (`runs/20261011-1753_session8a_validate-u-chunk256/validate/levels/U=*.parquet`) were read from the HF runs repo. Same selection as `predict_vs_measured.py` section A (status ok, nothing in flight at send, all five levels): 167 requests, 0.1971 ms/token (reproduced). First turns (`turn == 0`): 124 requests, 0.2161 ms/token (+9.6 %); later turns: 43, 0.052. Within 10 %, so 0.197 is kept and the 11 "not checked" caveats became "checked on first turns" (Ch1, 2, 3, 4 twice, 5, 6, 7, 9) or a stated sensitivity (Ch4 inheritance sentence, Ch10 limits). Sensitivity rerun with the repo's code on run 8a + 8b (`--l4-vllm`): calibrated Little 3,890 (was 3,918), simulator L4 standard 130 (159), L40S 1,694 (1,906), prefill ceiling 817 (897), L40S predicted prefill 0.0713 ms/token, +13 % against 9a (was +3 %); written into Ch4 and Table ch04-fit (new first-turn row). Ablation rows other than "both terms" were not rerun. Script `scripts/analysis/calib_first_turn.py`, result `results/analysis/predict/calibration-first-turn.txt`; dated lines in notes 12 and 43 and CHANGELOG step 186.
2. **Price 1.12 USD exactly.** Ch1, Ch7, Ch8, Ch9 (text, Table ch09-cost "with CPU, RAM" column: 0.50 / 0.35 / 0.37 standard and 0.43 / 0.28 / 0.25 relaxed, Figure ch09-sensitivity and ch09-cost redrawn from `ch09_figs.py` with `PRICE_L4_ALLIN = 1.12`) and Ch10 (0.80 / 1.12 = 0.71, about 29 %): 201 / 286 / 268 users per USD-hour. Ch8's "constant of 1.1 USD" of `autoscale_sim.py` stays (it describes the script). Update line in `docs/reports/final-capacity-summary.md`.
3. **Pass rule = code.** `slo_table.py` `passes()`: one seed, mean >= 0.90; two or more seeds, mean − sample sd >= 0.90 (rounded to 6 digits). Appendix (rule paragraph and glossary) and Ch1 now say "two or more seeds"; the appendix names run 18m as the only two-seed level (`results-slo-table.md`).
4. **`batch_reserve` of the AWS run: not determinable.** No log, config or note in git records the deployed value (tfvars git-ignored, not read); Ch8 and note 42 now both say note 42 reports 8, the deployed value is not recorded, and the example configuration uses 1.
5. **Figure ch04-fit (b): no change.** The pooled bars stay, labelled as mixed in the caption.
6. **Ch1 "about 12 %".** 1,602 / 1,434 = 1.117 from the levels that held in runs 10a and 10b (Table ch09-l40s); no other chapter states the interpolated 10-14 %. Note 14 gets a dated line.

Unverifiable items: 17 (the run 8a turn mix and the Ch1 share are now checked).

## Build

`latexmk -xelatex` in the worktree: 227 pages, 0 errors, 0 undefined references or citations, 0 overfull boxes, no float warning. After step 198: 229 pages, same counts.


## Addendum (2026-11-01, Step 199)

- Item 4 resolved: the deployed gateway configuration (`/opt/config/gateway.yaml` in Lambda layer `llmep-config-gateway:3`, created 2026-10-22 01:51 UTC, attached to `llmep-gateway`) has `batch_reserve: 1`. Only that key was read. Ch8 and note 42 now state 1 of 8 slots kept for chat.
