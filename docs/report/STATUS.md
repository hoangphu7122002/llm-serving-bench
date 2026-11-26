# Report status

Updated 2026-11-01 (CHANGELOG step 198: the six decisions of the final fact-check resolved; step 197: final fact-check of the whole report, `qa/audit-final-D.md`; step 195 added the results of steps 186 to 192). Plan: `docs/plan/deliverables.md`; brief: `docs/plan/report-brief.md`.
All ten chapters, the abstract and the appendix are written. The build (`latexmk -xelatex` in `report/`, step 198) gives 229 pages with 0 errors, 0 undefined references, 0 overfull boxes and no float warning.

| Ch | Title | Text | Figures | QA files | Open points |
|---|---|---|---|---|---|
| 1 | Introduction | written, audited | 5 used (8 files) | `qa/01-factcheck.md`, `qa/audit-ch01-ch03.md` | see group A/B audit |
| 2 | Background and Related Work | written, audited | 8 | `qa/02-factcheck.md` | bib entries to verify (`qa/bib-check.md`) |
| 3 | Workload: Trace Analysis | written, audited | 14 used (15 files) | `qa/03-factcheck.md`, `qa/audit-ch01-ch03.md` | 4 bib entries written from memory |
| 4 | Performance Model | written, audited; fit, ceiling and engine limits added (step 195) | 8 | `qa/04-factcheck.md`, `qa/audit-ch04.md` | bf16 relaxed baseline is 28 holds, 30 fails in every chapter (level files; note 04 corrected); the pooled cost fit of note 43 mixes cached later turns, the chapter gives the split by turn; the 0.197 calibration of run 8a was refit on first turns (step 198): 124 first turns give 0.216 ms/token (+10 %), so 0.197 is kept; the chapter gives the effect (simulator 130 instead of 159, ceiling 817 instead of 897) and the "not checked" caveats are gone |
| 5 | Single-GPU Optimisation | written, audited; TensorRT-LLM budget 2,048 on one L4 added (step 195) | 10 | `qa/05-factcheck.md`, `qa/audit-ch05.md` | 4 bib entries to verify; TensorRT-LLM tail cause inferred, not tested; TPOT-tail numbers hand-copied from CHANGELOG step 192 (request files on HF only) |
| 6 | Multi-GPU | written, audited | 13 | `qa/06-factcheck.md` | 4 bib entries with no recorded source check |
| 7 | KV Cache Frameworks and Offloading | written, audited | 7 | `qa/07-factcheck.md` | no `[TBD]` marks; float fixed; HiCache and vLLM 64 GB runs are one seed |
| 8 | Serving System | written, audited; text follows the code (Step 171) | 22 (12 system figures from `figures/system/`) | `qa/08-factcheck.md`, `qa/08-factcheck-system.md`, `qa/audit-final-C.md` | 3 system PNGs differ from the code in a detail (named in their captions); the deployed `batch_reserve` of the AWS run is 1 (read from the Lambda layer, step 199) |
| 9 | Evaluation | written, audited; length-wait, soak and power cap added (step 195) | 12 | `qa/09-factcheck.md`, `qa/audit-final-C.md` | gateway run is one bf16 run; class mix and think time are modelled; soak is one seed and one window; CHANGELOG step 188 says 50-70 % of misses behind a pending prompt, its own counts give 78-92 % (the chapter uses the counts; correction line added to step 188 in step 197) |
| 10 | Discussion, Limitations, Conclusion | written, audited; TensorRT-LLM on L4, power cap, wait limits (step 195) | 3 | `qa/10-factcheck.md`, `qa/audit-final-C.md` | none blocking |
| A-D | Appendix | written (reproduction, full tables, glossary, notes; notes 43, 44 added) | none | `qa/audit-final-C.md`, `qa/10-factcheck.md` | none |

Figures: 102 in the PDF (four added in step 195: `fig-ch04-fit`, `fig-ch05-trtllm-l4`, `fig-ch09-length-wait`, `fig-ch09-soak`, drawn by `figures/src/nov_figs.py`). `figures/` has 97 PNG files; seven are not referenced (three of Chapter 1, one of Chapter 3, and `fig-ch08-architecture`, `fig-ch08-flow-request`, `fig-ch08-batch`, replaced by the system figures). `figures/system/` has 24 PNG files; the 12 `-color` files are used, the `-bw` set is for black-and-white print.

## Headline numbers (one truth for every chapter)

- Standard tier: 1 x L4 holds 225 users (borderline, 0.906 ± 0.017, 3 seeds), 2 x L4 holds 640, 4 x L4 holds 1,200.
- Relaxed tier: 260, 800 and 1,800 users (the last one run). The bf16 baseline held 16 users (standard) and 28 (relaxed) on the synthetic workload.
- Price: 0.80 USD per L4-hour, GPU only (assumed). This gives 281, 400 and 375 users per USD per hour. Sensitivity with the CPU and RAM of the container, 1.12 USD (0.80 + 0.32): 201, 286 and 268 (step 198).
- Paper model: 17 to 24 times too optimistic on the L4 layouts, and 11 to 13 times on the L40S.
- TensorRT-LLM on one L4 (step 195): fails the standard tier at 150 to 300 users even with a token budget of 2,048 (0.767 to 0.789, one seed, run twice); on one L40S it holds 1,518 like vLLM (one seed).
- Re-checked 2026-11-01 (step 197, every chapter): the numbers above appear unchanged in the abstract and Chapters 1, 5, 6, 9 and 10 and the appendix; no chapter states another value.

## For the student to do

- Cover: supervisor filled in (Thoại Nam, Lê Thanh Vân; 2026-11-01). The date is the build date unless `\reportdate{...}` is set.
- Acknowledgements: there are none yet. Only the student can write them.
- Bibliography: check every entry that `qa/bib-check.md` lists as "needs human check". These are 42 project-added entries plus the 11 scaffold entries. S-LoRA was merged into one entry.
- Chapter 7: no `[TBD]` marks left (none found in the 2026-11-01 pass either).
- Decisions from the final fact-check (`qa/audit-final-D.md`): all six resolved in step 198 (0.197 refit on first turns and kept; exact 1.12 USD; pass rule "two or more seeds"; `batch_reserve` = 1, read from the deployed Lambda layer in step 199; pooled bars of Figure ch04-fit (b) kept; Ch1 "about 12 %").
- Items left unverifiable (17 after step 198, listed per chapter in `qa/audit-final-D.md`): mostly values whose raw files are on HF only (TPOT tail, soak, telemetry, run 24a power) or in git-ignored logs and configs; the run 8a turn mix and the Ch1 L40S share are now checked.
