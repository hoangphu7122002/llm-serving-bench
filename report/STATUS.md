# Report status

Updated 2026-10-24 (final audit, groups A to C). Plan: `docs/plan/deliverables.md`; brief: `docs/plan/report-brief.md`.
All ten chapters, the abstract and the appendix are written. The build (`make -C report pdf`) gives 215 pages with 0 errors, 0 undefined references and 0 overfull boxes. The only float warning left is in Chapter 7 (a figure 16 pt too tall).

| Ch | Title | Text | Figures | QA files | Open points |
|---|---|---|---|---|---|
| 1 | Introduction | written, audited | 5 used (8 files) | `qa/01-factcheck.md`, `qa/audit-ch01-ch03.md` | see group A/B audit |
| 2 | Background and Related Work | written, audited | 8 | `qa/02-factcheck.md` | bib entries to verify (`qa/bib-check.md`) |
| 3 | Workload: Trace Analysis | written, audited | 14 used (15 files) | `qa/03-factcheck.md`, `qa/audit-ch01-ch03.md` | 4 bib entries written from memory |
| 4 | Performance Model | written, audited | 7 | `qa/04-factcheck.md`, `qa/audit-ch04.md` | Table 4 bf16 relaxed row says 30 holds, 32 fails; Chapter 5 and note 04 data say 28 holds, 30 fails |
| 5 | Single-GPU Optimisation | written, audited | 9 | `qa/05-factcheck.md`, `qa/audit-ch05.md` | 4 bib entries to verify |
| 6 | Multi-GPU | written, audited | 13 | `qa/06-factcheck.md` | 4 bib entries with no recorded source check |
| 7 | KV Cache Frameworks and Offloading | written, audited | 7 | `qa/07-factcheck.md` | no `[TBD]` marks (vLLM offload added, Steps 169/170); one float is 16 pt too tall; HiCache and vLLM 64 GB runs are one seed |
| 8 | Serving System | written, audited; text follows the code (Step 171) | 22 (12 system figures from `figures/system/`) | `qa/08-factcheck.md`, `qa/08-factcheck-system.md`, `qa/audit-final-C.md` | 3 system PNGs differ from the code in a detail (named in their captions) |
| 9 | Evaluation | written, audited | 10 | `qa/09-factcheck.md`, `qa/audit-final-C.md` | gateway run is one bf16 run; class mix and think time are modelled |
| 10 | Discussion, Limitations, Conclusion | written, audited | 3 | `qa/10-factcheck.md`, `qa/audit-final-C.md` | none blocking |
| A-D | Appendix | written (reproduction, full tables, glossary, notes) | none | `qa/audit-final-C.md` | none |

Figures: 98 referenced in the text. `figures/` has 93 PNG files; seven are not referenced (three of Chapter 1, one of Chapter 3, and `fig-ch08-architecture`, `fig-ch08-flow-request`, `fig-ch08-batch`, replaced by the system figures). `figures/system/` has 24 PNG files; the 12 `-color` files are used, the `-bw` set is for black-and-white print.

## Headline numbers (one truth for every chapter)

- Standard tier: 1 x L4 holds 225 users (borderline, 0.906 ± 0.017, 3 seeds), 2 x L4 holds 640, 4 x L4 holds 1,200.
- Relaxed tier: 260, 800 and 1,800 users (the last one run). The bf16 baseline held 16 users (standard) and 28 (relaxed) on the synthetic workload.
- Price: 0.80 USD per L4-hour, GPU only (assumed). This gives 281, 400 and 375 users per USD per hour.
- Paper model: 17 to 24 times too optimistic on the L4 layouts, and 11 to 13 times on the L40S.

## For the student to do

- Cover: fill in the supervisor (`main.tex`). The date is the build date unless `\reportdate{...}` is set.
- Acknowledgements: there are none yet. Only the student can write them.
- Bibliography: check every entry that `qa/bib-check.md` lists as "needs human check". These are 42 project-added entries plus the 11 scaffold entries. S-LoRA was merged into one entry.
- Chapter 7: no `[TBD]` marks left.
