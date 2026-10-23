# Report status

Updated 2026-10-23. Plan: `docs/plan/deliverables.md`; brief: `docs/plan/report-brief.md`.
Order: 3, 1, 5, 6, 4, 2, 8, 9; chapter 7 after the GPU experiments; chapter 10 last.

| Ch | Title | Branch / PR | Text | Figures | Fact-check | Notes |
|---|---|---|---|---|---|---|
| 3 | Workload: Trace Analysis | feat/report-ch03 | written | 15 of 15 | `qa/03-factcheck.md` (in progress) | needs student check of 4 new bib entries |
| 1 | Introduction | feat/report-ch01-intro | merged (~11 pages) | 6 | yes (qa/01-factcheck.md) | |
| 5 | Single-GPU Optimisation | feat/report-ch05-single-gpu | written (~19 pages) | 9 | `qa/05-factcheck.md`, `qa/audit-ch05.md` | 4 new bib entries to check |
| 6 | Multi-GPU | feat/report-ch06-multi-gpu | written and audited (~17.5 pages) | 9 of 9 | yes (qa/06-factcheck.md) | 4 new bib entries to verify |
| 4 | Performance Model | feat/report-ch04-model | written (~15 pages) | 7 | `qa/04-factcheck.md`, `qa/audit-ch04.md` | none new |
| 2 | Background and Related Work | feat/report-ch02-background | written and audited (~15.5 pages) | 8 of 8 | yes (qa/02-factcheck.md) | 21 new bib entries checked on arXiv; venues/pages of 9 to re-check (see qa file) |
| 8 | Serving System | feat/report-ch08-system | written and audited (~19.5 pages) | 13 | yes (qa/08-factcheck.md) | no new bib entries; human-check items and Ch1 mismatches in the qa file |
| 9 | Evaluation | feat/report-ch09-evaluation | written, audited (17 pages) | 10 | `qa/09-factcheck.md` | gateway run is one single-seed bf16 run; class mix, think time and L40S per-dollar are modelled or single runs; see chapter reply |
| 7 | KV Cache Frameworks and Offloading | feat/report-ch07 | written and audited (16 pages); TensorRT-LLM, Dynamo, vLLM/LMCache subsections are marked not run with [TBD for the student] | 7 | `qa/07-factcheck.md` | 7 web-page bib entries fetched, titles fixed (NIXL version and doc-page years unverifiable); ch07 CSVs need `git add -f`; HiCache 64 GB result is one seed, no error bars; Ch1 row Q6 needs an update |
| 10 | Discussion, Limitations, Conclusion | feat/report-ch10 | written (~9 pages) | 3 | `qa/10-factcheck.md` | new facts from CHANGELOG steps 167, 168 (PR 227, not yet on main); ch10 CSVs need `git add -f` |

Figures so far: 15 of the 60-80 target.

## Bibliography entries added without a source check (student must verify)

- `stojkovic2025dynamollm` (DynamoLLM, HPCA 2025): author list and venue from memory.
- `wang2024burstgpt` (BurstGPT, arXiv 2401.17644): author list from memory.
- `raasveldt2019duckdb` (DuckDB, SIGMOD 2019) and `zaharia2012rdd` (Spark RDD, NSDI 2012): from memory.
- The 9 older entries of the scaffold are still unchecked.

## Open points

- Note 13 said 2.2 GB for the Parquet file; fixed to 353 MB.
- Cover fields marked TODO in `main.tex` (supervisor, date).
