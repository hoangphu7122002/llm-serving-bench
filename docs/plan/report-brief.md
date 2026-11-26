# Hand-over brief: write the final report (for a new session)

From the coordinator session (triton-06), 2026-10-23. The student (Nguyen Dac Hoang Phu) opened a new session to own the **writing of the final report**. Chat with the student in Vietnamese, plain and very short, bullets. Everything written into the repo is English.

## First, read

1. `docs/plan/deliverables.md`: spine, coverage matrix, the 10 chapters, figure policy, schedule (on branch `origin/docs/deliverables-plan`, PR #192, if not merged yet: `git show origin/docs/deliverables-plan:docs/plan/deliverables.md`).
2. `AGENTS.md`, `docs/reference/project-brief.md`, `docs/plan/roadmap.md`, `docs/results/final-capacity-summary.md`, `docs/results/results-slo-table.md`, and `docs/CHANGELOG.md` (Steps 132-153 are the endpoint work).
3. The LaTeX scaffold: branch `origin/feat/report-scaffold` (PR #193, files in `report/`: `main.tex`, ten chapter files with outlines, `common/` with `\fig` and `\todofig`, `Makefile` with `make pdf` and `make overleaf`, `README.md` with the writing rules). Base your work on it (or on main once it is merged).
4. Style reference for the setup, read-only: `~/Desktop/stuff/servant-thesis/latex` (the student's other thesis; its TT1 and TT2 are 57 and 84 pages with 23 figures; each chapter there had fact-check and human-check passes recorded as QA files). Never read `.env` or token files there.
5. Research notes for chapter 7 and the seminar (outside the repo): `/private/tmp/claude-501/-Users-hoangphu-Triton/de152e8c-63f3-4766-9ff2-76bcdff00dde/scratchpad/kv-research/{dynamo,tensorrt-llm,open-frameworks,seminar-extras}.md`. Keep their UNVERIFIED marks.

## What to write

A **long study document**, 100-130 pages, English, 10 chapters: 1 Introduction, 2 Background and Related Work, 3 Workload: Trace Analysis, 4 Performance Model, 5 Single-GPU Optimisation, 6 Multi-GPU, 7 KV Cache Frameworks and Offloading, 8 Serving System, 9 Evaluation, 10 Discussion, Limitations, Conclusion. The spine: **how many users per GPU and per dollar at each SLO, and the system that serves them.**

- Every concept is explained from the start; a worked numeric example; a short "Reading" paragraph after each table and figure.
- **Figures are important:** 60-80 in the whole report (6-8 per big chapter). Reuse `results/traces/fig_*.png`, draw the rest with matplotlib from the result CSVs (scripts in `docs/report/figures/src/`), system sketches with graphviz or matplotlib. File names `fig-chNN-name.png`.
- Order: **3**, then **1**, then 5, 6, 4, 2, 8, 9; chapter 7 after the GPU experiments (the coordinator runs them), chapter 10 last.

## Hard rules

- Every number has a source: a repo note (footnote "Repository note 13, section 5"), a results CSV, or a primary reference. If it cannot be traced, do not write it. Never write "not recorded" or "unknown".
- Do not invent bibliography entries. Add only papers you are sure of and list for the student those that need a human check. The 9 entries in `docs/report/common/references.bib` were written from memory and are not yet checked.
- No company logo, name or mascot anywhere. The cover uses the university logo that is already in `docs/report/common`.
- After each chapter: `make -C docs/report pdf` with 0 errors and 0 undefined references, then a fact-check pass: write `docs/report/qa/NN-factcheck.md` (each number, its source, ok or fixed).
- One branch and one PR per chapter (`feat/report-chNN`). The PR body ends with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`, commit messages end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. The student merges; never self-merge. Keep `docs/report/STATUS.md` current.
- Model tiers (the student's rule): cheap work (figures, extraction, formatting) on haiku or sonnet subagents, long chapters on sonnet at high effort, opus when it is design-heavy, never fable. Use subagents for figures and fact-check passes.
- Do not run Modal, GPU or AWS commands (GPU batches need the student's approval and belong to the coordinator). Never print secrets.

## Already known (use it)

- A subagent started chapter 3 and pushed a work-in-progress branch **`origin/feat/report-ch03`** (commit `0bab4fe`, no PR): figure scripts `docs/report/figures/src/{style,ch03_extract,ch03_figs}.py` with all 15 planned chapter-3 figures (never run; needs pandas, matplotlib, numpy, duckdb, pyyaml in a scratch venv) and data tables `docs/report/figures/data/ch03-*.csv`. No chapter text yet. Reuse what is good.
- The extract script reproduces notes 13 and 40: 49,063,752 rows; 89.30 G prompt tokens and 3.68 G output tokens; inter-arrival CV 1.69 / 1.96 / 17.2 for azure-conv / azure-code / burstgpt; 162,957 kept think-time gaps (median 103 s, p90 1032 s, mean 351.5 s).
- **Note 13 is wrong on one number:** it says "2.2 GB Parquet", the file `data/traces/requests.parquet` is **353 MB** (note 40 agrees). Use 353 MB and fix the note.
- **BurstGPT timestamps are whole seconds:** 66.3 % of its inter-arrival gaps are exactly 0, so part of its CV of 17 is timestamp resolution, not burstiness. Say so where the number is used.
- Chapter 3 may use the DuckDB, Polars, PySpark comparison of note 40 (median seconds on 49 M rows: Q1 DuckDB 4.95, Polars 3.00, Spark 5.25; Q2 DuckDB 0.28, Polars 0.55, Spark 1.22; Q3 DuckDB 0.33, Polars 4.00, Spark 1.62).
- Open items outside your scope: GPU experiments (KV offload, Dynamo prefill/decode split, TensorRT-LLM), the Lambda concurrency quota (10 to 1000, request open), the slide decks (3 introduction slides due 06/11, a mini-project deck, a seminar deck), all handled by the coordinator.

## Talking to the coordinator

Send `triton-06` a message (SendMessage) of at most 8 lines only when a chapter PR is ready (URL, pages, figures, what you could not source) or you are blocked. If a cross-session message is held for approval, the student must approve it in the receiving session; the files above are the fallback.
