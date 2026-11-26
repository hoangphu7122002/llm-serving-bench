# Final audit, group C: Chapters 8, 9, 10, appendix, front matter, bibliography, STATUS

Date: 2026-10-24. Worktree `report-audit`, branch `feat/report-audit`. Nothing was committed or pushed, and no GPU, Modal or AWS command was run.

Sources checked: `docs/reports/final-capacity-summary.md`, `results-slo-table.md` and `autoscale-sim.md`; CHANGELOG steps 143 to 168 (167 and 168 read from the main checkout); `docs/report/figures/data/ch08-*`, `ch09-*` and `ch10-*`; `results/runs/*/validate/metadata.json`; `endpoint/src/core/gateway/relay.py`; and Chapters 1, 4, 5, 6 and 7, for consistency.

## 1. Numbers

I recomputed every derived number in Chapters 8, 9 and 10 and found them correct:

- users per USD and per GPU
- the cost tables at 0.80, about 1.1, 1.95 and about 2.3 USD
- the think-time rescaling (Eq. ch09-think) and the edge request rates
- the class values, the per-seed spreads (3.4 and 5.4 points) and the ablation deltas
- the factors of the model against the measurements (5,301/225 = 23.6, /320 = 16.6, /300 = 17.7; 19,087/1,434 = 13.3 and /1,602 = 11.9)
- the Lambda in-flight estimates, the Mac estimate, the sizes of the autoscale simulation and the step prices of Table ch10-steps
- the TensorRT-LLM and Dynamo values against steps 167 and 168

The headline values match the agreed values: 1 x L4 holds 225 users (borderline), the baseline holds 28 at the relaxed tier, 2 x L4 holds 640, 4 x L4 holds 1,200, at 0.80 USD per L4-hour.

Fixes made:

- **Ch9 "13 to 24 times".** The summary merged the L40S factor (13) with the L4 factors (17 to 24). The correct statement is "17 to 24 times on the L4 layouts and 11 to 13 times on the L40S", which matches Chapter 4, Table ch04-gap (L40S standard 11 to 13; L4 standard 17 to 24). I changed the summary. The model paragraph now also gives the vLLM factor (12) and cites Table ch04-gap.
- **Ch9 Table ch09-edges caption.** It said "Holds is the highest level that passes", but on one L4 the single runs at 300 and 450 users also pass the relaxed tier. The caption now says that one and two L4 use the three-seed levels, and it names the two single runs.
- **Cross-chapter mismatch, not in my files.** In Ch4 Table ch04-gap, the bf16 synthetic relaxed row says "30, 32". Chapter 5, `ch05-baseline-synthetic.csv` and Ch9/Ch10 have 28 holds (0.948) and 30 fails (0.897). Note 04 rounds 0.897 to 0.90. The owner of Ch4 should change it to "28, 30" and the ratio to 7.
- **Not a number error, still open.** `final-capacity-summary.md` uses 1.1 USD per GPU-hour. The report's base price is 0.80 (GPU only), with 1.1 as the sensitivity. The chapters say this explicitly.

## 2. Writing (STYLE.md)

- Ch8 had 5 bold "Reading." paragraphs. I folded each into the running text, introducing its figure: flow-request, flow-scaler, flow-coldstart, flow-failure, flow-bench. Each of these figures now has a `\ref` in the text.
- I removed "slow on purpose" and fixed a missing space ("holds.A company").
- I cut the "X, not Y" pattern in 9 places in Ch8 and Ch9, for example "a reading, not a test", "slow, not wrong", "assumed, not billed" and "precise to the grid ..., not to a user". About one per section is left, where the contrast is the point.
- Chapters 9 and 10 have no "Reading." blocks.

## 3. Figures

I opened all 26 PNGs of Ch8, Ch9 and Ch10. The captions match what is drawn, and all values agree with the data files. I fixed and redrew three figures with `ch08_figs.py` and `ch09_figs.py`; the other PNGs came out byte-identical.

- **fig-ch08-flow-request.** The labels "503 + Retry-After if no slot after T" and "tokens relayed; TTFT, TPOT measured" ran across the gateway lifeline, and box 2 was too tight. Each label is now shorter and centred.
- **fig-ch08-flow-scaler.** Box 2 text ran outside its border. Box 3 said "cooldown: none, if too soon after a change", which is misleading; it now says "no step inside the cooldown of the last one".
- **fig-ch08-coldstart (b).** I moved the "1 min" and "4 min" labels to the top, clear of the curve.
- **fig-ch09-cost (a).** The legend touched the 0.49 label, so I raised the y-limit.

Not changed: the gateway panel (b) of fig-ch09-gateway uses two close oranges, but the legend and lines are distinguishable.

## 4. "not recorded" / "unknown"

None in Ch8, Ch9, Ch10, the appendix or the front matter. The cover's `[date]` placeholder is replaced by the build date. `[Lecturer name]` stays because no source names the supervisor (see STATUS).

## 5. Bibliography

See `qa/bib-check.md`, written by a sub-agent and then edited by me. It has 0 duplicate keys and 0 missing keys, and every entry is cited.

- The one near-duplicate was S-LoRA (`sheng2023slora` in ch2 and `sheng2024slora` in ch6, both arXiv 2311.03285). I fixed it in the bib only: I deleted the 2023 entry and added `ids = {sheng2023slora}` to the 2024 entry, so S-LoRA prints once and Chapter 2 needs no edit.
- Fields to check: 8 entries have truncated "others" author lists, 17 arXiv preprints have the arXiv text in `journal`, and 9 web pages have no author or `urldate`.
- All 42 project-added entries (ch2 23, ch3 4, ch5 4, ch6 4, ch7 7) are listed with what to verify. I invented no entry or field.

## 6. Appendix (was a stub)

The appendix is now written, and every number in it comes from a file:

- **A, reproduction.** Repository layout; the make targets, taken from the Makefile; how a session folder maps to the chapters; and the commit and platform of the 10 runs behind the edges, read from `validate/metadata.json`.
- **B, full tables.** The edges per layout and tier, and every level of the final configuration: 1 x L4 with SGLang and with vLLM, 2 x L4, 4 x L4 and the L40S, copied from `results-slo-table.md` and `final-capacity-summary.md`. The pooled 4 x L4 strict and relaxed values at 1,200 users are checked against Ch6.
- **C, glossary.** U, C, R, Z, Little's law, TTFT, TPOT, the tiers, attainment, the pass rule, edge, borderline, load generator, simulator, scaling simulation, layout and session.
- **D, notes 01 to 42.** One-line subjects shortened from each note's first heading.

## 7. Front matter and STATUS

- **Front matter.** I added an abstract (`chapters/abstract.tex`, numbers only from Ch9 and Ch10), which also appears in the table of contents. I added 19 abbreviations that the chapters use, among them PCIe, NIXL, SQS, SSE, RDMA, CV, KS, LRU and USD. The title, list of figures and list of tables are fine. There are no acknowledgements, and only the student can write them; this is flagged in STATUS.
- **STATUS.md.** I rewrote it to match the current state: all chapters written and audited, 205 pages, 89 of 93 figures referenced, the headline numbers, and the student to-dos (supervisor, acknowledgements, bibliography check, Ch7 TBDs, Ch4 baseline row).

## 8. Build

`make -C docs/report pdf` exits 0 and gives 205 pages. Chapters 8, 9 and 10, the abstract, the appendix and `common/` have 0 errors, 0 undefined references or citations, 0 overfull boxes and no float warnings. The only warning left in the whole document is "Float too large by 16 pt" in Chapter 7, line 52, which belongs to another group. One intermediate build failed because another agent was editing Ch1 at the same time; the rebuild was clean.

## Files changed

- `docs/report/chapters/08-serving-system.tex`, `09-evaluation.tex`, `appendix.tex`, `abstract.tex` (new)
- `docs/report/main.tex`, `docs/report/common/abbreviations.tex`, `docs/report/common/references.bib`, `docs/report/STATUS.md`
- `docs/report/figures/src/ch08_figs.py`, `ch09_figs.py`
- `docs/report/figures/fig-ch08-flow-request.png`, `fig-ch08-flow-scaler.png`, `fig-ch08-coldstart.png`, `fig-ch09-cost.png`
- `docs/report/qa/bib-check.md` (new), `docs/report/qa/audit-final-C.md` (new)
