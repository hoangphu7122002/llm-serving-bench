# Audit: Chapter 4 (Performance Model)

Date: 2026-10-23. File: `docs/report/chapters/04-performance-model.tex`. Line numbers refer to the draft before this revision (281 lines); the revised file was rewritten in place, so each item says what replaced the quoted text.

Checked against `docs/report/STYLE.md`, the five systematic problems of `docs/report/qa/audit-ch01-ch03.md` (worktree report-ch01), `configs/{hardware,models,slo}.yaml`, `src/predict/**`, `scripts/analysis/predict_vs_measured.py`, `results/analysis/predict/*.txt`, `docs/results/results-slo-table.md`, notes 04, 07, 10, 11, 12, 14, 20, 26 and 32, the seven figure PNGs and the rendered pages. Number checks are in `docs/report/qa/04-factcheck.md`.

Severity: **B** = wrong on a number, definition or technical statement the chapter rests on; **S** = should fix; **N** = nit.

**Totals: 2 B, 22 S, 8 N. All B and S items are fixed.** Length went from about 16.3 to about 15.3 pages (PDF pages 41-57), with no half-empty float page.

## Technical correctness (re-derived)

Roofline, ridge points, decode / prefill / chunked-prefill intensity, KV bytes per token, the C formula and Little's law were recomputed from `configs/` and `src/predict/domain` (factcheck rows 1-43). The datasheet arithmetic of the draft was right. The problems are in what the text claimed the model can do.

**B1, lines 62 and 261.** Quote: "This is the price of chunking in the model. The measurement points the same way: on the L40S the engine's default chunking prefilled at 0.0414 ms per token, and chunks of 256 tokens at 0.0634"; "the direction is the one the roofline suggests for larger chunks". Problem: only the datasheet roofline has a chunk-size effect. The calibrated model, the one used for every prediction after Section 4.5.3, divides compute by 0.169, which moves the effective ridge to 0.169 x 807 = 136 FLOP/B, reached at 68 tokens. A chunk of 256 is then compute-bound and costs 0.197 ms per token, exactly like a 10,000-token pass (`prefill_s = max(compute/eff, memory)`). The calibrated model therefore predicts no gain from larger chunks, and the +57 % error on run 9c is a model failure, not a confirmation. Fix: new paragraph in 4.1 derives the calibrated ridge and states the failure; the L40S section calls the 9c error "the chunk-size limit"; Section 4.6 lists it among the failures.

**B2, lines 138, 153, 163.** Quote: "The paper model is 17 to 24 times too optimistic" (title); "225 (borderline), 260; first single runs gave 260 and 320". Problem: 260 and 320 were linear interpolations (note 10, line 25), not runs (the same error as B1.1 of the Chapter 1 audit). The title gives the scope of one row (L4 standard) to a table whose ratios run from 6 to 24. Fix: title "6 to 24 times"; the row lists measured brackets per engine (SGLang 225 borderline, 260; vLLM 300, 320); one sentence gives the scope of 17 to 24 and cites Section 1.2 for the edge history.

**S1, line 31-35 and 52-56.** Symbol clash: $B$ is the bandwidth in Eq. (1) and the batch in Eq. (3); $P$ is the attainable speed in Eq. (1) and the parameter count in the text. Fix: Eq. (1) uses $S(I)$ and $\mathrm{BW}$.

**S2, line 56 and 66.** "It counts 2 FLOP per parameter and ignores the arithmetic of attention" without size. Fix: attention adds 4·36·32·128·2,052 = 1.2·10^9 FLOP per token (15 %) at the mean context and runs at 8 FLOP per KV byte, so decode stays memory-bound; one sentence.

**S3, line 100.** Quote: "a response time near 5 s, one request in flight stands for 74 users". 1 + 351.5/5 = 71. Fix: R = 4.84 s, the paper value of the standard tier, gives 74.

**S4, line 110 and 163 (Little's law).** The text never says what makes the step from C to U wrong. Fix: new paragraph in 4.3: Little's law needs the average in flight, the model inserts the largest batch that meets TPOT and assumes no request is ever prefilled; Section 4.5 quantifies both.

## Problem 1: uncalibrated model used to answer a question; measured / modelled / assumed

**S5, line 22.** "Workload ... measured on the mix (Chapter 3), note 12" and "think time Z = 351.5 s" under the same label. The 2,004 / 96 tokens are means of the requests sent (note 12, line 7); Z is the mean of the workload specification (script line 39). Fix: two rows, "measured" and "assumed".

**S6, line 21.** "4.02 billion parameters ... model card". The count is the safetensors metadata of `configs/models.yaml`. Fix: source corrected, exact count given.

**S7, lines 78 and 275.** "the dimensions of the 8B, 14B and 32B models are those of their model cards ... the files are not in the repository". They are in the repository as hard-coded values in `scripts/analysis/predict_vs_measured.py` (lines 308-314) and were never checked against a fetched `config.json`. Fix: caption names the script and labels the rows "assumed".

**S8, line 244 (L40S table) and line 156.** "about 1,260 (between 900 and 1,350)" is presented as measured. It is a linear interpolation (notes 10/11). Fix: the gap table gives the bracket 900, 1,350 (ratio 13 to 20); the L40S table writes "900 holds, 1,350 fails (about 1,260 interpolated)".

**S9, line 281.** Quote: "a speed that is known to better than 15 % still gives a user count that is uncertain by a factor of two". Only 15 % *less* prefill time was simulated (`users.txt`, section E). Fix: one-sided statement in 4.5.4 and 4.6.

## Problem 2: term drift

**S10, lines 100 and 140.** Section 4.4 re-derives Little's law (lambda = U/(R+Z), C = lambda R) and line 140 re-explains the edge; both are defined in Section 1.2. Fix: Section 4.3 cites Eq. (1) and Section 1.2 and keeps only the multiplier 1 + Z/R and the model-specific C. The tiers, pass rule and edge are cited, not restated.

**N1, line 3, 5.** "SLO tier (Section 1.2)" and "users U" are used consistently; "simulator" and "load generator" are kept apart. No change beyond S10.

## Problem 3: mechanisms asserted without evidence

**S11, line 163.** Quote: "Little's law overstates U even when C is measured, because it counts the requests that are in flight on average, while the SLO is missed in the bursts above the average." This is note 7's reading; note 11 says the misses at 225 users are mostly the requests' own long prompts. Fix: the text gives the measured in-flight numbers (1.7-2.2 on average, peaks 9 + 12, note 32) and says that a limit for a fixed batch says little about the average; no burst mechanism.

**S12, line 228.** Quote: "Measurement agrees (note 11, section A)". Note 11 line 123 calls this a correlation, not an intervention. Fix: "This is a correlation in the measured runs ... no run isolated it."

**S13, line 261.** Quote: "which fits the reading that the 7.8 ms is a host and launch cost". Not profiled. Fix: "we did not test whether it is host overhead, as we suspect".

**S14, line 275.** Quote: "larger matrices may reach a higher fraction of the peak, so the user counts of the larger models are probably too low". Fix: "may run closer to the peak ... but we did not test this".

**S15, line 279.** Quote: "the strict tier needs FP8". FP8 also fails the strict tier on one L4. Fix: "necessary, though not sufficient".

## Honesty about where the model fails

**S16, line 261 (omitted result).** The replayed median TPOT on the L40S is 41-49 % above the measurement for SGLang (12.9-15.1 against 8.8-10.7 ms), 12-15 % for vLLM (`replay.txt`); the draft reported only the passing attainment and TTFT. Fix: one sentence in 4.5.6.

**N2, line 236.** The simulator's relaxed L4 value (511, inside the measured 450-560) was not mentioned; added for balance.

## Problem 4: template, footnotes, bullets, self-assessment, "X, not Y"

**S17, lines 7-11.** A separate subsection "What a paper model is for" repeats the chapter introduction. Fix: folded into the introduction (one paragraph).

**N3, line 132.** "Three things stand out." Template opener. Removed.

**N4, lines 74, 96, 204, 275, 279, 281.** Six "X, not Y" contrasts ("Prefill compute is the limit, not memory", "a step-by-step replay, not a formula", "a cliff, not a slope", "the prefill speed, not the decode step", "the counts are not", "and not a property of the model"). Fix: none left; one "necessary, though not sufficient" remains.

**N5, line 196.** "The effect of the two numbers on the prediction is real but small". Self-assessment. Replaced by the numbers and "explain only a small part of the gap".

Footnotes: the draft had none; the revision has one (a source). The calibration bullets are two parallel items and stay.

## Problem 5: duplicated teaching and number formats

**S18, line 70.** KV cache re-explained ("for every token already in a request, the model keeps one key and one value vector per layer, so that a new token does not recompute them"). Fix: one clause and a pointer to Chapter 2.

**S19, line 182 and 187.** "5.7 times" for 0.0634 / 0.011 = 5.78. Fix: 5.8 in the table and the text.

**N6, line 149-150.** Ratios "9" and "7" for the bf16 baseline ignore the failing levels (17, 32). Fix: "8 to 9", "6 to 7", and the column "holds, fails" filled.

**N7, line 92.** KV pool "199,770 ... (notes 20 and 32; the log of run 24a says 200,067)": note 32 says 200,067, and Chapter 1 uses 200,067. Fix: 200,067 in text and figure (14.8 GB), 199,770 in a footnote.

## Figures and layout

**S20 (layout).** Two half-empty float pages (printed pages 45 and 54: the decode-prefill and the replay figure alone on a page). Fix: a chapter-local `\figch` with `[!tbp]`, tables `[!tbp]`, widths 0.70-0.86; the rendered pages 41-57 have no half-empty float page.

**S21 (figure vs caption).** Scaling panel (b), caption "Prefill of a 4,096-token prompt alone": `scale.txt` column "TTFT 4k" is a one-pass prefill; for the MoE it is 0.22 s, while the same prompt in chunks of 256 (the configuration of the table) takes 0.138 x 4,096 = 0.57 s. Dense rows are identical either way. Fix: `ch04_figs.py` draws 4,096 x the chunked per-token time; caption says "in chunks of 256 tokens".

**S22 (duplicated figure).** `fig-ch04-calibration.png` repeated the numbers of Table 4.6 (steps) and the L40S table. Removed from the chapter and the script (the CSV is still written).

**N8.** Decode-prefill panel (b): the "L40S measured" label sat on the legend; caption said "dots" for circles and squares. Label and legend moved, caption names both markers.

## Open questions

- The ±15 % sensitivity is one-sided. Re-running `scripts/analysis/predict_vs_measured.py` with efficiency 0.169/1.15 needs the level parquets from HF (not on this laptop).
- The chunk-size dependence of prefill efficiency is the clearest model failure; a second calibration point (SGLang default chunking on the L4) would let the model carry it.
- `results/analysis/predict/users.txt` still prints the note-10 interpolations (~260 / ~320 / ~560) as "MEAS"; a one-line fix in the script would align it with the SLO table.
