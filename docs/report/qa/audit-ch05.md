# Audit: Chapter 5 (Single-GPU Optimisation)

Date: 2026-10-23. Skeptical read of `docs/report/chapters/05-single-gpu-optimisation.tex` as it stood before the revision (414 lines, PDF pages 33-59, 27 pages), against the five systematic problems of `report-ch01/report/qa/audit-ch01-ch03.md` and `docs/report/STYLE.md`.

Checked against: docs/notes 04, 06, 07, 09, 10, 11, 12, 14, 15; `configs/slo.yaml`; `docs/results/final-capacity-summary.md`; `docs/report/figures/data/ch05-*.csv`; the 11 figure PNGs; the rendered PDF. The fact-check (`05-factcheck.md`) had already verified the numbers; this audit looks at definitions, mechanisms, duplication, template and figures.

Severity: **B** = wrong on a number, definition or mechanism the chapter rests on; **S** = should fix; **N** = nit (listed only when repeated).

**Totals: 4 B, 24 S, 7 N.** All B and S items are fixed in the revised chapter (now printed pages 32-51, about 19 pages) and figures; the "fix" column says how.

---

## Blockers

**B1, lines 59, 63, 65, 67 and Figure method ("User simulator"); lines 384, 391, 393 ("queue simulator", "simulator").**
- Quote: "Workload and closed-loop user simulator"; "The *user simulator* is a closed loop"; later "A queue simulator calibrated on the two numbers ... gives 159".
- Problem: one word names two different things in the same chapter: the load generator we run against the GPU and the queue model of Chapter 4 / note 12. STYLE section 1 reserves "simulator" for the queue model. A reader of Section 5.6 cannot tell which one reproduced the L40S.
- Fix: "load generator" everywhere for the client (text, section title, Figure method box); "simulator" only for the queue model of note 12.

**B2, line 192 and line 361.**
- Quote: "with heavy-tailed think times the number in flight is not steady and bursts above $C = 5$ miss the 50 ms limit, so the estimate is an upper bound"; "the validated numbers say the level of the estimate was too high by 498/225 = 2.2 times, because of bursts that Little's law averages away".
- Problem: this is note 07 section 3's first guess. Note 07 section 7, two pages later in the same note, shows the standard tier is flat in load (0.850 / 0.838 / 0.817 at 300 / 375 / 450 users) and that the misses are single prefill stalls on short answers, "not ... how many users share the GPU". The chapter itself quotes this right after the burst sentence. Nothing isolated why the C-search estimate is 2.2 times too high (the C search runs at think time 0 and does include prefill in R, so the note-12 argument about Little's law and prefill does not transfer directly either).
- Fix: drop the burst mechanism; state what was measured (flat curve, 54 of 61 TPOT misses with one gap > 300 ms) and write that the cause of the over-estimate was not isolated; mention note 06's observation that in-flight counts fluctuate (p90 about twice the mean) as an observation, not a cause.

**B3, line 353 (strict tier).**
- Quote: "a request alone on the server with 4,000 tokens or more has a TTFT p50 of 0.83 to 1.36 s, above even the 1.0 s limit for RAG and code, and about 13 % of the mix is that long (29 % have 3,000 or more tokens)".
- Problem 1: 0.83 and 0.85 s (U = 225, `ch05-ttft-length.csv`) are *below* 1.0 s; only the U = 150 values (1.32, 1.36 s) are above.
- Problem 2: "29 %" has no measured source (it is an unsourced line of the final summary). Chapter 3 / note 32 measured 24 % (266 of 1,120 requests in run 24a). Note 11 gives 13 to 17 % for 4,000 tokens or more, not "about 13 %".
- Fix: "0.83 to 1.36 s, above the 0.5 s chat limit and near or above the 1.0 s rag and code limit; 13 to 17 % of requests have prompts that long (note 11), and 24 % of the requests of run 24a had 3,000 tokens or more (note 32)". Also give the TPOT-only cap as 0.82 to 0.87 (note 11, section C), not "at most 0.87".

**B4, line 393 (paper model).**
- Quote: "So the gap to the paper is a missing *term* (prefill load and head-of-line waiting), not a wrong GPU speed".
- Problem: two lines earlier the chapter says prefill runs at 17 % of the datasheet peak (5.9 times slower). Note 12 section 3 shows that in the simulator the prefill speed alone takes the standard estimate from 1,919 to 160 users, while the decode overhead alone barely moves it (1,894). The wrong prefill speed *is* most of the gap; the queue term turns it into users.
- Fix: say both: the datasheet prefill speed is 5.9 times too fast, and Little's law never charges the GPU for prefill; give the 1,919 / 160 / 1,894 split. Also add the L4 caveat to the L40S success (B4 also covers line 409 of the summary, "reproduces the L40S", which omitted that the same simulator gives 159 against 225 to 320 on the L4).

## Should fix: facts and logic

**S1, line 355 ("Where the first token goes").**
- Quote: "What decides is whether a long prefill (3,000 tokens or more) is pending when the request is sent".
- Problem: note 11 (limits) says "long prefill pending is a correlation, not an intervention". The paragraph also leaves out note 11's finding that at U = 225 the requests' own long prompts dominate (9 of 15 SGLang, 8 of 16 vLLM misses are 4,000+ token prompts), which is the same point the Chapter 1 audit (1.4) made.
- Fix: "goes with"; add the own-prompt share at 225; state that no run isolated the effect.

**S2, lines 121 and 244 (per-request decode cost).**
- Quote: "Something per request and step (sampling ... was the prime suspect) costs twice what the memory traffic explains"; later the backend probe "refutes the hypothesis".
- Problem: the chapter never closes the loop: after the refutation the 1 ms per request and step is unexplained, and the summary pattern (line 399) talks as if decode were understood.
- Fix: say in the diagnosis that the suspect was tested in Section 5.3 and refuted, and that the cause was not found.

**S3, line 246 (torch.compile).**
- Quote: "it did not speed decode up (CUDA graphs had already removed the launch cost and the weight reads dominate)".
- Problem: the reason is note 07's reading of the code, not a profile.
- Fix: state the measured effect, attribute the mechanism to the code reading, and say that day's runs sat 5 points low.

**S4, line 226 (INT4).**
- Quote: "With more requests in flight a step does more arithmetic than weight reading; INT4 weights are converted to 16 bits ... so at C = 16 and 32 the throughput is ...".
- Problem: kernel explanation from note 07, not profiled; written as the cause.
- Fix: "Note 07 attributes this to ...; we did not profile it."

**S5, line 399 pattern (ii).**
- Quote: "moves misses between TPOT and TTFT without raising the pass count, because the prefill work per second is fixed".
- Problem: the "because" was never tested.
- Fix: keep the observation, drop the cause.

**S6, line 166 ("which the weight bytes do not explain").** Note 12 calls the 7.8 ms "host / launch cost" without a profile. Fix: "not profiled".

**S7, lines 393 and 409 (simulator on the L4).** "0.5 to 0.6 times the measured 260 and 320": against the headline 225 it is 0.7. Fix: "159 against 225 to 320 (0.5 to 0.7 times)", with the causes note 12 lists as not isolated.

**S8, line 315 ("both searches were stopped by the user").** "The user" is the student, confusing in a report about users (Chapter 1 audit 1.14). Fix: "a search we stopped after about an hour".

**S9, lines 315 and 363 (users per dollar, price ratio).** Chapter 9 content with two different price bases (Modal \$1.1 vs Lightning \$0.79) and a warning not to compare them. Fix: remove; point to Chapter 9.

## Should fix: duplicated teaching (belongs to Chapters 1, 2, 4)

**S10, lines 39-57.** TTFT, TPOT, the tier table (Table 5.2), attainment and the pass rule are restated. Home: Chapter 1, Section 1.2 and `configs/slo.yaml`. Fix: one paragraph that cites them; only the three-seed rule and the inter-token gap stay, because the chapter's results depend on them.

**S11, lines 69-73.** Little's law displayed and re-derived. Fix: cite Section 1.2; keep the one worked number (201 users) inline.

**S12, lines 17-21 and 37.** Decode-floor equation and KV-bytes-per-token derivation ($36 \times 8 \times 128 \times 2 \times 2$). Home: Chapter 4. Fix: keep the two floor numbers and the measured pool sizes, cite Chapter 4.

**S13, line 162.** FP8 formats (E4M3 bit layout, E5M2 for gradients). Home: Chapter 2. Fix: one clause.

**S14, lines 133, 230, 250, 276-278, 284.** "What it does" / "Why it should help" blocks for CUDA graphs, chunked prefill, prefix cache, speculative decoding, SM multiplexing. Fix: one or two sentences each with the mechanism needed to read the result; cite Chapter 2.

**S15, lines 93-109 vs Figure baseline (b); lines 327-343 vs Figure heatmap and Figure engines (a); line 397 vs Table overview and the summary; lines 7-11 vs lines 403-410.** Each result is shown twice. Fix: drop Table baseline (paper numbers go into the text), drop the heat map (Table final + Figure engines (a) carry it), drop the "What did not help" list (merged into the summary as three patterns), make the opening a paragraph.

## Should fix: template and style

**S16, whole chapter.** 8 bold "Reading." and 7 "Worked example." paragraphs, 52 `\paragraph{}` run-ins, 41 `\textbf`, 36 footnotes, 14 ", not X" contrasts. Fix: fold explanations into running text; run-in headers removed except where a reader scans; footnotes only for sources (now 7; run-in headers 23, `\textbf` 16, ", not X" 2); contrasts cut to about one per section.

**S17, footnotes that argue (lines 37, 85, 240, 292, 315).** Note 04's 3.95 GB discussion, chat-agree threshold, a second probe result, kernel-order caveat, who stopped the search. Fix: drop or move the needed clause into the text.

**S18, self-assessment words.** "the one the whole study turns on" (line 3), "deliberately plain" (line 5), "findings ..., not failures of the method" (line 397), "What is certain" (line 361), "clearly" (lines 303, 349). Fix: removed.

**S19, length.** 27 pages, the longest chapter. Fix: about 19 pages after cutting S10-S18; no measured result was removed (users per dollar moved to Chapter 9).

## Should fix: figures

**S20, Figure quality (c).** The quote-task gate is drawn at -3 points while the caption says it is widened to 8.5; the vLLM bar (-8) looks like a failure. The figure also repeats Table quality. Fix: figure removed; the table and text give the gates and the widened tolerance.

**S21, Figure ladder (b).** Single-seed points from other days (4e on 2026-10-09, 8a on 2026-10-11) and three-seed means drawn as one line, two points at U = 225; the legend sits on the pass line and the 225 error bar. Fix: single seeds open markers on a line, three-seed means filled with error bars and no line; legend lower left; annotation moved.

**S22, Figure chunk.** y axis starts at 0.6, so a 2.5-point gain that the text calls noise looks like a large one. Fix: axis from 0, values printed with 3 decimals inside the bars; tick labels 4,096 / 1,024.

**S23, Figure split (a).** Labels say "% prefill" but the hatched bar is the whole time to first token, queue included (C = 16). Fix: "% before 1st token".

**S24, Figure engines.** (c) "public claim" label sits on the curves; (d) the vLLM L40S line runs off the axis toward the invalid U = 2,700 level; log axes in 10^n notation. Also Figure probe: legend over the EAGLE3 curve, ticks "6 × 10^1"; Figure method: "User simulator", "1 x L4", and an edge box with the chat limits only. Fix: legends moved below or to empty corners, invalid levels dropped, plain tick labels, method box renamed and pointed to Chapter 1 / `configs/slo.yaml`; heat map removed (S15).

## Nits (repeated)

- **N1** "k" in prose: "4 to 8k tokens", "below 1k", "above 4k", "16k-token prompt" (lines 250, 355). Fixed: 4,000 to 8,000 etc.
- **N2** "RAG" and "rag" both used for the class (config uses `rag`). Fixed: "rag" for the class.
- **N3** Floor called 26.7 ms (weights only, line 115) and 13.8 ms (weights plus KV, line 166) without saying which. Fixed: both named.
- **N4** Figure baseline: "simulated users", "1000 in". Fixed.
- **N5** "163 rows for all layouts" (line 81), "the plans validate-pdmux carry a STOPPED line" (line 286): repository detail. Removed.
- **N6** "five times the L4" (line 315) without the basis; it is against the single-run L4 edges (5.2 to 5.6). Fixed.
- **N7** "A single run overstates the edge by several points" (line 349) generalises from two levels. Reworded to the two levels measured.

## Open for the student

1. Chapter 1 Section 1.2 and its Little's-law equation are cited as "Section 1.2 of Chapter 1" in plain text, because in this worktree Chapter 1 is a stub without the labels `sec:ch01-slo` / `eq:ch01-little`. After merging, replace with `\ref`.
2. Why the C-search estimate (498) is 2.2 times the validated edge is not explained by any note. A short CPU analysis of the 4d / 4e level files (in-flight distribution against the probe's fixed C) could answer it.
3. The three-seed rule (mean minus sd) is stated here; if Chapter 1 now defines it, cut the sentence in Section 5.1.
