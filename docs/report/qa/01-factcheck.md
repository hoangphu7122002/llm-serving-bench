# Fact-check: docs/report/chapters/01-introduction.tex (revised 2026-10-23 after the audit; 11 pages, was 16)

Recomputed by hand/Python from the sources, not copied. Sources: "RM" = docs/plan/roadmap.md, "CAP" = docs/results/final-capacity-summary.md, "SLO" = docs/results/results-slo-table.md, "N04..N40" = docs/notes/NN-*.md, "CL" = docs/CHANGELOG.md step, "HW/MOD/SLOC" = configs/hardware.yaml, models.yaml, slo.yaml, "KVY" = configs/kv_reuse.yaml. Model config (layers, KV heads, head dim) from tests/unit/predict/test_model_spec.py (copy of the Qwen3-4B config.json: 36, 8, 128) and N12 section 5; the HF cache has only the tokenizer, not config.json.

Edge cases resolved first:

- 1 x L4 edge, 260 vs 225: N15/RM/N12 "about 260 (SGLang) / 320 (vLLM)" = first search, one run per level. N15 section 2 says the three-seed means at 260 / 320 are 0.886 / 0.861 (< 0.90), so the true edge is lower. CAP and SLO row 24a: 225 gives 0.906 +- 0.017 (3 seeds, mean - sd = 0.889, just under) = "225 borderline"; 240 never measured. The chapter now tells this once, in the "capacity edge" paragraph of Section 1.2.

| # | claim | value in text | source | verdict |
|---|---|---|---|---|
| 1 | model, 4.02 B parameters; 24 GB per L4; two to four L4 | as text | MOD qwen3-4b; HW; RM section 1 | ok |
| 2 | USD per L4-hour | about 1.1 | CAP; N25 | ok (estimate, labelled) |
| 3 | one L4 standard attainment 0.956 / 0.521 / 0.140 / 0.009 at 225 / 600 / 750 / 900 | as text | SLO session 8a | ok |
| 4 | paper model predicts 5,301 users (L4 FP8, standard) | 5,301 | N12 section 1 | ok |
| 5 | factor 20 / 17 against the first-search edges 260 / 320; 24 against 225; written "17 to 24 times" | 20, 17, 24 | 5301/260 = 20.4, 5301/320 = 16.6, 5301/225 = 23.6 | ok (changed from "10 to 20 times", which was the standard-and-relaxed range of N12 and ignored 225) |
| 6 | 260 / 320 are interpolated between single runs (SGLang levels 225 and 300 on different days) | text | N10 key facts "linear interpolation"; table note "4e, 2026-10-09 (other day)" | fixed (was "found by a first search with one run per level", implying runs at 260 and 320) |
| 7 | three-seed repeat: 0.886 +- 0.021 at 260; vLLM 0.861 +- 0.045 at 320; 0.906 +- 0.017 at 225 (mean - sd 0.889); 240 never measured | as text | N15 section 1; SLO rows 12a, 12b, 24a; CAP "Open" | ok |
| 8 | 225 passes in the first run (0.956, one seed) and just misses the three-seed rule | text | SLO rows 8a, 24a | ok |
| 9 | ADR-0003 accepted 2026-09-27; order of work | text | ADR-0003 | ok |
| 10 | prefill 0.197 ms per token, TPOT 21.6 ms (empty L4, FP8, chunk 256); mean request 2,004 + 96 tokens; TTFT 0.395 s; 95 steps; 2.45 s; one sixth | as text | N12 sections 2, 4; header | ok (0.3948 s, 2.447 s, 16.1 %) |
| 11 | first measurement: 16 users against 140 on paper (bf16, synthetic 1000 x 250, Z = 30 s) | 16; 140 | N04 sections 2, 3; N12 section 2 | ok |
| 12 | peak KV use 11 % of a 200,067-token pool, at most 9 running (run 24a) | 11 %; 9 | N32 section 4 | ok (new; replaces the indirect "median 5 in flight" argument) |
| 13 | TTFT, TPOT, ITL, E2E definitions | text | project-brief section 4 | ok |
| 14 | tier limits and token rates | Table 1 | SLOC | ok |
| 15 | 3,000 to 6,000-token prompt: 0.6 to 1.2 s (0.197 ms per token); 7,686 tokens: 1.51 s; 145,651 azure-code requests; factor two decided 2026-10-08 | as text | 3000 x 0.197 = 0.59, 6000 x 0.197 = 1.18, 7686 x 0.197 = 1.514; ch03 fact-check; SLOC header | ok (was "about one second") |
| 16 | tier figure: both panels (chat limits; rag and code doubled); mean request inside strict on both; 7,686-token prompt outside standard for chat (1.51 s > 1 s), inside standard for code (2 s) | figure | ch01_figs.py from SLOC; PNG read | ok (redrawn; the old figure showed chat limits only) |
| 17 | attainment = share of all requests, failures count; pass at 90 %; three seeds mean - sd; one seed mean | text | SLOC pass_ratio; SLO header; N15 | ok |
| 18 | pass-rule examples: 0.906 - 0.017 = 0.889; 0.931 - 0.014 = 0.917 pass at 640; 0.894 - 0.009 = 0.885 fail at 800 | as text | SLO rows 24a, 15f | ok |
| 19 | attainment falls from near 1 to near 0 within a factor of about four | text | 225 -> 900 | ok |
| 20 | Little's law, Eq. (1); example C = 2, R = 10, Z = 30 -> U = 8 | eq. | CL 3; figure | ok |
| 21 | think time mean 351.5 s, median 103 s | as text | ch03 table; N13 | ok |
| 22 | 225 users, R = 2.45, Z = 351.5 -> 1.6 in flight (lower bound); measured 1.7 to 2.2 | 1.6; 1.7-2.2 | 225 x 2.45 / 353.95 = 1.557; N32 section 3 | ok (measured range added) |
| 23 | 150-user dip: replaying real arrivals reproduces it; 25 of 30 misses are the same requests in both engines and sit in a burst, median 5 in flight | text | N12 section 3; N11 section A | ok |
| 24 | at 225 users 9 of 15 misses (run 8a SGLang) are prompts of 4,000 tokens or more | 9 of 15 | N11 table and line 29 | ok (replaces "the burst of 5 puts the misses at the edge", which belongs to 150 users) |
| 25 | per GPU the edges are about 225, 300 to 320; single L4 0.51 at 560 users against 0.71 at 550 per GPU on two L4 | text | CAP; ch01-attainment.csv | ok |
| 26 | strict never passes: 0.60 (1 x L4, 260), 0.55 to 0.63 (2 x L4), 0.67 (4 x L4, 1,200), ceiling about 0.71 | as text | CAP; SLO | ok |
| 27 | strict thresholds: about 2,550 tokens (chat, 0.5 s) and about 5,100 tokens (rag, code, 1 s) | 2,550; 5,100 | 0.5 / 0.197 ms = 2,538; 1 / 0.197 ms = 5,076 | ok (replaces "29 % of prompts have 3,000 or more tokens, no scheduling can fix it", which ignored the doubled limit for rag and code) |
| 28 | run 24a: 24 % of 1,120 requests had 3,000 or more prompt tokens; 0.32 of them met strict; 0.76 of prompts under 1,000 tokens | 24 %; 0.32; 0.76 | N32 section 2 (266 of 1,120; strict 0.32; 0.76) | ok |
| 29 | 4V: 49,063,752 requests, 93.0 billion tokens, bursty, no think time in any trace | text | ch03 fact-check; N13 section 5 | ok (table now only in Chapter 3) |
| 30 | RQ1: 24 to 1 pooled (89.3 / 3.7); 17.5 to 1 in the mix we send (94.6 % prefill tokens, class mix 76.6 / 13.4 / 10 %) | 24; 17.5 | N13 sections 1 and 6 | ok; no GPU-time percentages in Chapter 1 (they depend on the calibration; Chapter 3) |
| 31 | RQ2: baseline 0 / 16 / 30 (strict / standard / relaxed) against 25 / 140 / 203 | as text | RM section 0; N12 | ok (mapping to tiers added) |
| 32 | RQ3: FP8 about twice bf16; chunk 256; engines not separable on one L4 | text | RM section 0; N15 | ok |
| 33 | RQ4: 640 / 1,200; 30B fails standard at 160 users on 2 L4 (0.669); multi-LoRA about 3 points, within noise of one seed | text | CAP; N23; CL 66 | ok |
| 34 | Q5: nine checks pass on real L4; run on a bf16 pool with 8 slots per replica, capacity not measured | text | CL 146, 150, 151 (step 151 text) | ok (caveat added) |
| 35 | Q6: HiCache with a small host pool gave no gain; simulation: 64 GB per L4 saves 20 to 24 % prefill work | text | CL 68 ("HiCache 8 GB: host hits 0"; "+64 GB: -24 %"); N20 sections 3 and 4 | ok (was "the GPU experiments are in Chapter 7", which is not an answer) |
| 36 | contribution 2: 17 % of FP8 peak, 7.8 ms per decode step, within 1.5 points on the L40S; L4 simulator 159 users against 225 to 320 | text | N12 section 4 ("159 vs 260 / 320"; with 225 the range widens) | ok (L4 failure added) |
| 37 | contribution 3: prefix cache +9 points at hit about 15 %; EAGLE3 hurt; INT4; torch.compile; TRT-LLM 0.667 / 0.672; engines | text | RM section 0; CL 26, 37, 80; N15 | ok |
| 38 | L40S: vLLM about 10 to 14 % more users, rough single-seed search stopped after about an hour | text | CL line 701; N14 section 2 | ok (replaces the 1,450 / 1,650 values; those are Chapter 9) |
| 39 | contribution 4: 2 x L4 at 800 users: 0.894 +- 0.009, 0.828 (round robin), 0.641 (TP), 0.000 (PD split); one seed each for alternatives | as text | SLO rows 15f, 15a, 15b, 16d, 16e | ok |
| 40 | contribution 5: LoRA 3 points (r16, 16 adapters, Zipf), 7 to 8 points (r64, 64 uniform); embedding 0.904 +- 0.020 at 0.2/s, 0.462 at 20/s (1 seed); vision 0.508 +- 0.028 | as text | CL 66, 108; SLO rows 25a-c | ok |
| 41 | contribution 6: sticky routing recovers locality; host pool several times GPU pool | text | CL 68; N20 | ok (the 64 GB number is now in Table 2) |
| 42 | contribution 7: snapshot 291 s -> 14 to 26 s (alpha, two restores); Terraform AWS; nine checks; batch race 20 of 200 -> 200 in 28 s | text | CL 125-151 | ok |
| 43 | contribution 8: Lambda limit 10; Mac 29 and 63 tokens per second | text | CL 141, 147; N39 | ok |
| 44 | edge table: 225 / 260; 640 / 800; 1,200 / 1,500; strict never; caption attainments | Table 3 | CAP; SLO | ok |
| 45 | 640 / 225 = 2.8; 1,200 / 640 = 1.9; round robin passes at 520 (0.921, one seed), 2.3 x 225; per GPU 225, 320, 300 | text | 2.84; 1.875; SLO row 15a; 520 / 225 = 2.31 | ok (replaces "routing by length is why it is more than twice") |
| 46 | chapter list ch2 to ch10 | text | docs/plan/deliverables.md | ok |
| 47 | citations: Qwen3, DistServe, Splitwise, PagedAttention, Orca, SGLang, Sarathi-Serve, Mooncake, Little | keys | references.bib | ok; Roofline (Williams) is no longer cited in Chapter 1 |

Figure scripts: `ch01_extract.py` re-parses SLO (unchanged). `ch01_figs.py` redrawn this round: the tier figure (two panels), the closed-loop panel text ("in flight"), the attainment legend (`1 x L4` in the house format) and comma tick labels. The roofline, memory and capacity figures are no longer used in Chapter 1; their functions and PNGs stay for Chapters 2, 4 and 5. `figures/data/ch01-capacity.csv` is only used by the unused capacity figure.

## Fixed (audit follow-up)

All blockers and should-fix items of the Chapter 1 section of `qa/audit-ch01-ch03.md` are resolved: 1.1 (edges interpolated, 17 to 24 times, story told once), 1.2 (RQ1 without GPU-time percentages), 1.3 (routing and borderline edge), 1.4 (1.6 in flight, own prompts), 1.5 (strict arithmetic with the doubled limit), 1.6 (compute-bound claim removed with the roofline), 1.7 and 1.8 (table dropped), 1.9 (17.5 to 1), 1.10 (L4 simulator), 1.11 (engines), 1.12 (LoRA noise), 1.13 (Q6), 1.14 (L40S wording), 1.15 to 1.16 (users, load generator), 1.17 (11 % of the pool), 1.18 (bf16 caveat), 1.19 (0.6 to 1.2 s), 1.21 to 1.26, 1.28 (tier figure), 1.29 (in flight). 1.20 and 1.27 are moot (the model table, the roofline and the memory figure left the chapter). Layout items: the layout labels of the edge table are short; Table 3 no longer breaks a word.

Template reduction: no bold "Reading." or "Worked example." paragraphs remain; footnotes 30 -> 11; `\\paragraph` headings now 8; bold only for the TTFT, TPOT and E2E definitions and two table cells; number formats `1,000`, `1~$\times$~L4`, 0.197 ms per token; the chapter is 11 pages (labelled 9 to 19).

## Audit follow-up

Items verified and not applied as written:

- 1.5, fix text "29 % of prompts have 3,000 or more tokens": the figure 29 % is the trace share (CAP, N20 section 1: 28 %); the Chapter 1 sentence now uses the run-24a share of 24 % (N32) and the arithmetic thresholds, because the 29 % is not the share that fails strict.
- 1.13, "give the measured GPU result": there is no GPU run with a large host pool (the optional 64 GB HiCache run of CL step 68 was never done). The answer says so: only the small-pool run (no gain) and the simulation.
- 1.3, "round robin passes at 520 users": that is one seed, and the text says so; it is not used as the edge of round robin.
- 1.10, "0.5 to 0.6 times": with the one-L4 edge of 225 the ratio is 0.71, so the text gives the numbers (159 against 225 to 320) and not the ratio.
- The audit counts "Chapter 1 now 6 to 8 pages" (1.24); we stopped at 11 pages because the task asked for 10 to 12 and the scenario, spine terms, tiers, users and Table 3 are all needed here.


## Needs human check

- Bib `williams2009roofline`: Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", Communications of the ACM 52(4), 65-76, 2009. Written from memory; fields look right (journal, volume, number, pages, year); not verified online.
- Bib `little1961proof`: J. D. C. Little, "A Proof for the Queuing Formula: L = lambda W", Operations Research 9(3), 383-387, 1961. Written from memory; looks right; not verified online. Little's law as used (C = U R/(R+Z) with arrival rate U/(R+Z)) is the standard application.
- Source inconsistency left in the repo, not used by the chapter: N04 section 3 and RM line 116/209 ("3.95 GB left for KV, ~52k tokens"; "~52k measured") mix the free memory after graph capture (3.82-3.95 GB) with the bf16 pool (52,311 tokens = 7.2 GiB). Suggest fixing N04/RM/N05 before chapters 4 and 5 quote them.
- The 199,770-token pool is only in N20 and configs/kv_reuse.yaml (raw SGLang logs of 4e/4h/4i/8a are on HF, not in git); the FP8 byte-per-token check above used the 154,343-token log that is in results/explore.
- "Q5, Q6" naming: chapter 10 (not written) must answer RQ1 to RQ4 plus Q5 and Q6 with the same labels.
- Course framing of the 4V ("the course frames big data by four properties") is a course statement, not in the repo sources.
- `make -C docs/report pdf` also copies the PDF to the main checkout's docs/report/report-draft.pdf (Makefile behaviour, git-ignored).

## Step 195 update (2026-11-01)

RQ3 short answer and contribution 3 now add TensorRT-LLM with a token budget of 2,048 on one L4: 0.767 to 0.789 standard at 150 to 300 users (runs 34a and 34c, one seed, run twice) and about a fifth of its requests over the 50 ms TPOT limit (CHANGELOG steps 190 to 192). Checked against the light reports and CHANGELOG step 192: ok.
