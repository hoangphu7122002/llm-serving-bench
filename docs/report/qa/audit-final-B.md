# Final audit, group B: Chapters 5, 6, 7

Date: 2026-10-24. Scope: `docs/report/chapters/05-single-gpu-optimisation.tex`, `06-multi-gpu.tex`, `07-kv-cache-frameworks-offloading.tex`, their figures (`docs/report/figures/src/ch0{5,6,7}_figs.py`, 29 PNGs viewed) and this file. Checked against `docs/report/STYLE.md`, `docs/report/qa/audit-ch05.md`, `docs/results/final-capacity-summary.md`, `docs/results/results-slo-table.md`, notes 08, 16, 20, 22, 41 (incl. section 9), CHANGELOG steps 156 to 168. No GPU, Modal or AWS command was run.

Final truth used: 1 x L4 standard about 225 (borderline, 0.906 +- 0.017), bf16 baseline 0 / 16 / 28 users, 2 x L4 640, 4 x L4 1,200, 0.80 USD per L4-hour (GPU only; 1.1 all-in only as sensitivity), TensorRT-LLM: L4 screen failed at budget 256, L40S budget 2,048 holds 1,518 (Step 167), HiCache 8 GB no gain, 64 GB gain at one seed.

## Issues and fixes

| # | Where | Issue | Fix |
|---|---|---|---|
| 1 | ch5 HiCache paragraph + `tab:ch05-hicache64` | 64 GB run taught twice (full table in ch5 and ch7); ch5 said `cached_tokens` host counting "open" and pool "confirmed only by server arguments" (both wrong: Step 158 log line, Step 166 / note 41 section 9.1 code read); 0.886 +- 0.021 cited to Chapter 1 | Shortened to four sentences with the key numbers and a pointer to Section `sec:ch07-hicache64`; table removed (no other reference) |
| 2 | ch5 TensorRT-LLM paragraph, engine-facts table, summary bullet, limits | Bullet "TensorRT-LLM failed its screen" and table row did not reflect the L40S budget-2,048 result | Paragraph now gives the cause (per-iteration budget shared with decode, about 30 ms per iteration) and the L40S result (0.933 at 1,518; vLLM 0.959, SGLang 0.849); table caption and budget cell say the L4 column is the budget-256 screen; bullet and limits consistent; reference to new label `sec:ch07-trtllm` |
| 3 | ch5 opening, "three patterns" paragraph | "exactly on the pass line" (it fails mean - sd by 0.011); "HiCache found no full pool" contradicts the 64 GB gain | "borderline under the three-seed rule"; pattern rewritten: extra KV memory gained nothing except a host pool several times the GPU pool |
| 4 | ch7 frameworks text and Table `tab:ch07-frameworks` | UNVERIFIED marks that note 41 section 9 has since confirmed or corrected (vLLM prefix cache default and block size 16, HiCache LRU, KVBM status and eviction, TensorRT-LLM tag v1.4.0rc1, NIXL v1.5.0, LMCache LRU, Dynamo 2-GPU disagg presets) | Replaced by the checked reading; mark kept only for still-open items (TensorRT-LLM L4/L40S numbers, Mooncake single-node speed); added the 14 / 8 / 5 verification count |
| 5 | ch7 "Does the counter include the host tier?" | Stated as unsettled; Step 166 settled it (host loads are in `cached_tokens`; only materialised loads; skip below 10 tokens; split not read by harness) | Rewritten as prose with the answer and the remaining gap (device/host split not read) |
| 6 | ch7 TensorRT-LLM framework subsection | "failed its screen for a cause we did not find" contradicted the L40S result two pages later | Now: two runs (L4 screen, L40S), both without host offload |
| 7 | ch7 section 7.6 | Title said "(not run)" but reports two runs; overview sentence said the section lists only not-run tests; footnote carried an argument (noise); "clearly"; two `\emph{Reading.}` paragraphs; Dynamo model not named (Qwen3-4B bf16) | Retitled "TensorRT-LLM, Dynamo and the offload tests not run" (label kept for ch9/ch10); footnotes folded into text with CHANGELOG step numbers; readings rewritten as plain paragraphs; model and precision named; TPOT 66 ms attributed to run 30d at 450/900 users |
| 8 | ch7 TBD marker | Covered only two of the four not-run offload tests | One marker, "not run", lists TensorRT-LLM host offload, Dynamo KVBM, vLLM OffloadingConnector, HiCache on L40S; no numbers |
| 9 | ch7 "In money" | "Chapter 9 prices the whole container at 1.1 USD" (ch9 uses 0.80 base, 1.1 as sensitivity) | Corrected |
| 10 | ch7 bullets after the 64 GB result | Four argued bullets | Prose |
| 11 | ch6 four `\emph{Reading.}` paragraphs after flow figures; flow figures had no `\ref` in text | Repeated template | Folded into the running text with `\ref` before each figure |
| 12 | ch6 PD result | Four bullets carrying an argument | Prose |
| 13 | ch6 opening | 225 cited to Chapter 1 without "borderline"; "the owner's guess" | "borderline under the three-seed rule (Chapter 5)"; "We chose ..." |
| 14 | Figure ch06-flow-routing | Box said "characters / 3.65-4.2" (code and text use 3.8); "RAG"; "2xL4" | "/ 3.8", "rag", "2 x L4" with the times sign; also ch06-flow-tp title |
| 15 | Figures ch06-ttft-groups, ch07-pd-budget, ch07-breakeven | 10^n tick labels; "us" for microseconds | Plain ticks (0.1 / 1 / 10; 10 ms ... 1,000 s; 0.0001 ... 0.1); "μs"; ch07-tiers footer "μs"; ch07-hicache (a) y label "(% of prompt tokens)" |

Numbers spot-checked and correct: ch5 tables against results-slo-table rows 4/4d/8a/12a/12b/24a and notes 06/07; ch6 four-L4 three-seed means (strict 0.669 +- 0.032, standard 0.924 +- 0.006, relaxed 0.974 recomputed from 18g + 18m), per-USD 281 / 400 / 375, note 16 (29 % / 60 %, 15 times, lag 43.6 / 58.8 ms, 1.8 ms); ch7 note 20 (841 tokens/s, p90 1,570 s, 48-59 %, 28 % / 58 %, 45 %, section 3e rows), Step 158 table, Step 167 table, Step 168 table, memory price arithmetic (0.48 / 1.02 USD per hour). Bib keys of ch5-7 all present in `common/references.bib`. No company name or logo in the chapter figures.

Build: `latexmk -xelatex` into a private outdir (the shared `docs/report/build` was being rebuilt concurrently by another agent and raced): 0 errors, 0 undefined references, 0 Overfull boxes in chapters 5-7 (remaining two Overfull are in the list of figures / appendix, not owned here).

## Residual human checks

1. Ch10 line 99 lists "the KV-aware router against prefix-hash routing on two L4" as a test of Section `sec:ch07-notrun`; ch7 does not list that test. Owner of ch10 should align.
2. Ch5 says vLLM and SGLang are equal on one L4 and ch7 shows SGLang well behind at 1,518 to 1,687 users on the L40S (one seed). Both are stated; whether to add an L40S engine verdict to the ch5 summary is a judgement call.
3. The TensorRT-LLM L4 screen was never rerun with budget 2,048; the text says so. If a rerun happens, update ch5 Table `tab:ch05-engine-facts` and ch9.
4. Ch6 uses 29 % of requests >= 3,000 tokens (note 16, mix spec), ch5 uses 24 % (run 24a, note 32) and ch7 28 % (simulated stream, note 20). Each names its source; a reader may still want one number.
5. Re-run the shared `make -C docs/report pdf` once the other agents stop editing, so `report-draft.pdf` in the main checkout picks up these chapters.
