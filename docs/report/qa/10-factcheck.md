# Chapter 10 fact-check (2026-10-24)

Sources: chapters 1, 3, 4, 5, 6, 7, 8, 9 of this branch and their qa files, `docs/reports/final-capacity-summary.md` (FCS), `results-slo-table.md` (SLO), CHANGELOG steps 152, 158, 166, 167, 168 (steps 167 and 168 read with `git show origin/feat/trtllm-dynamo-results:docs/CHANGELOG.md`; PR 227, not on main yet), `docs/report/figures/data/ch09-*.csv`, `docs/report/qa/reprice.md`. No new measurement; every number below is copied from a chapter or a source file, or is a division of such numbers (marked "ours").

| Claim | Source | Result |
|---|---|---|
| Standard edges 225 (borderline, 0.906 +- 0.017, mean-sd 0.889), 640, 1,200; fails 260, 800, 1,500 | FCS; Ch9 Table edges; qa/09 | ok |
| Per GPU 225, 320, 300; per USD 281, 400, 375 at 0.80 USD per L4-hour | Ch9 Table edges; qa/reprice.md | ok |
| Relaxed holds 260, 800, 1,800 (last one run); per GPU 260, 400, 450; per USD 325, 500, 563 (562.5 rounded half up) | Ch9 Table edges; SLO 18h | ok |
| Strict: no L4 layout holds | FCS; Ch9 | ok |
| L40S SGLang standard 1,434, strict 900, relaxed 1,687; vLLM standard 1,602; per USD 735 and 822, strict 462 and relaxed 865 per USD at 1.95 USD (ours: 900/1.95, 1,687/1.95) | Ch9 Table L40S; runbook price | ok; 462 and 865 are ours, in Figure 87 only |
| Price steps: 0.80, 1.60, 3.20 USD per hour; 0.36, 0.25, 0.27 USD per 100 users at the edge; 0.71 at 226 users on two L4 (160/226), 0.50 at 641 on four (320/641) | Ch9 Table cost; ours | ok (0.7080 and 0.4992) |
| 640 to 641 users doubles rent 1.60 to 3.20 USD and 100-user price 0.25 to 0.50 | ours | ok |
| Two groups of two L4 hold 1,280 for 3.20 USD (modelled, independence assumed) | Ch9 Section cost | ok |
| Round robin on two L4 holds 520 users, 260 per GPU, one seed | Ch6 Table summary; Ch1 | ok |
| 640/225 = 2.8; +42 % per GPU (320/225 = 1.42) | Ch9, Ch1 | ok |
| Relaxed edge 1.2 to 2.5 times the standard on one L4 (260 to 560 against 225) | Ch9 "Tier and pass line" | ok |
| Prefill of a chat prompt of about 2,550 tokens exceeds 0.5 s on an empty L4 | Ch1 section 1.2 (0.197 ms per token) | ok |
| L40S holds strict at 900 users (both engines), single runs | Ch9 Table L40S | ok |
| Think time mean 351.5 s, median 103 s; 225 users become 67 at Z = 103 s (modelled) | Ch9 Eq. think and Table edge-rate | ok |
| Edge request rate 0.62 per s (1 L4), 1.77 (2 L4), 3.32 (4 L4); per GPU 0.88 and 0.83 | Ch9 Table edge-rate; `ch09-edge-rates.csv` (0.8846, 0.8300) | ok (per GPU ours) |
| Datasheet model 5,301 users per L4, 17 to 24 times too high (5,301/225 = 23.6; 5,301/320 = 16.6) | Ch4, Ch9 section model | ok |
| FP8: 214 to 498 users in the search (2.3 times); search 2.2 times the validated edge; runs at 300 and 498 fail | Ch9 Table ladder | ok |
| Prefix cache +8.2 points at 498 users, hit rate 14.9 % | Ch9 ladder; Ch5 | ok |
| Chunk 256 +2.5 points; LoRA 16 adapters -3.1 points; 5-point spread between days | Ch9 ablation; Ch6 | ok |
| TP, PD, MoE, admission lose 8.7 to 83.8 points; MoE fails at 160 users | Ch9 Table failed | ok |
| Split: KV copy about 0.03 s against a median prefill-GPU wait of 0.9 to 4 s at 400 and 520 users | Ch7 section pd | ok |
| TRT-LLM L40S budget 256: 0.001 at 1,350 and 1,518 (30a); TTFT median 0.14 s under 500 tokens, 1.02 s over 6,000 (30c); about 30 ms per iteration, about 24 iterations for 6,000 tokens (6,000/256 = 23.4) | CHANGELOG step 167 | ok |
| TRT-LLM budget 2,048: TTFT p90 under 0.6 s for every prompt length; 0.950, 0.933, 0.891 at 1,350, 1,518, 1,687; vLLM 0.985, 0.959, 0.883; SGLang 0.982, 0.849, 0.733 (seed 0, same stream) | CHANGELOG step 167 table | ok |
| Noise 0.02 to 0.05; TRT and vLLM equal, SGLang behind; single-stream TPOT 28.6 ms high, cause not found | CHANGELOG step 167 | ok |
| L4 screen used budget 256 and was not rerun at 2,048 | Ch5 table engine-facts; CHANGELOG step 167 ("offload twin not run"; no L4 rerun listed) | fixed: "very probably a setting" removed; L4 single-stream TPOT 80 ms (Ch5) is not explained by a budget, so L4 stays "untuned build" |
| Dynamo 1.6.0, vLLM backend, 2 x A100-80GB, aggregated: KV router 0.983 / 0.960 / 0.863, round robin 0.898 / 0.871 / 0.652 at 1,500 / 2,250 / 3,000; prefix hit 5 to 9 %; queue wait 1.4 s against 3.1 s at 3,000 | CHANGELOG step 168 | ok |
| Dynamo run is bf16 | CHANGELOG step 165 (plan title "Qwen3-4B bf16"); step 168 does not repeat it | ok (plan-sourced) |
| Round robin loses 6.6 points against length-aware routing at 800 users on two L4 | Ch9 ablation text | ok |
| NVLink P2P 274 GB/s on Modal A100; NIXL/UCX fails (no /sys/class/net in gVisor), same on L4 (note 19) | CHANGELOG step 168; Ch7 | ok |
| Snapshot 235 to 291 s to 14 to 26 s (two restores, Modal alpha); nine checks; batch race 20 of 200 after 30 minutes, 200 in 28 s | Ch8 summary and section cold; Ch1 | ok |
| AWS: A and D passed before fix; B 71 % of 193 (gate 80 %); H 194 of 200 in 1,800 s; D 2 samples capacity above zero with no ready replica | Ch8 section aws-real; note 42 | ok |
| Through the gateway: 0.73 to 0.87 at 4 to 32 users; entry delay 0.31 s explains 5 to 8 points (reading); bf16, 8 slots | Ch9 section gateway; CHANGELOG step 152 | ok |
| Cost per 1,000 user-hours: 4.24 autoscaled weekday, 2.67 full four-L4, 7.84 static four-L4 (modelled) | Ch8 section cost | ok |
| Evidence map: 1,500 on four L4 = 0.838, one seed; relaxed 1,800 = 0.930, one run | FCS; SLO 18h | ok |
| 240 users never measured; interpolated 260 / 320 fail with 3 seeds (0.886 +- 0.021, 0.861 +- 0.045); first single run at 225 = 0.956 | Ch1, Ch9 | ok |
| MoE 160 users only, below 160, no quality comparison | Ch6 section moe | ok |
| 49,063,752 requests; max trace request 125,591 tokens; our longest prompts about 8,000 tokens (ch3 says about 8,200 from note 11, spec max 7,954 per qa/09) | Ch3 4V table and limits; qa/09 | ok; "about 8,000" chosen |
| BurstGPT timestamps whole seconds; load generator does not replay arrival times | Ch3 limits | ok |
| Code share 10 % assumed; no capacity run used another code share | Ch9 section sens | ok |
| Lag p99 under 17 ms at L4 levels (16.2 max), 58.8 ms at 1,100 users on two L4 | Ch9 threats; Table evidence | ok |
| Run 12a on Lightning; Modal only platform of 2 and 4 L4 layouts | Ch9 threats; Ch1 | ok |
| Price: 1.1 USD with CPU and RAM, values fall by 27 % (281 to 205, 400 to 291, 375 to 273; 1 - 205/281 = 0.270); 0.33 USD marketplace gives 2.4 times | Ch9 section sens | ok (27 % is ours) |
| Compute: L40S stopped after about an hour (note 14); TRT screen estimated 1.5 USD (note 22); steps 167 and 168 together 7.95 USD measured | Ch9; CHANGELOG steps 167, 168 | ok |
| HiCache 64 GB: 0.582 to 0.770 at 520 users, hit 16.0 to 29.2 %, one seed, no error bars | CHANGELOG step 158; Ch7; Ch9 | ok |
| `cached_tokens` counts host-tier loads in SGLang v0.5.20; harness does not read the split | CHANGELOG step 166 | ok |
| Ch7 tests not run: TRT host offload, KVBM, KV-aware router against prefix hash on L4, vLLM connector and LMCache, HiCache on overflowing working set | Ch7 section notrun | ok |
| Quality: 50 tasks per kind, agreement scores, no graded set | Ch5 limits | ok |
| Gateway search costs about 1 USD per level | Ch9 gateway (note 38) | ok |
| RQ1: 24.3 to 1 tokens; 43.7 % and 75.8 % prefill share (batch 16, modelled); code 11 % at 08:00-09:00 to 51 % at 19:00-20:00 | Ch3 section pd | ok |
| RQ2: baseline 0, 16, 28 users; paper 25, 140, 203; 17 % of FP8 peak; simulator 1.4 to 2 times too low on the L4 | Ch1 Table rq, Ch4 section use, Ch5 summary, Ch9 | ok; see conflict below |
| RQ4: 640 and 1,200 users, 320 and 300 per GPU; LoRA about 3 points | Ch6; Ch9 | ok |
| Q5: nine checks; 14 to 26 s; capacity not measured through the gateway | Ch8, Ch9 | ok |
| Q6: 8 GB no gain; simulation threshold several times the GPU pool; 64 GB 0.582 to 0.770 one seed; not paid on rented memory | Ch7 "What the chapter answers" | ok |

## Conflicts and items for a human check

- FIXED: Ch1 Table rq, row RQ2, said "0, 16 and 30 users"; Ch5 section baseline (0.948 at 28, 0.897 at 30) and Ch9 Table edges (28 -> 30) give 28. Ch1 now says 28. Still open: Ch4 Table gap, row "1 x L4, bf16, synthetic, relaxed", says "30, 32" (note 04 rounds 0.897 to 0.90).
- Ch5 and Ch9 describe the TensorRT-LLM screen on the L4 as a failed gate with an unknown cause, which stays true; they do not mention the L40S result of CHANGELOG step 167 (budget 256 is a setting). Chapter 10 states it. One sentence in Ch5 section engines and in Ch9 section failed would keep the report consistent. Ch1 contribution 3 says TensorRT-LLM "was screened ... and stopped".
- Ch7 section notrun says Dynamo was not run; Step 168 ran the KV-aware router against round robin on A100 (not KVBM, not NIXL). Chapter 10 says so in the limitations. Ch7 could add that sentence.
- CHANGELOG steps 167 and 168 are on branch `feat/trtllm-dynamo-results` (PR 227) and not on main; cited here by step number. Figure data in `docs/report/figures/data/ch10-*.csv` is git-ignored (rule `data/`) and needs `git add -f`.
- Dynamo bf16 and "two aggregated workers" are from the plan of step 165 and the title of step 168; step 168 gives no per-level request counts, so none are quoted.
- The strict-tier and L40S per-USD values in Figure 87 (462 and 865) are our divisions at 1.95 USD per hour; they appear in no other chapter.

## Audit fixes (2026-10-24, second pass)

Chapter text:
- Price inputs stated: 1.95 USD per L40S-hour is the Modal list price (`scripts/vendors/modal/accounts.py` line 35, runbook table, via Ch9 sections method and cost); caption of Figure capacity now says 462 and 865 are our division. 27 % is now written as own arithmetic with its inputs: 0.80 / 1.1 = 0.73 (1.1 = 0.80 + 0.32 runbook, as in Ch9; with 1.12 exactly the fall would be 29 %). 2.4 = 0.80 / 0.33, marked as ours.
- Users per USD recomputed (GPU only, 0.80): 225/0.8 = 281, 640/1.6 = 400, 1200/3.2 = 375; relaxed 325, 500, 563; L40S 1434/1.95 = 735, 1602/1.95 = 822, 900/1.95 = 462, 1687/1.95 = 865. All match.
- TensorRT-LLM: "the failure on the L4 was very probably a setting" was stronger than the evidence (L4 single-stream TPOT 80 ms is not a budget effect, our reading). Now: on the L40S the collapse came from the setting; the L4 result stays an untuned build. RQ3 answer says the same.
- Removed the false claim "Chapter 5 compared budgets of 256 and 512 for vLLM" (no such comparison in Ch5); replaced by "chunk sizes for SGLang only".
- Untested items worded as untested: Ch7 tests "None of them was run" (no `[TBD for the student]` mention); split on a fast link "untested" (was "unknown"); Q6 "were not tested".
- Conclusion no longer says the service "can deliver" the edges (capacity through the gateway not measured, AWS missed 3 gates).
- Style: removed "Five readings follow" (there were four), 4 bold run-in headers in 10.1.1, "clearly"; "Two results of the last day" became subsubsection `sec:ch10-late`; limitation "TensorRT-LLM and equal settings" shortened to "Engine settings" (no retelling); 240-user story told once (Limitations); "X, not Y" contrasts cut from 11 to one per section.

Figures:
- fig-ch10-evidence: column headers overlapped ("measured, measured,modelled or"); spacing widened, labels "1 x L4" -> "1 × L4", "no run" -> "untested".
- fig-ch10-capacity: thousands separators on the y axis (1,750). No overlap; values match ch10-capacity.csv.
- fig-ch10-engines: unchanged; values match CHANGELOG steps 167/168. No company name or logo in any figure.

Chapter 1: RQ2 row 30 -> 28. TensorRT-LLM caveat not added: Ch1 contribution 3 says "screened ... and stopped", not "failed with unknown cause".

Open for the student (not fixed here, outside Ch10):
- Ch4 Table gap relaxed baseline "30, 32" against 28 / 30 in Ch5, Ch9, Ch1.
- Ch1 RQ3 short answer lists "chunked prefill of 256 tokens" as a gain; Ch9 and Ch10 put chunk 256 (+2.5) inside the 5-point noise band.
- Ch9 conclusion says the paper model is "13 to 24 times" too optimistic; Ch1, Ch4, Ch5, Ch10 say 17 to 24 for one L4.
- Ch5 section engines and Ch9 section failed still do not mention step 167.

Build: `make -C docs/report pdf` 0 errors, 0 undefined references, 0 Overfull.

## Step 195 update (2026-11-01)

| # | claim (short) | value in text | source | verdict |
|---|---|---|---|---|
| 1 | TensorRT-LLM on one L4 at 2,048 | flat 0.767-0.789 at 150/225/300; 18.5-19.5 % vs 1.0 % TPOT > 50 ms; TPOT p50 27 ms | light reports 34a/34c; CHANGELOG steps 190-192 | ok |
| 2 | cost of 34a-34c | 0.79 + 1.26 + 0.78 = 2.83 USD | `docs/ops/compute-log.md` (billing deltas) | ok |
| 3 | power-cap limitation | 85 % of samples, 1,503 of 2,040 MHz | CHANGELOG step 190 | ok |
| 4 | why the edge falls there | 78-92 % of TTFT misses; ceilings 768 to 1,545 | Ch9 Table wait; Ch4 Table fit | ok (correlation and arithmetic, said so) |
| 5 | RQ3 answer | "about a fifth of its requests decode slower than 50 ms" | 18.5-21.6 % (CHANGELOG step 192) | ok |
| 6 | Ch1 RQ3 and contribution 3 | same values as rows 1 and 5 | as above | ok |
| 7 | Appendix | notes 43, 44 added to the notes table; `nov_figs.py` named | `docs/notes/43-*.md`, `44-*.md` headings | ok |
| 8 | abstract | unchanged: it makes no TensorRT-LLM claim; its headline numbers still hold | STATUS headline list | ok |
