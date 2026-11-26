# Audit: Chapter 1 (Introduction) and Chapter 3 (Workload: Trace Analysis)

Date: 2026-10-23. Reviewer: independent read-only audit; no chapter was edited.

Files audited:
- `docs/report/chapters/01-introduction.tex`, 238 lines, at mtime 11:56.
- `docs/report/chapters/03-workload-trace-analysis.tex`, 384 lines. It is identical in both worktrees, and the line numbers below refer to it.

Checked against:
- docs/notes 04, 10, 11, 12, 13, 14, 15, 20, 26, 32, 39 and 40
- `docs/results/results-slo-table.md` and `final-capacity-summary.md`
- `docs/CHANGELOG.md`
- `config/slo.yaml` and `configs/workloads/assistant-mix.yaml`
- the step 3 and step 5 code under `src/workload/analysis/`
- `docs/report/figures/src/ch03_extract.py` and `ch03_figs.py`
- the 23 figure PNGs, and both rendered PDFs (`build/main.pdf`, pages 9-24 for Chapter 1 and pages 9-30 for Chapter 3)

Style checklist: `docs/report/STYLE.md`.

Severity scale:
- **B** = blocker. The text is wrong on a number or definition that the report rests on.
- **S** = should fix.
- **N** = nit. Nits are listed only when they repeat.

**Totals: 5 B, 48 S, 11 N.** Chapter 1 has 2 B, 24 S and 3 N. Chapter 3 has 3 B, 24 S and 8 N. The cross-chapter items are counted in the chapter where the fix goes.

---

## Five systematic problems: instructions for every chapter writer

1. **Label every number as measured, modelled or assumed, and never answer a research question with an uncalibrated model.**
   - Chapter 3 answers RQ1 ("chat is decode-bound, the trace is about half and half") with the *bf16 datasheet* roofline. Chapter 1 and note 12 call that model 10 to 20 times too optimistic, and they show its prefill speed is 5.9 times too fast.
   - With the calibration of note 12, the answer flips (B1).
   - Rule: when a result comes from the paper model, give the dtype and batch, and give the calibrated value next to it.
2. **Define the spine terms once and use them the same way everywhere.** The spine terms are users $U$, edge, pass rule, the SLO tiers *with the doubled TTFT for rag and code*, load generator and simulator. The drafts break this in five places:
   - Chapter 3 states the tiers without the doubling (B3).
   - Chapter 3 calls $U$ "registered users" (B4).
   - Chapter 1 calls the same quantity "concurrent users".
   - Chapter 1 uses "simulator" for the load generator.
   - Chapter 3 lets a "configuration" pass a tier, while Chapter 1 lets a load level pass.

   Rule: cite Section 1.2 and Eq. (1) of Chapter 1 instead of restating them, and do not re-derive $U = C(R+Z)/R$ ("derived in Chapter 4" is now wrong).
3. **Do not tell a mechanism the data does not support.** The drafts do this four times:
   - Misses "at the edge" are blamed on bursts. Note 11 says that at 225 users most misses are the requests' own prompts of 4,000 tokens or more, and that the burst explains the 150-user dip.
   - "Routing by length is why 2 GPUs give more than twice" is contradicted by round robin, which passes at 520 users.
   - "JVM warm-up" is given as the reason, although every run is a fresh process.
   - "DuckDB reads only the needed columns" is given as the reason, although nobody profiled it and Polars also prunes columns.

   Rule: either cite the evidence, or write "we did not test why".
4. **Stop the template.** The drafts repeat the same blocks:
   - bold **Reading.** paragraphs: 18 in two chapters
   - **Worked example.** paragraphs: 8
   - bold run-in headers (`\textbf`/`\paragraph`): 37
   - footnotes: 53
   - "X, not Y" contrasts: 21
   - "honest", "on purpose", "by design": 5

   This repetition, more than any one word, makes the text read as machine-written. Rule: explain a table only when it needs it, inside the running text. Cut the self-assessment words. Keep one "not X but Y" per section at most. The README rule "after each table: a worked number and a Reading paragraph" produces this pattern; change it to "where useful".
5. **Say each thing once, in its home chapter, and keep the house format for numbers.**
   - Duplicated content:
     - Chapter 1 is 16 pages, and it re-teaches Chapter 2 (prefill, KV), Chapter 4 (roofline, Little's law) and Chapter 9 (users per dollar).
     - Chapter 3 re-teaches tokens, prefill, decode, SLO tiers and $U$.
     - The 4V table appears in both chapters.
     - The 225-against-260 history is told three times in Chapter 1.
   - Number format:
     - Use `1,000`, not `1\,000`, and never "3k" or "3.5 k" in prose.
     - Write `1~$\times$~L4`.
     - Use one unit per quantity: 0.066 ms, not 0.000066 s.
     - Use the same decimals within a column.
     - Cite notes as "note NN, section S" consistently.

---

## Chapter 1: `01-introduction.tex`

### Facts and logic

**1.1 (B), lines 22 and 214, together with lines 79, 147, 167 and 184.**
- Quote: "the measured edges were about 260 (SGLang) and 320 (vLLM) users, found by a first search with one run per level". Line 214 adds: "260 is the level that the first search with one run per level found to pass".
- Problem: there was no run at 260 or 320 in sessions 8a/8b. Note 10 (lines 24-25) says "standard >= 0.90 capacity (linear interpolation): ~U 260 SGLang, ~U 320 vLLM". The SGLang value is interpolated between 225 users (0.956) and 300 users (0.86, run 4e, on another day).
- Problem: the "10 to 20 times" factor is quoted five times, but the chapter's own edge of 225 gives 24 times.
- Fix: "Interpolating between single runs at 225 and 300 users gave about 260 (SGLang) and 320 (vLLM) users; the paper model was 17 to 20 times too optimistic against these, and 24 times against the three-seed edge of 225 used in this report." Use "17 to 24 times" wherever the factor appears.

**1.2 (B), lines 166 and 183 (RQ1 answer).**
- Quote: "Both, by class: prefill-heavy by tokens (24 to 1), 43.7 % of modelled GPU time; chat is decode-bound, rag and code prefill-bound."
- Problem: this rests on the uncalibrated bf16 roofline of Chapter 3 (see 3.1). The answer also ignores the "does that change over the day?" half of the question.
- Fix: after Chapter 3 is fixed, write: "Prefill-heavy by tokens (24 to 1). By GPU time it depends on the model: about half and half with datasheet speeds, about three quarters prefill with the measured prefill speed (Chapter 3). Over the day the share moves with the class mix (36 % to 52 % in the datasheet model)."

**1.3 (S), line 210.**
- Quote: "routing by prompt length is why it is more than twice: long prompts no longer block short ones".
- Problem: plain round robin on two L4 also passes at 520 users (0.921, one seed, row 15a), which is already 2.3 times 225. The super-linearity is at least partly the conservative one-L4 edge (borderline under mean minus sd), not routing alone.
- Fix: "Two GPUs give 640 / 225 = 2.8 times one GPU. Part of the gain is routing by length (round robin reaches 0.828 at 800 users, length-aware routing 0.894); part is that the one-L4 edge of 225 is borderline, since round robin already passes at 520 (one seed)."

**1.4 (S), line 127.**
- Quote: "Yet this load is already at the limit, because requests do not arrive evenly: the misses occur when a burst puts a median of 5 requests in flight at once (the burst of the 150-user level, note 11)".
- Problem: note 11 (section A) says this burst explains why 150 users score lower than 225 users. At 225 users, "the own prompt dominates: 9 of 15 misses are 4k+ prompts". The 1.6 requests in flight is an empty-GPU lower bound; note 32 (section 3) measured 1.7 to 2.2 at the 225-user level.
- Fix: "... keep on average only 1.6 requests in flight (1.7 to 2.2 measured, note 32). Yet this load is already at the limit: most misses at 225 users are requests whose own prompt has 4,000 tokens or more, and a short request that arrives behind such a prefill waits for it (note 11)."

**1.5 (S), line 115.**
- Quote: "About 29 % of the prompts have 3,000 or more tokens and their prefill alone takes more than the 0.5 s limit, so no scheduling can fix it".
- Problem 1: rag and code have a strict TTFT limit of 1.0 s (`config/slo.yaml`). A prompt of 3,000 tokens takes 0.59 s, so only prompts above about 5,100 tokens exceed 1 s on their own.
- Problem 2: the 29 % has no source here, and Chapter 3 Table 10 shows 24 % (266 of 1,120) in run 24a.
- Fix: "Chat prompts of 2,500 tokens or more (0.5 s at 0.197 ms per token), and rag or code prompts of 5,100 tokens or more (1 s), miss strict on their prefill alone; in run 24a, 24 % of the requests had 3,000 or more prompt tokens and only 0.32 of them met strict (Chapter 3)."

**1.6 (S), line 29.**
- Quote: "prefill is limited by arithmetic speed (compute-bound)".
- Problem: the same chapter (line 79) says the 256-token chunk the study uses is left of the ridge, which means memory-bound on paper.
- Fix: "a long prefill is limited by arithmetic speed (compute-bound); Section ... shows that a 256-token chunk is not".

**1.7 (S), line 144.**
- Quote: "the KV cache grows with users × context".
- Problem: the cache grows with *requests in flight*, not with users, which is the distinction this chapter builds at line 117.
- Fix: "the KV cache grows with requests in flight × context".

**1.8 (S), line 146.**
- Quote: "a chat follow-up of 60 tokens (median)".
- Problem: 60 is a placeholder. The spec says "followup_tok: placeholder (not in traces)".
- Fix: "a chat follow-up (60 tokens, a placeholder)". Better, move it to the Veracity row.

**1.9 (S), line 152.**
- Quote: "the real mix is prefill-heavy by tokens (24 to 1)".
- Problem: 24 to 1 is the pooled trace. The mix actually sent (10 % code) is 94.6 % prompt tokens, about 17.5 to 1 (note 13, section 6).
- Fix: "the pooled traces are prefill-heavy by tokens (24 to 1; 17.5 to 1 in the workload mix we send)".

**1.10 (S), line 184.**
- Quote: "plus a queue simulation reproduce the attainment measured on the L40S to within 1.5 points".
- Problem: this is selective. The same simulator on the L4 predicts 159 users against 260 to 320 measured, 0.5 to 0.6 times (note 12, section 4).
- Fix: add "; on the L4 the same simulator is too pessimistic (159 users against about 225 to 320)".

**1.11 (S), lines 168 and 185.**
- Quote: "SGLang and vLLM end within noise of each other ($0.886 \pm 0.021$ at 260 users and $0.861 \pm 0.045$ at 320)".
- Problem: the two values are at different loads, so they say nothing about which engine holds more users. Note 15 (line 45) says exactly this. On the L40S, vLLM held about 10 to 14 % more users (note 14, rough).
- Fix: "On one L4 the three-seed repeats cannot separate the engines (each fails narrowly at its own one-run edge); on the L40S vLLM held about 10 to 14 % more users in a rough single-seed search."

**1.12 (S), line 187.**
- Quote: "costs about 3 points ... (one seed at 225 users; differences under about 3 points are noise)".
- Problem: the headline cost is then at the noise level, and the sentence does not say so.
- Fix: "about 3 points, which is within the noise of one seed; rank 64 or 64 uniform adapters cost 7 to 8 points".

**1.13 (S), line 171 (Q6).**
- Quote: "A CPU simulation: only if the host pool is several times the GPU pool; the GPU experiments are in Chapter 7."
- Problem: the second half is not an answer.
- Fix: give the measured GPU result, or write "No, on this workload and one L4: ..." with the 64 GB number from contribution 6.

**1.14 (S), line 214.**
- Quote: "from a search that the user stopped after about an hour".
- Problem: this is copied from note 14. "The user" means the student, which is confusing in a report about users.
- Fix: "a search we stopped after about an hour".
- Problem: this is the third telling of the 225-against-260 history (after the line 22 footnote and the Table 6 caption).
- Fix: keep it once, in this paragraph, and cut it from the line 22 footnote.

**1.15 (S), line 15.**
- Quote: "how many *concurrent users* the GPUs serve".
- Problem: line 117 defines users as closed loops, not concurrent requests. A reader takes "concurrent" to mean the opposite.
- Fix: "how many *users* (Section 1.2) the GPUs serve".

**1.16 (S), line 125.**
- Quote: "measures it with the simulator (Chapter 5)".
- Problem: Chapter 5 measures with the load generator on real GPUs. "Simulator" is the queue model of Chapter 4 (line 184).
- Fix: "measures it with the load generator on real GPUs (Chapter 5)".

**1.17 (S), line 85.**
- Quote: "Memory is, however, not the first limit ... (a median of 5 inside the burst that holds the misses at 150 users)".
- Problem: the evidence is indirect. Note 32 (section 4) is direct: at 225 users the peak KV use was 11 % of a 200,067-token pool, with at most 9 requests running.
- Fix: cite the 11 %.

**1.18 (S), line 190.**
- Problem: missing context. The nine checks ran on a bf16 pool with 8 slots per replica (CHANGELOG step 151), not on the FP8 configuration of the capacity tables.
- Fix: add "(functional checks on a bf16 pool; capacity was not measured there)".

**1.19 (N), line 107.**
- Quote: "A rag or code prompt of 3,000 to 6,000 tokens needs about one second of prefill".
- Problem: at 0.197 ms per token this is 0.59 to 1.18 s.
- Fix: "0.6 to 1.2 s".

**1.20 (N), line 56 (caption).**
- Quote: "an engine log of an FP8 start reports 4.30 GiB".
- Problem: 4.30 GiB is 4.62 GB, 15 % more than the 4.02 GB in the table, and nothing explains the gap.
- Fix: explain it in one clause (non-FP8 layers), or drop the sentence.

### Unclear or wrong explanations, and style

**1.21 (S), line 156.**
- Quote: "which the plan lists only as extensions (the gateway under ``Planned'', KV offload in the ``Menu'' of section 8, and as seminar topic)".
- Problem: this is project-management detail that a reader does not need.
- Fix: "The study also built a service and studied KV reuse; these give two further questions, Q5 and Q6."

**1.22 (S), line 176.** The whole "Reading." paragraph under the RQ table says nothing new. Delete it.

**1.23 (S), line 214.**
- Quote: "The hatched ranges are honest:".
- Fix: "The true edge lies inside the hatched range:".

**1.24 (S), length.**
- Problem: the introduction runs 16 pages (PDF pages 9-24). It contains:
  - two full tables of hardware and model numbers
  - three worked roofline and KV examples that belong to Chapters 2 and 4
  - a 4V table that duplicates Table 11 of Chapter 3
  - a users-per-dollar worked example that belongs to Chapter 9
- Fix: target 6 to 8 pages. Keep the scenario, the two-phase picture with Figure 1, the SLO tiers and the definition of users, the RQ table, the contributions and the headline Table 6. Move the rest to the home chapters and point to them.

**1.25 (S), throughout.**
- Problem: there are 30 footnotes. Several of them argue instead of citing (the line 22 footnote is five sentences long).
- Fix: keep only source citations in footnotes.

**1.26 (N), line 21.**
- Quote: "the service does not get slowly worse, it stops meeting the target".
- Problem: this restates the bold heading "Capacity is a cliff, not a slope".
- Fix: drop the clause.

### Figures and layout (Chapter 1)

**1.27 (S), Figure 2 (roofline).**
- Problem: the FP8 ridge is drawn at 807 on an x-axis labelled "tokens per pass, bf16". The text (line 75) says that with FP8 weights the ridge stays at about 403 tokens. A reader will think FP8 needs 807-token chunks.
- Fix: draw the FP8 roof on the same token axis with the ridge at 403, or add a note.
- Also: the "decode, batch 1" label overlaps the line.

**1.28 (S), Figure 4 (SLO tiers).**
- Problem: the regions are the chat limits only. The square (7,686 tokens, 1.51 s) is shown outside standard, but as a code request it is *inside* standard (2 s).
- Fix: draw the doubled TTFT limits as a second outline. Caption: "regions for chat; rag and code have twice the TTFT".

**1.29 (S), Figure 5 (closed loop).**
- Problem: "two of the eight are waiting" can be read as "thinking".
- Fix: write "in flight" in the caption and in the panel title.

Layout: the rendered PDF of Chapter 1 has no overfull boxes, but two pages have problems:
- Page 20: Table 5 floats with half a page blank above it.
- Page 22: Table 6 breaks "least-loaded" onto its own line. Shorten the layout labels, for example "4 × L4, 2 long + 2 short, least-loaded".

---

## Chapter 3: `03-workload-trace-analysis.tex`

### Facts and logic

**3.1 (B), lines 142-162 and 375; Table 4; Figure 6.**
- Quote: "Step 3 uses the paper model of Chapter 4 ... a decode token costs 0.001975 s for chat ... chat is decode-bound (75 % of its time) ... the whole trace spends 43.7 % of its GPU time in prefill".
- Problem: the costs come from the **bf16 datasheet** roofline. Step 3 loads `qwen3-4b` (bf16; `s3_prefill_decode/adapters.py` line 25), and 0.066 ms is 8.04 GFLOP at 121 TFLOPS. The chapter does not say so. Chapter 1 and note 12 show this model is 5.9 times too fast for prefill but only 1.2 to 1.6 times too fast for decode.
- I re-ran `token_cost` with the FP8 model and the two calibrated numbers of note 12 (prefill efficiency 0.169, +7.8 ms per decode step). The prefill share of GPU time becomes:

  | | chat | rag | code | all |
  |---|---|---|---|---|
  | bf16 and FP8, datasheet | 25 % | 76 % | 74 % | 44 % |
  | FP8, calibrated | **57 %** | **94 %** | **92 %** | **76 %** |

  The FP8 datasheet model gives the same shares as bf16, so the change comes only from calibration.
- Consequence: "chat is decode-bound" and "about half and half" do not survive calibration. Line 375 contradicts the chapter's own conclusion when it says real runs show "SLO misses are first-token delays behind long prefills".
- Fix:
  - Say "bf16, datasheet peaks, decode batch 16, class-median context".
  - Add a row "Prefill share, GPU time (calibrated FP8, note 12)" with the four values above.
  - Rewrite the Reading: "With datasheet speeds the trace is about half prefill and chat is decode-bound; with the prefill speed we measured, prefill takes about three quarters of the GPU time in every class but chat, which is close to even."
  - Then update RQ1 in Chapter 1.
  - Show per-token costs in ms.

**3.2 (B), line 328 and Table 10.**
- Quote: "strict 0.5 s and 30 ms, standard 1 s and 50 ms, relaxed 2 s and 100 ms; a configuration passes a tier when at least 90 % of requests meet it".
- Problem 1: the per-class doubling for rag and code is missing (`config/slo.yaml`; Chapter 1 Table 3). This omission is why the fact-check (`qa/03-factcheck.md`, "Needs human check") wrongly concluded that a TTFT p50 of 1.02 s cannot go with 79 % meeting standard. Most requests of 3,000 tokens or more are rag or code with a 2 s limit, so the numbers are consistent.
- Problem 2: the pass rule is for a *load level* under mean minus sd, not for a "configuration".
- Fix: "The tiers and the pass rule are defined in Section 1.2 (rag and code get twice the TTFT limit)." Restore the TTFT p50 column of note 32, since it is correct.

**3.3 (B), line 369.**
- Quote: "it makes one active request stream stand for many registered users".
- Problem: this contradicts Chapter 1 (line 117): $U$ is the number of closed-loop users, "not the number of employees". "Registered users" is the very reading Chapter 1 rules out.
- Fix: "With a median of 103 s and a mean of 351.5 s, one request in flight stands for about 145 users ($U/C = (R+Z)/R$ at $R = 2.45$ s; Eq. 1)."

**3.4 (S), line 206.**
- Quote: "Burstiness then appears as bursts of requests in flight at the server, which is what the capacity runs of Chapter 5 observed (the misses at the edge sit in a burst, with a median of 5 requests in flight)."
- Problem 1: the closed loop does *not* reproduce the trace's burstiness (CV 1.7 to 2.0). Bursts in the runs are chance clusters of independent users.
- Problem 2: the median of 5 is from the 150-user dip, not the edge (note 11, section A).
- Fix: "Our load generator is closed-loop ... and does not replay the trace's timestamps, so the measured capacity is for a load less bursty than the Azure traces. The runs still see chance clusters: the 150-user level scores below the 225-user level because of one such cluster (median 5 requests in flight, note 11)." Add this to the limits list.

**3.5 (S), lines 221 and 230 (re-sent history).**
- Quote: "Over all requests, 90.4 % of prompt tokens are re-sent history".
- Problem: the value is computed from token counts alone, as $\min(\text{in}_{k-1} + \text{out}_{k-1},\ \text{in}_k)$ (`s5_sessions/domain.py` lines 32-33). It assumes the prompt *extends* the previous turn.
  - From turn 6 the mean prompt stays at about 1,580 tokens while the share reads 98 %, which is what a client that drops the oldest turns (a sliding window) produces.
  - With a sliding window the prefix changes every turn, and a prefix cache gains nearly nothing.
- Fix: "Without the text we cannot check that the history is re-sent unchanged; the share assumes so. From turn 6 the flat length suggests the client cuts old turns, and then the true reuse would be far lower than 98 %."

**3.6 (S), line 230.**
- Quote: "because in a 10-minute test with an average think time of 350 s few users reach a second turn".
- Problem: this is unsupported. With a median think time of 103 s, more than half of the chat users that start early send a second request within 10 minutes. Other causes are at least as likely:
  - the spec's chat sessions have a median of 2 turns
  - rag and code (23 % of requests) are single-turn
  - the follow-up length is a placeholder
- Fix: list these and write "we did not measure which dominates".

**3.7 (S), lines 259-261.**
- Problem: the description of the spec is incomplete.
  - `share` in the YAML is a *session* share (chat 0.4673, rag 0.3048, code 0.2279), from which the 76.6 / 13.4 / 10 % request mix follows with 3.74 chat turns.
  - Follow-up lengths are placeholders and are first mentioned only in the limits (line 376).
  - The mean prompt and output as sent (2,004 and 96 tokens), which Chapter 1 (line 69) attributes to "the assistant mix of Chapter 3", appear nowhere in Chapter 3.
- Fix: add two sentences with these numbers, and add the spec-mix prefill share (94.6 % of tokens, about 36 % of datasheet GPU time; note 13, section 6).

**3.8 (S), Table 8 and line 282.**
- Quote: "Medians and p90 agree within about 1 % for every class and quantity."
- Problem 1: they agree *by construction*, because the lognormal is fitted to the median and p90. This is not a validation; only the KS value tests the shape.
- Problem 2: "Trace p50 631" for chat clashes with Table 3 (588). The spec's chat lengths are fitted on azure-conv chat only.
- Problem 3: Figure 13 shows that the spec draws rag prompts below 2,048 tokens (about 15 %), which the class rule forbids.
- Fix: "Median and p90 match by construction; the KS statistic measures the shape. Chat lengths are fitted on azure-conv chat rows (median 631) rather than the pooled chat class (588). The clipped lognormal also draws about 15 % of rag prompts below the 2,048-token rag threshold."

**3.9 (S), line 96.**
- Quote: "The star falls in a region where the traces have few requests".
- Problem: in the azure-conv panel the star sits in a green cell of about $10^4$ requests per bin. The fact-check gives 9.7 % of all requests with 250 or more output tokens.
- Fix: "Only 9.7 % of all requests have 250 or more output tokens, so the old workload sits in the upper tail of the output axis."

**3.10 (S), Figure 4 (long tail) and its caption.**
- Quote: "The flat steps of azure-code come from many requests sharing almost the same length".
- Problem: the plateaus are a plotting artefact. `ch03_extract.py` (lines 63-71) groups requests by length, then reads the cumulative share at the *end* of the tie group. The 145,651 requests at 7,686 tokens therefore appear as a vertical jump followed by a flat line, instead of a rising segment from x = 0.1 % to 0.97 %. The 10 % values are not affected.
- Fix: interpolate inside each tie group, then drop the caption sentence.

**3.11 (S), line 132.**
- Problem: k-means agrees with the rule on only 61.8 %, but "code" is defined by *source*, not by shape, so no shape-based clustering can recover it. The comparison mixes these two effects.
- Fix: report the agreement on chat against rag only, or add "code is defined by source, so k-means cannot find it".

**3.12 (S), line 110.**
- Quote: "rag (retrieval-augmented generation, a prompt that carries retrieved documents)".
- Problem: the traces have no text, so nothing shows that documents were retrieved.
- Fix: "rag (named after retrieval-augmented generation, whose prompts are long and answers short; the traces cannot show whether documents were retrieved)".

**3.13 (S), line 204.**
- Quote: "the gap histogram is wider than the Poisson curve: more very short and very long gaps".
- Problem: Figure 10 shows many very short gaps but no excess of long ones for the Azure traces (both end near 0.2 s).
- Fix: "more very short gaps than a Poisson process: requests arrive in tight groups".

**3.14 (S), lines 294 and 322.**
- Quote: "Each (engine, query) pair runs in a fresh process" against "its first run is 2.7 to 3.7 times slower than its median (JVM warm-up, 18 s on Q1)".
- Problem 1: a fresh JVM starts in every run, so warm-up cannot explain run 1 alone. DuckDB's run 1 on Q1 is also 1.7 times its median, which points to caches (OS, jar and class caches).
- Problem 2 (line 318): "The difference comes from the way DuckDB reads only the needed columns". Nobody profiled this, and Polars' lazy scan also prunes columns.
- Fix: "Run 1 is slower for every engine (most for Spark, 18 s on Q1); we did not isolate the cause." Mark the line 318 explanation as a guess, or cut it.

**3.15 (S), line 253.**
- Quote: "Think time matters more than any other parameter for the user count ... (derived in Chapter 4)".
- Problem: this is an overclaim. Also, the formula is now Eq. (1) of Chapter 1.
- Fix: "When $Z \gg R$ the user count grows almost in proportion to $Z$ (Eq. 1 of Chapter 1)".

**3.16 (S), line 174.**
- Quote: "Queueing theory says clumps are expensive".
- Problem: vague attribution.
- Fix: cite Kingman's approximation (waiting time grows with $(c_a^2 + c_s^2)/2$), or write "a burst fills the queue even when the average load is low".

**3.17 (S), line 192.**
- Problem: missing link. "A deployment should be sized for the busiest hour", but the report measures users, not requests per minute. Nothing says how a peak factor of 1.7 to 3.0 maps to $U$.
- Fix: one sentence. For example: the gateway capacity in users should cover the users active in the peak hour, about 1.7 to 3 times the daily mean.

**3.18 (S), line 368.**
- Quote: "Up to 90 % of the prompt tokens of chat sessions are history".
- Problem: 90.4 % is an average over BurstGPT conversation rows, not an upper limit of "chat sessions".
- Fix: "In BurstGPT conversations, 90 % of prompt tokens repeat the previous turn (an upper bound on prefix reuse)".

**3.19 (S), Table 10, "all" row.**
- Problem: 0.896 here against 0.906 for the same run 24a in Chapter 1, with no explanation. Note 32 gives "small TPOT-calc difference".
- Fix: a footnote such as "pooled over 1,120 requests and recomputed from the logs; the per-seed mean is $0.906 \pm 0.017$".

**3.20 (S), Table 1 and line 50.**
- Problem: the "Raw rows" column holds line counts including the header, and a paragraph is then needed to explain that.
- Fix: show data rows (27,303,999 / 16,803,695 / 5,344,021) and delete the explanation.

**3.21 (S), line 18.**
- Quote: "A trace tells us how many of each real users send, which decides which phase hurts most."
- Problem: the sentence is garbled.
- Fix: "A trace tells us how many prompt and output tokens real users send, and so which phase costs most."

**3.22 (N), line 88.**
- Quote: "Outputs are an order of magnitude shorter than prompts".
- Problem: the medians differ by a factor of 23 to 240.
- Fix: "one to two orders of magnitude".

**3.23 (N), line 148.**
- Quote: "(sums over 24 hours)".
- Problem: the sums are over the whole trace.
- Fix: "(sums over the whole trace)".

**3.24 (N), line 50.**
- Quote: "Chapter~\ref{sec:ch09} will not claim that any of them is the company's own traffic".
- Problem: odd forward reference.
- Fix: "None of the three is the company's own traffic (Section 3.14)."

### Duplication and style

**3.25 (S), lines 9-16, 253 and 328.**
- Problem: the chapter re-defines token, prefill, decode, the SLO tiers and $U$. Chapter 1 now does all of this.
- Fix: replace each with a one-line pointer.

**3.26 (S), AI-sounding phrases. Replace:**

| Line | Quote | Replacement |
|---|---|---|
| 138 | "they give different answers on purpose" | "they give different answers" |
| 162 | "The honest answer to 'prefill or decode?' is therefore both, by class" | "So the answer depends on the class:" |
| 286 | "This is by design, not a bias." | "This is expected." |
| 102 | "A 'long request' is not an outlier to ignore: a third of the prompt tokens come from one request in ten." | "One request in ten carries a third of the prompt tokens, so long requests are not outliers." |
| 132 | "not separate clusters but regions of a continuous cloud ... a convenient label, not ... a discovered structure" | "regions of one continuous cloud, which we use as labels." |
| 324 | "The limits of this experiment are honest and small: ... Read the ranking, not the decimals." | "The ranking is robust, the decimals are not: the laptop was not idle, three runs only, warm cache, Spark with default partitioning." |
| 192 | "That says 'small services are spiky', not 'every service peaks at 20 times'" | "A small service has larger relative peaks, so we do not use BurstGPT's factor for the company." |

There are 14 ", not" contrasts in this chapter. Keep at most one per section.

**3.27 (S), throughout.** There are 11 "Reading." paragraphs and 4 "Worked example." paragraphs (template). Merge into the prose where the table is self-explanatory. Tables 2, 3, 5 and 7 need at most one sentence each.

**3.28 (N), number format.**
- `1\,000` on line 3, but "1,000" on line 88.
- "3k", "1k to 3k" and "8k" in prose (lines 337-339 and 380); "3.5 k" and "7.7 k" in Table 11.
- "1,142.3" in a column of integers (Table 7).
- "0.000066 s" (line 142).
- "1$\times$L4" (line 332) against "1 $\times$ L4" in Chapter 1.

Fix: follow `STYLE.md` section 4.

### Figures and layout (Chapter 3)

**3.29 (S), Figure 5 (classes).**
- Problem: the pooled rag label reads "8.3", but the text and Table 3 give 8.4 (4,097,253 / 49,063,752 = 8.35 %, a rounding mode issue).
- Problem: the legend box covers the BurstGPT bar, and BurstGPT's 0.8 % rag share is unlabelled.

**3.30 (S), Table 11 (4V).**
- Problem: the table is never referenced by number in the chapter, and Section 3.13 opens with the float and no lead sentence.
- Problem: it duplicates Table 4 of Chapter 1.
- Fix: keep one of the two tables, and reference it.

**3.31 (S), rendered PDF.**
- Pages 21, 26 and 29 are float pages that are half empty.
- The sentence "Our load generator is closed-loop ... Burstiness then appears as bursts" starts on page 19 and resumes on page 22, after two pages of figures (Figures 8-10).
- Page 29 places Figure 15 and Table 11 between "in four points:" and the list.
- Fix: use `[tbp]`, reduce the 0.98 linewidth figures to about 0.85, and move Figures 9 and 10 after the "Consequence" paragraph.

**3.32 (N), footnotes with long `\file{}` paths** (lines 114 and 142) give underfull lines with large gaps (main.log lines 991-1004). Allow breaks with `\path`, or shorten the paths.

**3.33 (N), Figure 12 (think time).** The spike and dip near 10 s come from log bins over integer seconds. Use integer-aligned bins, or note it.

**3.34 (N), other figures.**
- Figure 13: the rag prompt panel uses a linear axis, while the other five panels use log axes.
- Figure 10: the Azure gap axes run to $10^3$ s with nothing there, and gaps below $10^{-4}$ s are clipped into the first bin without a note.
- Figure 3: cells with 1-9 requests are drawn in the darkest colour (vmin = 10); say so in the caption.

**3.35 (N), engine labels in Figure 14** are lowercase ("duckdb, polars, spark"); the text writes DuckDB, Polars and Spark.

---

## Checked and correct (no action)

Chapter 3:
- every row and column of Tables 1, 2, 3, 5, 6 and 7
- token sums and the 24.3 to 1 ratio
- the class threshold sensitivity
- the zero-gap shares
- the think-time filters
- all KS values
- the engine table

All of these match the CSVs, the notes and `qa/03-factcheck.md`. That fact-check was careful; its only wrong conclusion is the "Needs human check" on Table 10 (see 3.2).

Chapter 1:
- arithmetic in lines 69, 81, 85, 113, 127 and 210
- the pass-rule examples (rows 24a and 15f)
- the 2 × L4 alternatives at 800 users (rows 15a, 15b, 16d and 16e)
- TRT-LLM at 0.667 and 0.672
- the embedding ladder and the VLM result of 0.508
- snapshot 291 s → 14 to 26 s
- the batch race (20 of 200 → 200 of 200 in 28 s)
- the 10-execution limit on Lambda
- the Mac at 29 and 63 tok/s
- KL 0.027 and 95.4 % top-1 agreement

## Ready to merge?

- **Chapter 3: not yet.** It is ready after the three blockers (3.1 calibrated GPU-time share, 3.2 per-class tiers, 3.3 users) and items 3.4 to 3.8 are fixed. The data work is solid; the problems are in the interpretation and the template prose.
- **Chapter 1: not yet.** It needs 1.1 (interpolated edges, one consistent paper-model factor) and the RQ1 answer of 1.2, which follows from 3.1. Cutting it to 6 to 8 pages (1.24) is strongly advised before the other chapters copy its pattern.
