# 13 — Trace analysis closed: RQ1 answered, the 4V table, traces vs our load

*2026-10-11 · CPU only, no new download. The 7 steps of roadmap §4 were built and run on 2026-10-08 (CHANGELOG step 11);
this note re-checks them, adds the reading and the numbers for the 08/11 slides. Numbers: `results/traces/*.csv`
(`make analysis STEP=<name>`; step 2 re-run on 2026-10-11, same numbers). Input: `data/traces/requests.parquet`, 49.1 M rows.*

## 0. Status of the seven steps

```
 step                          status                         where
 0 clean + unify               done 10-08, verified 10-11     make traces → requests.parquet (ts, source, kind, in_tok, out_tok, session_id)
 1 lengths                     done                           lengths.csv, fig_lengths_*.png
 2 three classes (+ k-means)   done, re-run 10-11             classes.csv, class_lengths.csv, fig_classes.png
 3 prefill vs decode           done                           prefill_decode.csv, fig_prefill_decode.png
 4 arrivals                    done                           arrivals.csv, fig_arrivals.png
 5 sessions                    done (BurstGPT, not ShareGPT)  sessions.csv, fig_sessions.png
 6 think time Z                done (modelled)                think_time.csv, fig_think_time.png
 7 spec export + validation    done                           workloads/specs/assistant-mix*.yaml, validation.csv
```

Nothing was missing: this PR adds no step code, only this note and the roadmap sync.

## 1. RQ1 — prefill-heavy or decode-heavy?

Two ways to count, and they disagree on purpose:

```
 prefill share of           chat      rag      code     all (trace mix)
 TOKENS  (Σ prompt ÷ (Σ prompt + Σ output))
                            90.8 %    99.4 %   99.1 %   96.0 %
 GPU TIME on one L4  (paper model, step 3; modelled, not measured)
                            25.0 %    76.3 %   73.7 %   43.7 %
```

- By tokens every class is prefill-heavy: 89 G prompt tokens vs 3.7 G output tokens (24 : 1). Real outputs are short
  (p50 8 code, 15 rag, 43 chat), so the old synthetic 1000 in / 250 out was far too decode-heavy.
- By GPU time it flips per class: a decode token costs ~30x a prefill token (0.0020 vs 0.000066 s per token, batch 16,
  roofline of Qwen3-4B on L4). Chat is **decode**-bound (75 % of its time), rag and code are **prefill**-bound (74-76 %).
- So the answer is "both, by class": techniques for decode speed (FP8 weights, KV, bigger batch) matter for chat;
  techniques for prefill stalls (chunking, PD split, prefix cache) matter for rag / code and for the TTFT tail of all.
- The costs are the paper model at B = 16, not a GPU measurement. Real runs agree in shape (notes 04, 06, 11: the L4 is
  decode-bandwidth-bound, but the SLO misses are TTFT behind long prefills).

### Over the day (hour of day, UTC; all sources folded onto 24 h)

```
 hour   requests/h (M)   prefill share tokens / GPU time   code share of requests
 00-03   1.5-1.8          95.5-95.7 % / 41-42 %              27-30 %
 08-09   1.5-1.6          94.4-94.5 % / 36 %  (low)          11 %
 14      2.8              96.4 % / 46 %                       40 %
 19-20   2.9-3.0          97.2 % / 51.8 % (high)             51 %
 23      1.8              96.1 % / 44 %                       36 %
```

- Token share moves only 94.4 → 97.2 %: prefill-heavy at every hour.
- GPU-time share moves 36 → 52 % (never above 52 %, so over the whole day decode time is about as big as prefill time).
- The swing is almost only the class mix (code share 11 % → 51 %), not a change inside a class: chat alone stays at
  24.2-25.7 % prefill time all day, rag 73.5-78.5 %, code 70.7-75.2 %.
- Caution: the hours mix three sources. Azure conv / code are 7 days; BurstGPT is 110 days folded onto 24 h. Azure code
  and conv are different customers, so "code share by hour" is how the pooled dataset behaves, not one company. The
  company's code share stays an **assumption** (10 % in our spec).

## 2. Velocity — arrivals

```
 source        mean rpm   peak-minute ÷ mean   peak-hour ÷ mean   inter-arrival CV
 azure-conv     2 709       1.89                 1.66               1.69
 azure-code     1 667       3.53                 3.01               1.96
 burstgpt          31      29.3                 19.9              17.2
```

- CV > 1 everywhere: bursty, not Poisson (CV = 1). Azure: peak hour 1.7-3.0x the mean; size for the busy hour.
- BurstGPT is a low-volume service (31 rpm) with huge spikes; its peak factor (20-29x) says "small services are spiky".
  Do not use it as the company's peak factor.
- Our load is closed-loop (users with think time), so burstiness shows up as bursts of requests in flight (note 11
  §A: the U150 misses sit in a burst, median 5 in flight). The spec does not replay trace timestamps.

## 3. Sessions and prefix-cache potential (step 5)

Source: BurstGPT conversation logs, the only trace with a session id (55 295 sessions, 231 761 requests). ShareGPT
(no timestamps, no token counts per turn in our pipeline) is only the chat text corpus, not used for this step.

```
 turns per session, cumulative share of sessions:  1 turn 35 % · ≤2 56 % · ≤3 68 % · ≤5 80 % · ≤10 92 % · 20+ turns 2.6 %
 prompt tokens by turn (mean):   t1 178 · t2 534 · t3 899 · t4 1262 · t5 1610 · t6+ ~1580 (flat from turn 6: looks like a length cut, not verified)
 share of prompt tokens already seen in the previous turn:  t2 81 % · t3 89 % · t4 92 % · t5 94 % · t6+ ~98 %
 overall:  90.4 % of all prompt tokens are re-sent history
```

- Upper bound on prefix-cache saving: ~90 % of prompt tokens in chat sessions (assumes the previous answer is kept
  verbatim and the cache still holds it). The prompt grows ~350 tokens per turn until the log's own length cut.
- Measured in our runs: prefix hit 13-15 % (note 07 §4, note 09), worth +9 pt standard. Far below 90 % because in a
  10-minute level with mean Z = 350 s few users reach turn 2. It is a property of our short runs, not of the workload.
  A longer level or a pre-warmed session population would show more.
- Not measured here: whether the answer re-sent by the client equals the generated text (BurstGPT has token counts only).

## 4. Think time Z (step 6, modelled)

Traces have no think time. We take the gap between two requests of the same BurstGPT session: median 103 s, p90 1032 s,
mean 351 s (162 957 gaps kept; 60 negative and 13 449 gaps over 1 h dropped, 7.7 %: a gap over 1 h is a new visit).
It includes the time to read the answer, so it is an upper bound on "thinking" and biased to API/bot users in BurstGPT
(not necessarily staff). The spec fits a truncated lognormal (median 116 s, p90 1567 s, cap 3600 s) so the truncated Z
has the trace's median/p90. Z is the main lever on users: U = C × (R + Z) / R.

## 5. The 4V table (slides 08/11)

```
 Volume    49.1 M requests (azure-conv 27.3 M, azure-code 16.8 M, burstgpt 5.0 M); 93 G tokens (89.3 G prompt, 3.7 G output);
           353 MB Parquet (note 40; this note said 2.2 GB, wrong); 7 days (Azure) + 110 days (BurstGPT); processed lazily (Polars), never fully in memory
 Variety   prompt p50 340 (burstgpt) · 928 (azure-conv) · 1930 (azure-code); p99 3.5k-7.7k, max 126k (burstgpt)
           output p50 8-41; p99 270-912  → classes: chat 57.4 % / code 34.3 % / rag 8.4 % of the pooled rows
 Velocity  mean 31-2709 rpm; peak hour ÷ mean 1.7 / 3.0 / 19.9; inter-arrival CV 1.7 / 2.0 / 17
 Veracity  (extra) no think time in any trace (modelled); session ids only in BurstGPT; token counts, no text
```

## 6. Traces vs our load generator

```
 class   source          in p50   in p90   out p50   out p90      KS (step 7, n = 200 000)
 chat    traces            588     2668       43       353
         our spec          631     2819       46       369        in 0.16 · out 0.05   (spec = first-turn trace sample)
         our load, run    ~855     3105       46       395        multi-turn history added (note 11 §E)
 rag     traces           3348     6004       15        61
         our spec         3355     5992       15        60        in 0.14 · out 0.22
 code    traces           1930     6251        8        43
         our spec         1931     6256        8        43        in 0.08 · out 0.06
```

- Per-class lengths match at median and p90 (±1 %, chat first turn 631 vs 588 because the spec fits azure-conv chat only,
  without the BurstGPT rows). KS 0.05-0.22: not a perfect shape (lognormal clipped to max), the largest gaps are the
  short outputs (rag out 0.22: discrete values near 15) and chat prompts (0.16). **Mismatch reported, not fixed** here:
  past runs must stay reproducible.
- Chat prompts in our runs (855) are longer than the pooled traces (588) because our closed-loop users send multi-turn
  chats and the history is part of the prompt (first turns 581, like the trace; turn 4+ 2731, note 11 §E). The trace
  rows are single requests; BurstGPT rows with a session id do carry history. Not a bias to fix.
- Class mix: spec = chat 76.6 / rag 13.4 / code 10 % of requests (chat:rag from azure-conv, code **assumed**). On that mix
  the trace means give 94.6 % prefill tokens and ~36 % prefill GPU time (vs 96 % / 44 % on the pooled mix with 34 % code).
- Arrival shape is not replayed (closed loop), max prompt ~8k vs trace tails up to 126k (BurstGPT) — we do not test long context.
- k-means check of the rule (step 2): k-means (k = 3, log in, log out, 1 M sample) agrees with the rule on only 61.8 %.
  The three classes are not separate clusters but a smooth cloud; the rule is a modelling choice, class shares move with the
  threshold (rag 15.7 / 8.4 / 3.0 % at 1k / 2k / 4k tokens).

## Not verified / honest limits

- Prefill vs decode time share is the paper model (L4, B = 16), not measured per class on a GPU.
- Class mix, code share, follow-up message length (`followup_tok`) are placeholders; no trace carries them.
- No trace is from an internal assistant; Azure conv / code are cloud customers, BurstGPT is an API/bot service.
- Sessions: one trace only; its mean prompt stays flat at ~1.6k from turn 6, so turn 6+ growth may be censored.
