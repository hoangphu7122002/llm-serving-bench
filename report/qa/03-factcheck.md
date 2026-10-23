# Fact-check: report/chapters/03-workload-trace-analysis.tex

Recomputed from `data/traces/requests.parquet` and `data/traces/raw/*.csv` (duckdb/pandas), not copied from notes. "P" = parquet recompute, "CSV" = results/traces or report/figures/data CSV, "N13/N32/N40/N11/N07/N09" = docs/notes, "CAP" = docs/reports/final-capacity-summary.md.

| # | claim (short) | value in text | source | verdict |
|---|---|---|---|---|
| 1 | total requests, 3 traces | 49.1 M / 49,063,752 | P count = 49,063,752 | ok |
| 2 | Azure trace 2024, 1 week conv + 1 week code | 2024, 7 days | README, domain.py; P ts span 604,799 s | ok |
| 3 | BurstGPT = GPT-3.5 + GPT-4 hosted service, 110 days | GPT-3.5/4, 110 d | domain.py ("Azure OpenAI GPT-3.5/4, 110 days"); P ts max 9,503,983 s = 110.0 d | ok |
| 4 | licence CC-BY-4.0 (both) | CC-BY-4.0 | README, domain.py (licence not re-checkable offline) | ok |
| 5 | file sizes 1.1 / 0.7 / 0.23 GB | 1.1, 0.7, 0.23 | raw files: 1,135,195,393 / 691,989,454 / 231,682,327 B (decimal GB) | ok |
| 6 | raw line counts | 27,304,000 / 16,803,696 / 5,344,022 | `wc -l` raw/*.csv | ok |
| 7 | kept rows | 27,303,999 / 16,803,695 / 4,956,058 | P, lengths.csv | ok |
| 8 | BurstGPT dropped 387,963 (7.3 %) | 387,963; 7.3 % | 5,344,021 - 4,956,058; P: resp<=0 = 387,963; 387,963/5,344,021 = 7.26 % | ok |
| 9 | Azure loses no rows | 0 | P kept = raw rows - 1 header | ok |
| 10 | Parquet size 353 MB = 336 MiB | 353 MB (336 MiB) | `ls`: 352,774,677 B = 352.8 MB = 336.4 MiB | ok |
| 11 | note 13 said 2.2 GB (wrong) | footnote | N13 section 5 (already corrected there; wording adjusted) | fixed |
| 12 | schema of seven columns | 7 cols | P describe; domain.py | ok |
| 13 | ts = seconds since 00:00 of first day | text | domain.py docstring | ok |
| 14 | "a token is roughly three quarters of an English word" | text | no repo source; tokenizer dependent | removed |
| 15 | token lengths span four orders of magnitude | text | P: 1 to 125,591 (five) | fixed ("several") |
| 16 | prompt table: mean/p50/p90/p99/max, 3 sources | table | P quantile_cont, max; lengths.csv | ok |
| 17 | output table: mean/p50/p90/p99/max, 3 sources | table | P, lengths.csv | ok |
| 18 | azure-conv p50 928, p90 3,830 | text | P | ok |
| 19 | median code output 8, conv output 41 | text | P | ok |
| 20 | "outputs an order of magnitude shorter than prompts" | text | medians 928/41, 1930/8, 340/14 | ok |
| 21 | old synthetic 1000 in / 250 out near prompt median, far above output median | text | N13 section 1; medians above | ok |
| 22 | Azure maxima 7,999 / 7,743 "look like a context limit" | text | P max; no source for the cause | fixed (marked as "our reading") |
| 23 | BurstGPT max 125,591 | text | P | ok |
| 24 | most requests in 100-8,000 prompt tokens and < 100 output | text | P: 80.4 % of rows | ok |
| 25 | star (1000/250) in a sparse region | text | P: out_tok >= 250 only 9.7 % of rows | ok |
| 26 | output curve steps at 1, 2, 3 tokens | text | P: out_tok = 3 is the top rag value (1.23 M) | ok |
| 27 | longest 10 % carry 33.7 % of prompt tokens (pooled) | 33.7 % | P: 33.66 % | ok |
| 28 | per source 31.6 / 29.7 / 42.9 % | text | P: 31.61 / 29.65 / 42.85 % | ok |
| 29 | azure-code flat steps = same maximum length | caption | P: 145,651 requests at 7,686 (not 7,743) | fixed |
| 30 | "a third of the prefill work from 1 request in 10" | text | it is a token share, not work | fixed ("prompt tokens"), also summary item 2 |
| 31 | class rule: code = azure-code; rag = in >= 2048 and out <= 100 | text | s2_classes/domain.py; P reproduces counts | ok |
| 32 | class counts 28,162,804 / 4,097,253 / 16,803,695 | table | P | ok |
| 33 | class shares 57.4 / 8.4 / 34.3 % | table, 4V table | P: 57.40 / 8.35 / 34.25 % (0.34249) | fixed (34.3 -> 34.2, two places) |
| 34 | class p50/p90 prompt and output | table | P: chat 588/2668/43/353, rag 3348/6004/15/61, code 1930/6251/8/43 | ok |
| 35 | rag share 15.7 / 8.4 / 3.0 % at 1024/2048/4096 | text | P counts 7,690,129 / 4,097,253 / 1,480,052 of 49,063,752 | ok |
| 36 | k-means k=3 agrees on 61.8 % (1 M sample) | text | N13 section 6 only (not recomputed) | ok (note-sourced) |
| 37 | azure-conv 85.1 % chat / 14.9 % rag; BurstGPT 99.2 % chat | caption | P: 85.14 / 14.86; 99.21 % | ok |
| 38 | figure sample of 14,000 requests | caption | ch03_figs.py `smp.sample(14000)` | ok |
| 39 | 89,302,855,806 prompt, 3,677,987,442 output tokens | text | P sums | ok |
| 40 | ratio 24.3 : 1; 96.0 % prompt tokens | text | P: 24.28; 96.04 % | ok |
| 41 | per-token costs 0.000066 / 0.001975 / 0.002627 / 0.003325 s, batch 16 | text | prefill_decode.csv; s3 domain.py DECODE_BATCH = 16 | ok |
| 42 | decode token ~30x prefill (29.9 for chat) | text | 0.001975 / 0.000066 = 29.92 | ok |
| 43 | model = roofline of Qwen3-4B on one L4 | text | N13 section 1 | ok |
| 44 | worked: 588 x 0.000066 = 0.039 s; 43 x 0.001975 = 0.085 s; 31 %; 93 % | text | 0.0388, 0.0849, 31.4 %, 93.2 % | ok |
| 45 | chat class total 25 % | text | 24.9998 % | ok |
| 46 | table prompt G 31.70 / 15.40 / 42.20 / 89.30; output G 3.20 / 0.10 / 0.38 / 3.68 | table | P (rag output 0.096) | ok |
| 47 | token share 90.8 / 99.4 / 99.1 / 96.0 % | table | P: 90.83 / 99.38 / 99.10 / 96.04 | ok |
| 48 | GPU-time share 25.0 / 76.3 / 73.7 / 43.7 % | table | prefill_decode.csv: 25.00 / 76.27 / 73.70 / 43.72 | ok |
| 49 | chat 75 % decode time; rag/code 74-76 % prefill | text | derived from 48 | ok |
| 50 | token share by hour 94.4 -> 97.2 % | text | CSV by hour: 94.42 (h10) to 97.18 (h19/h20) | ok |
| 51 | GPU-time share 36 % (h 08, 09) -> 52 % (h 19, 20) | text | min is h10 = 35.6 %, h08 35.9, h09 35.7; max 51.8 % at h19, h20 | fixed (hours 08 to 10) |
| 52 | chat stays 24.2-25.7 % all day | text | CSV: 24.21-25.72 % | ok |
| 53 | code share 11 % (08-09) -> 51 % (19-20) | text | P: 10.8 / 11.4 %; 50.8 / 50.7 % | ok |
| 54 | BurstGPT 110 days folded onto 24 h | text | N13 section 1 | ok |
| 55 | arrivals table hours 168 / 168 / 2,640 | table | P span 168.0, 168.0, 2,639.98 h | ok |
| 56 | mean rpm 2,709 / 1,667 / 31 | table | P 2,708.73 / 1,667.03 / 31.29 | ok |
| 57 | peak rpm 5,112 / 5,884 / 918 | table | P | ok |
| 58 | peak min / mean 1.89 / 3.53 / 29.3 | table | P 1.887 / 3.530 / 29.34 | ok |
| 59 | peak hour / mean 1.66 / 3.01 / 19.9 | table | P 1.657 / 3.010 / 19.865 | ok |
| 60 | gap CV 1.69 / 1.96 / 17.2 | table | P 1.692 / 1.963 / 17.229 | ok |
| 61 | worked: 5,884 / 1,667 = 3.53; 60 / 2,709 = 22 ms | text | 3.530; 22.15 ms | ok |
| 62 | Azure peak 1.7-3.0 x mean over an hour | text | 1.66-3.01 | ok |
| 63 | BurstGPT zero gaps 66.3 %; Azure 0.002 % and 0.0007 % | text | P: 0.663384; 2.0e-5; 7e-6 | ok |
| 64 | Azure timestamps sub-second, BurstGPT whole seconds | text | raw head; P | ok |
| 65 | code service trough "few hundred" rpm, peak ~5,000 | text | hourly CSV: min 151, peak 5,018 rpm | ok |
| 66 | conv service flatter | text | max/min hourly 3.6 vs 33 | ok |
| 67 | BurstGPT bursts "several hundred times larger" than quiet days | text | hourly: max 622 rpm vs median 4.9 = 126 x | fixed ("more than a hundred times larger than the median hour") |
| 68 | gap histogram: BurstGPT tall bar at zero, second bar at 1 s | text | ch03-gaps.csv: 3.29 M in first bin, 1.01 M at 1.0-1.26 s | ok |
| 69 | figure window: first 10 min of busiest hour | caption | ch03-persecond-window.csv; per-second rates not quoted in text | ok |
| 70 | misses at the edge sit in a burst, median 5 in flight | text | N11 section A (U150/U225 knee) | ok |
| 71 | BurstGPT: 55,295 sessions, 231,761 requests | text | P | ok |
| 72 | sessions by turn 55,295 / 35,891 / 24,584 / 17,916 / 13,675 / 10,822 | table | P | ok |
| 73 | mean prompt 178 / 534 / 899 / 1,262 / 1,610 / ~1,580 | table | P (turn 6: 1,554; turns 7+ about 1,580) | ok |
| 74 | prompt seen in prior turn 0 / 81.1 / 88.7 / 92.0 / 93.9 / ~98 % | table | P 0 / 81.07 / 88.74 / 91.98 / 93.85 / 98.4 | ok |
| 75 | 35.1 / 55.5 / 80.4 / 92.2 % at <= 1, 2, 5, 10 turns; 2.6 % (1,434) with 20+ | text | P: 35.09 / 55.54 / 80.43 / 92.15 / 2.59 %; 1,434 | ok |
| 76 | worked: 899 x 0.887 = 797, new 101 | text | 797.4; 899 - 797 = 102 | fixed (101 -> 102, two places) |
| 77 | 90.4 % of prompt tokens re-sent | text | P 90.41 % | ok |
| 78 | prompt grows ~350 per turn to turn 5, flat ~1,580 from 6 | text | +356, +365, +363, +348 | ok |
| 79 | prefix hit 13-15 % in our runs | text | N07 section 4 (15 %), N09 (0.13, 0.14) | ok |
| 80 | 10-minute test, think time 350 s | text | N07 section 4 (10 min, Z about 6 min), N13 section 3 (350 s) | ok |
| 81 | think time = gap between two requests | text | s6 domain.py: Z = ts_next - (ts + elapsed), end of answer to next request | fixed (wording) |
| 82 | 176,466 gaps, 162,957 kept, 60 negative, 13,449 > 1 h, 7.7 % | text | P: 176,466 / 162,957 / 60 / 13,449; 13,509 / 176,466 = 7.66 % | ok |
| 83 | think table (all; turn 2; turns 3-5; turns 6+) counts, median, p90, mean | table | P recompute matches every cell | ok |
| 84 | "lognormal shape explains the mean" | text | interpretation, consistent with spec fit in N13 section 4 | ok |
| 85 | U = C (R + Z) / R | text | N13 section 4 (derivation in Chapter 4, still a stub) | ok |
| 86 | spec think: median 116, p90 1,567, cap 3,600; truncated gives 103 / 1,032 | text | assistant-mix.yaml `think`; validation.csv | ok |
| 87 | mix 76.6 / 13.4 / 10 %; code share assumed; chat:rag from azure-conv | text | yaml header; 85.1:14.9 = 76.6:13.4 | ok |
| 88 | KS table values and p50/p90 | table | validation.csv | ok |
| 89 | 200,000 draws vs 200,000 rows | text | validation.csv n | ok |
| 90 | medians/p90 agree within ~1 %; KS 0.05-0.22 | text | max diff 0.5 % (chat out p90 371/369); KS 0.051-0.217 | ok |
| 91 | rag output "many at exactly three tokens" | text | P: out_tok = 3 is the mode among rag rows (1.23 M) | ok |
| 92 | spec first-turn chat median 631; runs measured ~855 | text | validation.csv; N13 section 6, N11 section E | ok |
| 93 | engines: three queries, same numbers rtol 1e-6, 3 runs, fresh process | text | N40 section 2 | ok |
| 94 | M1 Pro 16 GB, DuckDB 2.0.0, Polars 1.44.2, Java 17, warm cache, Spark start-up 3.5-4.7 s | caption | N40 section 3 | ok |
| 95 | engine table (9 rows x 4 numbers) | table | N40 section 3; ch03-engine-compare.csv | ok |
| 96 | DuckDB 0.55 / 0.28 = 2.0 x; 1,910 / 212 = 9 x | text | 1.96; 9.0 | ok |
| 97 | Q2/Q3: DuckDB 0.28-0.33 s vs Polars 0.55-4.0 s, Spark 1.2-1.6 s | text | table | ok |
| 98 | Q1 close, 3.0-5.3 s; DuckDB/Polars 2.5-2.8 GB; Spark 1.3 GB | text | table | ok |
| 99 | "Spark spills" | text | N40 asserts it, no measurement | removed |
| 100 | Spark first run "four to eight times slower than median" | text | table: 18.25/5.25 = 3.5, 4.56/1.22 = 3.7, 4.38/1.62 = 2.7 (N40 prose is wrong) | fixed (2.7 to 3.7) |
| 101 | Spark start-up "4 to 5 s" | text | N40 table text: 3.5-4.7 s | fixed (3.5 to 4.7 s) |
| 102 | DuckDB reads only needed columns and aggregates while scanning | text | N40 section 3 (explanation, not profiled) | ok (note-sourced) |
| 103 | Kafka out of scope | text | N40 section 1 | ok |
| 104 | run 24a = 1xL4, 225 users, 3 seeds, 1,120 requests | text | N32 section 2 | ok |
| 105 | SLO tiers strict 0.5 s / 30 ms, standard 1 s / 50 ms, relaxed 2 s / 100 ms | text | CAP line 4 | ok |
| 106 | tier passes at >= 90 % of requests | text | CAP line 3 (rule: mean - sd >= 0.90 over 3 seeds; simplified) | ok |
| 107 | attainment table (443 / 411 / 266 / 1,120; TTFT p50; strict / standard / relaxed) | table | N32 section 2; ch03-attainment-by-length.csv | ok |
| 108 | 266 = 24 % of 1,120 | text | 23.75 % | ok |
| 109 | <3k pass standard (0.92, 0.94), >=3k 0.79 | text | table | ok |
| 110 | ">=3k TTFT median 1.02 s > 1 s so cannot meet standard by construction" | text | contradicts the same row: 79 % of those requests meet standard | fixed (claim dropped, numbers kept) |
| 111 | 4V: 93.0 G tokens (89.3 + 3.7), 353 MB, 7 d / 110 d | table | P: 92.98 G | ok |
| 112 | 4V: p99 3.5k-7.7k, output p50 8-41, p99 271-912, peak hour 1.7 / 3.0 / 19.9, CV 1.7 / 2.0 / 17 | table | P | ok |
| 113 | 4V: no think time, session id only in BurstGPT, no text | table | P (session_id only on 231,761 conversation rows) | ok |
| 114 | limits: max prompt of our runs ~8k | text | N11 section E (8.2k) | ok |
| 115 | all \ref targets exist (sec:ch01-ch09, tab:*, fig:*) | n/a | grep \label + \fig 4th argument | ok |
| 116 | cite keys stojkovic2025dynamollm, wang2024burstgpt, raasveldt2019duckdb, zaharia2012rdd | n/a | report/common/references.bib | ok |
| 117 | 15 \fig files exist in report/figures | n/a | all 15 present | ok |

## Fixed
- Table and 4V table: code share 34.3 % -> 34.2 % (16,803,695 / 49,063,752 = 34.249 %).
- Step 5 worked example: new tokens 101 -> 102 (two places), so 797 + 102 = 899.
- Hour-of-day low point: "hours 08 and 09" -> "hours 08 to 10" (minimum is hour 10, 35.6 %).
- Spark first run "four to eight times" -> "2.7 to 3.7 times"; start-up "4 to 5 s" -> "3.5 to 4.7 s" (note 40 prose contradicts its own table).
- Think time definition: end of the answer to next request (as coded), not request to request.
- "Four orders of magnitude" -> "several"; BurstGPT bursts "several hundred times" -> "more than a hundred times larger than the median hour" (126x).
- "A third of the prefill work" -> "a third of the prompt tokens" (text and summary item 2).
- Long-tail caption: plateau is at 7,686 tokens (145,651 requests), near but not at the maximum 7,743.
- Footnote on note 13 / 2.2 GB reworded (note 13 already corrects itself).
- Azure maxima: context-limit statement marked as our reading.
- Attainment reading: dropped "cannot meet it by construction".

## Removed
- "roughly three quarters of an English word" (no repo source, depends on tokenizer).
- "Spark spills" (asserted in note 40, never measured).
- "cannot meet it by construction" (see Needs human check).

## Needs human check
- Table `tab:ch03-attain`: for prompts >= 3k the TTFT p50 is 1.02 s yet 79 % meet the standard tier (TTFT 1 s). A median above the limit implies under 50 % pass if TTFT alone were the criterion. Either the p50 column is measured differently (client vs server) or the tier test is not a plain 1 s TTFT cut. Check note 32 script and results-slo-table.md.
- Chapter 1 (`sec:ch01`) is still a stub: this chapter refers to it for research question 1 and the SLO tier definition (90 % pass rule). Chapter 4 (U = C(R+Z)/R derivation, paper model) and Chapters 5-7, 9 are stubs too; forward references hold only if they get written as promised.
- k-means 61.8 % and "DuckDB reads only needed columns" come from notes 13 / 40 (not recomputed or profiled).
- CC-BY-4.0 and "GPT-3.5/4" come from the repo's own records (README, domain.py), not checked against upstream.
- Table `tab:ch03-think` row labels ("before turn 2", "turns 3 to 5") mean "gap ending at turn 2 / 3-5 / 6+" in the code (s6 BUCKETS); wording could be made explicit.

## Follow-up (writer)

- Table `tab:ch03-attain`: the TTFT p50 column of note 32 (1.02 s for prompts of 3k or more) cannot be right next to a standard attainment of 0.79 (a median above 1 s would put attainment below 0.5). The column and the sentence using it were removed; note 32 needs a human check of how that column was computed.
