# Fact-check: docs/report/chapters/07-kv-cache-frameworks-offloading.tex

Checked against the repo, not copied from memory. "N07/N18/N19/N20/N22/N41" = docs/notes; "CH" = CHANGELOG; "RUN29a/b" = results/runs/20261023-1225_session29{a,b}_one-l4-hicache-{radix,64} (not in git; they sit in the main checkout and on the HF dataset; read with docs/report/figures/src/ch07_extract.py); "CSV" = docs/report/figures/data/ch07-*.csv. Verdict: ok = matches the source; fixed = the draft was corrected while writing.

| # | claim (short) | value in text | source | verdict |
|---|---|---|---|---|
| 1 | KV bytes per token, Qwen3-4B | 147,456 (bf16), 73,728 (FP8) | 2 x 36 x 8 x 128 x b; configs/kv_reuse.yaml; Ch2 | ok |
| 2 | other models, bytes per token | Qwen3-32B 262,144; Mistral-7B 131,072; DeepSeek-V3 70,272 (MLA); Qwen3-Next 24,576 | N41 section 5.2 (configs), recomputed in ch07_extract.py; computed, not run | ok (computed; Qwen3-Next excludes its fixed DeltaNet state, as in the text) |
| 3 | GPU pool | 200,084 tokens (29a), 200,085 (29b); 14.8 GB | server.log of RUN29a/b ("#tokens"); 200,084 x 73,728 = 14.75 GB | ok |
| 4 | host pool 64 GB | 868,056 tokens, 64.00 GB; 4.34 x GPU pool | server.log of RUN29b ("Allocating kv hierarchical KV host pool") | ok (CH step 158 says this line was not found; it is in the log) |
| 5 | host pool 8 GB | 108,506 tokens, 0.54 x GPU pool | 8e9 / 73,728; N20 says "about 108 k" | ok |
| 6 | live KV share | 11 % at 225 users, at most 9 running; "token usage" never above 0.24 | Ch1 (N32 section 4); server.log of both runs (max 0.24 over 30,286 and 27,926 batch lines) | ok; the definition of "token usage" is not checked (marked in the text) |
| 7 | retention at U=260 | 238 s = 4.0 min (GPU), 2.2 min (8 GB), 17.2 min (64 GB) | pool / 841 tokens per s (N20 section 2) | ok (modelled) |
| 8 | think-time numbers | mean 351.5 s; p90 about 1,570 s | Ch3 / N13 (mean); N20 section 2 (p90 of generator draws) | ok; NOTE conflict: N20 gives median 116 s, Ch1/N13 median 103 s (p90 1,032 s, empirical). Text uses only the mean and the N20 p90 and says whose draws they are |
| 9 | 8 GB HiCache run | standard 0.777 / 0.782; hit 14.9 / 14.6 %; U=498, 826 requests | N07 section 4; Ch5 Table 5.x; N20 section 2 | ok |
| 10 | simulation reproduces 8 GB run | 14.9 % simulated, host hits 0; pool 154,343 | N20 section 2; configs/kv_reuse.yaml | ok |
| 11 | note 07 reading ("pool never filled") | quoted, then contradicted by N20 | N07 section 4; N20 section 2 | ok (the two notes disagree; the text says so) |
| 12 | simulation checks | 14.9/14.9 (821 vs 826 requests); 14.5 vs 13.3 vLLM 7a; within about 2 points on 8b levels | N20 section 2 table (8b: differences 0.4, 0.3, 0.3, 0.6, 0.2, 1.9 points) | ok |
| 13 | reuse structure | 48-59 % own session, 0.2-1.0 % other, 40-52 % new; 28 % / 58 % long; 45 % first turns (427, 156, 97 of 680) | N20 section 1 | ok |
| 14 | simulation table, 1 x L4 | all cells of Table "sim" (0 to 128 GB, U=260 and 520) | N20 section 3a; CSV ch07-sim-offload; change recomputed from busy | ok (changes recomputed: -1.7, -13.9, -23.8, -29.9 and -1.5, -13.0, -23.7, -32.2 %; N20 rounds to "-1 to -2, -13, -20 to -24, -25 to -32") |
| 15 | 16 / 32 / 64 GB in tokens and ratios | 217,014 (1.08 x), 2.17 x, 4.34 x | arithmetic, GPU pool 200,084 | ok |
| 16 | warm-up predictions | 260: 16.9/25.2 (-10 %), 22.9/35.8 (-16 %), 24.7/41.1 (-21 %); 520: 15.1/25.4 (-12 %), 17.8/36.8 (-23 %) | N20 section 3e; CSV ch07-prediction | ok |
| 17 | routing in the simulation | 2 x L4 U=520: 17.9, 30.6, 40.5 %; 4 x L4: 39.4 vs 14.1 %, -29 % busy | N20 sections 3b, 3c | ok |
| 18 | Ch6 sticky measurement | 0.834 vs 0.838, one seed | Ch6 text (N16 section 9.6) | ok |
| 19 | RUN29a/b settings | U 260 and 520, seed 1, warm-up 1,200 s, window 600 s, write_through, hicache-size 64, chunk 256, fp8_e4m3 | configs/validation.yaml, engine_cmd.txt | ok |
| 20 | container RAM | 16 GiB (29a), 128 GiB (29b) | docs/ops/plans/hicache-offload.md; CH step 158 | ok |
| 21 | SGLang version of RUN29 | "pinned to 0.5.20 in the Modal requirements file; the log does not print a version" | src/ops/modal/sglang-requirements.txt line 164; server.log has no version line | ok (stated with that limit; see "Needs human check") |
| 22 | hit, busy, attainment of the four cells | 23.1/34.6, 16.0/29.2 %; busy 0.210/0.179, 0.489/0.414; standard 0.914/0.927, 0.582/0.770; relaxed 0.992/0.992, 0.869/0.951; strict 0.643/0.720, 0.248/0.359; n 395/396/833/836 | level JSONs of RUN29a/b; hicache_compare.py output; CH step 158 | ok (CSV recomputed with duckdb; busy = sum(in_tok - cached_tok) x 0.2 ms / window) |
| 23 | hit gain, busy change | +11.5 and +13.2 points; -14.8 % and -15.3 % ("15 % at both") | hicache_compare.py | ok |
| 24 | decision rule | supported if hit gain >= 6.5 points and busy change <= -8 %; falsified below +3 points; written before the run | hicache_compare.py docstring and constants; commit bdc2c92 at 2026-10-23 11:55 +0700; run started 05:30 UTC = 12:30 +0700 | ok |
| 25 | prediction vs measurement | 22.9 -> 35.8 and -16 % vs 23.1 -> 34.6 and -15 %; 520 between 5-min and 60-min values | N20 section 3e; CH step 158 | ok |
| 26 | seed spread in the simulation | 2 to 3 points of hit share | N20 section 3 | ok (simulated, said so) |
| 27 | one-L4 three-seed value at 260 | 0.886 +- 0.021 | Ch5 table; N15 | ok |
| 28 | CUDA helper warning in the 29b log | "get_device_accessible_ptr is missing ... using raw host addresses" | server.log of RUN29b | ok (effect untested, said so) |
| 29 | PD result numbers | 0.569, 0.243, 0.000 at 400, 520, 800+; 0.916/0.931 for length-aware; 2P+2D 0.000 at 1,500 | Ch6 Table 6.x; SLO | ok |
| 30 | KV per prompt | 2,004 x 73,728 = 148 MB = 141 MiB (FP8), 296 MB (bf16) | arithmetic; Ch2, Ch6 | ok |
| 31 | link speeds | 25 GB/s datasheet; 12.7 (GPU to host), 12.3 (host to GPU), 5.83 (GPU 0 to GPU 1) GB/s | configs/hardware.yaml; N19 section 10.1 probe | ok |
| 32 | copy times | 5.9, 11.6, 25.3 ms | 148 MB / speed | ok (modelled) |
| 33 | PD measured times | transfer about 0.03 s; wait 0.9 to 4 s (U 400-520), 85 to 315 s (U >= 800); prefill 0.395 s | N18 section 7.2; N12 section 4 | ok |
| 34 | bandwidth load | 5.7 tok/s per user; 219 MB/s at 520 users (3.7 %), 462 MB/s at 1,100 (7.9 %) | 2,004 / 351.5; x 73,728; / 5.83 GB/s | ok (modelled) |
| 35 | host reload rate | 378 tokens/s = 28 MB/s at U=520 | CSV: 2,446.3 - 2,068.2 = 378.1 tok/s x 73,728 | ok |
| 36 | vLLM issue on NIXL pull/push | 0.50 vs 49 GB/s, 30,000-token prompt, another machine | N19 section 2 (vLLM issue 52607, read in the note) | ok (reported, not reproduced; GPU model not named in the text) |
| 37 | Dynamo RDMA claim | about 98 s over TCP vs 200-500 ms over RDMA, no model or hardware | N41 section 3.4 | ok (UNVERIFIED mark kept) |
| 38 | break-even | t_p 197 us, t_r 3 us (estimate), ratio 66; 73,728 B / 197 us = 0.37 GB/s; 12.7 / 0.374 = 34, text says "33 times" against 12.3 and 12.7 | N12; N20 header; arithmetic | fixed: text now says 33 to 34 times (12.3/0.374 = 32.9, 12.7/0.374 = 33.9) |
| 39 | worked example | U=520: 2,446 and 2,068 uncached tok/s, 378 moved; 0.073 saved (194 us), reload 0.0011, 0.011 at 10x; 7.3 % of an L4; U=260: 154 tok/s, 0.030, 0.0005 | CSV; arithmetic | ok (modelled) |
| 40 | money | 0.80 USD/L4-hour; memory 0.00000222 USD/GiB-s; 64 GB = 60 GiB = 0.48 USD/h; 128 GiB = 1.02 USD/h; 7.3 % x 0.80 = 0.06 USD/h | docs/ops/plans/hicache-offload.md line 40 price list (L4 0.000222 USD/s = 0.80 USD/h) | ok (estimate; the repo's final-capacity-summary uses 1.1 USD/h, not used here) |
| 41 | framework table | all rows, versions, flags, gains | N41 sections 2 and 3, read again row by row | ok; every UNVERIFIED of N41 kept (list below) |
| 42 | TensorRT-LLM screen | 0.667 at 260, 0.672 at 320, vLLM 0.861 at 320; TPOT 80 vs about 23 ms; block reuse on, no host cache | N22 sections 3, 7, 8; Ch5 | ok |
| 43 | published gain "GH200 up to 2x H100 offload" | wording | N41 section 3.3 ("GH200 up to 2x vs x86-H100 offload"; the blog text and caption disagree on H200 vs Hopper) | ok |
| 44 | Dynamo launch-blog claim | up to 30x more requests, GB200 NVL72, projected | N41 section 3.4 | ok |
| 45 | N40 (engine compare) | not used | N40 is the DuckDB/Polars/Spark comparison of trace queries, not an LLM engine comparison | n/a |
| 46 | audit pass 2026-10-23: hicache_compare.py re-run (read-only) on RUN29a/b | all cells of Table hicache, +11.5/+13.2, -15 %, verdict supported | script output = CSV = text | ok |
| 47 | vLLM "6 % less throughput at 0 % hit" | was unqualified | N41 table + research file open-frameworks.md: "kernel mode" / custom kernel; vLLM blog (web check) | fixed: "with the custom-kernel copy" |
| 48 | TensorRT-LLM "twice the H100 offload speed on GH200"; "128 GB/s for the H100 link" | wording | N41 §3.3 "GH200 up to 2x vs x86-H100 offload"; research file tensorrt-llm.md "PCIe quoted 128 GB/s"; blog (web check) | fixed: "up to twice the gain of the x86 H100 offload"; "128 GB/s for the PCIe link of the x86 system" |
| 49 | "the two runs send the same request stream" | overclaim (closed loop) | n = 395 vs 396, 833 vs 836 | fixed: same sessions and prompts, send times differ |
| 50 | "HiCache did not move the edge" | overclaim | both pass 260, fail 520, nothing run between | fixed: "these runs show no shift of the edge and place no edge with HiCache" |
| 51 | summary: attainment 0.582 -> 0.770 "as the simulation predicted" | wrong attribution | N20 §6: simulation has no queue, predicts no attainment | fixed: prediction limited to hit and busy |
| 52 | summary: "on owned memory the saving is about 7 % of the GPU's prefill time" | wrong base | 0.073 GPU-s/s = 7.3 % of one L4's time | fixed |
| 53 | "sticky routing: a larger and cheaper gain than a shared pool on four GPUs" | wrong | N20 §3c: sticky 39.4 % / 0.103 vs round robin + 64 GB shared 40.5 % / 0.101 | fixed: "about the hit rate of a shared 64 GB pool at no cost in memory" |
| 54 | "the second 64 GB buys 6 to 9 points of busy share" | ambiguous unit | Table sim: -23.8 -> -29.9, -23.7 -> -32.2 % | fixed: "6 to 9 points more" of busy reduction |
| 55 | Fig breakeven (b) prints 0.074 at U=520, text 0.073 | both right (gross 197 us vs net 194 us) | CSV: 378.1 x 197 us = 0.0745; x 194 us = 0.0733 | fixed: legend "prefill avoided, 197 us", caption says gross vs Eq. net |
| 56 | PD 0.03 s "agrees with the slowest copy" | overclaim (Mooncake TCP, not a GPU copy) | N18 §7.2 | fixed: "of the same order as" |
| 57 | PD section restated Ch6 numbers (0.243, 0.931, 0.000 from 800) and Ch6's reading | repetition | Ch6 §6.x | fixed: one sentence of Ch6 result kept; conclusion now "queueing at the single prefill GPU, not bandwidth", with Ch6's caveat |
| 58 | TBD TensorRT-LLM subsection repeated 0.667 / 0.672 from §7.2 | repetition | N22 | fixed: numbers kept once |
| 59 | Modal RAM price | 0.00000222 USD/GiB-s; 60 GiB = 0.48 USD/h; 128 GiB = 1.02 USD/h; L4 0.000222 USD/s = 0.80 USD/h | docs/ops/plans/hicache-offload.md line 40 (price list copied there, not re-checked on Modal's page) | ok (arithmetic: 128 x 0.00000222 x 3600 = 1.023; 60 x ... = 0.480); text now says "not re-checked" and that Ch9 uses 1.1 USD for the whole container. The text never claims RAM > GPU; it compares RAM cost with the 0.06 USD/h of freed GPU time |
| 60 | spine terms | users, tiers, attainment, edge | Ch1 Section sec:ch01-slo | fixed: one \ref added in the chapter intro |
| 61 | mechanism claims | KV-aware router "could add where prefix hashing cannot see an eviction"; larger GPU needs larger host pool | none measured | fixed: marked "our reading, untested" / "on the account of the simulation" |

## UNVERIFIED items kept as such in the text (all from note 41)

vLLM default block size; `--enable-prefix-caching` default in v1; SGLang HiCache eviction policy; TensorRT-LLM release tag of the docs commit 0372799; no L4/L40S offload number for TensorRT-LLM; Dynamo KVBM eviction policy and KVBM status in v1.6.0; NIXL release version; the "98 s over TCP against 200-500 ms over RDMA" figure; disaggregation on PCIe-only 1-2 GPU boxes and official 2-GPU guidance; LMCache eviction and the LMCache-SGLang integration; Mooncake single-node speed and eviction. The two doc pages of each version (v0.9.0, v1.2.0, dev, latest) are mixed for Dynamo, as note 41 says.

## Conflicts between notes

- Note 07 says the GPU pool "never filled" in the 8 GB run; note 20 says it filled and evicted but the 8 GB host pool was smaller than the GPU pool. The text gives both and uses note 20 (a simulation, not a measurement of host hits).
- Think time: Ch1 and note 13 give median 103 s, p90 1,032 s (BurstGPT gaps); note 20 gives median 116 s, p90 about 1,570 s for the generator's own draws. Only the mean (351.5 s, same in both) and the note 20 p90 are used.
- CHANGELOG step 158 says the host-pool size line of server.log was not found; it is there, re-checked 2026-10-23: RUN29b validate/server.log line 28 "Allocating kv hierarchical KV host pool: 868056 tokens, 64.00 GB host memory." (GPU pool line 14: #tokens 200085; 29a: 200084). The CHANGELOG entry is not edited here; a later step should correct it.
- Ch9 ablation text calls the 8 GB HiCache run "a pool that never filled" (note 07); this chapter follows note 20 (filled and evicted, host pool too small). Ch9 not edited.
- Unit detail: the log prints the GPU pool as K 6.87 GB + V 6.87 GB (binary units, = 14.75e9 bytes) but the host pool as 64.00 GB (decimal, 868,056 x 73,728 = 64.0e9). The text uses decimal GB for both (14.8 GB, 64 GB).
- GPU pool: note 20 and configs/kv_reuse.yaml use 199,770 tokens (earlier logs), the plan 29 logs say 200,084 / 200,085, Ch2 says 200,067 (run 24a). The text uses the 29a/29b value for its own runs.
- Cost basis: 0.80 USD per L4-hour as instructed; Ch6 and Ch9 use 1.1 USD per hour.

## Needs human check

- The seven web-page bib entries were fetched 2026-10-23 (WebFetch, summarising tool) and all URLs resolve; titles replaced with the page titles: sglang2025hicacheblog ("SGLang HiCache: Fast Hierarchical KV Caching with Your Favorite Storage Backends", 2025-09-10), sglang2026hicachedocs ("HiCache System Design and Optimization", undated), vllm2026offloadblog ("Inside vLLM's New KV Offloading Connector: ...", 2026-01-08), vllm2026docs ("KV Offloading Usage Guide", undated latest), nvidia2024gh200offload ("NVIDIA GH200 Superchip Accelerates Inference by 2x in Multiturn Interactions with Llama Models", 2024-10-28), nvidia2025dynamoblog ("NVIDIA Dynamo, A Low-Latency Distributed Inference Framework for Scaling Reasoning AI Models", 2025-03-18; the URL slug says "introducing", the title does not), nvidia2026nixl ("NVIDIA Inference Xfer Library (NIXL)"). Not verifiable: year of the two undated doc pages (2026 = year read) and the NIXL release version (no release listed on the page). Titles came through a summariser; a human should glance at each page once.
- vLLM blog: the web check says the 6 % loss at 0 % hit is for a small model (Llama-3.2-1B) and the custom-kernel variant; only "custom kernel" is in note 41, so only that is in the text.
- Figure data: docs/report/figures/data/ is ignored by .gitignore (rule `data/`); the ch07-*.csv files need `git add -f` like the other chapters' CSVs, else ch07_figs.py cannot run (RUN29a/b are not in git).
- SGLang version of plans 29a/29b (0.5.20 only by the requirements file).
- Chapter 1, research-question table, row Q6 says "Not so far" and gives the simulation only; after this chapter the row should say that HiCache with 64 GB raised the hit rate by 11.5 and 13.2 points and the prefill busy share by -15 % on one seed (and that 8 GB gave nothing). Ch1 and the Ch1 contributions are not edited here.
- Ch2 (offloading section) says "20 to 24 %" saving at 64 GB (simulation, steady state); this chapter keeps that and adds the measured -15 % at a 20-minute warm-up.
- The 64 GB result is one seed with no error bars; three seeds (plan cost about 6.3 USD for 29b in the runbook) would be needed for a headline.

## Update 2026-10-24: TensorRT-LLM L40S and Dynamo A100 (CHANGELOG Steps 167, 168, PR #227)

| Claim | Source | Status |
|---|---|---|
| TRT-LLM budget 256: standard 0.001 at 1,350/1,518; 0.82/0.89 at 450/900 | Step 167 (30a, 30c) | ok |
| TTFT median 0.14 s (<500 tok), 1.02 s (>6,000 tok); iteration ~30 ms | Step 167 (30c) | ok |
| Budget 2,048: TTFT p90 < 0.6 s; TPOT p90 66 ms vs 50 ms | Step 167 (30d) | ok |
| Table ch07-trtllm (TRT 0.950/0.933/0.891; SGLang 0.982/0.849/0.733; vLLM 0.985/0.959/0.883) | Step 167 (30e) | ok |
| Dynamo KV router 0.983/0.960/0.863; round-robin 0.898/0.871/0.652 | Step 168 | ok |
| Gain 8.5 pt at 1,500, 21 pt at 3,000 (0.983-0.898; 0.863-0.652=21.1) | computed | ok |
| P2P 274 GB/s; prefix hit 5-9 %; queue wait 1.4 vs 3.1 s | Step 168 | ok |
| NIXL/UCX fails, no /sys/class/net | Step 168, note 19 | ok |
| Ch9 "pool that never filled" replaced by "host pool smaller than the GPU pool" | note 20 | fixed |

## Update 2026-10-24: vLLM native KV offload on one L4 (CHANGELOG Steps 169, 170)

New subsection `sec:ch07-vllm-offload` with `tab:ch07-vllm-offload`; the `[TBD for the student]` marker and its mention in the intro and in `sec:ch07-notrun` are removed.

| Claim | Value in text | Source | Status |
|---|---|---|---|
| Flags and connector | `--kv-offloading-size 64 --kv-offloading-backend native` start `OffloadingConnector`, 64 GiB host pool, next to FP8 KV and prefix caching, no error | Step 169; `configs/plans/one-l4/one-l4-vllm-offload-64.yaml` | ok |
| Setup | vLLM 0.30, one L4, FP8, budget 256, warm-up 1,200 s, window 600 s, 1 seed, U = 320 and 520 | Steps 169, 170; plan yaml (VALIDATE_WARMUP_S 1200, VALIDATION_MEASURE_S 600, seed 1) | ok |
| Host hits in `cached_tokens` | counted ("External prefix cache hit rate 13.8 %") | Step 169 | ok |
| U = 320 | hit 23.3 -> 34.8 %; standard 0.904 -> 0.915; strict 0.575 -> 0.603; relaxed 0.989 -> 0.981; failed 0 | Step 169 table (runs 32a, 32b) | ok |
| U = 520 | hit 16.2 -> 28.9 %; standard 0.783 -> 0.799; strict 0.294 -> 0.304; relaxed 0.958 -> 0.954; failed 0 | Step 170 table (runs 33a, 33b) | ok |
| Differences | hit +11.5 / +12.7 points; standard +0.011 / +0.016; strict +0.028 / +0.010; relaxed -0.008 / -0.004 | computed from the two tables | ok |
| Noise of single runs | 0.02 to 0.05; no pass claim | Steps 169, 170 | ok |
| GPU pool use at U = 320 | about 2 % | Step 169 ("KV usage about 2 %") | ok |
| Extra hits did not lower TTFT | stated for U = 520 only | Step 170 ("prefill saved is small next to queueing at this load") | fixed (first draft applied it to both levels) |
| Agreement with HiCache 64 GB | both +11 to +13 points of hit; HiCache 520 standard 0.582 -> 0.770 vs vLLM 0.783 -> 0.799 | Table `tab:ch07-hicache`; Steps 158, 170 | ok (text says the baselines differ, one seed each) |
| Not tested | 2+ seeds, `lmcache` backend | Steps 169, 170 | ok |
| Still not run | TensorRT-LLM host offload, Dynamo KVBM, LMCache, HiCache on an L40S with an overflowing working set | `docs/plan/deliverables.md`; Steps 167, 168 (no offload) | ok, stated as "not run", no marker |
| Ch10 limits, future work, Q6; Ch1 contributions item | vLLM connector moved from "not run" to "run, hit up, attainment in noise" | this table | fixed |
| Ch1 Q6 row of `tab:ch01-rq` | not extended: the added clause made the table 28 pt too tall | build log | left as before |

## Step 195 update (2026-11-01)

| # | claim (short) | value in text | source | verdict |
|---|---|---|---|---|
| 1 | TensorRT-LLM on one L4 at 2,048 | 0.767 to 0.789 at 150-300 users; 18.5-19.5 % of requests at 225 users with TPOT > 50 ms vs 1.0 % SGLang; tail grows with prompt length | light reports 34a/34c; CHANGELOG steps 190-192 | ok |
| 2 | L40S TPOT p90 66 ms "points the same way" | reading | CHANGELOG step 167 (run 30d) | marked "our reading ... untested" |
| 3 | `[TBD]` marks | none in the chapter source at the start of this pass (`grep -n TBD docs/report/chapters/*.tex` empty); the last one was replaced in Step 172 | git history of the chapter | nothing to resolve |
| 4 | float 16 pt too tall | `tab:ch07-frameworks` (input line 52); fixed with `\tabcolsep` 3 pt inside the float, no text cut | build log: no "Float too large" after the change | fixed |
| 5 | HiCache 64 GB one-seed caveat | kept in the result, "what this supports" and summary paragraphs | chapter text | ok, unchanged |
