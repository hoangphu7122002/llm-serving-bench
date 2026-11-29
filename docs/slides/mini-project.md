---
marp: true
theme: momos
title: Mini-project slides
paginate: true
size: 16:9
---

<!-- _class: cover -->
<!-- _paginate: false -->

###### Big Data · LLM serving

# How many users can one cheap GPU serve?

## Capacity, cost and a serverless endpoint for Qwen3-4B-Instruct-2507 on NVIDIA L4

Nguyễn Đắc Hoàng Phú · 2670352 · Big Data, HCMUT · December 2026

<!--
Good morning. This is the mini-project: serving a small language model to many users on cheap GPUs without breaking latency. A company hands us the model Qwen3-4B-Instruct-2507 and two to four NVIDIA L4 GPUs for an internal assistant, and asks how many users each GPU can hold. We answer with real traces, a paper model, and measurements on real GPUs, and then we build the endpoint that serves the users. The talk follows that order: the workload, the paper model, one GPU, several GPUs, KV cache offload, the serverless endpoint, and the evaluation.
-->

---

###### Problem

# Problem and scenario

<div class="cards grid-2">
<div class="card cream roomy">

### The company

An internal assistant for staff: chat, code help, questions over documents

</div>
<div class="card sage roomy">

### The model

Qwen3-4B-Instruct-2507, 4 billion parameters, handed over as it is

</div>
<div class="card blue roomy">

### The hardware

2 to 4 NVIDIA L4 GPUs, each with 24 GB of memory and 300 GB/s of bandwidth

</div>
<div class="card red roomy">

### The question

How many users per GPU, and per dollar, at each latency target?

</div>
</div>

> We answer with measurements, not with datasheet numbers

<!--
The scenario is simple and realistic. A company wants an internal assistant for its staff. They give us one model, Qwen3-4B-Instruct-2507, and a small number of L4 GPUs. An L4 is a cheap inference card: 24 GB of memory and 300 GB per second of memory bandwidth, which is low. The question is not only how many users fit. It is how many users per GPU and per dollar, at each of three latency targets that I explain next. We will see that datasheet numbers are far too optimistic, so every capacity number in this talk comes from a measurement or is marked as an estimate.
-->

---

###### Problem

# The three latency targets

<div class="stats">
<div class="stat red">
<p class="label">Strict</p>
<p class="fig">0.5 s</p>
<p class="reading">to the first token, then 30 ms per token. Feels live, like a search box</p>
</div>
<div class="stat cream">
<p class="label">Standard</p>
<p class="fig">1 s</p>
<p class="reading">then 50 ms per token. The user's train of thought is not broken: the promise we make</p>
</div>
<div class="stat blue">
<p class="label">Relaxed</p>
<p class="fig">2 s</p>
<p class="reading">then 100 ms per token. Noticeable but acceptable: the fallback tier</p>
</div>
</div>

TTFT is the time to first token; TPOT is the time per output token. RAG and code requests get twice the TTFT limit.

> A tier passes when at least 90 % of all requests meet both of its limits

<!--
We judge a service with two numbers per request. TTFT, the time to first token, is how long the user waits before the answer starts. TPOT, the time per output token, is how smooth the stream is once it started. Three tiers combine them. Strict is half a second and 30 milliseconds. Standard is one second and 50 milliseconds, and it is the tier we promise, because one second is the classic limit where a user's flow of thought is not broken. Relaxed is two seconds and 100 milliseconds and is the fallback. For RAG and code requests the first-token limit is doubled. A tier passes when at least 90 percent of all requests meet both limits; failed requests count as misses. Source: configs/slo.yaml.
-->

---

###### Data

# 49.1 M requests and the 4V

<div class="cards">
<div class="card cream">

### Volume

49.1 M requests, 93 B tokens, 353 MB Parquet

</div>
<div class="card sage">

### Variety

Prompt median 340 to 1,930 tokens, p99 up to 7.7k, max 126k

</div>
<div class="card blue">

### Velocity

Peak hour 1.7 to 19.9 × the mean, bursty (CV above 1)

</div>
<div class="card red">

### Veracity

No think time, token counts only: modelled

</div>
</div>

| Trace | Requests | Prompt p50 | Prompt p99 | Output p50 | Peak hour ÷ mean |
|---|---|---|---|---|---|
| Azure conversation | 27.3 M | 928 | 6,683 | 41 | 1.7 |
| Azure code | 16.8 M | 1,930 | 7,685 | 8 | 3.0 |
| BurstGPT | 5.0 M | 340 | 3,482 | 14 | 19.9 |

> Real traffic is long-tailed and bursty, and it carries no text and no think time

<!--
We use three public traces: Azure conversation with 27.3 million requests, Azure code with 16.8 million, and BurstGPT with 5.0 million. Together that is 49.1 million requests and 93 billion tokens, stored in a 353 MB Parquet file. Volume: tens of millions of rows. Variety: the prompt median is between 340 and 1,930 tokens depending on the trace, but the tail reaches 126 thousand tokens. Velocity: the busiest hour is 1.7 to 19.9 times the mean. Veracity: the traces hold token counts and timestamps but no text and no think time, so think time has to be modelled. The next slides show each of these with one figure. Source: docs/notes/13-trace-analysis-rq1-4v.md.
-->

---

###### Data

# Prompt-length distribution

<div class="cols fixed" style="--left:1060px">
<figure>
<img src="figures/mini-lengths.png" alt="Cumulative distribution of prompt length for the three traces on a log axis, with a dashed line at 3,000 tokens" width="1060">
</figure>
<div class="col">

<div class="stat cream">
<p class="label">Prompt median</p>
<p class="fig">340 to 1,930</p>
<p class="reading">tokens, depending on the trace</p>
</div>
<div class="stat">
<p class="label">Longest prompt</p>
<p class="fig">126 k</p>
<p class="reading">tokens (BurstGPT); p99 is 3.5k to 7.7k</p>
</div>

</div>
</div>

> About 29 % of the prompts in our load are 3,000 tokens or longer: their prefill alone passes 0.5 s

<!--
This is the cumulative distribution of prompt length for the three traces, on a log axis. Most prompts are short, but each curve has a long tail. The dashed line is 3,000 tokens. On the L4 a prompt of that size needs more than half a second just to be read, before the first token can appear, and in our load generator about 29 percent of prompts are at least that long. Medians are 340 to 1,930 tokens, p99 is 3.5 to 7.7 thousand, and the longest prompt, in BurstGPT, is 126 thousand tokens. This long tail is the reason the strict tier will never pass later. Sources: results/traces/lengths.csv and docs/results/final-capacity-summary.md.
-->

---

###### Data

# Arrivals: bursts and a peak hour

<figure>
<img src="figures/mini-arrivals.png" alt="Left: requests per minute during one day for the three traces on a log axis. Right: load divided by mean load for each hour of the day" width="1300">
</figure>

**Peak hour is 1.7 × (Azure conversation), 3.0 × (Azure code) and 19.9 × (BurstGPT) the mean; inter-arrival CV is 1.7, 2.0 and 17.2**

<!--
Left: one day, minute by minute, on a log axis. Azure conversation is smooth and busy, Azure code follows a day and night rhythm, and BurstGPT is small, around 31 requests per minute, with huge spikes. Right: the daily profile, load divided by mean load, folded over all days. Azure code peaks at about 2.1 times the mean in the evening trace hours. The peak-hour factors are 1.7, 3.0 and 19.9 times the mean, and the inter-arrival coefficient of variation is above 1 everywhere, so arrivals are bursty and not Poisson. Careful: BurstGPT timestamps are whole seconds, so 66 percent of its gaps are zero and part of its very high coefficient of variation is clock resolution. Our users are a closed loop, so bursts show up as bursts of requests in flight. Source: results/traces/arrivals.csv and docs/notes/13.
-->

---

###### Data

# Three request classes

<div class="cols fixed" style="--left:1060px">
<figure>
<img src="figures/mini-classes.png" alt="Stacked bars of chat, rag and code share of requests for the pooled data and for each trace" width="1060">
</figure>
<div class="col">

<div class="cards stack">
<div class="card blue">

### Chat · 57.4 %

Everything else

</div>
<div class="card cream">

### RAG · 8.4 %

A prompt of 2,048 tokens or more and an answer of 100 tokens or fewer

</div>
<div class="card sage">

### Code · 34.2 %

Every Azure code request

</div>
</div>

</div>
</div>

> The classes are a modelling rule, not clusters: a k-means check agrees with it on only 61.8 %

<!--
To reason about 49 million shapes we label every request with a fixed rule. Every Azure code request is code. A request with a prompt of at least 2,048 tokens and an answer of at most 100 tokens is RAG, a long retrieved context with a short answer. Everything else is chat. On the pooled data that gives 57.4 percent chat, 8.4 percent RAG and 34.2 percent code. Azure conversation has 14.9 percent RAG, BurstGPT almost none. We checked the rule with k-means: it agrees on only 61.8 percent, because the three classes are a smooth cloud and not separate clusters. So the rule is a modelling choice, and the class shares move with the threshold. Source: results/traces/classes.csv and note 13 section 6.
-->

---

###### Data

# Prefill or decode: by tokens, by GPU time

<figure>
<img src="figures/mini-prefill-decode.png" alt="Left: prefill share of tokens and of GPU time for chat, rag and code. Right: the same shares over the 24 hours of the day" width="1300">
</figure>

**By tokens every class is prefill-heavy (96 % pooled). By GPU time chat is decode-bound (25 % prefill), RAG and code are prefill-bound (76 % and 74 %)**

<!--
Two ways to count give two answers on purpose. By tokens, every class is prefill-heavy: 89 billion prompt tokens against 3.7 billion output tokens, 24 to 1. By GPU time it flips per class, because a decode token costs about 30 times more than a prefill token. Chat is decode-bound, with only 25 percent of its time in prefill, while RAG and code are prefill-bound with 76 and 74 percent. The right panel shows the day: the pooled GPU-time share moves between about 36 and 52 percent, and that swing is almost only the class mix, code rising from 11 to 51 percent of requests, not a change inside a class. These GPU-time numbers come from the paper model on an L4 at batch 16, not from a measurement. Source: docs/notes/13 section 1.
-->

---

###### Data

# DuckDB, Polars or PySpark on 49 M rows

<div class="cols fixed" style="--left:960px">
<figure>
<img src="figures/mini-engines.png" alt="Grouped bars of median seconds for three queries on DuckDB, Polars and PySpark" width="960">
<figcaption>Apple M1 Pro, 16 GB, warm cache, median of 3 runs, same results on all three</figcaption>
</figure>
<div class="col-tight">

<div class="card sage">

### DuckDB

Group-by and time buckets: 0.28 s and 0.33 s, 212 to 273 MB

</div>
<div class="card blue">

### Polars

Exact percentiles (3.0 s) and the step-by-step pipelines

</div>
<div class="card cream">

### PySpark, local

Never faster: 18 s first run, 3.5 to 4.7 s start-up

</div>

</div>
</div>

> 49 M rows fit one laptop: Spark would pay at terabytes or on a cluster

<!--
We ran the same three queries on all 49 million rows with three tools: percentiles of the token counts, requests per minute with the peak, and prefill share by hour. All three tools return identical numbers. DuckDB wins the group-by and time-bucket queries by a wide margin, 0.28 and 0.33 seconds, with only 212 to 273 megabytes of memory, against 1.9 to 3.7 gigabytes for Polars. Polars is fastest on exact percentiles, 3.0 seconds. Spark in local mode is never faster: its first run is up to 3.7 times slower than its median, 18 seconds on the percentile query, and it adds 3.5 to 4.7 seconds of start-up. Its value is a cluster, which a 336 MB file does not need. So we use DuckDB for group-by queries and Polars for pipelines. Caveats: one laptop, warm cache, three repeats. Source: docs/notes/40-engine-compare.md.
-->

---

###### Paper model

# The L4 roofline: prefill and decode

<div class="cols fixed" style="--left:1060px">
<figure>
<img src="figures/mini-roofline.png" alt="Roofline of one L4: attainable TFLOPS against tokens per pass for bf16 and FP8, with decode and prefill points" width="1060">
</figure>
<div class="col-tight">

<div class="card blue">

### Decode: memory-bound

One token per request per step: the GPU mostly reads the weights

</div>
<div class="card cream">

### Prefill: compute-bound

Thousands of tokens at once: the tensor cores set the speed

</div>
<p class="small"><strong>Two numbers set the roof:</strong> 300 GB/s of memory, 121 TFLOPS (bf16) or 242 TFLOPS (FP8)</p>

</div>
</div>

> The L4 has little bandwidth, so a token is limited by reading the weights

<!--
The roofline shows what limits a step. The horizontal axis is how many tokens are processed per pass over the weights. At low values the speed is set by the 300 GB per second of memory bandwidth; at high values by the tensor cores, 121 teraflops in bf16 and 242 in FP8. Decode, with a batch of one to sixteen requests, sits far on the memory side: every step reads all the weights for a few tokens. Prefill of a 2,000-token prompt sits on the compute side. This is why the L4 is cheap but slow to decode: only 300 GB per second. The datasheet peaks are upper bounds; real kernels reach 60 to 80 percent, and our measured prefill reaches only 17 percent of the FP8 peak. Source: configs/hardware.yaml and report figure fig-ch01-roofline.
-->

---

###### Paper model

# Bytes per token, in bf16 and FP8

Size of the KV cache per token = **layers × KV heads × head dim × 2 (K and V) × bytes per element**. Qwen3-4B: 36 × 8 × 128 × 2.

| Qwen3-4B on one L4 | bf16 | FP8 |
|---|---|---|
| Weights | 8 GB | 4 GB |
| KV cache per token | 144 KiB (147,456 B) | 72 KiB (73,728 B) |
| Decode floor per step (weights ÷ 300 GB/s) | 27.4 ms | 13.8 ms |
| Measured idle time per token | 33.9 ms | 21.6 ms |
| Prefill per token, FP8 | | 0.033 ms datasheet, 0.197 ms measured |

> FP8 halves the bytes both ways, and the measured numbers are 1.2 to 6 × slower than the datasheet

<!--
Two formulas explain most of the memory story. The KV cache stores keys and values for every past token; its size per token is layers times KV heads times head dimension times two times bytes per element. For Qwen3-4B that is 36 layers, 8 KV heads and a head dimension of 128, so 72 KiB per token in FP8 and 144 KiB in bf16. SGLang's FP8 pool on one L4 holds 199,770 tokens, about 14.7 GB. The weights are 8 GB in bf16 and 4 GB in FP8. Decode reads all weights each step, so the floor is 27.4 milliseconds in bf16 and 13.8 in FP8 at 300 GB per second; we measured 33.9 and 21.6. Prefill is worse: the datasheet says 0.033 milliseconds per token, we measured 0.197, which is 17 percent of the FP8 peak. Sources: docs/GLOSSARY.md, docs/notes/12 sections 1 to 2, docs/notes/20.
-->

---

###### Paper model

# Little's law: from requests to users

<div class="cols fixed" style="--left:760px">
<div class="col">

<div class="card cream big">

### The formula

**users = concurrency × (think time + response time) ÷ response time**

A user only occupies the GPU while waiting for an answer

</div>
<div class="card sage roomy">

### One worked number

30 requests in flight × (30 s thinking + 10 s waiting) ÷ 10 s = **120 users**

</div>

</div>
<div class="col-tight">

| Standard-tier users on one L4, FP8 | Strict | Standard | Relaxed |
|---|---|---|---|
| Paper model, datasheet | 3,907 | 5,301 | 5,933 |
| Little's law on measured concurrency | ~219 | ~498 | ~1,297 |
| Measured | never | ~225 | holds at 260 |

</div>
</div>

> The paper model says thousands, Little's law on measurements says hundreds, the real edge is lower still

<!--
Little's law turns requests in flight into users. A user occupies the GPU only while waiting for an answer, not while reading and thinking, so users equal concurrency times think time plus response time, divided by response time. The illustration: thirty requests in flight, thirty seconds of thinking and ten seconds of waiting give 120 users. Now apply it. The paper model with datasheet numbers predicts 3,907, 5,301 and 5,933 users for the three tiers. A concurrency search on a real L4, with a mean think time of 351.5 seconds, gives about 219, 498 and 1,297 users by Little's law. The measured edge is lower still: strict never passes, standard is borderline at 225, relaxed holds at 260. Validation at 498 users gave 0.76 at the standard tier, a fail. Sources: docs/notes/07 section 3, docs/notes/12 section 1, docs/results/final-capacity-summary.md.
-->

---

###### Paper model

# Why the paper model is so optimistic

<div class="cols fixed" style="--left:1060px">
<figure>
<img src="figures/mini-paper-vs-measured.png" alt="Bars on a log axis: 5,301 then 3,918 then 897 then 159 simulated users, against about 225 measured" width="1060">
</figure>
<div class="col-tight">

<p>Little's law counts only <strong>decoding</strong> requests. It never charges the GPU for the prefill every request needs.</p>
<p class="small">Two numbers measured on an idle L4 (prefill at 17 % of peak, +7.8 ms per step) and a queue model explain the gap. On the L40S the calibrated simulator then matched all three tiers within 1.5 points.</p>

</div>
</div>

> Prefill and queueing, not decode, decide how many users fit

<!--
This is where the datasheet number goes. Start with 5,301 users from the datasheet and Little's law. Add what we measured on an idle L4, prefill at 17 percent of peak and 7.8 milliseconds of overhead per step, and it drops to 3,918. Then notice that prefill alone would fill the GPU at about 897 users. Add a queue and the wait behind long prompts, and a simulator gives 159, while the measurement is between 225 and 320 depending on the engine. The lesson is that Little's law counts only requests that are decoding; it never charges the GPU for prefill. A good test of the idea: we calibrated the simulator on the L4 and predicted the L40S without refitting, and it matched attainment within 1.5 points at all three tiers. On the L4 itself it is still 0.5 to 0.6 times the measured edge. Source: docs/notes/12 sections 3 and 4.
-->

---

###### One GPU

# The techniques we tried on one L4

| Technique | What it changes | Result on one L4 |
|---|---|---|
| FP8 weights + FP8 KV | weights 8 to 4 GB, KV bytes halved | standard share at C = 8: 0.62 to 0.92 |
| Prefix (radix) cache | skips re-reading shared history | +9 points standard at a 14.9 % hit (1 seed); L40S +2 to 4 (3 seeds) |
| Chunked prefill 256 | slices a long prompt between decode steps | longest gap p90 617 to 104 ms |
| Speculative decoding | drafts tokens, verifies in one step | EAGLE3 worst under load, dropped; NGRAM works, first request 122 s |
| torch.compile, lpm schedule | faster kernels, smarter order | 0.75 and 0.79 against 0.84: dropped |

> Two techniques paid off (FP8, prefix cache); one moves the misses (chunking); the rest did nothing

<!--
These are the single-GPU techniques, each tested on one L4 with the same workload. FP8 for weights and KV cache is the big one: at a concurrency of eight, the standard-tier share goes from 0.62 to 0.92. The prefix cache is worth 9 points at the standard tier even at a hit rate of only 15 percent, with one seed; on an L40S with three seeds it was 2 to 4 points. Chunked prefill with a chunk of 256 tokens removes the long stalls between decode steps but moves the misses to the first token, which I show next. Speculative decoding with EAGLE3 was the worst variant under load and slower at concurrency one, so we dropped it; the n-gram variant works but its first request took 122 seconds. torch.compile and the lpm scheduling policy lowered the standard share, 0.75 and 0.79 against 0.84. All single seed except where stated. Sources: docs/notes/07, docs/notes/06, CHANGELOG steps 12 and 37.
-->

---

###### One GPU

# Chunked prefill: stalls against first-token waits

<div class="cols fixed" style="--left:1060px">
<figure>
<img src="figures/mini-techniques.png" alt="Bars of the standard-tier share at 450 users for default chunk, chunk 256, 512, 1024, torch.compile and lpm" width="1060">
</figure>
<div class="col-tight">

<div class="card sage">

### Chunk 256 against default

Longest gap between tokens, p90: **617 to 104 ms**

Token misses: 12.9 to **4.6 %**

</div>
<div class="card red">

### The price

First-token misses: 6.5 to **13.0 %**

</div>

</div>
</div>

> No chunk size reaches 90 % at 450 users: one GPU only moves the misses between TTFT and TPOT

<!--
A long prompt arriving in the middle of a busy batch blocks every decode step for 0.3 to 0.6 seconds, and a short answer feels that as a single huge gap between two tokens. Chunked prefill cuts the prompt into slices of 256 tokens interleaved with everyone's decode steps. At 450 users the longest gap per request drops from 617 to 104 milliseconds and the time-per-token misses from 12.9 to 4.6 percent. The price is paid by the long prompt itself: its first token comes later, so first-token misses rise from 6.5 to 13 percent. Chunks of 512 and 1024 were worse, and torch.compile and the lpm schedule did not help. Net: 0.84 against 0.82 at 450 users, still below the 0.90 pass line. On one GPU, prefill and decode compete and the misses just move. Source: docs/notes/07 sections 7 to 10.
-->

---

###### One GPU

# FP8 and INT4: bytes against quality

<div class="cols fixed" style="--left:1060px">
<figure>
<img src="figures/mini-precision.png" alt="Bars of the standard-tier share at concurrency 4, 8 and 16 for bf16, FP8 and INT4 with FP8 KV" width="1060">
</figure>
<div class="col-tight">

<div class="card sage">

### FP8 is within noise

Accuracy −0.5 / −0.3 / −0.0 points (chat / RAG / code), perplexity +0.1 / +0.3 / +0.8 %

</div>
<div class="card red">

### INT4 is worse

−1.1 / −1.2 / −1.1 points, perplexity +10.9 / +5.3 / +5.3 %. Faster at C ≤ 8 (TPOT 15 against 24 ms), no edge at C ≥ 16

</div>

</div>
</div>

> FP8 weights and KV: 0.62 to 0.92 at C = 8, quality within noise; on one L40S the weights carry most of it

<!--
Precision changes both memory terms. bf16 to FP8 halves the weight bytes, 8 to 4 GB, and the KV bytes per token, 144 to 72 KiB. At a concurrency of eight the standard-tier share goes from 0.62 to 0.92, and the time per token drops from 38 to 24 milliseconds at concurrency four. The quality check matters: FP8 loses at most 0.5 point of next-token accuracy and under one percent of perplexity, which is within the noise floor measured by running bf16 twice. INT4 weights are measurably worse, about one point of accuracy and 5 to 11 percent of perplexity. INT4 is faster at low load because decode reads fewer weight bytes, 15 against 24 milliseconds per token, but at concurrency 16 and above it loses its edge because it must dequantise. NVFP4 KV needs Blackwell and did not run on the L4. Which half gives the gain? On one L40S we split weights and cache, one seed. With FP8 weights, a bf16 cache halves the pool, 261 against 521 thousand tokens, yet the standard share moves only from 0.958 to 0.945 at 1,350 users and from 0.899 to 0.803 at 1,700, near the pool limit. With bf16 weights it falls to 0.75 at 1,350 and near zero at 1,700, whatever the cache. So the weights carry most of the gain; the FP8 cache pays when the cache runs out. One seed. Sources: docs/notes/07 sections 1, 2 and 5, CHANGELOG step 238.
-->

---

###### One GPU

# Prefix cache: +9 points on L4, +2 to 4 on L40S

<div class="cols fixed" style="--left:960px">
<figure>
<img src="figures/mini-prefix.png" alt="Bars of the standard-tier share at 498 users: 0.69 with the radix cache off, 0.78 on, 0.78 with HiCache and 8 GB host memory" width="960">
</figure>
<div class="col-tight">

<div class="card cream">

### The workload

Chat sessions re-send the whole history: **90.4 %** of prompt tokens in BurstGPT sessions were already seen (an upper bound)

</div>
<div class="card sage">

### Why it helps prefill

A cached token is a prefill token not computed, and prefill is what the L4 lacks

</div>

</div>
</div>

> L4: +9 points at a 14.9 % hit, 1 seed. L40S, 3 seeds, SGLang and vLLM: +2.2 to 3.8 points at 12 to 13 %

<!--
The prefix cache, SGLang's radix tree, keeps the KV of prompts already processed so a repeated prefix is not recomputed. Chat sessions are the ideal case: every turn re-sends the whole conversation, and in the BurstGPT sessions 90.4 percent of prompt tokens had been seen in the previous turn, an upper bound. Our measured level is much lower. In a 10-minute level with a mean think time of six minutes, few users reach a second turn, so the hit rate was only 14.9 percent. Even so, the standard-tier share goes from 0.69 with the cache off to 0.78 with it on, nine points, because about 15 percent fewer prefill tokens relieve the bottleneck. The right bar, HiCache with an 8 GB host pool, adds nothing; that is the offload story later. That was one seed, so we repeated it on one L40S near its edge with three seeds and both engines. The gain is real but smaller: SGLang plus 2.3 and 3.8 points at 1,350 and 1,434 users, vLLM plus 2.2 and 3.1, at a hit of 12 to 13 percent; the strict tier gains 6 to 7 points. A bigger GPU has more prefill headroom per user, so each saved prompt token matters less at the standard tier. Sources: docs/notes/07 section 4, docs/notes/13 section 3, CHANGELOG step 238.
-->

---

###### Engines

# SGLang, vLLM and TensorRT-LLM on one L4

| Engine | Standard tier at the edge (FP8) | Effort to run |
|---|---|---|
| SGLang 0.5.20 | 225: 0.906 ± 0.017, borderline · 260: 0.886 ± 0.021, fails (3 seeds) | Our main engine; every capacity result |
| vLLM 0.30.0 | 300: 0.912, passes (1 seed) · 320: 0.861 ± 0.045, fails (3 seeds) | Needs the Triton linear backend: the default Marlin FP8 scored 0.607 at 450, Triton 0.825 |
| TensorRT-LLM | Budget 256: 260: 0.667 · 320: 0.672, stopped. Budget 2,048: 0.767 to 0.789 at 150 to 300, fails (1 seed) | A release candidate and a container; the budget must be raised by hand |

> SGLang and vLLM are the same within noise; TensorRT-LLM misses the standard tier on an L4 even with budget 2,048

<!--
We compared the three engines with the same FP8 configuration and the same load. SGLang is our main engine: with three seeds the standard tier is borderline at 225 users, 0.906 plus or minus 0.017, and fails at 260. vLLM looks better in single seeds, 0.912 at 300, but three seeds at 320 give 0.861 plus or minus 0.045, so the two are the same within noise. vLLM needed one non-default setting, the Triton linear backend: its default Marlin FP8 path scored 0.607 at 450 users against 0.825. TensorRT-LLM with the shared budget of 256 gave 0.667 and 0.672, far below, so we stopped at the decision gate; it needed a release-candidate container. Later we found that budget 256 is a mis-setting for this engine (next slide) and reran it with 2,048: it still fails, 0.767 to 0.789. Sources: docs/notes/22-trtllm.md, docs/results/results-slo-table.md, docs/notes/15, CHANGELOG steps 190 and 191.
-->

---

###### Engines

# TensorRT-LLM on one L4: budget 2,048 still misses

<figure>
<img src="../report/figures/fig-ch05-trtllm-l4.png" alt="Three panels: standard attainment of TensorRT-LLM runs 34a and 34c at 150, 225 and 300 users stays near 0.77 to 0.79 while SGLang is near 0.90; share of requests with TPOT above 50 ms is 19.5 and 18.5 percent for TensorRT-LLM and 1.0 percent for SGLang; TPOT p90 by prompt length is 55, 71 and 129 ms for TensorRT-LLM and 30, 31 and 40 ms for SGLang" width="1180">
</figure>

<p class="small">Token budget 2,048, FP8, 1 seed. 34c repeats 34a in a new container: the two agree within 0.02. TRT-LLM at U = 225, SGLang at U = 200; about 400 against 2,053 requests.</p>

> A TPOT tail, not queueing. Tested on one L40S: budgets 512 to 4,096 leave it unchanged, so not the budget; cause open

<!--
We reran TensorRT-LLM on one L4 with the larger token budget of 2,048, FP8 weights and KV, one seed, at 150, 225 and 300 users. Standard attainment was 0.767, 0.772 and 0.788 in run 34a, and 0.768, 0.789 and 0.776 in run 34c, which repeats the same plan and seed in a new container, so the two agree within 0.02. It fails already at 150 users and does not fall as load grows, while SGLang holds 0.906 at 225. At 150 users the GPU was only half busy, 50 percent, and the miss was the same, so this is not a capacity limit. Panel b: the share of requests with a time per output token above the 50 millisecond standard limit is 19.5 and 18.5 percent for TensorRT-LLM against 1.0 percent for SGLang, and 21.6 percent at 150 users. The medians are close: TPOT 27 against 23 milliseconds, so our earlier guess that single-stream decode is slow, 80 milliseconds, was wrong. Panel c: the TPOT p90 by prompt length is 55, 71 and 129 milliseconds for TensorRT-LLM against 30, 31 and 40 for SGLang. It is worst for long prompts, which made us guess that a large prefill chunk holds the step while running requests wait. We then tested that guess on one L40S, one seed. Budgets of 512, 1,024, 2,048 and 4,096 moved the standard share by at most 2.3 points, and the TPOT p90 at 450 users stayed at about 63 milliseconds in every arm and in every prompt-length bin, against 32 to 35 at 1,350 users. So the tail is not the budget and not specific to long prompts there; its cause is still open. Turning chunked prefill off was much worse: minus 30 points, and no prompt of 3,000 tokens or more completed. Limits: one seed, about 400 requests for TensorRT-LLM against 2,053 for SGLang, and SGLang at 200 users, not 225. Sources: CHANGELOG steps 190, 191, 192 and 239; report chapter 5, figure fig-ch05-trtllm-l4.
-->

---

###### One GPU

# Users per L4 at each tier

<div class="cols fixed" style="--left:1000px">
<figure>
<img src="figures/mini-attainment.png" alt="Share of requests inside each tier against the number of users on one L4, with error bars for three seeds and a pass line at 0.90" width="1000">
</figure>
<div class="col-tight">

| Tier | Result on one L4 |
|---|---|
| Strict | never: 0.599 ± 0.009 at 260 |
| Standard | borderline at 225 (0.906 ± 0.017), fails at 260 |
| Relaxed | holds at 260, fails at 560 (0.804 ± 0.125) |

<p class="small">Pass: at least 0.90 of all requests. One seed: mean ≥ 0.90. Three seeds: mean − sd ≥ 0.90.</p>

</div>
</div>

> About 225 users at the standard tier; the strict tier never passes

<!--
The result of the one-GPU work. The figure shows the share of requests inside each tier against the number of users. Thin lines are single-seed levels; the dots with error bars are three seeds. The dashed line is the 0.90 pass line. Standard sits just around it at 225 users: mean 0.906, but mean minus one standard deviation is 0.889, just under our pass rule, so we call it borderline. At 260 it fails. Relaxed holds at 260 and fails by 560. Strict never passes, whatever the number of users, because about 29 percent of prompts have at least 3,000 tokens and their prefill alone takes more than half a second. All values are FP8 weights and KV, SGLang, chunk 256. The edge between 225 and 260 was not pinned because the 240 level was cut by a cancelled run. Source: docs/results/final-capacity-summary.md.
-->

---

###### One GPU

# A 60-minute soak, and the L4 power cap

<figure>
<img src="../report/figures/fig-ch09-soak.png" alt="Left: TTFT p90 in each 10-minute part of a 60-minute SGLang run at 200 users, between 0.91 and 1.77 seconds with no upward drift. Right: TensorRT-LLM telemetry at 150, 225 and 300 users: GPU busy 50, 96 and 99 percent, power cap set in 25, 89 and 94 percent of samples, mean SM clock 89, 80 and 75 percent of 2,040 MHz, standard attainment flat near 0.77 to 0.79" width="1180">
</figure>

<p class="small">1 seed, one window, clean noise label. 34b: standard 0.923, 2,053 requests, none failed; VRAM 23.42 to 23.52 GB. Power cap set in 85 % of samples, clock 1,503 of 2,040 MHz, 64.9 W mean.</p>

> No drift in one hour at 200 users; every one-L4 edge was measured on a chip at its power cap

<!--
A soak: the final one-L4 configuration, SGLang with FP8 weights and KV, at 200 users, about 0.9 times the edge, for 60 minutes, one seed, run 34b. Standard attainment 0.923, strict 0.695, relaxed 0.983, over 2,053 requests, all ok. Panel a: TTFT p90 per 10-minute window was 1.77, 1.17, 0.91, 1.10, 1.36 and 1.19 seconds; the first window is the highest and nothing rises after it; VRAM went from 23.42 to 23.52 gigabytes. So no large drift in one hour at this load; one window, not repeated. The new GPU sampler also showed that the L4 runs power-capped under load: the throttle reason for the software power cap was set in 85 percent of the samples, 3,061 of 3,608; the SM clock averaged 1,503 megahertz against a 2,040 maximum, about 74 percent; power averaged 64.9 watts, maximum 76.4. Earlier one-L4 runs, with no clock record, show the same power band, 66 to 72 watts on average, so their edges include this cap. Panel b, TensorRT-LLM run 34c: as load grows from 150 to 300 users the GPU goes from 50 to 99 percent busy, the cap from 25 to 94 percent of samples, and the clock falls from 89 to 75 percent of maximum, while standard attainment stays flat at 0.77 to 0.79. Another host with another cap or cooling could move our edges; we did not test that. Sources: CHANGELOG steps 190 and 191; report chapter 9, figure fig-ch09-soak.
-->

---

###### Several GPUs

# Length-aware routing and scaling

<div class="cols fixed" style="--left:1000px">
<figure>
<img src="figures/mini-capacity.png" alt="Bars of users at the standard tier for one, two and four L4 with markers where each layout fails" width="1000">
</figure>
<div class="col-tight">

<div class="card cream">

### The idea

Prompts of 3,000 tokens or more go to one replica, short ones to the other: a short question no longer waits behind a long prefill

</div>
<div class="card sage">

### The result

2 × L4: 640 holds (0.931 ± 0.014), 800 fails. 4 × L4 (2 long, 2 short): 1,200 holds (0.924 ± 0.006), 1,500 fails (1 seed)

</div>

</div>
</div>

> About 225, 320 and 300 users per GPU: close to linear, and no cheaper user after two GPUs

<!--
With two or four GPUs the best layout we measured is two independent replicas, with a router that sends long prompts, 3,000 tokens or more, to one group and short prompts to the other. A short question then no longer waits behind a long prefill, which was the head-of-line blocking we saw on one GPU. With two L4 the standard tier holds at 640 users, 0.931 plus or minus 0.014 over three seeds, and fails at 800: that is 2.5 to 2.8 times the single-GPU edge, more than two times because of the routing. With four L4, two long and two short, it holds at 1,200 and fails at 1,500 on one seed; the edge is 1.9 times the two-GPU edge. Per GPU that is about 225, 320 and 300 users, so a user is not cheaper after two GPUs. Source: docs/results/final-capacity-summary.md and docs/notes/16.
-->

---

###### Several GPUs

# Bigger GPUs: TensorRT-LLM and Dynamo

<div class="cols">
<div class="col">

### TensorRT-LLM on one L40S (standard share)

| U | TRT-LLM | SGLang | vLLM |
|---|---|---|---|
| 1,350 | 0.950 | 0.982 | 0.985 |
| 1,518 | 0.933 | 0.849 | 0.959 |
| 1,687 | 0.891 | 0.733 | 0.883 |

</div>
<div class="col">

### Dynamo, 2 × A100, 2 workers

| U | KV router | Round robin |
|---|---|---|
| 1,500 | 0.983 | 0.898 |
| 2,250 | 0.960 | 0.871 |
| 3,000 | 0.863 | 0.652 |

</div>
</div>

<p class="small">1 seed, noise 0.02 to 0.05. TRT-LLM at token budget 256 collapsed (0.001 at 1,350); with 2,048 it holds. Prefill/decode split could not start: NIXL fails on Modal, as on L4.</p>

> Engines are within noise at 1,518 and 1,687; the KV router wins by balancing load, not by cache reuse

<!--
Two new runs on bigger GPUs, one seed each, noise 0.02 to 0.05. First, TensorRT-LLM on one L40S. Our first run collapsed to 0.001 because we gave it the same token budget of 256 as the other engines; in TensorRT-LLM that budget is shared with decode tokens and each iteration takes about 30 milliseconds, so a long prompt needs many iterations. Equal flag values are not equal settings. With a budget of 2,048 it holds the standard tier at 1,518 users with 0.933, like vLLM at 0.959 and unlike SGLang at 0.849; at 1,687 it is at 0.891, just under the 0.90 gate, and vLLM at 0.883. Below 1,500 it is a little behind because of per-token time. So the three engines are within noise of each other at 1,518 and 1,687, and SGLang is clearly behind there. The statement that TensorRT-LLM is much slower is wrong. Second, Dynamo 1.6.0 on two A100 with NVLink, aggregated mode with two workers: the KV-aware router beats round robin, 0.983 against 0.898 at 1,500 users and 0.863 against 0.652 at 3,000. The prefix hit is about the same, 5 to 9 percent, so the gain is load balance: worker queue wait 1.4 seconds against 3.1 at 3,000. The prefill/decode split could not start: the NIXL transfer library fails in the Modal sandbox, the same as on L4. Sources: CHANGELOG steps 167 and 168.
-->

---

###### Several GPUs

# What did not work on L4

<div class="cols fixed" style="--left:1060px">
<figure>
<img src="figures/mini-layouts.png" alt="Bars of the standard-tier share at 400 and 520 users on two L4 for round robin, tensor parallel, length-aware, and two prefill/decode split variants" width="1060">
</figure>
<div class="col-tight">

<div class="card red">

### Prefill/decode split

One prefill GPU queued: wait 0.9 to 4 s at U = 400 to 520. The KV transfer took only 0.03 s

</div>
<div class="card cream">

### Tensor parallel 2

All-reduce over PCIe: measured on 2 × L40S, next slide

</div>
<p class="small">vLLM with NIXL did not start on Modal L4. On 4 × L4, 2P+2D scored 0.000 at 1,500.</p>

</div>
</div>

> The split lost to a single prefill queue, not to the link; more prefill GPUs or NVLink is still to test

<!--
Three layouts that looked good on paper did not work on two L4. Tensor parallel across the two GPUs scored 0.880 and 0.872 at 400 and 520 users, below plain replicas; we suspect the all-reduce over PCIe, because there is no NVLink on the L4, but we did not measure it. Splitting prefill and decode on separate GPUs was far worse: 0.569 and 0.243. The cause was not the KV transfer, which took only 0.03 seconds. It was the single prefill GPU, whose queue waited 0.9 to 4 seconds at these loads and minutes later, so one prefill GPU is the bottleneck. With a bigger prefill chunk it improved to 0.736 and 0.617, still far behind length-aware routing. On four GPUs, 2 prefill plus 2 decode, it scored zero at 1,500 users. vLLM with NIXL did not even start on Modal L4. More prefill GPUs with sticky routing, or NVLink hardware, remain to test. Sources: notes 16, 17, 18, 19.
-->

---

###### Several GPUs

# Two L40S on one box: replicas win, TP 2 pays for PCIe

<figure>
<img src="figures/mini-box.png" alt="Left: users at the standard tier on 2 x L40S without P2P: one GPU 1,434, tensor parallel 2 1,702, two SGLang replicas 3,223, two vLLM replicas 3,548, two TensorRT-LLM replicas none from 750 to 3,000. Right: all-reduce time per decode step from 1.3 ms at batch 1 to 9 ms at batch 256, against a TP 2 time per token of 10 to 12 ms" width="1500">
</figure>

<p class="small">1 seed each. NCCL goes through host memory (no GPU-to-GPU path); SGLang turns its own all-reduce off, so both TP arms tie (0.922 / 0.914 at 1,702). First a parity check: one box GPU matches Modal L40S within 0.02 for all 3 engines.</p>

> Two replicas: 2.2–2.5 × one GPU. TP 2: only 1.2 ×

<!--
In the last days we got two L40S on one shared machine, linked only by PCIe, without a direct GPU-to-GPU path. First we checked that one GPU there matches the Modal L40S: SGLang, vLLM and TensorRT-LLM all came within 0.02 of the Modal numbers, once we let the engine warm up at a low level. Then the layouts. Two independent replicas behind the length-aware router hold 3,223 users with SGLang and 3,548 with vLLM, 2.2 to 2.5 times one GPU. Tensor parallel 2 holds only 1,702, 1.2 times one GPU. We measured why. Every all-reduce goes through host memory at about 15 gigabytes per second; one decode step needs 72 of them, 1.3 to 2 milliseconds at the batch sizes we saw and 9 at batch 256, against a time per token of 10 to 12 milliseconds; a step that also carries a 256-token prefill chunk pays about 9 milliseconds more. SGLang switches its own all-reduce off without a GPU-to-GPU path, so turning it off by flag changed nothing. So the all-reduce explains a good part, and a 4-billion-parameter model is too small to gain much from splitting. TensorRT-LLM with two replicas missed the tier at 3,000, 1,500 and 750 users, and lower load was worse: 0.892, 0.865, 0.832, always on time per token, which matches its slow tokens at low load on one GPU. One seed each. Sources: CHANGELOG steps 217 to 228, runs on Hugging Face.
-->

---

###### Several GPUs

# A 30B MoE and the cost of multi-LoRA

<figure>
<img src="figures/mini-moe-lora.png" alt="Left: standard-tier share of two 4B replicas against a 30B-A3B mixture-of-experts model on two L4. Right: standard-tier share with no LoRA and three multi-LoRA settings at 225 users" width="1200">
</figure>

<div class="cols gap-md">
<p><strong>MoE:</strong> 30B-A3B in FP8 on 2 × L4 already fails the standard tier at 160 users (0.669). On 2 × L40S: 700 users with TP 2, 950 with two replicas, against 1,702 and 3,223 for the 4B.</p>
<p><strong>Multi-LoRA:</strong> 16 adapters of rank 16 cost 3 points at 225 users; rank 64 or 64 uniform adapters fail the tier. All single seed.</p>
</div>

<!--
Two extensions of the problem. First, with two L4: many 4B replicas, or one 30B-A3B mixture-of-experts model split over both GPUs? The MoE has 30.5 billion parameters but only 3.3 billion active per token. In FP8 it fits on two L4, and a single stream is twice as fast as the 4B. But under load it already fails the standard tier at 160 users, 0.669, while two 4B replicas hold 640. There only about 2 GB per GPU was left for the KV cache. On two L40S, with room to spare, the MoE holds 700 users with tensor parallel 2 and 950 with two whole copies behind the length router, against 1,702 and 3,223 for the 4B on the same GPUs: 29 to 41 percent. Replicas win again, and the 4B still serves far more users. Second, multi-LoRA: serving a different adapter per user. At the knee, 225 users, 16 adapters of rank 16 with Zipf popularity cost about 3 points, 0.925 against 0.956. Rank 64, or 64 adapters with uniform popularity, push the tier below the line. At 450 users LoRA costs 14 points because the LoRA math lands on prefill. Sources: notes 23 and 08.
-->

---

###### KV cache offload

# Offload with an 8 GB host pool: no gain

<div class="cols fixed top" style="--left:700px">
<div class="card cream big">

### Setup

- SGLang **HiCache**: the GPU pool backed by host RAM
- Host pool **8 GB**, about 108 k tokens at 72 KiB per token
- 498 users, 10 minutes, 1 seed

</div>
<div class="col-tight">

<div class="stats">
<div class="stat cream">
<p class="label">Standard share</p>
<p class="fig">0.78 = 0.78</p>
<p class="reading">radix only against HiCache, 8 GB</p>
</div>
<div class="stat blue">
<p class="label">Prefix hit</p>
<p class="fig">14.9 → 14.6 %</p>
<p class="reading">no extra hits from the host pool</p>
</div>
</div>

<p>8 GB is smaller than the 154 k-token GPU pool, and HiCache writes through: the host copy only shadows the GPU. A CPU simulation reproduced the 14.9 % hit and zero host hits.</p>

</div>
</div>

> A host pool only helps when it is several times the GPU pool

<!--
KV cache offload keeps evicted KV in host memory instead of dropping it. SGLang calls it HiCache. Our first test gave nothing: the standard share stayed at 0.78 and the prefix hit went from 14.9 to 14.6 percent. At first we thought the GPU pool never filled. A CPU simulation of our workload gave the real reason: 8 GB of host memory is about 108 thousand tokens, smaller than the 154 thousand token GPU pool, and HiCache writes through, so the host copy only shadows what is on the GPU and adds nothing. The simulation reproduced the measured hit rate and showed zero host hits. The rule is that offload only helps when the host pool is several times the GPU pool. Source: docs/notes/20 section 2 and docs/notes/07 section 4.
-->

---

###### KV cache offload

# A 64 GB host pool: prediction and result

<div class="cols fixed" style="--left:1060px">
<figure>
<img src="figures/mini-hicache.png" alt="Left: prefix hit for radix only and HiCache with 64 GB at 260 and 520 users. Right: standard-tier share for the same runs" width="1060">
</figure>
<div class="col-tight">

<div class="card cream">

### Predicted (simulation)

Hit 23 to 36 %, prefill busy −16 %, after a 20-minute warm-up

</div>
<div class="card sage">

### Measured

Hit 23.1 to 34.6 % (U = 260), 16.0 to 29.2 % (U = 520). Prefill busy −15 %. Standard 0.582 to 0.770 at U = 520

</div>

</div>
</div>

> Prediction supported on a busy L4 (1 seed); 3 seeds on an L40S with headroom: hit 5 to 15 %, no SLO change

<!--
We then ran the check the simulation asked for: one L4, SGLang with a 64 GB host pool, against radix only, with a warm-up of 20 minutes and a 10-minute window at 260 and 520 users. The simulation predicted a hit rate from 23 to 36 percent and 16 percent less prefill work. Measured: the hit goes from 23.1 to 34.6 percent at 260 users and from 16.0 to 29.2 at 520; prefill busy time drops by 15 percent; the standard-tier share at 520 users goes from 0.582 to 0.770, and relaxed from 0.869 to 0.951 at 520. Both measured values fall inside the prediction, so it is supported. This is one seed and has no error bars. We repeated the test with three seeds on one L40S. Its machine has less RAM, so we kept the ratio: a GPU pool capped at 40 thousand tokens and a 12 GB host pool, four times larger, at 520 users. The hit went from about 5 to about 15 percent, and since the GPU pool is the same in both arms, SGLang does count host hits as cached. But strict stayed at 0.96 and standard at 1.00 in both arms: at 520 users one L40S is at a third of its edge, while the L4 was at twice its edge. So the host pool pays only where prefill is the bottleneck. Sources: CHANGELOG Step 158 (PR 209, run 20261023-1225) and Step 240.
-->

---

###### KV cache offload

# vLLM host offload: more cache hits, no SLO gain

| One L4, FP8 KV, 64 GiB host pool | Prefix hit | Standard | Strict | Relaxed |
|---|---|---|---|---|
| U = 320, baseline | 0.233 | 0.904 | 0.575 | 0.989 |
| U = 320, offload | 0.348 | 0.915 | 0.603 | 0.981 |
| U = 520, baseline | 0.162 | 0.783 | 0.294 | 0.958 |
| U = 520, offload | 0.289 | 0.799 | 0.304 | 0.954 |

<p class="small">1 seed, noise 0.02 to 0.05, 0 failed requests. Host hits are counted in cached tokens. One L40S, 3 seeds, 40k-token GPU pool, 11 GiB host, U 520: hit 0.05 to 0.14, strict 0.97 both, standard 1.00. LMCache 0.5.0: version incompatible with vLLM 0.30, not measured.</p>

> The prefix hit rises 11.5 to 12.7 points at both loads; attainment stays inside noise, so no pass claim

<!--
We repeated the host-offload check with vLLM 0.30 native offload, on one L4, FP8 KV cache, a 64 GiB host pool. It works with no error, and the host hits show up in cached tokens, so our prefix-hit metric sees them. At 320 users the prefix hit goes from 0.233 to 0.348, and at 520 users from 0.162 to 0.289, so a stable gain of 11.5 and 12.7 points, close to SGLang HiCache on the previous slide. But the attainment moves are inside the noise: standard 0.904 to 0.915 and 0.783 to 0.799, strict and relaxed the same. More cache hits did not become a lower first-token latency here, because the prefill saved is small next to queueing at this load. One seed each, so on the L4 we claim no pass. On one L40S we repeated it with three seeds, a GPU pool capped at 40 thousand tokens and an 11 GiB host tier at 520 users: the hit rose from 0.05 to 0.14, and strict 0.97 and standard 1.00 did not move, the same as with the prefix cache switched off, because that GPU has headroom at this load. The LMCache backend did not start: LMCache 0.5.0 does not load with vLLM 0.30 and torch 2.13, so we report it as not measured. Sources: CHANGELOG steps 169, 170 and 240.
-->

---

###### KV cache offload

# Simulation, and what the L40S box measured

<div class="cols">
<div class="card cream big">

### Simulation (note 20, no GPU)

- 1 × L4, steady state: 64 GB host pool cuts prefill work 20 to 24 %, 128 GB 25 to 32 %
- 2 × L4: sticky routing 17.9 to 30.6 % hit; a shared 64 GB pool 40.5 %
- Assumes our load: history re-sent, no shared system prompt, reload 3 µs per token (estimate)

</div>
<div class="card sage big">

### Measured on 1 and 2 × L40S

- Host tier 4× the GPU pool, 3 seeds: hit 5 to 15 %, SLO unchanged at a third of the edge
- 2 replicas, U 3,223, 1 seed: cache-aware 0.948, length 0.925, round robin 0.920, sticky 0.910; sticky hit 6.5 to 11.9 %
- Still open: LMCache (version clash), a pool shared over NVLink, prefill/decode split

</div>
</div>

> More cache hits are not more users: sticky routing doubled the hit and scored lowest; balance decides

<!--
Beyond the single-GPU check, the simulation predicts the following. On one L4 in steady state, a 64 GB pool cuts prefill work by 20 to 24 percent and 128 GB by 25 to 32 percent; PCIe reload is not the problem, even ten times slower changes little. On two L4, a shared pool is a substitute for sticky routing, not an addition: round robin gives 17.9 percent hit, sticky routing 30.6, a shared 64 GB pool 40.5. The assumptions matter: our generator re-sends the history verbatim and has no shared system prompt or shared documents, and the 3 microseconds per token reload cost is an estimate. On the two-L40S box we then measured both answers. The host tier, with three seeds, tripled the hit but changed no latency share at a load the GPU handles easily. Routing, with one seed and four routers on two SGLang replicas at 3,223 users: sticky routing nearly doubles the hit over round robin, 6.5 to 11.9 percent, yet scores lowest, 0.910 against 0.920. SGLang's cache-aware router gets the same hit and keeps both queues even, and it is best at 0.948; length routing is 0.925, but its long-prompt replica alone falls to 0.70. So reuse only helps together with balance, as the Dynamo router showed on two A100. Gaps of one to three points are inside single-run noise. Still open: LMCache, which did not start with our vLLM version, a pool shared over NVLink, and the prefill/decode split. Sources: docs/notes/20 sections 3 and 4, CHANGELOG steps 240 and 241.
-->

---

###### Endpoint

# The endpoint as built: laptop version

<figure>
<img src="../serve/figures/serve-stack-color.png" alt="Laptop stack in Docker Compose: apps call the gateway, which takes a slot or waits in Redis and streams from the Modal app llmep-llm-short (0 to 4 L4 replicas) or a fake engine; Prometheus alerts Alertmanager, which posts to the scaler; the Batch API puts files in S3 and tasks in SQS on LocalStack, and a batch worker calls the gateway at batch priority" width="1220">
</figure>

> One base URL; vendor code only in adapters. All nine checks ran on this stack against a real Modal pool

<!--
This is the endpoint that turns the capacity results into a service, drawn as the code builds it on the laptop, where all nine checks ran. Users call one OpenAI-style base URL on a gateway copy; every copy shares one Redis for slots, the queue and usage. Prometheus scrapes the gateway every 5 seconds, Alertmanager posts alerts to the scaler, and the scaler sets the Modal replicas. The Batch API puts files in S3 and tasks in SQS, both on LocalStack. Only the llm-short app is deployed on Modal; the long, embedding and VLM pools are routes in the example config or design only. The AWS version of the same code comes at the end of this section. The gateway authenticates the department key, applies fair-share rate limits, takes a slot (Redis here, DynamoDB on AWS), and relays the token stream from the GPU pool. The pool is SGLang on one L4 per replica on Modal, from zero to four replicas, with a GPU memory snapshot to start fast. The code follows ports and adapters: vendor SDKs live only in adapters, enforced by a test. There is no LiteLLM and no Postgres: the gateway is our own code. Sources: src/serve/README.md, docs/serve/figures (make_aws_figs.py), CHANGELOG step 171.
-->

---

###### Endpoint

# Queue and overload

<figure>
<img src="../report/figures/system/fig-seq-queue-color.png" alt="Sequence of a chat request: over the department share gets 429; no free slot but freed within 30 seconds waits in Redis; no free slot after 30 seconds gets 503 with Retry-After" width="1400">
</figure>

> Over the share: 429. No slot: wait up to 30 s, then 503 with Retry-After

<!--
Three outcomes for one chat request. Over the department share, the answer is 429 with Retry-After at once. If the pool has no free slot, a ticket waits in Redis, chat before batch, until a slot frees or 30 seconds pass; if it frees, the tokens stream; if not, 503 with Retry-After. The wake-up uses a Redis list, not pub/sub. On the AWS version the gateway has no queue and refuses at once, which is why case B missed its gate. Source: CHANGELOG step 171 and note 42.
-->

---

###### Endpoint

# Replica or gateway failure

<figure>
<img src="../report/figures/system/fig-seq-failure-color.png" alt="Sequence of failures: a replica dies before the first token and the gateway retries once on another replica; a replica breaks mid-stream and the client gets an error frame; a dead gateway loses its slot when the lease expires after 120 seconds" width="1400">
</figure>

> Before the first token: one silent retry. After it: an error frame. Dead gateway: the lease frees the slot

<!--
What the user sees when something breaks. If a replica dies before the first token, the gateway retries once on the same pool URL, and the user notices only a delay. If a replica breaks mid-stream, the gateway cannot take back tokens already sent, so it sends an error frame and the client can regenerate. If the gateway itself dies, its slot is freed when the lease expires after 120 seconds, and the client retries. The health check before the call is design only and is marked so in the figure. Source: CHANGELOG step 171.
-->

---

###### Endpoint

# One request, from key to stream

<div class="flow">
<div class="node">Key to department</div>
<div class="arrow"></div>
<div class="node">Fair share</div>
<div class="arrow"></div>
<div class="node">Slot</div>
<div class="arrow"></div>
<div class="node hot">Relay stream</div>
</div>

<div class="cols fixed" style="--left:1000px">
<figure>
<img src="figures/mini-ttft-budget.png" alt="Horizontal bars of time to first token: the 1 s standard limit, 0.13 s for the engine alone, 0.45 to 0.47 s through the gateway at the median, 1.26 to 1.35 s at p95" width="1000">
</figure>
<div class="col-tight">

<p class="small"><strong>Full pool:</strong> 503 + Retry-After at once, counted for the scaler. <strong>Over the share:</strong> 429. <strong>Pool at 0:</strong> wait for the start.</p>
<p class="small">The network and proxy add about 0.3 s; Modal's entry adds 0.13 s in the same region and 0.2 to 0.5 s across regions. Time per token is unchanged.</p>

</div>
</div>

<!--
Follow one request. The gateway maps the API key to a department, applies a work-conserving fair share so one department cannot starve the others, and asks the slot ledger for a slot on the pool. If the pool is full, the serverless gateway answers 503 with a Retry-After header at once, and counts the refusal because the scaler needs it to scale from zero. If the department is over its share, it answers 429. If the pool has no replica yet, it waits for the start instead. Then it relays the token stream and measures the first-token and per-token times. Where does the time go? The engine alone gives a median 0.13 second first token; through the gateway on a real L4 the median is 0.45 to 0.47 second, p95 1.26 to 1.35. Modal's entry adds 0.13 second in the same region and 0.2 to 0.5 across regions; time per token is not affected. Sources: CHANGELOG step 152, notes 32 and 38.
-->

---

###### Endpoint

# Autoscaling from zero

<div class="cols fixed top" style="--left:800px">
<div class="card cream big">

### The rule

- **Up:** a refused request at once, or in-flight at 70 % of capacity for 30 s
- **Down:** under 10 % in-flight for 300 s, one replica at a time
- **Zero:** the minimum is 0 replicas
- Runs every minute on a schedule

</div>
<div class="col-tight">
<figure>
<img src="figures/mini-autoscale.png" alt="Simulated cost per day for a weekday, a weekend and a spike: autoscaling against a fixed four-L4 fleet" width="800">
</figure>
<p class="small">Simulation: minimum 1 replica, 4 min start, USD 0.80 per GPU-hour (assumed, GPU only)</p>
</div>
</div>

> Idle means no GPU container; the first request after idle waits for a start

<!--
The scaler is a small rule engine. A pool at zero replicas shows no load, so a refused request is itself the signal to scale up. Otherwise it scales up when in-flight requests stay at or above 70 percent of capacity for 30 seconds, with a cooldown of 60 seconds. It scales down when in-flight stays under 10 percent of capacity for 300 seconds, one replica at a time, with a longer cooldown. The minimum is zero, so an idle service holds no GPU container, and Modal bills per second. The first request after an idle period waits for a start, which the snapshot cut to seconds. The figure is a simulation, not a measurement: with a minimum of one replica and a four-minute start, autoscaling costs 42 dollars a day on a weekday against 77 for a fixed four-GPU fleet, 46 percent less, and 19 on a weekend, at 0.80 dollars per L4-hour. On the AWS side everything is pay per use, with a one dollar budget alarm; the monthly AWS bill was not measured. Sources: scaler config, notes 24, 25, docs/results/autoscale-sim.md.
-->

---

###### Endpoint

# GPU snapshot: cold start from 291 s to 14 s

<div class="cols fixed" style="--left:1000px">
<figure>
<img src="figures/mini-snapshot.png" alt="Bars of seconds until a healthy chat: 235 without snapshot, 291 on the first start, 26 and 14 on two restores" width="1000">
</figure>
<div class="col-tight">

<div class="card sage">

### How

SGLang warms up with 3 chats, releases GPU memory, Modal snapshots the container; a restore only wakes it

</div>
<div class="card red">

### What it does not fix

An alpha feature. A redeploy deletes the snapshots, so the next start is full. Snapshot storage and restore billing are not visible yet

</div>

</div>
</div>

> Restore takes 14 to 26 s instead of 235 to 291 s; the first start after a deploy still pays in full

<!--
A cold start of the pool, from container start to a healthy chat, took 235 seconds on the first real run and 291 seconds on the first start with snapshots on. A snapshot changes that. SGLang starts with its memory saver on, warms up with three chats, releases GPU memory, and Modal snapshots the container. On the next start it only restores the snapshot and wakes the engine: 26 seconds on the first restore and 14 on the second, a chat answered each time, for about 17 cents. The limits matter. It is an alpha Modal feature, so it can change; a redeploy invalidates the snapshots and the next start is a full 291 seconds, so we run one check after every deploy to create a new one; and storage and restore billing were not visible in the bill yet. Source: CHANGELOG steps 143 and 144.
-->

---

###### Endpoint

# What the user sees while a replica starts

<div class="stats">
<div class="stat blue">
<p class="label">Pool at zero</p>
<p class="fig">wait 90 s</p>
<p class="reading">The gateway holds the request instead of answering 503</p>
</div>
<div class="stat cream">
<p class="label">Pool full</p>
<p class="fig">503 at once</p>
<p class="reading">With Retry-After; the refusal tells the scaler to add a replica</p>
</div>
<div class="stat">
<p class="label">Over the share</p>
<p class="fig">429</p>
<p class="reading">Only the gateway's own fair-share limiter says it</p>
</div>
</div>

<div class="cols gap-md">
<p>Measured on a real L4 with the snapshot on: the first chat answered 200 after <strong>60 s</strong>. Before the rule: a 503 at 30 s, then a 200 about 21 s later.</p>
<p>A client or load balancer in front must allow 90 s idle (an ALB defaults to 60 s). A <code>queued</code> status event is sent only to keys that opt in.</p>
</div>

> The rule we chose: wait for a cold start, refuse at once when full

<!--
During a start the user must not see a broken service. We chose one rule with three cases. If the pool has no replica at all, the gateway holds the request up to 90 seconds, the cold-start timeout, instead of answering 503. On a real L4 with the snapshot on, the first chat was answered with a 200 after 60 seconds; before the rule the client got a 503 at 30 seconds and a 200 about 21 seconds later. If the pool has replicas but is full, the gateway answers 503 with Retry-After at once, and that refusal is the signal that makes the scaler add a replica. A 429 only ever comes from the gateway's own fair-share limiter. The limits: the client and any load balancer in front must tolerate 90 seconds of idle connection, and the queued status event is only sent to keys that opt in. Source: CHANGELOG steps 145 and 148, endpoint gateway settings.
-->

---

###### Endpoint

# Batch API and workers

<figure>
<img src="../serve/figures/serve-batch-color.png" alt="Batch flow on AWS: the batch job calls llmep-batch-api, which puts the file in S3 and one task per line on SQS llmep-batch-tasks; SQS starts llmep-worker, which calls llmep-gateway at batch priority and writes the result to S3 and the count to DynamoDB llmep-batches; after 6 tries a task goes to the DLQ, a CloudWatch alarm and SNS e-mail the operator; EventBridge runs llmep-sweeper every 5 minutes" width="1020">
</figure>

> Batch API, worker, sweeper, DLQ and its e-mail alarm are built on AWS; only redrive is design only

<!--
This is the batch path as Terraform builds it on AWS. The Batch API Lambda takes a JSONL file, stores it in the S3 bucket and the status in the DynamoDB table llmep-batches, and puts one task per line on the SQS queue. SQS starts the worker Lambda with one task per call, two at a time; the worker calls the gateway with the department's key and batch priority, so batch work only uses spare slots, then writes one result per task to S3 and counts it once. A 429, 503 or 5xx is retried with backoff; after 6 tries (the AWS config; the laptop uses 4) the task goes to the dead-letter queue, and a CloudWatch alarm on a non-empty DLQ e-mails the operator through SNS. EventBridge runs the sweeper every 5 minutes to expire or finish idle batches. Only redrive from the DLQ is design only. Real-GPU check H ran this path. Sources: src/ops/serve/aws/terraform, src/serve/core/batch, CHANGELOG steps 150, 151 and 171.
-->

---

###### Endpoint

# The same system on AWS

<figure>
<img src="../serve/figures/serve-aws-color.png" alt="AWS layout in ap-southeast-1 without a VPC, 55 llmep resources: apps call the llmep-gateway Function URL, which takes a slot in DynamoDB llmep-admission and streams from the Modal app llmep-llm-short (0 to 4 L4 replicas); EventBridge runs llmep-scaler every minute, which reads the Modal token from Parameter Store and sets min_containers; batch jobs call llmep-batch-api, which writes S3 and llmep-batches and queues tasks on SQS; SQS starts llmep-worker; a DLQ alarm e-mails the operator through SNS; llmep-sweeper runs every 5 minutes; an EC2 GPU pool and the llm-long, embed and vlm apps are not built" width="1080">
</figure>

> Five Lambdas, two Function URLs, no load balancer, no queue in the gateway; the GPU stays on Modal

<!--
On AWS the same code runs as five Lambda functions, all named llmep. Follow the numbers. One: an app calls the gateway's Function URL with a department key. Two: the gateway takes a slot in the DynamoDB table llmep-admission; there is no queue, so if none is free it answers 503 at once. Three: it calls the Modal app llmep-llm-short with a proxy token and streams the answer back; the app runs 0 to 4 replicas of one L4 each, with the weights on a Modal volume. Four and five: EventBridge starts the scaler every minute; it reads capacity and refusals from llmep-admission, reads the Modal token from Parameter Store, and sets min_containers on Modal. Six to eight are the batch path of the previous slide: the Batch API, S3 and the llmep-batches table, SQS with a dead-letter queue, the worker, the sweeper every 5 minutes, and a CloudWatch alarm that e-mails the operator through SNS when the DLQ is not empty; a 1 dollar budget alarm also e-mails. There is no load balancer, no ECS and no VPC; Terraform built 55 resources in ap-southeast-1. Drawn as not built: an EC2 GPU pool, whose scaler adapter exists but Terraform creates none, and the llm-long, embed and VLM apps. Sources: src/ops/serve/aws/terraform, CHANGELOG step 171, note 42.
-->

---

###### Endpoint

# Embeddings: query path and bulk path

<figure>
<img src="../report/figures/system/fig-seq-embed-color.png" alt="Embedding paths: a query shares an LLM GPU through the gateway and returns a vector; bulk indexing is a batch that would borrow a GPU off-peak, embed chunks with a checkpoint each and return the GPU" width="1400">
</figure>

> Query path measured; borrowing a GPU for bulk indexing is design only

<!--
Two ways to embed. A query, about one call per second, shares an LLM GPU and returns a vector; this path was measured. Indexing a large corpus is a batch that would borrow a GPU off-peak, embed chunks with one checkpoint each, and give the GPU back. That borrow is design only, and the figure marks it. Source: CHANGELOG step 171.
-->

---

###### Real-GPU checks

# Nine real-GPU checks, nine passes

| Case | What it tests | Result on real L4s |
|---|---|---|
| A cold start | first chat after 0 containers | 200 after 60 s |
| B overload | 1 to 2 replicas | capacity 8 to 16, 100 % 200 |
| C burst | 1 to 4 replicas | capacity peak 32, 71 % 200 while scaling |
| D idle | back to 0 | capacity 0, no break |
| E warm schedule | replica before the peak | capacity 8, chat 200 in 1.7 s |
| F kill a container | chats keep flowing | 100 % 200 |
| G gateway restart | state survives | capacity 24 before and after |
| H batch of 200 | batch next to chat | 200 of 200 in 28 s, after a bug fix |
| I scaler dies | replicas stay | chats 100 % 200 |

> Laptop gateway, pool on Modal, 8 slots per replica: the local gate is 9 of 9

<!--
We tested the control loop on real GPUs, not only on a fake engine. Nine cases, A to I, each with a pass condition read from the scaler state, from Modal and from the chat results. The gateway ran on the laptop and the pool on Modal with real L4s. A: a cold start answered the first chat after 60 seconds. B: overload took capacity from 8 to 16 slots with every request answered. C: a burst grew the pool to its ceiling of 32 slots. D: idle went back to zero. E: a warm schedule had capacity before any request. F: a killed container did not break the chats. G: a gateway restart kept the capacity. I: killing the scaler left the replicas running. H found a real bug: a batch task could be queued before its batch was marked in progress, so a worker dropped it; 20 of 200 tasks finished. After the fix, 200 of 200 in 28 seconds. Sources: CHANGELOG steps 146, 150 and 151.
-->

---

###### Real-GPU checks

# AWS: A and D pass; B and H miss their gates

<div class="cards">
<div class="card sage">

### Applied

55 resources by Terraform in one region: gateway and Batch API Lambdas behind function URLs, DynamoDB, SQS, S3, scaler and sweeper schedules. Health checks answer 200; no key gives 401

</div>
<div class="card cream">

### The quota

The account allowed **10** concurrent Lambda executions in total, so the scaler could not reserve any and a demo with many streams was blocked. The limit is now 1,000

</div>
<div class="card red">

### B and H: gates missed

After the scaler fix (#211): **B** 71 % of 193 chats answered 200 (gate 80 %); **H** 194 of 200 batch tasks done in 1,800 s. One run each

</div>
</div>

| Where the cases ran | Result |
|---|---|
| Laptop gateway, pool on Modal (real L4) | 9 of 9 pass |
| AWS, before the fix | A cold start: 200 after 28 s. D idle: pass |
| AWS, after the fix | B: FAIL (gate). H: FAIL (gate), 0 failed. D: FAIL (invariant) |

> Nine of nine pass on the laptop stack; on AWS the logic works but three gates are not met

<!--
The same stack was applied on AWS with Terraform: 55 resources in one region, the two web Lambdas behind streaming function URLs, DynamoDB for slots and state, SQS and S3 for the Batch API, and scheduled scaler and sweeper functions. The account allowed only 10 concurrent Lambda executions, shared with other functions, so calls were throttled; the quota is now 1,000. Before the scaler fix, case A passed with a first chat 200 after 28 seconds and case D passed. The first run of B found stale scaler memory in DynamoDB, fixed in PR 211. After the fix the scale-up worked as designed: first replica within 17 seconds of the first refusals, then up to three, back to zero when idle, each set_replicas call 0.5 to 0.7 seconds. But three gates failed and we claim no pass. B: capacity went from 8 to 16 as designed, but the gateway has no queue, so callers that arrived while capacity was still 8 got 503; 71 percent of 193 chats were 200, the gate is 80. H: 194 of 200 batch tasks finished inside the 1,800 second limit with none failed, and chat stayed at 100 percent 200 of 258; it is slow, not wrong, because worker concurrency is 2. D: capacity reached zero, but two samples showed capacity one to two scaler ticks behind the replicas, so the invariant check failed; PR 218 adds a grace window. Also, a fresh pool deploy invalidates the snapshot, so the first capacity took about 5 minutes and the gateway answered 503 after its 90 seconds. One deploy per run, no repeats, so no variance. Sources: docs/notes/42-aws-serverless-results.md, CHANGELOG steps 141, 142 and 159.
-->

---

###### Evaluation

# SLO through the gateway, on one real L4

<div class="cols fixed" style="--left:1000px">
<figure>
<img src="figures/mini-gateway-slo.png" alt="Share of requests inside the standard and relaxed tiers at 4, 8, 16 and 32 simulated users through the gateway on one L4" width="1000">
</figure>
<div class="col-tight">

<div class="card cream">

### Setup

U users, think time 20 s, one L4 (bf16, Triton backend, 8 slots), laptop to Modal, 0 failed

</div>
<div class="card sage">

### Result

TTFT p50 0.45 to 0.47 s, p95 1.26 to 1.35 s. Strict 0.02 to 0.09. Standard 0.73 to 0.87 (fails), relaxed 0.96 to 1.00 (passes)

</div>

</div>
</div>

> The pool is far from full and standard still fails: latency per request, not load

<!--
Last, we measured the SLO through the gateway on one real L4. Simulated users with a 20-second think time send streaming chats through the gateway; the engine is bf16 on the Triton backend with 8 slots per replica, and the client is a laptop calling Modal over the network. At 4, 8, 16 and 32 users nothing failed and no 429 or 503 appeared. The relaxed tier passes at every level. The standard tier fails everywhere, 0.73 to 0.87, even at four users, while the pool is nowhere near full, with a mean concurrency of 2.4 at 32 users. So it is per-request latency, not load: the time per token median of 34 to 37 milliseconds is already above the strict limit, and the first token is about 0.3 second slower than the engine alone because of the network and proxy. Slots are the binding limit: about 90 users per GPU before queueing. Samples are small, 22 to 158 requests per level, one run. Source: CHANGELOG step 152.
-->

---

###### Evaluation

# Users per GPU and per dollar

| Layout (SGLang, FP8 + FP8 KV) | Standard edge | Per GPU | Per $/h |
|---|---|---|---|
| 1 × L4 | ~225, borderline (3 seeds) | ~225 | ~281 |
| 2 × L4, length-aware | 640 holds, 800 fails (3 seeds) | ~320 | ~400 |
| 4 × L4, 2 long + 2 short | 1,200 holds, 1,500 fails (1 seed) | ~300 | ~375 |

<p class="small">Cost assumes USD 0.80 per L4-hour (Modal list price, GPU only; CPU and memory add about 40 %). Strict never passes, on any layout (about 0.60, 0.55 to 0.63, 0.67). Source: docs/results/final-capacity-summary.md.</p>

<div class="cards">
<div class="card sage">

### Close to linear

2 × L4 is 2.5 to 2.8 × one L4; 4 × L4 is 1.9 × two

</div>
<div class="card cream">

### Strict never passes

29 % of prompts are 3,000 tokens or longer: the ceiling is about 0.71

</div>
<div class="card red">

### What did not help

TP=2, prefill/decode split, sticky routing, threshold 4,000, admission control (0.751 at 1,500), TensorRT-LLM, 30B MoE

</div>
</div>

> The best price is two L4: about 400 users per dollar-hour

<!--
The summary table of the whole study. For each layout, the number of users at the standard edge, per GPU, and per dollar-hour at an assumed 0.80 dollars per L4-hour, GPU only. One L4: about 225 users, borderline, 281 per dollar-hour. Two L4 with length-aware routing: 640 users hold and 800 fail, three seeds, about 320 per GPU and 400 per dollar-hour. Four L4: 1,200 hold, 1,500 fail on one seed, about 300 per GPU and 375 per dollar-hour. So scaling is close to linear but a user is not cheaper beyond two GPUs. Strict never passes on any layout. The edge of four GPUs between 1,200 and 1,500 is not pinned. The price is the Modal list price of the GPU alone, not a bill; adding CPU and memory (about 0.32 dollars per hour) raises every dollar figure by 40 percent, so read the dollar columns as relative. Every number is a cell of the SLO table in docs/results/results-slo-table.md.
-->

---

###### Evaluation

# Cost per 1,000 users, and the Mac

<div class="cols fixed" style="--left:1000px">
<figure>
<img src="figures/mini-cost.png" alt="Bars of dollars per hour for 1,000 users: about 4.9 on one L4, 3.4 on two, 3.7 on four" width="1000">
<figcaption>1,000 ÷ users per dollar-hour; USD 0.80 per L4-hour, GPU only</figcaption>
</figure>
<div class="col-tight">

<div class="card cream">

### A Mac, llama.cpp

M1 Pro 16 GB, Q4 model: 29 tok/s for one request, **63 tok/s total** at 8, first token 5.3 s

</div>
<div class="card sage">

### Renting a Mac

EC2 Mac: 24 h minimum, about USD 21; about USD 3.9 per million output tokens at full load

</div>

</div>
</div>

> A Mac fits a small local pool for development, not a replacement for an L4 under load

<!--
Converting the table to a price: about 3.6 dollars an hour per thousand users on one L4, 2.5 on two and 2.7 on four, computed as 1,000 divided by users per dollar-hour, so the two-GPU layout is the cheapest. We also asked whether a laptop could serve the model. A MacBook with an M1 Pro and 16 GB running llama.cpp with a 4-bit version of the same model decodes 29 tokens per second for one request and saturates near 63 tokens per second for eight; the first token takes 5.3 seconds at eight requests. Renting an EC2 Mac costs about 21 dollars minimum because of a 24-hour host minimum, and about 3.9 dollars per million output tokens at full load, using the M1 Pro speed as a stand-in. So a Mac fits development, not production. Not measured: L4 tokens per second on the same script, and the quality of the 4-bit weights. Sources: docs/notes/39 and CHANGELOG step 147.
-->

---

###### Wrap-up

# Three lessons and the limits

<div class="cols">
<div class="col-tight">

<div class="card cream">

### 1 · Measure, do not trust the datasheet

The paper model was 17 to 20 × too optimistic; prefill and the queue explain it

</div>
<div class="card sage">

### 2 · Prefill sets the user count

Routing long and short prompts apart gave 2.5 to 2.8 × on two GPUs

</div>
<div class="card blue">

### 3 · A technique needs its workload

Prefix cache +9 points on L4, +2 to 4 on L40S; offload only with a big pool on a busy GPU; split, TP and MoE failed

</div>

</div>
<div class="card red big">

### The limits

- Mostly L4, L40S at the end; the cost is a list-price estimate
- Simulated users, think time modelled from BurstGPT
- BurstGPT timestamps are whole seconds
- Synthetic prompt structure: no shared system prompt
- Many results are one seed
- The L4 runs at its power cap (85 % of samples in one hour); other hosts may differ
- AWS cases B and H missed their gates

</div>
</div>

<!--
Three lessons. One: measure, do not trust the datasheet. The paper model was 17 to 20 times too optimistic on the L4 because prefill and the queue are missing from Little's law. Two: prefill sets the user count. Routing long and short prompts to different replicas gave 2.5 to 2.8 times the one-GPU edge on two GPUs, which no extra hardware would have done. Three: a technique is only as good as the workload it meets. The prefix cache gives nine points at a 15 percent hit on one L4 with one seed, and two to four points on an L40S with three seeds; offload needs a host pool several times the GPU pool, and even then it lifts latency only on a GPU that is short of prefill; prefill and decode split, tensor parallel and the MoE failed on L4 and PCIe. And the limits, honestly: we used mostly L4, with L40S runs at the end; users are simulated and their think time is modelled from BurstGPT, whose timestamps are whole seconds; our prompts have a synthetic structure with no shared system prompt; many results are one seed; the dollar numbers are estimates; and on AWS cases B and H did not meet their gates.
-->

---

###### Wrap-up

# The answer, and what more GPU time would add

<div class="cols fixed" style="--left:780px">
<div class="stat cream">
<p class="label">The answer</p>
<p class="fig">~225 users</p>
<p class="reading">per L4 at the standard tier, ~320 per GPU on two with length-aware routing, strict never</p>
</div>
<div class="card sage big">

### With more GPU time (HPC Lab)

- KV offload on a GPU at its edge, 3 seeds (done on L40S with headroom: hit up, SLO flat)
- Prefill/decode split with real fast links (NIXL fails on Modal), LMCache with a compatible version, 3 seeds on every engine run
- AWS cases B and H again with a warm snapshot, and a final run through the gateway

</div>
</div>

> One L4 holds about 225 users at the standard tier, and a serverless endpoint serves them

<!--
So, how many users can one L4 serve? About 225 at the standard latency tier, FP8 weights and KV cache, three seeds, borderline. Two L4 with length-aware routing serve 640, about 320 per GPU. The strict tier is never met, because 29 percent of prompts need more than half a second of prefill, so a real service should define its tiers per prompt length class. And we built the endpoint that serves them: a gateway with fair share, a scaler that goes to zero, a batch API, and a GPU snapshot that cuts the start to seconds. With more GPU time, from a node at the HPC Lab, we would run the KV offload check with three seeds on a GPU at its edge, since on an L40S with headroom it raised the hit but not the latency share, test prefill and decode split over fast links, compare TensorRT-LLM with vLLM and SGLang, and rerun the AWS cases B and H with a warm snapshot.
-->

---
<!-- _class: statement -->
<!-- _paginate: false -->

# Questions

github.com/hoangphu7122002/llm-serving-bench · report in `docs/report/` · phu.nguyen7122002@hcmut.edu.vn

<!--
Thank you. The code, the scripts and the report are in the repository. Questions are welcome.
-->
