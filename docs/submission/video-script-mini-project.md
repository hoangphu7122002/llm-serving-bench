# Video script: Mini-project: How many users can one cheap GPU serve?

Deck: `docs/slides/mini-project.md` (speaker notes, origin/main). Total estimated time: **15:30** (about 930 s). Spoken text: about 2060 words at 140 words per minute.

## Recording checklist

- Record screen plus the slide PDF in full-screen mode. Hide notifications and other windows.
- Mic test: record 10 seconds, play it back, check volume and background noise.
- Keep this script on a second screen or on paper. Speak, do not read word for word.
- Pause and take a breath at each slide change. Slides marked `[skip or 10 s]` can be cut or read as one line.
- Good places to pause or split the take: after the table of contents timings below show about 5:00 and 10:00.
- If a take goes wrong, restart from the last slide boundary and cut in editing.

## Table of contents

| # | Slide | Time | Running |
|---|---|---|---|
| 1 | How many users can one cheap GPU serve? | 20 s | 0:20 |
| 2 | Problem and scenario | 20 s | 0:40 |
| 3 | The three latency targets | 25 s | 1:05 |
| 4 | 49.1 M requests and the 4V | 20 s | 1:25 |
| 5 | Prompt-length distribution | 20 s | 1:45 |
| 6 | Arrivals: bursts and a peak hour | 5 s | 1:50 |
| 7 | Three request classes | 20 s | 2:10 |
| 8 | Prefill or decode: by tokens, by GPU time | 20 s | 2:30 |
| 9 | DuckDB, Polars or PySpark on 49 M rows (skip or 10 s) | 15 s | 2:45 |
| 10 | The L4 roofline: prefill and decode | 15 s | 3:00 |
| 11 | Bytes per token, in bf16 and FP8 | 25 s | 3:25 |
| 12 | Little's law: from requests to users | 20 s | 3:45 |
| 13 | Why the paper model is so optimistic | 20 s | 4:05 |
| 14 | The techniques we tried on one L4 | 25 s | 4:30 |
| 15 | Chunked prefill: stalls against first-token waits | 20 s | 4:50 |
| 16 | FP8 and INT4: bytes against quality | 20 s | 5:10 |
| 17 | Prefix cache: +9 points on L4, +2 to 4 on L40S | 25 s | 5:35 |
| 18 | SGLang, vLLM and TensorRT-LLM on one L4 | 15 s | 5:50 |
| 19 | TensorRT-LLM on one L4: budget 2,048 still misses (skip or 10 s) | 20 s | 6:10 |
| 20 | Users per L4 at each tier | 15 s | 6:25 |
| 21 | A 60-minute soak, and the L4 power cap | 15 s | 6:40 |
| 22 | Length-aware routing and scaling | 20 s | 7:00 |
| 23 | Bigger GPUs: TensorRT-LLM and Dynamo (skip or 10 s) | 15 s | 7:15 |
| 24 | What did not work on L4 | 15 s | 7:30 |
| 25 | Two L40S on one box | 40 s | 8:10 |
| 26 | A 30B MoE and the cost of multi-LoRA (skip or 10 s) | 10 s | 8:20 |
| 27 | Offload with an 8 GB host pool: no gain | 20 s | 8:40 |
| 28 | A 64 GB host pool: prediction and result | 35 s | 9:15 |
| 29 | vLLM host offload: more cache hits, no SLO gain | 20 s | 9:35 |
| 30 | Simulation, and what the L40S box measured (skip or 10 s) | 15 s | 9:50 |
| 31 | The endpoint as built: laptop version | 25 s | 10:15 |
| 32 | Queue and overload (skip or 10 s) | 10 s | 10:25 |
| 33 | Replica or gateway failure (skip or 10 s) | 10 s | 10:35 |
| 34 | One request, from key to stream | 25 s | 11:00 |
| 35 | Autoscaling from zero | 20 s | 11:20 |
| 36 | GPU snapshot: cold start from 291 s to 14 s | 15 s | 11:35 |
| 37 | What the user sees while a replica starts | 20 s | 11:55 |
| 38 | Batch API and workers | 20 s | 12:15 |
| 39 | The same system on AWS | 20 s | 12:35 |
| 40 | Embeddings: query path and bulk path (skip or 10 s) | 10 s | 12:45 |
| 41 | Nine real-GPU checks, nine passes | 25 s | 13:10 |
| 42 | AWS: A and D pass; B and H miss their gates | 20 s | 13:30 |
| 43 | SLO through the gateway, on one real L4 | 20 s | 13:50 |
| 44 | Users per GPU and per dollar | 20 s | 14:10 |
| 45 | Cost per 1,000 users, and the Mac | 15 s | 14:25 |
| 46 | Three lessons and the limits | 35 s | 15:00 |
| 47 | The answer, and what more GPU time would add | 25 s | 15:25 |
| 48 | Questions | 5 s | 15:30 |

**Total: 15:30**

## Slide 1 — How many users can one cheap GPU serve?

[~20s]

Good morning. This mini-project asks how many users one cheap GPU can serve without breaking latency. A company gives us Qwen3-4B-Instruct-2507 and two to four NVIDIA L4 GPUs. We answer with real traces, a paper model, and measurements. Then we build the endpoint.

## Slide 2 — Problem and scenario

[~20s]

A company wants an internal assistant for its staff. An L4 is cheap: 24 GB of memory and only 300 GB per second of bandwidth. The question is how many users per GPU and per dollar, at three latency targets. Every number here is measured or marked as an estimate.

## Slide 3 — The three latency targets

[~25s]

TTFT is the wait before the answer starts. TPOT is the time per output token. Strict is half a second and 30 milliseconds. Standard is one second and 50 milliseconds, and it is the tier we promise. Relaxed is two seconds and 100 milliseconds. A tier passes when at least 90 percent of requests meet both limits.

## Slide 4 — 49.1 M requests and the 4V

[~20s]

We use three public traces. Together that is 49.1 million requests and 93 billion tokens, in a 353 MB Parquet file. Prompt medians are between 340 and 1,930 tokens, but the tail reaches 126 thousand. The busiest hour is 1.7 to 19.9 times the mean.

## Slide 5 — Prompt-length distribution

[~20s]

Most prompts are short, but every curve has a long tail. On the L4, a prompt of 3,000 tokens needs more than half a second just to be read. About 29 percent of prompts in our load generator are that long. This is why the strict tier will never pass.

## Slide 6 — Arrivals: bursts and a peak hour

[~5s]

Arrivals are bursty, not Poisson. The peak-hour factors are 1.7, 3.0 and 19.9 times the mean.

## Slide 7 — Three request classes

[~20s]

We label every request with a fixed rule. Azure code is code. A prompt of at least 2,048 tokens with an answer of at most 100 tokens is RAG. The rest is chat. That gives 57.4 percent chat, 8.4 percent RAG and 34.2 percent code.

## Slide 8 — Prefill or decode: by tokens, by GPU time

[~20s]

By tokens, every class is prefill-heavy: 89 billion prompt tokens against 3.7 billion output tokens. By GPU time it flips, because a decode token costs about 30 times more. Chat is decode-bound, with 25 percent of time in prefill. RAG and code are prefill-bound, with 76 and 74 percent.

## Slide 9 — DuckDB, Polars or PySpark on 49 M rows

[~15s]
[skip or 10 s]

Same three queries, three tools, identical numbers. DuckDB wins group-by queries at 0.28 and 0.33 seconds. Polars is fastest on percentiles, 3.0 seconds. So we use DuckDB and Polars, not Spark.

## Slide 10 — The L4 roofline: prefill and decode

[~15s]

The roofline shows what limits a step. Decode sits on the memory side: every step reads all the weights for a few tokens. Prefill sits on the compute side. So the L4 is cheap but slow to decode.

## Slide 11 — Bytes per token, in bf16 and FP8

[~25s]

For Qwen3-4B, the KV cache is 144 KiB per token in bf16 and 72 KiB in FP8. The weights are 8 GB in bf16 and 4 GB in FP8. The decode floor is 27.4 milliseconds in bf16 and 13.8 in FP8. We measured 33.9 and 21.6. Prefill is worse: 0.033 milliseconds per token on the datasheet, 0.197 measured.

## Slide 12 — Little's law: from requests to users

[~20s]

Little's law turns requests in flight into users. Thirty requests in flight, thirty seconds of thinking and ten seconds of waiting give 120 users. The paper model predicts 3,907, 5,301 and 5,933 users for the three tiers. A real L4 gives about 219, 498 and 1,297. Measured, standard is borderline at 225.

## Slide 13 — Why the paper model is so optimistic

[~20s]

Start with 5,301 users from the datasheet. Add the measured prefill and overhead, and it drops to 3,918. Add the queue, and a simulator gives 159, while the measurement is between 225 and 320. Little's law never charges the GPU for prefill.

## Slide 14 — The techniques we tried on one L4

[~25s]

FP8 for weights and KV cache is the big one: at concurrency eight, the standard share goes from 0.62 to 0.92. The prefix cache is worth 9 points on the L4 with one seed, and 2 to 4 points on an L40S with three seeds. Chunked prefill only moves the misses. EAGLE3 was the worst under load, so we dropped it.

## Slide 15 — Chunked prefill: stalls against first-token waits

[~20s]

A long prompt blocks every decode step for 0.3 to 0.6 seconds. Chunks of 256 tokens cut the longest gap from 617 to 104 milliseconds at 450 users. But first-token misses rise from 6.5 to 13 percent. Net: 0.84 against 0.82, still below the 0.90 line.

## Slide 16 — FP8 and INT4: bytes against quality

[~20s]

FP8 halves the weights and the KV bytes per token. It loses at most 0.5 point of accuracy and under one percent of perplexity. INT4 is worse: about one point of accuracy and 5 to 11 percent of perplexity. Which half gives the gain? On one L40S, mostly the weights; the FP8 cache counts only near the pool limit.

## Slide 17 — Prefix cache: +9 points on L4, +2 to 4 on L40S

[~25s]

The prefix cache keeps the KV of prompts already processed. On the L4 the hit rate was only 14.9 percent, yet the standard share goes from 0.69 to 0.78, nine points, with one seed. On one L40S with three seeds and both engines, it was 2 to 4 points at a 12 to 13 percent hit. A bigger GPU has more prefill headroom, so each saved token matters less.

## Slide 18 — SGLang, vLLM and TensorRT-LLM on one L4

[~15s]

SGLang is our main engine: standard is borderline at 225 users, 0.906 plus or minus 0.017. TensorRT-LLM scored 0.667 and 0.672 with budget 256, a mis-setting we found later. With 2,048 it still fails, 0.767 to 0.789.

## Slide 19 — TensorRT-LLM on one L4: budget 2,048 still misses

[~20s]
[skip or 10 s]

TensorRT-LLM with budget 2,048 fails already at 150 users, on a tail in time per token, not queueing. We guessed the budget, so we tested it on one L40S: budgets 512 to 4,096 left the tail unchanged. So it is not the budget; the cause is still open.

## Slide 20 — Users per L4 at each tier

[~15s]

Standard sits just around the 0.90 line at 225 users: mean 0.906, but mean minus one standard deviation is 0.889. So we call it borderline. At 260 it fails. Relaxed holds at 260 and fails by 560. Strict never passes.

## Slide 21 — A 60-minute soak, and the L4 power cap

[~15s]

A 60-minute soak at 200 users: standard 0.923, strict 0.695, relaxed 0.983, over 2,053 requests. Nothing drifts. The L4 is power-capped in 85 percent of samples, so our edges include this cap.

## Slide 22 — Length-aware routing and scaling

[~20s]

With more GPUs, the best layout is independent replicas with a router. It sends prompts of 3,000 tokens or more to one group, and short prompts to the other. Two L4 hold the standard tier at 640 users, and fail at 800. That is 2.5 to 2.8 times the single-GPU edge.

## Slide 23 — Bigger GPUs: TensorRT-LLM and Dynamo

[~15s]
[skip or 10 s]

On one L40S, TensorRT-LLM with budget 2,048 holds the standard tier at 1,518 users with 0.933. On two A100, the Dynamo KV-aware router beats round robin, 0.983 against 0.898 at 1,500 users.

## Slide 24 — What did not work on L4

[~15s]

Three layouts failed on two L4. Tensor parallel scored 0.880 and 0.872 at 400 and 520 users. Splitting prefill and decode scored 0.569 and 0.243. The KV transfer took only 0.03 seconds. The single prefill GPU was the bottleneck.

## Slide 25 — Two L40S on one box: replicas win, TP 2 pays for PCIe

[~40s]

At the end we got two L40S on one machine, linked only by PCIe. One GPU there matches the Modal L40S within 0.02 for all three engines. Two replicas with the length-aware router hold 3,223 users with SGLang and 3,548 with vLLM. Tensor parallel 2 holds only 1,702. We measured why: every all-reduce goes through host memory, about 15 percent of a decode step, and 9 milliseconds more on every step with a prefill chunk. TensorRT-LLM with two replicas missed at every level, and lower load was worse, always on time per token. One seed each.

## Slide 26 — A 30B MoE and the cost of multi-LoRA

[~10s]
[skip or 10 s]

A 30B mixture-of-experts model on two L4 fails the standard tier at 160 users, 0.669. On two L40S it holds 700 users with tensor parallel and 950 with two replicas, against 1,702 and 3,223 for the 4B. Multi-LoRA with 16 adapters costs about 3 points at 225 users.

## Slide 27 — Offload with an 8 GB host pool: no gain

[~20s]

Offload keeps evicted KV in host memory. Our first test gave nothing: the standard share stayed at 0.78. 8 GB of host memory is about 108 thousand tokens, smaller than the 154 thousand token GPU pool. Offload only helps when the host pool is several times the GPU pool.

## Slide 28 — A 64 GB host pool: prediction and result

[~35s]

We ran the check with a 64 GB host pool on the L4. At 520 users the hit went from 16.0 to 29.2 percent, inside the prediction, and the standard share from 0.582 to 0.770, one seed. On one L40S, with three seeds and a host pool four times the GPU pool, the hit went from 5 to 15 percent, but the SLO did not move: that GPU was at a third of its edge, the L4 at twice. Offload pays only where prefill is the bottleneck.

## Slide 29 — vLLM host offload: more cache hits, no SLO gain

[~20s]

With vLLM offload on the L4, the prefix hit goes from 0.233 to 0.348 at 320 users, but attainment stays inside the noise. On the L40S with three seeds, the same: hit 0.05 to 0.14, no SLO change. LMCache did not start with our vLLM version, so it is not measured.

## Slide 30 — Simulation, and what the L40S box measured

[~15s]
[skip or 10 s]

On two L40S we measured routing, one seed, at 3,223 users. Sticky routing nearly doubles the hit but scores lowest, 0.910; SGLang's cache-aware router is best, 0.948. More cache hits are not more users: balance decides.

## Slide 31 — The endpoint as built: laptop version

[~25s]

Now the endpoint. Users call one OpenAI-style URL on a gateway. The gateway checks the department key, applies fair-share limits, takes a slot, and relays the token stream. The pool is SGLang on one L4 per replica on Modal, from zero to four replicas, with a GPU snapshot to start fast. The gateway is our own code.

## Slide 32 — Queue and overload

[~10s]
[skip or 10 s]

Over the department share: 429. Pool full: wait up to 30 seconds, then 503 with Retry-After.

## Slide 33 — Replica or gateway failure

[~10s]
[skip or 10 s]

A replica dying before the first token gets one retry.Mid-stream, the gateway sends an error frame.

## Slide 34 — One request, from key to stream

[~25s]

The gateway maps the API key to a department and asks for a slot. If the pool is full, it answers 503 with Retry-After at once, and the scaler counts that refusal. The engine alone gives a median 0.13 second first token. Through the gateway on a real L4, the median is 0.45 to 0.47 second.

## Slide 35 — Autoscaling from zero

[~20s]

A refused request is itself the signal to scale up from zero. Otherwise it scales up when in-flight stays at or above 70 percent of capacity for 30 seconds. In a simulation, autoscaling costs 42 dollars a day on a weekday against 77 for a fixed four-GPU fleet, 46 percent less.

## Slide 36 — GPU snapshot: cold start from 291 s to 14 s

[~15s]

A cold start took 291 seconds on the first start with snapshots on. Restoring a snapshot takes 26 seconds the first time and 14 the second. It is an alpha Modal feature, and a redeploy invalidates the snapshots.

## Slide 37 — What the user sees while a replica starts

[~20s]

With no replica, the gateway holds the request up to 90 seconds instead of answering 503. On a real L4, the first chat was answered with a 200 after 60 seconds. If replicas exist but are full, it answers 503 at once, and that makes the scaler add a replica.

## Slide 38 — Batch API and workers

[~20s]

The Batch API takes a JSONL file, stores it in S3, and puts one task per line on SQS. Workers use batch priority, so they only use spare slots. After 6 tries, a task goes to the dead-letter queue and an alarm e-mails the operator.

## Slide 39 — The same system on AWS

[~20s]

On AWS the same code runs as five Lambda functions. The gateway takes a slot in DynamoDB and streams from the Modal app. A scaler runs every minute. There is no load balancer, no ECS and no VPC. Terraform built 55 resources.

## Slide 40 — Embeddings: query path and bulk path

[~10s]
[skip or 10 s]

Query embedding was measured. Bulk indexing on a borrowed GPU is design only.

## Slide 41 — Nine real-GPU checks, nine passes

[~25s]

We ran nine checks, A to I, on real L4s. A cold start answered the first chat after 60 seconds. Overload took capacity from 8 to 16 slots. Idle went back to zero. Check H found a real bug: 20 of 200 batch tasks finished. After the fix, 200 of 200 in 28 seconds.

## Slide 42 — AWS: A and D pass; B and H miss their gates

[~20s]

On AWS, A and D passed. B and H missed their gates, so we claim no pass. B: the gateway has no queue, so 71 percent of 193 chats were 200, and the gate is 80. H: 194 of 200 batch tasks finished in time, because worker concurrency is 2.

## Slide 43 — SLO through the gateway, on one real L4

[~20s]

Through the gateway on one real L4, at 4 to 32 users, nothing failed. Relaxed passes at every level. Standard fails everywhere, 0.73 to 0.87, even at four users. So it is per-request latency, not load. Slots are the binding limit: about 90 users per GPU.

## Slide 44 — Users per GPU and per dollar

[~20s]

At an assumed 0.80 dollars per L4-hour. One L4: about 225 users, 281 per dollar-hour. Two L4: 640 users, about 320 per GPU, 400 per dollar-hour. Four L4: 1,200 hold, about 300 per GPU, 375 per dollar-hour. A user is not cheaper beyond two GPUs. Strict never passes.

## Slide 45 — Cost per 1,000 users, and the Mac

[~15s]

About 3.6 dollars an hour per thousand users on one L4, 2.5 on two and 2.7 on four. A MacBook with an M1 Pro decodes 29 tokens per second for one request. A Mac fits development, not production.

## Slide 46 — Three lessons and the limits

[~35s]

One: measure, do not trust the datasheet. The paper model was 17 to 20 times too optimistic. Two: prefill sets the user count. Routing long and short prompts apart gave 2.5 to 2.8 times the one-GPU edge. Three: a technique is only as good as the workload it meets. The prefix cache gave 9 points on the L4, 2 to 4 on the L40S, and offload helps only a GPU short of prefill. The limits: mostly L4, simulated users, many one-seed results, estimated dollars, and AWS cases B and H missed their gates.

## Slide 47 — The answer, and what more GPU time would add

[~25s]

How many users can one L4 serve? About 225 at the standard tier, three seeds, borderline. Two L4 with length-aware routing serve 640, about 320 per GPU. The strict tier is never met, so tiers should depend on prompt length. With more GPU time, we would rerun offload with three seeds on a GPU at its edge; on an L40S with headroom it raised only the hit.

## Slide 48 — Questions

[~5s]

Thank you. The code and the report are in the repository. Questions are welcome.
