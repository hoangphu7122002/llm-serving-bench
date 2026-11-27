# Video script: Seminar: KV Cache Management Techniques for Efficient LLM Inference

Deck: `docs/slides/seminar.md` (speaker notes, origin/main). Total estimated time: **14:35** (about 875 s). Spoken text: about 1972 words at 140 words per minute.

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
| 1 | KV Cache Management Techniques for Efficient LLM Inference | 30 s | 0:30 |
| 2 | Why the KV cache matters | 30 s | 1:00 |
| 3 | KV bytes per token | 25 s | 1:25 |
| 4 | Four ways to cut the cost of the KV cache | 25 s | 1:50 |
| 5 | PagedAttention | 30 s | 2:20 |
| 6 | RadixAttention and prefix caching | 25 s | 2:45 |
| 7 | GQA, MQA, MLA | 30 s | 3:15 |
| 8 | Sliding window | 20 s | 3:35 |
| 9 | Hybrid and linear attention | 25 s | 4:00 |
| 10 | Architectures compared: KV bytes per token | 25 s | 4:25 |
| 11 | FP8, INT4, KIVI | 35 s | 5:00 |
| 12 | StreamingLLM | 30 s | 5:30 |
| 13 | H2O | 30 s | 6:00 |
| 14 | SnapKV | 25 s | 6:25 |
| 15 | MagicPIG (LSH) | 25 s | 6:50 |
| 16 | Eviction methods side by side | 25 s | 7:15 |
| 17 | Offload: tiers and who offers them | 30 s | 7:45 |
| 18 | Offload in six systems | 30 s | 8:15 |
| 19 | KV transfer for prefill/decode split | 30 s | 8:45 |
| 20 | KV-aware routing | 30 s | 9:15 |
| 21 | Multimodal KV: the size of the problem | 25 s | 9:40 |
| 22 | Multimodal KV: prune, cache, reuse | 25 s | 10:05 |
| 23 | Prefix-cache side channels | 25 s | 10:30 |
| 24 | Mitigations and their price | 30 s | 11:00 |
| 25 | Frameworks compared | 20 s | 11:20 |
| 26 | Our evidence 1: prefix cache and FP8 KV | 30 s | 11:50 |
| 27 | Our evidence 2: HiCache with 8 GB gave nothing | 30 s | 12:20 |
| 28 | Our evidence 3: HiCache with 64 GB works (1 seed) | 25 s | 12:45 |
| 29 | Negative results on L4 | 25 s | 13:10 |
| 30 | Open problems | 25 s | 13:35 |
| 31 | Summary: what each technique saves and costs | 30 s | 14:05 |
| 32 | References (1 of 3) (skip or 10 s) | 10 s | 14:15 |
| 33 | References (2 of 3) (skip or 10 s) | 10 s | 14:25 |
| 34 | References (3 of 3) (skip or 10 s) | 10 s | 14:35 |

**Total: 14:35**

## Slide 1 — KV Cache Management Techniques for Efficient LLM Inference

[~30s]

Welcome. This seminar is about one data structure, the KV cache, and the many techniques that manage it. Every user keeps a KV cache on the GPU, and it limits how many users one GPU can serve. I cover four groups: make the cache smaller per token, keep fewer tokens, reuse and tier it, and move or route it. At the end I show our own L4 measurements.

## Slide 2 — Why the KV cache matters

[~30s]

When a request arrives, prefill runs the whole prompt in one pass. It is compute-bound, and it writes a Key and a Value vector for every prompt token in every layer. Then decode adds one entry per step and reads all earlier entries again, so it is limited by memory bandwidth. On a 24 GB card, the KV pool decides how many requests run together.

## Slide 3 — KV bytes per token

[~25s]

The size per token is two, for Key and Value, times layers, times KV heads, times head dimension, times bytes per element. For Qwen3-4B that is 36 layers, 8 KV heads and head dimension 128. That gives 144 KiB per token in bf16 and 72 KiB with an FP8 cache. In our SGLang runs one L4 has room for 199,770 tokens of FP8 cache.

## Slide 4 — Four ways to cut the cost of the KV cache

[~25s]

This is the map. Group one makes the cache smaller per token: fewer KV heads, lower precision, or fixed-size state. Group two keeps fewer tokens: a sliding window, eviction like StreamingLLM, H2O and SnapKV, or MagicPIG. Group three is reuse and where the cache lives: paging, prefix caching, offload. Group four moves the cache between GPUs, routes requests, and covers images and security.

## Slide 5 — PagedAttention

[~30s]

PagedAttention is the memory layout of vLLM, copied by every other engine here. Before it, each request got one contiguous slab sized for the longest answer. Most of it stayed empty. The fix comes from operating systems: fixed-size blocks, and a block table per request. The vLLM paper reports near-zero waste and two to four times the throughput of FasterTransformer and Orca at the same latency.

## Slide 6 — RadixAttention and prefix caching

[~25s]

Prefix caching removes work instead of memory. If two requests share the first tokens, the second skips that prefill. SGLang stores prompts in a radix tree. vLLM uses hashed blocks. SGLang reports up to five times the throughput on an A10G, and the paper reports up to 6.4 times. The limit: the prefix must be identical.

## Slide 7 — GQA, MQA, MLA

[~30s]

The cheapest way to shrink the cache is to store fewer Keys and Values. Multi-query attention shares one K and V across all heads. Grouped-query attention is the middle way, and almost every open model uses it, including the Qwen3 models we serve. Multi-head latent attention, from DeepSeek-V2, stores one shared latent per token. The paper reports a 93.3 percent smaller cache than DeepSeek 67B and 5.76 times the generation throughput.

## Slide 8 — Sliding window

[~20s]

A sliding window caps the cache. A layer with window W only attends to the last W tokens. Mistral 7B uses a window of 4,096 with grouped-query attention, so the cap is 512 MiB per sequence. The cost: local layers forget distant tokens.

## Slide 9 — Hybrid and linear attention

[~25s]

A linear-attention or state-space layer keeps a fixed-size state per sequence, however long the text is. Qwen3-Next mixes 12 full-attention layers with 36 Gated DeltaNet layers. I computed 24 KiB per token for the attention layers, plus a fixed state of about 38 megabytes per sequence. Prefix caching for a fixed state is open.

## Slide 10 — Architectures compared: KV bytes per token

[~25s]

This chart puts the architectures on one log scale. Qwen3-32B needs 256 KiB per token, Mistral-7B 128 KiB before its window cap.  Gemma 3 27B needs 80 KiB beyond the window. DeepSeek-V3 with latent attention needs 68.6 KiB. Qwen3-Next needs 24 KiB plus a fixed state.  The architecture decides the order of magnitude of the cache.

## Slide 11 — FP8, INT4, KIVI

[~35s]

Quantising the cache makes every entry smaller. FP8 is the practical default: it halves the bytes and needs no retraining. KIVI goes to two bits. Keys are quantised per channel and values per token. The paper reports 2.6 times lower peak memory and 2.35 to 3.47 times the throughput.  In our sessions, INT4 weights cost five to eleven percent perplexity. FP8 for weights and cache gave about twice the users of bf16 with almost the same accuracy.

## Slide 12 — StreamingLLM

[~30s]

When the first tokens fall out of a window, the model breaks. It puts strong attention on the very first tokens. The authors call them attention sinks. Keeping a few initial tokens plus the newest window restores stable behaviour. The paper reports stable language modelling up to four million tokens without fine-tuning, and up to 22.2 times faster than the recomputing baseline. Dropped tokens are gone.

## Slide 13 — H2O

[~30s]

H2O observes that a handful of tokens, the heavy hitters, receive most of the attention. It keeps the heavy hitters and the most recent tokens inside a fixed budget, and decides again at every step. With 20 percent heavy hitters, the paper reports throughput up to 29 times that of DeepSpeed Zero-Inference and Hugging Face Accelerate, and 3 times FlexGen. An evicted token never returns.

## Slide 14 — SnapKV

[~25s]

SnapKV targets long prompts. Each head keeps looking at the same prompt features during generation, and an observation window at the end of the prompt finds them. So it selects the important positions per head once, after prefill. At 16K input tokens the paper reports 3.6 times faster generation and 8.2 times better memory efficiency. 

## Slide 15 — MagicPIG (LSH)

[~25s]

MagicPIG keeps every token. Top-K selection hurts on some tasks, because attention is not always sparse. So it samples with locality-sensitive hashing. The KV cache and hash tables live in CPU memory, and the CPU computes the sampled attention. The paper reports up to five times higher decoding throughput. The result is approximate.

## Slide 16 — Eviction methods side by side

[~25s]

StreamingLLM uses a fixed rule, with a constant cache size. H2O re-decides at every step. SnapKV decides once, before decoding. MagicPIG drops nothing and reads only a sample. The common risk of the first three: an evicted token is gone for every later question. So they fit long prompts with short answers, or endless streaming, better than multi-turn assistants.

## Slide 17 — Offload: tiers and who offers them

[~30s]

When the GPU pool is full, an engine can throw cold blocks away, or move them to a slower tier. The four tiers are GPU memory, pinned host memory, local disk, and a remote store. vLLM, SGLang with HiCache, TensorRT-LLM, Dynamo with KVBM, LMCache and Mooncake all offer some of it. Every published gain I found is on H100-class or cluster hardware, none on an L4.

## Slide 18 — Offload in six systems

[~30s]

Six systems, and each number is vendor-published, on different GPUs, so none is comparable. vLLM reports 2 to 22 times lower time-to-first-token on an H100. SGLang HiCache reports up to 6 times throughput on 8-GPU boxes. TensorRT-LLM reports up to 14 times faster first token. Dynamo KVBM reports 2.2 to 12 times. Mooncake reports 75 percent more requests under the latency target. None is on an L4.

## Slide 19 — KV transfer for prefill/decode split

[~30s]

Splitting prefill and decode puts the phases on different GPUs. A long prefill no longer stalls decode. The price: the whole KV cache of every prompt must travel. DistServe reports 7.4 times more requests or 12.6 times tighter latency targets. Splitwise reports 1.4 times throughput at 20 percent lower cost.  For our model, a 3,000-token prompt is 211 MiB of FP8 cache to move for every request.

## Slide 20 — KV-aware routing

[~30s]

KV-aware routing moves the request to the cache. In Dynamo, the router keeps a global radix tree of blocks per worker, and picks the lowest-cost worker. Dynamo reports three times faster time-to-first-token and two times lower average latency, a vendor result from one workload.  Our simulation shows sticky routing roughly doubles or triples the hit rate on 2 and 4 GPUs. The risk: load piles up on the replica holding a popular prefix.

## Slide 21 — Multimodal KV: the size of the problem

[~25s]

One visual token costs the same KV bytes as one text token. What changes is how many tokens a picture becomes.  With 144 KiB per token for Qwen3-VL-8B, one 1024 by 1024 image is about 144 MiB, and a video at the token cap would be about 31 GiB. These are computed, not measured.

## Slide 22 — Multimodal KV: prune, cache, reuse

[~25s]

Two things help. First, prune visual tokens. FastV reports a 45 percent cut in FLOPs on LLaVA-1.5-13B. VisionZip reports keeping 96.2 percent of the TextVQA score at 64 of 576 tokens.  Second, reuse. In vLLM the image hash goes into the key of every block that covers the image. So editing any earlier text breaks the chain, and the image is prefilled again.

## Slide 23 — Prefix-cache side channels

[~25s]

A cache hit makes the first token faster, so anyone who can time requests can learn whether someone else sent that prefix. The Early Bird paper reports a true-positive rate of 0.88 at a false-positive rate of 0.10 from one sample. It recovers 89 percent of the tokens of a hidden prompt. Seven real API providers shared the cache globally.

## Slide 24 — Mitigations and their price

[~30s]

Every defence trades hit rate for isolation. In vLLM and TensorRT-LLM, a cache salt goes into the hash of the first block.  The Early Bird paper suggests sharing only in units of K tokens: K equal to four cut recovery from 91.5 to 49 percent. For our workload, sessions share only 0.2 to 1.0 percent of prompt tokens across users, so per-session salting would cost little. That is our reading.

## Slide 25 — Frameworks compared

[~20s]

This table compares the four engines.  vLLM and SGLang use paged or radix structures with LRU eviction. TensorRT-LLM adds partial reuse and priority retention. Dynamo is a layer on top of other engines that adds tiers, NIXL transfer and the KV-aware router.

## Slide 26 — Our evidence 1: prefix cache and FP8 KV

[~30s]

Now our own measurements, on one L4 with Qwen3-4B. At 498 simulated users, the standard share was 0.69 with the radix cache off and 0.78 with it on. Nine points, even though the hit rate was only 14.9 percent. One seed. Second, FP8 cache is 72 KiB per token, half of bf16. FP8 for weights and cache gave roughly twice the users of bf16 per tier.

## Slide 27 — Our evidence 2: HiCache with 8 GB gave nothing

[~30s]

HiCache with an 8 GB host pool changed nothing: the hit was 14.6 percent against 14.9, and attainment was 0.78 in both. Our CPU simulation explains it. 8 GB is 108 thousand tokens, smaller than the 154 thousand-token GPU pool, and HiCache writes through. With a 16 GB host pool the hit barely moves, from 21.6 to 22.7 percent. It grows only when the host pool is two, four or nine times the GPU pool.

## Slide 28 — Our evidence 3: HiCache with 64 GB works (1 seed)

[~25s]

With a 64 GB host pool, the result changed. The prefix hit rose from 23.1 to 34.6 percent at 260 users, and from 16.0 to 29.2 percent at 520.  At 520 users the standard share rose from 0.582 to 0.770. Our simulation predicted a hit of 23 to 36 percent, so the prediction is supported. But it is one seed.

## Slide 29 — Negative results on L4

[~25s]

Not everything worked. Prefill and decode split over two L4 GPUs scored 0.569 at 400 users and 0.243 at 520, against 0.916 and 0.951 for two replicas with length-aware routing. The cause was not the transfer, about 0.03 seconds. It was the single prefill queue.  A negative result here means not here, not never.

## Slide 30 — Open problems

[~25s]

Three open problems. One: reuse beyond exact prefixes. A single changed early token breaks radix trees and block hashes. Two: lossy methods on real workloads. We only measured quality for FP8 and INT4 weights, so eviction on a multi-turn assistant is untested. Three: sharing against isolation. Per-user salts remove the leak and also the hit rate.

## Slide 31 — Summary: what each technique saves and costs

[~30s]

The whole map. Architecture changes save the most, but they are decided at training time. Quantisation is the cheap first step. Eviction keeps fewer tokens but loses accuracy. Prefix reuse gave us nine points, at the price of a timing leak. Offload only paid with a 64 GB pool. Splitting prefill and decode failed on our L4 setup. For a deployment like ours the order is: FP8, prefix cache, then a large host pool.

## Slide 32 — References (1 of 3)

[~10s]
[skip or 10 s]

Three reference slides follow. Numbers on the slides come from paper abstracts or computed configs. Anything I could not confirm is marked unverified.

## Slide 33 — References (2 of 3)

[~10s]
[skip or 10 s]

Eviction papers, framework docs, Mooncake, DistServe and Splitwise.

## Slide 34 — References (3 of 3)

[~10s]
[skip or 10 s]

Thank you. Questions are welcome, and I can open any of these links.
