---
title: "KV cache and paged attention"
description: "Why one Qwen3-4B token costs 72 KiB of GPU memory, how paged attention packs about 200,000 of them onto one L4, and what a bigger cache did and did not change."
pubDatetime: 2026-10-25T00:00:00Z
kind: concept
series: concepts
part: 1
project: llm-serving-bench
tags: [kv-cache, paged-attention, prefix-cache, offload, l4, sglang, vllm]
status: draft
---

## 1. One request, in bytes

Take one request of the mean size in our workload: 2,004 prompt tokens and 96 answer tokens, 2,100 tokens in all. We serve it with Qwen3-4B on one NVIDIA L4, a 24 GB GPU. While the request runs, the GPU keeps a key vector and a value vector for every token, in every layer, for every KV head. That store is the **KV cache**. This post works out how big it is, how engines lay it out in memory, and what changed in our runs when we gave it more room.

### 1.1 Bytes per token

Qwen3-4B has 36 layers, 8 KV heads and a head dimension of 128. The factor 2 counts keys and values. The repo keeps the inputs next to the number:

`config/kv_reuse.yaml:4`

```yaml
kv_bytes_per_token: 73728  # Qwen3-4B FP8 KV: 2 (K, V) x 36 layers x 8 KV heads x 128 dims x 1 byte = 72 KiB
```

The paper model computes the same product for any model and dtype:

`src/predict/domain/model_spec.py:55`

```python
    def kv_bytes_per_token(self) -> float:
        """K and V for every layer and KV head: 2 × layers × kv_heads × head_dim × bytes."""
        return 2 * self.layers * self.kv_heads * self.head_dim * self.kv_bytes
```

Both values below are computed from the model config. Neither is a measurement.

```
 bf16 cache (2 bytes per element)
   2 x 36 x 8 x 128 x 2 = 147,456 bytes = 144 KiB per token   (computed)
 FP8 cache (1 byte per element)
   2 x 36 x 8 x 128 x 1 =  73,728 bytes =  72 KiB per token   (computed)
```
<!-- calc: 2 * 36 * 8 * 128 * 2 / 1024 = 144 -->
<!-- calc: 2 * 36 * 8 * 128 * 1 / 1024 = 72 -->

Note 20 uses the 72 KiB figure, because every run there used an FP8 cache. For our request of 2,100 tokens the cache ends at 2,100 x 73,728 bytes, about 155 MB in FP8 and 310 MB in bf16 (computed, report Chapter 2). The prefill writes most of it at once: 2,004 tokens of cache in a measured 0.395 s. After that, each decode step adds one token's 72 KiB, which is 0.05 % of what the prompt created. <!-- src: report/chapters/02-background.tex -->

### 1.2 How many tokens fit on one L4

The engine takes what the weights and its working memory leave and turns the rest into a **KV pool**, a fixed number of token slots. The server logs give that number directly, so the token counts below are measured.

| setup on 1 x L4 (SGLang) | weights | KV pool, tokens | source |
|---|---|---|---|
| bf16 weights, bf16 cache | 7.71 GB | 52,311 | report Ch. 5 <!-- src: report/chapters/05-single-gpu-optimisation.tex --> |
| FP8 weights, bf16 cache | 4.30 GB | 77,171 | report Ch. 5 |
| FP8 weights, FP8 cache | FP8, as above | 154,343 | report Ch. 5, note 20 |
| final config (FP8, chunk 256), run 24a | 4.0 GB (modelled) | 200,067 | note 32 |
<!-- src: report/chapters/05-single-gpu-optimisation.tex, report/chapters/04-performance-model.tex -->

FP8 weights freed about 3.4 GB, and the pool grew by about 25,000 tokens. <!-- calc: 7.71 - 4.30 = 3.4 --> Halving the bytes per token then nearly doubled it: 154,343 tokens, 2.95 times the bf16 pool. The final configuration's pool is 200,067 x 73,728 bytes, or 14.8 GB of the 24 GB card (computed from the logged count). Report Chapter 7 attributes the gap between 154,343 and the final pool to the default chunk size of the earlier run. <!-- src: report/chapters/05-single-gpu-optimisation.tex, report/chapters/04-performance-model.tex -->

Divide the pool by our request and we get 200,067 / 2,100 = 95 requests of the mean size held at once (computed). <!-- calc: 200067 / 2100 = 95 --> We come back to whether 95 was ever the limit in Section 4.

## 2. Why the cache exists at all

Attention at step t compares the new token's query with the keys of all earlier tokens and mixes their values. Without a cache, every decode step would recompute keys and values for the whole prompt again. With one, a decode step computes K and V for one new token and reads the rest from memory. On our L4 a decode step took a measured 21.6 ms, and the prefill of the mean prompt took 0.395 s, about 18 decode steps' worth of time. <!-- src: report/chapters/02-background.tex --> <!-- calc: 0.395 / 0.0216 = 18 -->

The price is memory, and also bandwidth: every decode step reads the cache of every running request as well as the weights. Note 21 puts the single-stream ceiling at about 75 tokens per second from the 4 GB of FP8 weights over 300 GB/s, and measured 43 to 46 tokens per second; it names KV reads and kernel overhead as the rest. So the cache sets two limits: how many requests fit, and how slow each step gets as contexts grow.

## 3. Paged attention

### 3.1 The problem with one slot per request

Before paged attention, engines gave each request one contiguous slot sized for the longest answer it might produce. Report Chapter 2 works one example with an assumed slot of 8,192 tokens. Our request of 2,100 tokens leaves (8,192 - 2,100) / 8,192 = 74 % of its slot reserved and unused. That space cannot go to another request, and gaps between slots of different sizes are lost too. <!-- src: report/chapters/02-background.tex -->

```
 contiguous slots (each sized for the longest possible answer)

 GPU memory  |AAAAA...............|BBB.................| gap |CC....
              ^used ^reserved,     ^used                 ^ too small
                     unused                                for anyone
```

### 3.2 Blocks and a block table

PagedAttention (Kwon et al., arXiv 2309.06180, the source note 41 names) borrows the virtual-memory idea from operating systems. The pool is cut into small fixed-size blocks. Each request owns a **block table** that maps its logical blocks, in order, to physical blocks anywhere in the pool. The attention kernel reads the cache through that table. A request takes a new block only when it crosses a block boundary, so the waste per request is at most the unused tail of its last block.

```
 physical pool   [P0][P1][P2][P3][P4][P5][P6][P7][P8] ...

 request A       logical:  0    1    2
 block table A   physical: P0   P5   P2

 request B       logical:  0    1
 block table B   physical: P0   P7        <- P0 holds the prefix A and B
                                             share; it is stored once
```

The default block size in vLLM is 16 tokens; note 41 confirmed it in the vLLM v0.32.0 source. With that size our request needs ceil(2,100 / 16) = 132 blocks, 2,112 slots, and leaves 12 slots empty, or 0.6 % (computed in report Chapter 2). The paper reports 2 to 4 times the throughput of FasterTransformer and Orca at the same latency, on its own hardware and models (note 41 reads this from the abstract); we did not reproduce that comparison. <!-- src: report/chapters/02-background.tex -->

### 3.3 Sharing a prefix

The last row of the diagram matters as much as the packing. Once KV lives in blocks with a table in front, two requests that start with the same tokens can point at the same physical block. Note 41 describes how the engines find such a block: vLLM and TensorRT-LLM key each block by a hash of all the tokens before it, while SGLang keeps a token-level radix tree. Same prefix, same key, and the engine skips the prefill for that part. vLLM caches only full blocks, so a shared prefix of 20 tokens with 16-token blocks reuses one block (our example).

In our workload, almost all reuse is a user's own history. Every chat turn re-sends the whole conversation, so 48 to 59 % of prompt tokens repeat that session's earlier tokens, and only 0.2 to 1.0 % come from other sessions (note 20, §1). Freed blocks stay in the pool until the engine needs the space, so a returning user can hit them.

## 4. What this meant on our L4

### 4.1 The pool was never the limit

Note 32 read the server log of run 24a at 225 users, the capacity edge of the final configuration: at most 9 requests running, and peak KV usage of 11 % of the pool, about 22,000 tokens. At that load standard attainment was 0.906 ± 0.017 over 3 seeds (SLO table), and the pool of 95 mean requests was mostly empty. Note 32's reading is that prefill compute is the limit on 1 x L4. The paged pool did its job; it just was not where the time went.

One counter-example shows what happens when the pool is small. When we co-hosted three models on one L4, the LLM's pool shrank to about 28,800 tokens, and SGLang logged 98 % of it in use with up to 11 requests queued (note 26, report Chapter 8). Standard attainment fell to 0.508 ± 0.028 over 3 seeds. That run could not separate KV pressure from GPU time taken by the vision model. <!-- src: report/chapters/08-serving-system.tex -->

### 4.2 The prefix cache helped even at a low hit rate

In session 4 (U = 498, 10 minutes, one seed each) we ran SGLang's radix cache on and off. With the cache on, 14.9 % of prompt tokens were hits, and standard attainment rose from 0.69 to 0.78, which note 07 records as +9 points. The hit rate was low because the pool forgets fast. Note 20's simulation finds that at U 260 the pool holds 2 to 4 minutes of new KV traffic (841 tokens per second), while a user's think time has a median of 116 s and a mean of 351 s. Many histories are evicted before their owner returns.

### 4.3 Offload to host RAM: hits up, SLO mostly flat

If the GPU pool forgets too fast, one fix is a second tier: copy evicted blocks to host RAM and copy them back on a hit. Note 20 simulated this before any GPU time and found a ratio rule. A host pool helps only when it is several times the GPU pool. The first test broke that rule: an 8 GB host pool holds 108,506 tokens, 0.54 times the GPU pool of that run, and it gave a 14.6 % hit against 14.9 % without it. <!-- src: report/chapters/07-kv-cache-frameworks-offloading.tex -->

The 64 GB host pool is 4.34 times the GPU pool. SGLang's log for run 29b reads "Allocating kv hierarchical KV host pool: 868056 tokens, 64.00 GB host memory". That count agrees with the computed 72 KiB: 64 x 10^9 / 73,728 = 868,056 tokens. <!-- calc: 64 * 10**9 / 73728 = 868056 --> <!-- src: report/chapters/07-kv-cache-frameworks-offloading.tex -->

We then ran two engines, each with and without a 64 GB host tier, on one L4 with an FP8 cache, a 20-minute warm-up and a 10-minute window, one seed per cell. The two engines differ, and so do their baselines at U = 520, so compare each row with its own baseline only.

| engine, U | prefix hit | standard | strict | source |
|---|---|---|---|---|
| SGLang HiCache, U = 260 | 23.1 % -> 34.6 % | 0.914 -> 0.927 | - | Step 158 |
| SGLang HiCache, U = 520 | 16.0 % -> 29.2 % | 0.582 -> 0.770 | - | Step 158 |
| vLLM offload, U = 320 | 0.233 -> 0.348 | 0.904 -> 0.915 | 0.575 -> 0.603 | Step 169 |
| vLLM offload, U = 520 | 0.162 -> 0.289 | 0.783 -> 0.799 | 0.294 -> 0.304 | Step 170 |

The hit rate moved in every row, by 11.5 to 13.2 points. Note 20 had predicted 23 -> 36 % and 16 % less prefill work for the SGLang case; the measured values at U = 260 were 23.1 -> 34.6 % and 15 % less (prefill busy 0.210 -> 0.179), so the prediction held.

Attainment is the part that did not move reliably. On vLLM every change sits inside the 0.02 to 0.05 noise band of one L4 run, and Step 170 makes no pass claim. On SGLang, standard attainment at U = 520 jumped by 0.19 with one seed; Step 158 asks for 3 seeds before that gain becomes a headline. Step 170's reading is that the prefill saved is small next to queueing at this load. Note 20 adds a structural reason: at U 520, 45 % of the prompts of 3,000 tokens or more are first turns (mostly rag and code), and no cache of any size can serve a first turn.

## 5. Limits

- Bytes per token (144 KiB and 72 KiB) are computed from the model config, not read from an engine. The 64 GB host-pool count agrees with 72 KiB; on the GPU side we only have the 14.8 GB computed from the logged token count.
- Every offload number comes from one seed per cell. The SGLang gain at U = 520 is unconfirmed.
- The SGLang and vLLM offload runs used different engines, versions and baselines, so the table does not rank them.
- The hit rates depend on our synthetic generator: no shared system prompt, no shared RAG documents, random corpus offsets (note 20, §6). A workload with a long shared system prompt would see more cross-user hits.
- We did not profile the attention kernels. What we say about blocks and block tables comes from the PagedAttention paper and the framework docs as read in note 41.
- The waste figure of 74 % uses an assumed slot of 8,192 tokens, an example rather than any engine's setting.

## 6. Reproduce

Bytes per token and the pool arithmetic, on a laptop:

```bash
python -c "print(2*36*8*128*2, 2*36*8*128*1)"        # 147456 73728
python -c "print(200067/2100, 64e9/73728, 8e9/73728)"  # 95.3, 868055.6, 108506.9
make predict ARGS="--model qwen3-4b-fp8 --kv-dtype fp8"
```

The offload simulation of note 20 (CPU only, about 11 minutes on 10 cores):

```bash
make kv-reuse
```

GPU runs, all on one L4: sessions 29a and 29b (SGLang radix against HiCache 64 GB, about 3.5 USD estimated), 32a and 32b, 33a and 33b (vLLM offload, about 2 USD per pair, estimated). Plans and the runbook are in `docs/ops/plans/hicache-offload.md`.

## 7. Sources

- CHANGELOG Step 158 (HiCache 64 GB), Step 169 and Step 170 (vLLM offload at U = 320 and 520).
- `docs/notes/07` §4 (radix cache on and off, HiCache 8 GB), `docs/notes/20` (reuse structure, offload simulation), `docs/notes/21` (single-stream ceiling), `docs/notes/26` (three models on one L4), `docs/notes/32` §4 (pool and usage of run 24a), `docs/notes/41` §1, §3.1 (paged blocks, prefix keys, vLLM block size).
- Report Chapters 2, 4, 5, 7 and 8 (`report/chapters/`).
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", https://arxiv.org/abs/2309.06180.
- Code: `config/kv_reuse.yaml:4`, `src/predict/domain/model_spec.py:55`.
- Runs: `results/runs/20261014-2347_session24a_one-l4-edge-seeds`, `results/runs/20261009-1254_session4_quant-cache`, `20261023-1225_session29a_one-l4-hicache-radix`, `20261023-1225_session29b_one-l4-hicache-64`; sessions 32a, 32b, 33a, 33b on the outputs repository.

> **Học nhanh**
>
> - Mỗi token của Qwen3-4B cần 72 KiB KV khi lưu FP8, 144 KiB khi lưu bf16 (số tính từ cấu hình, không đo).
> - Một L4 giữ được khoảng 200,067 token KV, tức khoảng 95 yêu cầu cỡ trung bình 2,100 token.
> - Cấp ô liền khối 8,192 token cho yêu cầu 2,100 token thì bỏ phí 74 %; chia khối 16 token chỉ phí 0.6 %.
> - Ở 225 users, server chỉ dùng 11 % pool KV: giới hạn là prefill, không phải bộ nhớ.
> - Prefix cache chỉ trúng 14.9 % nhưng vẫn tăng standard từ 0.69 lên 0.78.
> - Offload 64 GB sang RAM host tăng tỷ lệ trúng khoảng 12 điểm, nhưng SLO của vLLM vẫn nằm trong nhiễu.

Written with Claude Code. Numbers checked against the runs under Sources.
