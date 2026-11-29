---
marp: true
theme: momos
title: Seminar slides, KV cache management
paginate: true
size: 16:9
# Seminar deck: KV Cache Management Techniques for Efficient LLM Inference (Big Data, HCMUT).
# Separate from the mini-project deck; the serving endpoint is excluded. Layouts: docs/slides/README.md.
# Figures: docs/slides/figures/make_seminar_figures.py (run with .venv/bin/python). `make slides-todo` lists what is left.
# Rule: paper results are written as "paper reports X on model Y"; every UNVERIFIED mark stays on the slide or in its note.
# Picture slides: one figure.hero + a band; detail lives in the note. Paper figures: figures/web/ (SOURCES.md there).
style: |
  section:has(figure.hero) { gap: 20px; }
  figure.hero { align-items: center; min-height: 0; }
  figure.hero img { width: auto; height: auto; max-width: 100%; max-height: 600px; min-height: 0; }
  figure.hero figcaption { text-align: center; }
  p.take { font-size: 28px; line-height: 1.4; color: var(--ink); text-align: center; }
---

<!-- _class: cover -->
<!-- _paginate: false -->

###### Seminar · Big Data

# KV Cache Management Techniques for Efficient LLM Inference

## How engines store, shrink, reuse, move and protect the KV cache, with measurements on one NVIDIA L4

Nguyễn Đắc Hoàng Phú · 2670352 · Big Data course, HCMUT · 11/12/2026

<!--
Welcome. This seminar is about one data structure, the KV cache, and the many techniques that exist to manage it. Every user of a language model keeps a KV cache on the GPU, and it is the main thing that limits how many users one GPU can serve. I will go through the techniques in four groups: make the cache smaller per token, keep fewer tokens, reuse and tier it, and move or route it. For each technique I say what it is, show the key mechanism in one picture or table, give what the papers report, and name the trade-off. Near the end I show three kinds of evidence: theory from papers, our own measurements on L4 GPUs, and negative results where a technique did not work for us. The serving endpoint of our mini-project is not part of this talk.
-->

---

###### Motivation

# Why the KV cache matters

<div class="cols fixed gap-md" style="--left:600px">
<div class="col">

For every token and every layer the model stores a **Key** and a **Value**, so it never recomputes the past.

- **Prefill** reads the whole prompt at once (compute-bound) and fills the cache
- **Decode** adds one token per step and re-reads the whole cache (memory-bound)
- The cache grows with context length and with the number of users

</div>
<figure>
<img src="figures/fig_kv_growth.png" alt="Three rows of token cells: after prefill eight prompt tokens, after decode step 1 nine cells, after decode step 4 twelve cells" width="1000" height="463">
<figcaption>One K V entry per token and layer: prefill fills it, decode appends</figcaption>
</figure>
</div>

> The size of the KV pool decides how many requests fit next to each other

<!--
Here is the basic picture. When a request arrives, prefill runs the whole prompt through the model in one pass. That pass is compute-bound, and it writes a Key and a Value vector for every prompt token in every layer. Then decode starts: each step produces one new token, appends one more entry to the cache, and has to read all earlier entries again, so decode is limited by memory bandwidth. The cache therefore grows with the context and is multiplied by the number of active users. On a 24 GB card the weights of a small model take only a few gigabytes, and the rest is the KV pool, so the size of that pool decides how many requests can run together. Every technique in this talk changes one factor of that product.
-->

---

###### Motivation

# KV bytes per token

<div class="cols fixed gap-md" style="--left:560px">
<div class="col">

`bytes = 2 x layers x kv_heads x head_dim x bytes per element`

<div class="stat">
<p class="label">Our model, per token</p>
<p class="fig">144 / 72 KiB</p>
<p class="reading">Qwen3-4B bf16 / FP8 KV: 36 layers, 8 KV heads, head dim 128. One L4 holds 199,770 tokens of FP8 KV (SGLang log, note 20)</p>
</div>

</div>
<figure>
<img src="figures/fig_kv_bytes.png" alt="Bar chart of KiB of KV cache per token for four models in bf16 and FP8" width="1080" height="612">
<figcaption>Computed from model configs: Qwen3-4B, Qwen3-30B-A3B (notes 05, 12), Mistral-7B and Qwen3-32B (Hugging Face config.json, note 41)</figcaption>
</figure>
</div>

<!--
The size of the cache per token follows one formula: two, for Key and Value, times the number of layers, times the number of KV heads, times the head dimension, times the bytes per element. For our model Qwen3-4B that is 36 layers, 8 KV heads and head dimension 128, which gives 144 KiB per token in bf16 and 72 KiB with an FP8 cache. The chart shows the same computation for three other models from their published configuration files: Qwen3-30B-A3B with only 4 KV heads, Mistral-7B and Qwen3-32B. All bars halve with FP8. In our SGLang runs one L4 has room for 199,770 tokens of FP8 cache, so a few thousand-token conversations already fill it. This number is why the rest of the talk exists.
-->

---

###### Overview

# Four ways to cut the cost of the KV cache

<div class="cards">
<div class="card blue">

### Smaller per token

GQA, MQA, MLA, FP8 and INT4 caches, KIVI, hybrid and linear attention

</div>
<div class="card sage">

### Fewer tokens

Sliding window, StreamingLLM, H2O, SnapKV, MagicPIG

</div>
<div class="card cream">

### Reuse and tiers

PagedAttention, radix and prefix caching, offload to host, disk and remote stores

</div>
<div class="card red">

### Move and protect

Prefill/decode transfer, KV-aware routing, multimodal KV, side channels

</div>
</div>

<div class="pills">
<span>Theory from papers</span>
<span>Our own measurements</span>
<span class="hl">Negative results</span>
</div>

<style scoped>.card p{font-size:30px}.card h3{font-size:36px}.pills span{font-size:28px}.cards .card{min-height:430px}</style>

<!--
This is the map for the next half hour. The first group makes the cache smaller per token: fewer KV heads or a shared latent, lower precision, or layers that keep a fixed-size state instead of a cache. The second group keeps fewer tokens: a sliding window, or smart eviction like StreamingLLM, H2O and SnapKV, or MagicPIG, which keeps everything but reads only a sample. The third group is about reuse and where the cache lives: paged blocks, prefix caching, and offload to host memory, disk and remote stores. The fourth group is about moving the cache between GPUs, routing requests to where the cache already is, images and video, and the security of shared caches. Throughout, I separate three kinds of evidence: what papers report, what we measured on L4 GPUs, and what failed for us.
-->

---

###### Memory layout

# PagedAttention

<div class="cols fixed gap-md" style="--left:560px">
<div class="col">

- **Problem:** one contiguous slab per request, sized for the longest answer, wastes memory and fragments it
- **Idea:** fixed-size blocks anywhere in the pool, plus a block table (logical to physical), like OS pages
- **Paper reports** (vLLM, SOSP 2023): near-zero waste of KV memory, 2 to 4 times the throughput of FasterTransformer and Orca at the same latency
- **Trade-off:** the attention kernel reads through the table; block size is a knob (TensorRT-LLM sets it at engine creation, power of 2)

</div>
<figure>
<img src="figures/fig_paged.png" alt="Top: contiguous slabs with unused reserved cells. Bottom: a block table mapping logical blocks of request A to physical blocks in a pool" width="1060" height="513">
<figcaption>Illustration, no data: contiguous slabs against blocks and a block table</figcaption>
</figure>
</div>

<!--
PagedAttention is the memory layout used by vLLM and copied by every other engine in this talk. Before it, each request got one contiguous slab sized for the longest possible answer. Most of that slab stays empty, and the gaps between slabs cannot be used. The fix is borrowed from operating systems: cut the pool into fixed-size blocks, give each request a block table that maps its logical blocks to any free physical blocks, and allocate a new block only when the request needs one. The vLLM paper, at SOSP 2023, reports near-zero waste and two to four times the throughput of FasterTransformer and Orca at the same latency. The price is that the attention kernel must follow the table, and the block size becomes a tuning knob. In TensorRT-LLM the block size is a power of two fixed when the engine is created.
-->

---

###### Reuse

# RadixAttention and prefix caching

<div class="cols fixed gap-md" style="--left:640px">
<div class="col">

- **SGLang** keeps a radix tree of token sequences; values are KV tensors; LRU eviction from the leaves
- **vLLM** hashes full blocks: parent hash + block tokens + extras (LoRA id, image hash, cache salt); LRU free queue
- **Papers report:** SGLang up to 5x throughput (blog, A10G, Llama-7B and Mixtral-8x7B), up to 6.4x in the arXiv abstract
- **Ours:** L4 +9 points standard SLO at a 14.9 % hit (1 seed); L40S +2 to 4 points at 12 to 13 % (3 seeds, SGLang and vLLM)

</div>
<figure>
<img src="figures/fig_radix.png" alt="Radix tree: root, system prompt, documents X and Y and a chat, then questions; the path of a new request is dashed" width="960" height="507">
<figcaption>Illustration, no data: a new request hits two nodes and prefills only its question</figcaption>
</figure>
</div>

> Reuse needs an identical prefix: change one early token and every later block misses

<!--
Prefix caching removes work instead of memory. If two requests start with the same tokens, the second does not need to prefill them again. SGLang stores prompts in a radix tree: each node is a run of tokens with its KV tensors, and a new request walks down the tree as far as it matches. vLLM does the same with hashed blocks, where each hash covers the parent hash, the tokens of the block and extra keys such as a LoRA id, an image hash or a cache salt. Only full blocks are cached, and both engines evict least recently used entries first. The SGLang blog reports up to five times the throughput on an A10G, and the paper abstract reports up to 6.4 times across several tasks. On our own workload the gain was smaller but real: nine points on one L4 with one seed, and two to four points on an L40S with three seeds in both SGLang and vLLM, which I show on the evidence slides. The limit is that the prefix must be identical.
-->

---

###### Fewer KV heads

# GQA, MQA, MLA

<figure class="hero">
<img src="figures/web/deepseek-v2-mla.png" alt="Four panels: MHA caches keys and values for every head, GQA one per group, MQA one for all heads, MLA one compressed latent that is projected back to keys and values" width="1910" height="501">
<figcaption>Figure: DeepSeek-AI, DeepSeek-V2 (arXiv 2024), Fig. 3. Hatched = cached during inference</figcaption>
</figure>

<p class="take">DeepSeek-V3: 68.6 KiB per token with MLA, against 4,880 KiB if every head were cached (computed)</p>

> The saving is fixed when the model is trained: serving can only pick a model that has it

<!--
The cheapest way to shrink the cache is to store fewer Keys and Values. The picture, from the DeepSeek-V2 paper, shows all four layouts; hatched vectors are what stays in the cache. Multi-head attention gives every query head its own K and V. Multi-query attention, from Shazeer in 2019, shares one K and V across all heads, which makes decoding much faster at the price of minor quality loss. Grouped-query attention, from Ainslie and colleagues at EMNLP 2023, is the middle way: a few groups, and the paper reports quality close to multi-head attention with speed comparable to multi-query. Almost every current open model uses it, including the Qwen3 models we serve. Multi-head latent attention, from DeepSeek-V2, stores one shared latent per token instead of separate keys and values. The paper reports a 93.3 percent smaller cache than DeepSeek 67B and 5.76 times the generation throughput. From the DeepSeek-V3 config I computed 68.6 KiB per token against 4,880 KiB if all heads were cached. All of this is decided at training time.

Detail moved from the slide (not spoken): KV per token: MHA 2 x L x H x d x b, every query head has its own K and V. MQA (Shazeer, 2019): one K and V shared by all heads, 1/H of MHA; much faster decoding, only minor quality loss; uptraining from MHA takes 5 % of pre-training compute (GQA paper). GQA (Ainslie et al., EMNLP 2023): G groups, 1 < G < H, G/H of MHA; uptrained GQA reaches quality close to MHA with speed comparable to MQA. MLA (DeepSeek-V2, 2024): one shared latent, L x (kv_lora_rank + rope dim) x b; KV cache -93.3 % against DeepSeek 67B, 5.76x generation throughput. DeepSeek-V3: 68.6 against 4,880 KiB is about 71x.
-->

---

###### Fewer tokens

# Sliding window

<figure class="hero">
<img src="figures/web/mistral-swa.png" alt="Left: causal mask of vanilla attention. Middle: sliding-window mask, each token sees only the last W tokens. Right: stacked layers widen the effective context" width="1648" height="631">
<figcaption>Figure: Jiang et al., Mistral 7B (arXiv 2023), Fig. 1 (here W = 3), CC BY 4.0</figcaption>
</figure>

<p class="take">Mistral 7B: at most 512 MiB per sequence; Gemma 3 27B at 128k: about 11.2 GB against 66.6 GB (computed)</p>

> The cache is capped at W tokens per layer; local layers forget what falls outside the window

<!--
A sliding window caps the cache instead of shrinking each entry. A layer with a window of W tokens only attends to the last W tokens, so its cache never grows beyond W times the bytes per token. Mistral 7B uses a window of 4,096 together with grouped-query attention, so from its configuration the cap is 512 MiB per sequence. Gemma 3 mixes five local layers with a window of 1,024 and one global layer; the technical report says this ratio was chosen to reduce the KV memory that explodes with long context. My computation for the 27B model at 128 thousand tokens gives about 11 GB against 67 GB with all-global layers, and the ten global layers (layers 5, 11, up to 59) follow from the Hugging Face configuration rule that every sixth layer is global. The cost is that local layers forget distant tokens; only the global layers see everything. Engines support this per layer, and vLLM notes that sliding-window layers are more sensitive to FP8. The picture is from the Mistral paper: the middle mask shows the window, and the right panel shows that stacked layers still pass information further back, W tokens per layer.

Detail moved from the slide (not spoken): a layer attends only to the last W tokens, so its KV per sequence is capped at W x bytes per token. Mistral 7B: window 4,096 with GQA (8 KV heads, 128 KiB per token), at most 4,096 x 128 KiB = 512 MiB per sequence (computed from its config). Gemma 3: 5 local layers (window 1,024) for 1 global; the report says this cuts the KV cache that explodes with long context; 27B at 128k tokens about 11.2 GB against 66.6 GB all-global (computed; 10 global layers, read from the HF config rule). What it forgets: tokens outside the window in the local layers; only the global layers still see the whole text. In engines: TensorRT-LLM takes a per-layer max_attention_window list; vLLM warns that sliding-window layers are more sensitive to an FP8 cache (skip-layers flag).
-->

---

###### Other architectures

# Hybrid and linear attention

<figure class="hero">
<img src="figures/fig_hybrid.png" alt="A strip of 48 layers, every fourth full attention; below, a schematic: attention KV grows with tokens while the linear layers keep a flat, fixed state" width="3060" height="1167">
<figcaption>Layout and sizes computed from the Qwen3-Next config; curves schematic, not to scale</figcaption>
</figure>

> Open: a fixed state is not per token, so prefix caching needs state snapshots (UNVERIFIED)

<!--
The most radical change is to remove the per-token cache from most layers. A linear-attention or state-space layer keeps a fixed-size state per sequence, no matter how long the text is. Qwen3-Next mixes 12 full-attention layers with 36 Gated DeltaNet layers, one attention layer in every four. From its config I computed 24 KiB per token for the attention layers plus a fixed state of about 38 megabytes per sequence in bf16; the state data type is unverified, it could be fp32 and twice as large. Jamba interleaves Transformer and Mamba layers and reports a small memory footprint and 256K context on one 80 GB GPU. Mamba reports five times the throughput of Transformers. The serving catch is that a fixed state cannot be split into prefix blocks, so prefix caching needs snapshots; I did not research that, so it is marked as open.

Detail moved from the slide (not spoken): Qwen3-Next-80B-A3B, 48 layers, 12 attention and 36 Gated DeltaNet (1 in 4); 24 KiB per token (computed from config); fixed state about 38 MB bf16 per sequence (computed; state dtype UNVERIFIED). Jamba (2024): Transformer and Mamba layers interleaved, with MoE; paper: small memory footprint, 256K context, fits one 80 GB GPU; fixed state not given in the abstract. Mamba (Gu and Dao, 2023): selective state-space layers, no attention, no KV per token; paper: 5x the throughput of Transformers. Gated DeltaNet (ICLR 2025) is the linear layer behind Qwen3-Next: gating erases memory, the delta rule updates it. Open: prefix caching needs state snapshots at block boundaries (not researched, UNVERIFIED); vLLM says its offload is not optimised for hybrid models.
-->

---

###### Other architectures

# Architectures compared: KV bytes per token

<figure>
<img src="figures/fig_kv_arch.png" alt="Horizontal log-scale bars of KiB per token: DeepSeek-V3 as MHA 4880, Qwen3-32B 256, Mistral-7B 128, Gemma 3 27B 80, DeepSeek-V3 MLA 68.6, Qwen3-Next 24" width="1300" height="537">
<figcaption>bf16, computed from config.json (note 41 section 5.2). The MHA bar is our hypothetical comparison. * Gemma 3: 10 global layers (62 // 6, rule read in the HF config class); Qwen3-Next also keeps a fixed state per sequence</figcaption>
</figure>

> Models differ in size: read the shapes, not the ranking

<!--
This chart puts the architectures on one log scale. The hatched bar is a hypothetical: DeepSeek-V3 if every head were cached, which is our own comparison and not a published number. Qwen3-32B with grouped-query attention needs 256 KiB per token, Mistral-7B 128 KiB before its window cap. Gemma 3 27B needs 80 KiB per token beyond the window, with the ten global layers that the Hugging Face configuration rule gives. DeepSeek-V3 with latent attention needs 68.6 KiB, and Qwen3-Next, with one attention layer in four and two KV heads, needs 24 KiB plus a fixed state. Please read the shapes and not a ranking: these models have very different parameter counts and quality. The message is that the architecture decides the order of magnitude of the cache.
-->

---

###### Smaller numbers

# FP8, INT4, KIVI

<figure class="hero">
<img src="figures/fig_quant.png" alt="Left: Qwen3-4B KV per token 144 KiB in bf16, 72 KiB in FP8. Middle: KIVI quantises keys per channel and values per token. Right: our L40S run, standard share with FP8 against bf16 KV at 1,350 and 1,700 users" width="2414" height="1204">
<figcaption>Bytes computed from the config; KIVI sketch after the paper (ICML 2024); right: ours, 1 x L40S, 1 seed</figcaption>
</figure>

> Ours: FP8 about doubles the users of bf16 (L4); the weights carry most of it

<!--
Quantising the cache is the second way to make every entry smaller. FP8 is the practical default: it halves the bytes and needs no retraining. In vLLM the plain fp8 setting uses scales of one, and per-head scales need a calibration step. TensorRT-LLM supports an FP8 cache on Hopper, Ada and Ampere. KIVI pushes to two bits. Its key finding is that keys should be quantised per channel and values per token. The paper reports 2.6 times lower peak memory including weights, batches up to four times larger and 2.35 to 3.47 times the throughput on Llama, Falcon and Mistral. In our own sessions the INT4 test was about the weights, not the cache, and it cost five to eleven percent perplexity. FP8 for weights and cache gave about twice the users of bf16 with almost the same accuracy. On one L40S we then separated the two, with one seed. With FP8 weights, a bf16 cache instead of FP8 halves the pool, 261 against 521 thousand tokens, but the standard share drops only from 0.958 to 0.945 at 1,350 users; the loss appears near the pool's limit, 0.899 against 0.803 at 1,700. With bf16 weights the share falls to 0.75 and lower whatever the cache. So the weights carry most of the gain, and an FP8 cache pays when the cache is what runs out. An NVFP4 cache is Blackwell-only, so SGLang refused it on the L4.

Detail moved from the slide (not spoken): FP8 KV (vLLM, TensorRT-LLM, SGLang): K and V stored in 8 bits, scales per tensor or per head; bytes halve; vLLM default fp8 uses scales 1.0, per-head scales need calibration; FP8 KV runs on Hopper, Ada, Ampere (TensorRT-LLM docs). KIVI (ICML 2024): 2-bit K per channel, V per token, no tuning; paper: peak memory 2.6x lower incl. weights, batch up to 4x, 2.35x to 3.47x throughput (Llama, Falcon, Mistral). INT4 in our run: the weights, not the KV (KV stayed FP8); ours: perplexity +5 to 11 %, accuracy -1 point; slower than FP8 at 16 or more requests. Split on one L40S (1 seed): standard 0.958 vs 0.945 at U 1,350, 0.899 vs 0.803 at 1,700 (FP8 vs bf16 KV, FP8 weights). NVFP4 KV needs Blackwell: SGLang refused it on our L4 (note 07 section 5).
-->

---

###### Eviction

# StreamingLLM

<div class="cards">
<div class="card blue">

### Keeps

The first few tokens (attention sinks) plus a window of the newest tokens; the middle is dropped

</div>
<div class="card sage">

### Paper reports (ICLR 2024)

Stable language modelling up to 4 million tokens on Llama-2, MPT, Falcon, Pythia, with no fine-tuning; up to 22.2x speedup over sliding-window recomputation

</div>
<div class="card red">

### Cannot do

Plain window attention fails once the text outgrows the cache; the sinks fix that, but dropped tokens are gone, so it is not a longer memory

</div>
</div>

<div class="pills">
<span>Fixed rule, no scores</span>
<span>Constant cache size</span>
<span class="hl">Streaming chat, not document QA</span>
</div>

<style scoped>.card p{font-size:30px}.card h3{font-size:34px}.pills span{font-size:26px}.cards .card{min-height:470px}</style>

<!--
StreamingLLM starts from an observation: when a window of recent tokens is used and the first tokens fall out, the model breaks, because it puts strong attention on the very first tokens even if they carry little meaning. The authors call these tokens attention sinks. Keeping the Keys and Values of a few initial tokens plus a window of the newest ones restores stable behaviour. The paper, at ICLR 2024, reports stable language modelling up to four million tokens on Llama-2, MPT, Falcon and Pythia without fine-tuning, and up to 22.2 times faster than the sliding-window baseline that recomputes. The limitation is by design: tokens that left the window are gone, so the method suits endless chat or streaming, not questions about the middle of a long document.
-->

---

###### Eviction

# H2O

<figure class="hero">
<img src="figures/web/h2o-attention-maps.png" alt="Four 10 by 10 attention maps: dynamic sparsity, a strided pattern, a local window, and the local window plus heavy-hitter columns kept by H2O (green)" width="1461" height="385">
<figcaption>Figure: Zhang et al., H2O (NeurIPS 2023), Fig. 1, upper row. Green = heavy hitters kept beside the recent window</figcaption>
</figure>

<p class="take">Keeps the heavy hitters (tokens that get most attention) plus the newest tokens, re-chosen every step</p>

> Paper: up to 29x the throughput of offloading baselines; an evicted token never returns

<!--
H2O keeps a small, changing set of tokens. The authors observe that a handful of tokens, the heavy hitters, receive most of the attention value, and that removing them hurts a lot. H2O keeps the heavy hitters and the most recent tokens inside a fixed budget, and decides again at every decoding step, which they frame as a dynamic submodular problem with a theoretical guarantee. On OPT, LLaMA and GPT-NeoX the paper reports that with 20 percent heavy hitters the throughput on OPT-6.7B and OPT-30B is up to 29 times that of DeepSpeed Zero-Inference and Hugging Face Accelerate, and 3 times FlexGen, and latency is up to 1.9 times lower at the same batch size. Note that these baselines are offloading systems. The cost is that you need the attention scores to rank tokens, and an evicted token never returns. In the picture from the paper, the last map is a local window plus a few green columns: those are the heavy hitters that H2O keeps.

Detail moved from the slide (not spoken): keeps heavy hitters plus the newest tokens under a fixed budget, chosen again at every step; budget set by the user; dynamic submodular view with a guarantee. Paper reports (NeurIPS 2023), with 20 % heavy hitters on OPT-6.7B and OPT-30B: up to 29x, 29x and 3x the throughput of DeepSpeed Zero-Inference, Hugging Face Accelerate and FlexGen; up to 1.9x lower latency at the same batch size. Trade-off: needs attention scores to rank tokens; an evicted token cannot come back; the baselines are offloading systems, not other eviction methods.
-->

---

###### Eviction

# SnapKV

<figure class="hero">
<img src="figures/web/snapkv-workflow.png" alt="SnapKV workflow: the observation window at the end of the prompt votes for important prefix positions per head; these are clustered and kept with the window as the compressed KV" width="1678" height="523">
<figcaption>Figure: Li et al., SnapKV (NeurIPS 2024), Fig. 1, CC BY 4.0</figcaption>
</figure>

<p class="take">The end of the prompt (observation window) picks, per head, which positions to keep, once</p>

> Paper at 16K input: 3.6x faster generation, 8.2x better memory efficiency

<!--
SnapKV is an eviction method for long prompts. Its finding is that each attention head keeps looking at the same prompt features during generation, and that these features can be found early, by looking at an observation window at the end of the prompt. So SnapKV selects the important positions per head once, right after prefill, and keeps only those. It needs no fine-tuning. The paper, at NeurIPS 2024, reports at 16K input tokens a 3.6 times faster generation and 8.2 times better memory efficiency, comparable accuracy on 16 long-sequence datasets, and 380K tokens of context on one A100 80 GB with a negligible drop on needle in a haystack. The trade-off is my reading, not tested: the selection depends on what the end of the prompt attends to, so a prompt whose question is not at the end is riskier.

Detail moved from the slide (not spoken): keeps, for each attention head, the prompt positions that the last tokens of the prompt (an observation window) attend to; chosen once, before decoding; fine-tuning free; one selection per prompt; suits long prompts with short answers. Paper reports (NeurIPS 2024) at 16K input tokens: 3.6x faster generation and 8.2x better memory efficiency; comparable quality on 16 long-sequence datasets; 380K tokens on one A100-80GB with a negligible drop on Needle-in-a-Haystack. Trade-off: it compresses the prompt only; a question placed far from the end is a risk (our reading, not tested).
-->

---

###### Retrieval

# MagicPIG (LSH)

<figure class="hero">
<img src="figures/web/magicpig-partition.png" alt="Left: memory hierarchy, small fast GPU VRAM over PCIe to large slower CPU DRAM. Right: workload partition, model parameters and random projectors on the GPU, KV cache and hash tables on the CPU" width="1850" height="625">
<figcaption>Figure: Chen et al., MagicPIG (arXiv 2024), Fig. 7, CC BY 4.0</figcaption>
</figure>

<p class="take">Keeps every token; samples attention with LSH; the KV cache and hash tables live on the CPU</p>

> Paper: up to 5x decoding throughput; 54 ms per token at 96k context on one RTX 4090

<!--
MagicPIG takes the opposite route from eviction: it keeps every token. The authors show that selecting the top-K tokens by attention score hurts on some tasks, because attention is not always as sparse as expected. They propose sampling instead, with locality-sensitive hashing and theoretical guarantees for the estimate. The system is heterogeneous: the KV cache and the hash tables live in CPU memory, and the CPU computes the sampled attention, so the GPU memory is not the limit. The paper reports up to five times higher decoding throughput on various GPUs, and 54 milliseconds per token for Llama-3.1-8B-Instruct at 96 thousand tokens of context on a single RTX 4090. The trade-off is that the result is approximate and you need a strong CPU and a lot of host memory. The picture from the paper shows the split: the GPU keeps the model and the random projectors, the CPU keeps the KV cache and the hash tables.

Detail moved from the slide (not spoken): premise, attention is not always as sparse as expected, so TopK selection hurts some tasks. Idea: sample the attention with locality-sensitive hashing (LSH) and keep every token; hash tables and attention run on the CPU, where the KV lives. Paper reports (arXiv 2024): up to 5x decoding throughput across various GPU hardware; 54 ms decoding latency per token on one RTX 4090 for Llama-3.1-8B-Instruct at 96k context. Trade-off: approximate output; needs a strong CPU and a lot of host memory.
-->

---

###### Eviction

# Eviction methods side by side

<div class="cols fixed gap-md" style="--left:940px">
<figure>
<img src="figures/fig_eviction.png" alt="Three rows of 24 token cells showing which tokens StreamingLLM, H2O and SnapKV keep" width="940" height="483">
<figcaption>Illustration, no data: kept tokens in colour</figcaption>
</figure>
<div class="tiles" style="grid-template-columns:1fr">
<p class="tile blue">StreamingLLM: fixed rule, no scores, constant size</p>
<p class="tile sage">H2O: scores added up at every decoding step</p>
<p class="tile cream">SnapKV: scores once, from the end of the prompt</p>
<p class="tile red">MagicPIG: drops nothing, reads a sample from CPU</p>
</div>
</div>

> An evicted token is gone for every later question; only MagicPIG keeps the full cache

<!--
Side by side, the methods differ in when and how they choose. StreamingLLM uses a fixed rule: the first tokens and the newest window, so no attention scores are needed and the cache has a constant size. H2O adds up the attention a token receives and re-decides at every step. SnapKV decides once, from the last tokens of the prompt, before decoding starts. The picture is schematic, the positions are illustrative and not from the papers. MagicPIG is the odd one: it drops nothing and keeps the whole cache in CPU memory, reading only a sample of it through hashing. The common risk of the first three is that an evicted token is gone for every later question in the same conversation, which is why they fit long prompts with short answers, or endless streaming, better than multi-turn assistants.
-->

---

###### Tiered storage

# Offload: tiers and who offers them

<div class="cols fixed gap-md" style="--left:1100px">
<figure>
<img src="figures/fig_tiers.png" alt="Four tiers GPU memory, host memory, local disk and remote store with the frameworks that offer each; red arrows down for eviction, grey arrows up for a hit" width="1100" height="623">
<figcaption>From the framework docs (note 41); names only</figcaption>
</figure>
<div class="col-tight">

<div class="card cream">

### Reading rule (note 20)

Offload pays only when the host pool is several times the GPU pool

</div>
<div class="card sage">

### Published gains

On H100-class or cluster hardware, none on an L4 (CHANGELOG Step 155)

</div>

</div>
</div>

<!--
When the GPU pool is full, an engine can throw cold blocks away, or move them to a slower tier and load them back on a hit. The picture shows the four tiers and the names each framework uses: GPU memory, pinned host memory over PCIe, local disk, and a remote shared store. vLLM has an offloading connector, SGLang has HiCache with a host tier and storage backends, TensorRT-LLM has a host cache size, Dynamo has KVBM with four tiers, LMCache is a separate layer with many backends, and Mooncake offers a store across machines. Two rules from our own work frame the next slides. First, our CPU simulation says offload pays only when the host pool is several times the GPU pool. Second, every published gain I found is on H100-class or cluster hardware, and none is on an L4.
-->

---

###### Tiered storage

# Offload in six systems

<figure class="hero">
<img src="figures/fig_offload_six.png" alt="Six cards with the headline gain each system publishes: vLLM, SGLang HiCache, TensorRT-LLM, Dynamo KVBM, LMCache, Mooncake" width="3060" height="1180">
<figcaption>Copied from vendor blogs, docs and papers (references 18 to 23); different metric, model and GPU in each card</figcaption>
</figure>

> Each gain is the authors' own, on H100-class or cluster hardware; none is on an L4

<!--
Here are six systems and what they report. Every number is published by the team behind the system, on a specific GPU and workload, and none is comparable with another. vLLM's offloading connector reports 2 to 22 times lower time-to-first-token on an H100 with Llama-3.1-8B, with the GPU prefix cache switched off, and about 6 percent throughput loss when nothing hits. SGLang HiCache reports up to 6 times throughput on 8-GPU boxes, and its eviction is LRU by default; I read that in the code, because the documentation does not say. TensorRT-LLM reports up to 14 times faster first token on an H100 over PCIe against recompute. Dynamo's KVBM reports 2.2 to 12 times; in version 1.6.0 it is still shipped, but its offload tutorial now lists only LMCache, HiCache and FlexKV, and its eviction is priority first, then least recently used, from the design document. LMCache is a layer outside the engine, evicts least recently used first by default, and CacheBlend and CacheGen are its related papers. Mooncake, the Kimi platform, reports 75 percent more requests under the latency target. None of them is on an L4.

Detail moved from the slide (not spoken): no paper compares with another one. Per system: how it works; eviction; published gain.
vLLM OffloadingConnector: GPU + pinned CPU; optional fs, S3, P2P tiers; cpu_bytes_to_use; LRU (default), ARC; blog: TTFT 2x to 22x lower, throughput up to 9x (Llama-3.1-8B, H100, GPU prefix cache off); about 6 % loss at 0 % hit.
SGLang HiCache: GPU, host, storage L3 (Mooncake, 3FS, NIXL); write-through or write-back; LRU by default (read in the code, v0.5.20; the docs name none); blog: up to 6x throughput, up to 80 % lower TTFT (8-GPU H20 and H800 boxes).
TensorRT-LLM: host_cache_size (off by default); priority 0 to 100 per token range; prioritised LRU; blog: up to 14x TTFT on H100 over PCIe, vs recompute (Llama 3 70B, multi-turn).
Dynamo KVBM: tiers G1 to G4, NIXL moves blocks; priority, then LRU-like (repo design doc, v1.6.0); still shipped in v1.6.0 but not in its offload tutorial; docs (undated page): TTFT 2.2x to 12x vs vLLM GPU prefix cache (Qwen3-8B, H100).
LMCache: layer outside the engine: CPU, SSD, Redis, S3, NIXL; LRU by default (code, v0.5.6); LFU, FIFO, MRU, ARC also exist; CacheBlend: TTFT 2.2x to 3.3x lower; CacheGen: KV 3.5x to 4.3x smaller.
Mooncake: Transfer Engine (RDMA) + Store (DRAM and SSD pool); eviction not read; Kimi: 75 % more requests under SLO; up to 525 % in simulation.
-->

---

###### Transfer

# KV transfer for prefill/decode split

<figure class="hero">
<img src="figures/fig_pd_transfer.png" alt="A prefill GPU sends 211 MiB of FP8 KV per 3,000-token prompt to a decode GPU; below, a fast RDMA link and a slow TCP link with the figures each source gives" width="3060" height="1160">
<figcaption>211 MiB computed (3,000 x 72 KiB); link figures from the Mooncake README and Dynamo docs (anecdotal)</figcaption>
</figure>

> No interference between phases, but the whole cache moves per request: it needs RDMA

<!--
Splitting prefill and decode puts the two phases on different GPUs, so a long prefill can no longer stall everyone's decode steps. The price is that the whole KV cache of every prompt has to travel from the prefill GPU to the decode GPU. DistServe, at OSDI 2024, reports 7.4 times more requests or 12.6 times tighter latency targets, and Splitwise reports 1.4 times throughput at 20 percent lower cost. NIXL and the Mooncake Transfer Engine are the transfer libraries; the Mooncake README reports up to 87 gigabytes per second on four 200-gigabit RoCE links. For our model a 3,000-token prompt is 211 MiB of FP8 cache to move for every request. Dynamo's Kubernetes docs state that disaggregation needs RDMA and quote 98 seconds over TCP against 200 to 500 milliseconds, but give no model or hardware, so treat that as anecdotal.

Detail moved from the slide (not spoken): DistServe (OSDI 2024): prefill and decode on different GPUs, so they never interfere; placement follows cluster bandwidth; paper reports 7.4x more requests or 12.6x tighter SLOs, over 90 % of requests within the limits. Splitwise (arXiv 2023): two phases on separate machines, state sent over cluster links; 1.4x throughput at 20 % lower cost, or 2.35x throughput at the same cost and power. NIXL: point-to-point transfers over UCX, GDS and more. Mooncake Transfer Engine reports up to 87 GB/s on 4 x 200G RoCE, 2.4x TCP (README). What has to move: 211 MiB, the FP8 KV of one 3,000-token prompt of Qwen3-4B (computed: 3,000 x 72 KiB). Dynamo's Kubernetes docs say disaggregation needs RDMA (about 98 s TTFT over TCP against 200 to 500 ms; model and hardware not given, anecdotal).
-->

---

###### Routing

# KV-aware routing

<figure class="hero">
<img src="figures/fig_routing.png" alt="Ours, four routers on 2 x L40S: standard share cache-aware 0.948, by length 0.925, round robin 0.920, sticky 0.910; prefix hit cache-aware 11.6 %, round robin 6.5 %, sticky 11.9 %" width="2860" height="1167">
<figcaption>Ours: 2 x L40S, 2 SGLang replicas, the same request stream for each router, 1 seed (left axis starts at 0.85)</figcaption>
</figure>

> Sticky doubles the hit and still scores lowest: reuse pays only together with balanced queues

<!--
KV-aware routing moves the request to the cache instead of moving the cache to the request. In Dynamo, workers publish which blocks they store or remove, the router keeps a global radix tree of blocks per worker, and it picks the worker with the lowest cost: the uncached prefill blocks scaled by a load factor plus the decode blocks. Dynamo reports three times faster time-to-first-token and two times lower average latency against random routing, on 100 thousand real queries with a 70B model on two H100 nodes. That is vendor data from one workload. Preble, at ICLR 2025, balances reuse against load and reports 1.5 to 14.5 times lower average latency. We measured it on two L40S with two SGLang replicas, the same request stream for four routers, one seed. Sticky routing, which keeps a conversation on one replica, nearly doubles the hit against round robin, 11.9 against 6.5 percent, but has the lowest standard share, 0.910 against 0.920. SGLang's own cache-aware router gets the same hit and keeps the two queues even, and it is best at 0.948. Routing by prompt length is in between, and its long-prompt replica alone falls to 0.70. So reuse only pays together with balance, which matches what Dynamo's router did on two A100 in our earlier run. Gaps of one to three points are inside single-run noise; only the lead of cache-aware is suggestive.

Detail moved from the slide (not spoken): Dynamo router: workers publish stored and removed blocks; a global radix tree maps blocks to workers; cost = uncached prefill blocks x scale + decode blocks, lowest wins. Reports: 3x faster TTFT, 2x lower average latency than random routing (100K real queries, R1-Distill-Llama-70B FP8, 8 workers on 2 H100 nodes; vendor, one workload). Preble (ICLR 2025): reuse balanced against load; 1.5x to 14.5x lower average latency, 2x to 10x lower p99. Measured, 2 x L40S, 2 SGLang replicas, 1 seed, standard at 3,223 users: SGLang cache-aware 0.948, length 0.925, round robin 0.920, sticky 0.910. Hit: round robin 6.5 %, sticky 11.9 %, cache-aware 11.6 %.
-->

---

###### Beyond text

# Multimodal KV: the size of the problem

<figure class="hero">
<img src="figures/fig_mm_tokens.png" alt="Log-scale bars of visual tokens: Gemma 3 256, LLaVA-1.5 576, Qwen3-VL 1024 x 1024 image about 1,024 (about 144 MiB of KV), Qwen2.5-VL 4 to 16,384, Qwen3-VL video under 224K (about 31 GiB of KV)" width="3323" height="1046">
<figcaption>Token counts from the papers and model cards (reference 27); KV bytes computed for Qwen3-VL-8B</figcaption>
</figure>

> A visual token costs the same KV as a text token, and one picture is hundreds of them

<!--
Images and video enter the same decoder as text, so one visual token costs exactly as many KV bytes as one text token. What changes is how many tokens a picture becomes. LLaVA-1.5 uses a 336-pixel encoder, which gives 576 tokens; the FastV and VisionZip papers state that count. Qwen2.5-VL uses 28 by 28 pixels per token and allows 4 to 16,384 tokens per image. Qwen3-VL uses 32 by 32 pixels per token by my derivation from its config, and merges two video frames per token group; its report samples at 2 frames per second with a cap of 224 thousand video tokens. Gemma 3 fixes 256 tokens per image. With 144 KiB per token for Qwen3-VL-8B, one 1024 by 1024 image is about 144 MiB, and a video at the token cap would be about 31 GiB. All these are computed numbers, not measurements.

Detail moved from the slide (not spoken): LLaVA-1.5: 336 px encoder, 24 x 24 grid, 576 tokens (FastV and VisionZip papers). Qwen2.5-VL: 28 x 28 pixels per token, 4 to 16,384 per image, set by min and max pixels. Qwen3-VL: 32 x 32 (computed from config); video: 2 frames per token group; evaluation: 2 fps, up to 2,048 frames, under 224K video tokens. Gemma 3: fixed, 256 per image. One visual token costs the same KV bytes as one text token (same decoder). Qwen3-VL-8B: 144 KiB per token, so a 1024 x 1024 image (about 1,024 tokens) is about 144 MiB; at the 224K-token cap, about 31 GiB (computed).
-->

---

###### Beyond text

# Multimodal KV: prune, cache, reuse

<figure class="hero">
<img src="figures/fig_mm_reuse.png" alt="Left: vLLM chains block keys with the image hash; the same prefix and image hit, one edited early token makes every later block miss, image included. Right: pruning keeps only a few visual tokens" width="3060" height="1180">
<figcaption>Illustration, no data. SGLang puts the image hash into the radix key in the same way; TensorRT-LLM docs disagree (UNVERIFIED)</figcaption>
</figure>

> Edit any earlier token and the whole image KV after it is recomputed

<!--
Two things can be done about the size. The first is to prune visual tokens. FastV prunes them after layer two using attention, and the paper reports a 45 percent cut in FLOPs on LLaVA-1.5-13B at ECCV 2024; but the first layers still hold the full cache. VisionZip prunes inside the vision encoder; its paper reports keeping 96.2 percent of the TextVQA score at 64 of 576 tokens when the projector is tuned for 30 minutes, and 95.4 percent without tuning. VLCache reuses vision-token cache for a repeated image; its abstract reports accuracy on par with full recomputation while computing only 2 to 5 percent of the tokens, and 1.2 to 16 times faster first token. The second is reuse. In vLLM the image hash goes into the key of every block that covers the image, so blocks match only for the same image at the same position. That has a consequence: edit any earlier text and the chain of hashes breaks, so the image has to be prefilled again. SGLang has a similar scheme: the image hash becomes a pad token id in the radix key, which I read in its code. TensorRT-LLM uses a BLAKE3 key, but its two documentation pages disagree on whether reuse works with multimodal models, so that part stays unverified.

Detail moved from the slide (not spoken). Make it smaller: FastV (ECCV 2024) prunes visual tokens after layer 2 by attention; the paper reports 45 % fewer FLOPs on LLaVA-1.5-13B; layers 0 to 2 still hold the full KV. VisionZip prunes inside the vision encoder; paper reports 96.2 % of TextVQA kept at 64 of 576 tokens with 30 minutes of projector tuning, 95.4 % without. VLCache: paper reports accuracy on par with full recomputation while computing only 2 to 5 % of the tokens, with 1.2x to 16x faster first token. Reuse it: vLLM adds the image hash to the key of every block covering the image; same image at the same position only; processor cache and encoder cache with a token budget. SGLang: image hash becomes a pad token id (1,000,000 + hash mod 2^30) in the radix key (read in the code, v0.5.20). TensorRT-LLM: key = BLAKE3 of UUID and content; its docs disagree on reuse with multimodal (UNVERIFIED).
-->

---

###### Security

# Prefix-cache side channels

<figure class="hero">
<img src="figures/fig_side_channel.png" alt="A victim sends a secret prompt into a shared prefix cache; an attacker sends probes sharing its first L tokens or not, and times the first token: a hit is short, a miss is long" width="3060" height="1160">
<figcaption>Illustration, no data: the attack of Early Bird (arXiv 2024) and the Auditing paper (ICML 2025)</figcaption>
</figure>

<p class="take">Ours (1 x L40S): idle vLLM, AUC 0.94 to 1.0 for 32 to 512 shared tokens; under load only 512 leaks</p>

> A hit returns the first token sooner, so TTFT leaks what someone else asked

<!--
Prefix caching has a security cost. A cache hit makes the first token faster, so anyone who can time requests can learn whether somebody else sent that prefix. The Early Bird paper shows a co-tenant attacker on a black-box API: against SGLang with Llama-3.1-70B it reports a true-positive rate of 0.88 at a false-positive rate of 0.10 from one sample, 0.99 and 0.003 from ten samples, and it recovers 89 percent of the tokens of a hidden prompt with about 113 queries per token. The auditing paper, at ICML 2025, tested real API providers and found global cache sharing at seven of them, per-organisation sharing at two, and per-user at one; at least five providers changed behaviour after disclosure. There is also a low-severity vLLM advisory, CVE-2025-46570 with a score of 2.6; I read its text, and the AUC of 0.99 with an 8-token prefix was measured on vLLM 0.5.1 with a 70B model. We also measured it ourselves, only against our own engine on one L40S and only with random token ids. A victim sends a secret, then one probe shares its first L tokens or not, and we time the first token. On an idle vLLM a single probe tells a hit for a shared prefix of 32 tokens or more, AUC 0.94 to 1.0; 8 tokens cannot hit, because vLLM caches whole blocks of 16. Under load short prefixes disappear in the noise, but 512 tokens still leak, AUC 0.91 at 700 users and 0.76 at 1,300. SGLang behaves the same at 512 tokens.

Detail moved from the slide (not spoken). Early Bird (Song et al., arXiv 2024): co-tenant on a black-box API, times its own requests; SGLang v0.3.0, Llama-3.1-70B-GPTQ-INT4: 1 sample TPR 0.88 at FPR 0.10; 10 samples TPR 0.99 at FPR 0.003; prompt stealing recovers 89.0 % of tokens, about 112.7 queries per token. Auditing prompt caching (Gu et al., ICML 2025): normal API user, timing crafted prompts; global cache sharing at 7 providers; per-organisation at 2; per-user at 1; at least 5 providers changed after disclosure. vLLM CVE-2025-46570: same timing test; versions below 0.9.0, low severity (CVSS 2.6), AUC 0.99 with an 8-token prefix (advisory text; tested on vLLM 0.5.1, 70B GPTQ). Ours (1 x L40S, own engine, random tokens): one probe, max_tokens 1; vLLM 0.30 idle: AUC 0.94 to 1.0 for a shared prefix of 32 to 512 tokens; under load only 512 leaks (0.76 to 0.91); SGLang 0.5.20 alike at 512.
-->

---

###### Security

# Mitigations and their price

<figure class="hero">
<img src="figures/fig_isolation.png" alt="A line from more sharing to more isolation with three stops: global (found at 7 API providers), per organisation (OpenAI, Claude API), per user with a cache salt (vLLM honours it, SGLang 0.5.20 ignores it)" width="3060" height="1180">
<figcaption>From the Auditing paper, provider docs and our L40S test (vLLM 0.30 with a salt: AUC 0.38 to 0.65)</figcaption>
</figure>

> Isolation scope is the design choice: global, per organisation or per user

<!--
The defences all trade hit rate for isolation. In vLLM and TensorRT-LLM a cache salt goes into the hash of the first block, so only requests with the same salt share the cache. In our test vLLM 0.30 honoured it: with a per-user salt the probe never hit and the AUC stayed between 0.38 and 0.65, which is chance for 50 trials. SGLang 0.5.20 ignored the salt field, so there the isolation has to come from outside the engine; on an idle SGLang even short shared prefixes were separable, because hits came back two to three milliseconds slower than misses. The big API providers isolate caches per organisation, and one also per workspace. The Early Bird paper suggests sharing only in units of K tokens: in their simulation K equal to four cut the recovery of a prompt from 91.5 to 49 percent, so it reduces the signal but does not remove it. The auditing paper recommends per-user caching, disclosing the policy, and adding a delay on hits. vLLM moved to the sha256 hash by default since version 0.11, because xxhash is not cryptographic. For our workload, sessions share almost nothing across users, 0.2 to 1.0 percent of prompt tokens, so per-session salting would cost little; that is our reading, specific to our generator.

Detail moved from the slide (not spoken), defence; what it does; price. Cache salt (vLLM, TensorRT-LLM): salt goes into the first block hash; only equal salts share KV; ours: vLLM 0.30 honours it, AUC 0.38 to 0.65; SGLang 0.5.20 ignores it; price: no sharing across salts, so a lower hit rate. Per-user or per-organisation isolation: OpenAI caches not shared across organisations; Claude API isolated per organisation, per workspace; price: shared system prompts no longer help other tenants. Share in units of K tokens (Early Bird): simulation, K = 4 cuts prompt recovery from 91.5 % to 49 %; reduces the signal, does not remove it. Delay on hits, disclosure (Auditing paper): hide the timing gap, publish the policy; slower hits; cost of a delay is not quantified. Strong hash (vLLM): sha256 by default since v0.11; xxhash has collision risk in multi-tenant; a little more CPU.
-->

---

###### Comparison

# Frameworks compared

<figure class="hero">
<img src="figures/fig_frameworks.png" alt="Dynamo drawn as a layer over vLLM, SGLang and TensorRT-LLM; for each engine its reuse, offload, prefill/decode transfer and routing" width="3060" height="1260">
<figcaption>From the docs at the version shown (vLLM 2026-10-18; TensorRT-LLM docs 2026-10-19; SGLang docs show no version; most Dynamo pages v1.2.0 or dev)</figcaption>
</figure>

> Dynamo adds tiers, NIXL transfer and the KV-aware router on top of the engines

<!--
This table compares the four engines on the five topics of the last slides. The versions matter, because these projects move fast: I read vLLM version 0.32.0 from 18 October 2026, the TensorRT-LLM documentation built on 19 October, which is the release candidate 1.4.0rc1, and for Dynamo the latest documentation is version 1.6.0 but most pages I could read were from version 1.2.0 or the dev branch. SGLang's pages show no version. vLLM and SGLang use paged or radix structures with LRU eviction. SGLang's cache-aware router is the one routing entry we have since measured ourselves, on the routing slide. TensorRT-LLM adds partial reuse and priority retention. Dynamo is not an engine but a layer on top of the others that adds the tiers, NIXL transfer and the KV-aware router. The Dynamo documentation also changed: its offload guide now lists LMCache, HiCache and FlexKV as backends, but KVBM itself is still shipped in version 1.6.0: it has a configuration reference and launch scripts, only the offload tutorial does not mention it.

Detail moved from the slide (not spoken), framework (version read): paging and reuse; offload; transfer for prefill/decode; routing. vLLM (v0.32.0, 2026-10-18): paged blocks, hashed prefix blocks, LRU; OffloadingConnector, LMCache, tiering spec; Nixl and Mooncake connectors (experimental); routing not in the docs read. SGLang (docs show no version): radix tree, token level, LRU; HiCache: host and storage L3; Mooncake or NIXL backend; cache-aware router (ours: best of 4 routers, 1 seed). TensorRT-LLM (docs 2026-10-19 = release v1.4.0rc1): paged blocks, radix search tree with 256-bit hashes, partial reuse; host_cache_size, priority retention; NIXL cache transceiver (UCX default); routing through Dynamo. Dynamo (docs latest v1.6.0; most pages v1.2.0 or dev): engine-agnostic over vLLM, SGLang, TensorRT-LLM; KVBM tiers G1 to G4, or LMCache, HiCache, FlexKV; NIXL, GPU to GPU; KV-aware router, Planner.
-->

---

###### Evidence

# Our evidence 1: prefix cache and FP8 KV

<div class="cols fixed gap-md" style="--left:1000px">
<figure>
<img src="figures/fig_ours_prefix.png" alt="Bars of standard SLO share at 498 users: radix cache off 0.69, on 0.78, HiCache with 8 GB host 0.78" width="1000" height="497">
<figcaption>Note 07 section 4: 1 x L4, SGLang 0.5.20, real think times, 826 requests, one seed</figcaption>
</figure>
<div class="col-tight">

<div class="stat">
<p class="label">Prefix cache</p>
<p class="fig">+9 / +2 to 4</p>
<p class="reading">L4: 0.69 off, 0.78 on, hit 14.9 %, 1 seed. L40S near its edge: +2.2 to 3.8 points, hit 12 to 13 %, 3 seeds, SGLang and vLLM</p>
</div>
<div class="stat blue">
<p class="label">FP8 KV</p>
<p class="fig">72 KiB</p>
<p class="reading">per token, half of bf16. L40S split: the weights carry most of the gain; FP8 KV counts near the pool limit</p>
</div>

</div>
</div>

<!--
Now our own measurements with Qwen3-4B; the chart is a single L4. First the prefix cache. At 498 simulated users, with real think times and 826 requests, the share of requests within the standard latency target was 0.69 with the radix cache off and 0.78 with it on. That is nine points, even though the prefix hit rate was only 14.9 percent, because each hit removes prefill work and prefill stalls are what break the target. That was one seed, so we repeated it on an L40S near its edge with three seeds and two engines. The gain is real but smaller: plus 2.3 and 3.8 points for SGLang at 1,350 and 1,434 users, plus 2.2 and 3.1 for vLLM, at a hit of 12 to 13 percent; the strict tier gains six to seven points. The L40S has more prefill headroom per user, so each saved token matters less. Second, the FP8 cache: 36 layers, 8 KV heads, 128 dimensions, 2 for K and V, 1 byte gives 72 KiB per token, half of bf16. FP8 for weights and cache together gave roughly twice the users of bf16. On the L40S, with one seed, the weights carry most of that; the FP8 cache matters only when the pool runs short. The third bar is HiCache with an 8 GB host pool: no change, which the next slide explains.
-->

---

###### Evidence

# Our evidence 2: HiCache with 8 GB gave nothing

<div class="cols fixed gap-md" style="--left:940px">
<figure>
<img src="figures/fig_sim_host.png" alt="Bars of simulated prefix hit for GPU pool only and for 16, 32, 64 and 128 GB host pools at 520 users" width="940" height="511">
<figcaption>Note 20 section 3a, simulation: 1 x L4, 520 users, mean of 3 seeds, GPU pool 199,770 tokens (72 KiB each)</figcaption>
</figure>
<div class="col-tight">

<div class="card cream">

### Measured, 8 GB host

Prefix hit 14.6 % against 14.9 %; standard SLO 0.78 against 0.78

</div>
<div class="card sage">

### Why

8 GB is 108k tokens, less than the 154k-token GPU pool, and write-through copies what the GPU already holds

</div>

</div>
</div>

> The simulation reproduced the null result: the host pool must be several times the GPU pool

<!--
We first tried HiCache with an 8 GB host pool, and nothing changed: the prefix hit was 14.6 percent against 14.9, and the standard attainment was 0.78 in both cases. At first we thought the GPU pool never filled. Our CPU simulation, which reads the same request stream, says the opposite and explains it. Eight gigabytes is 108 thousand tokens, smaller than the 154 thousand-token GPU pool of that run, and HiCache writes through, so the host copy only shadows what the GPU holds. The chart is the simulation for 520 users: with a 16 GB host pool the hit rate barely moves, from 21.6 to 22.7 percent, and it grows only when the host pool is two, four or nine times the GPU pool. This is a simulation with a simplified cache, not a measurement.
-->

---

###### Evidence

# Our evidence 3: a big host pool, L4 and L40S

<div class="cols fixed gap-md" style="--left:1000px">
<figure>
<img src="figures/fig_ours_hicache.png" alt="Left: prefix hit for radix only and HiCache 64 GB at 260 and 520 users. Right: standard SLO share" width="1000" height="510">
<figcaption>CHANGELOG Step 158 (PR #209), run 20261023-1225: 1 x L4, Qwen3-4B FP8, 1 seed, no error bars</figcaption>
</figure>
<div class="col-tight">

<div class="stat">
<p class="label">Standard SLO at 520 users</p>
<p class="fig">0.58 to 0.77</p>
<p class="reading">radix only 0.582, HiCache 64 GB 0.770; at 260 users 0.914 to 0.927; prefill busy -15 %</p>
</div>
<p class="tile cream">L4 hit 16.0 to 29.2 % at 520 users. L40S, 3 seeds, host pool 4x a capped GPU pool, 520 users: hit 5 to 15 % (HiCache and vLLM offload), host hits counted; strict 0.96 to 0.97 and standard 1.00 in every arm</p>

</div>
</div>

> Offload pays only where prefill is the bottleneck: the L4 was at 2x its edge, the L40S at a third

<!--
With a 64 GB host pool the result changed. This is a new measurement: one L4, Qwen3-4B in FP8, 260 and 520 users, one seed and no error bars, from our changelog step 158. The prefix hit rose from 23.1 to 34.6 percent at 260 users, and from 16.0 to 29.2 percent at 520. Prefill busy time fell about 15 percent. At 260 users the standard share barely changed, 0.914 to 0.927, because the GPU is not saturated. At 520 users it rose from 0.582 to 0.770. Our simulation had predicted a hit of 23 to 36 percent and 16 percent less prefill busy time, and both measured values fall inside that, so the prediction is supported, with one seed. We then repeated the test on one L40S with three seeds. The machine has less RAM, so we kept the ratio instead: the GPU pool capped at 40 thousand tokens and a host pool four times larger, at 520 users. The hit tripled, from about 5 to about 15 percent, for SGLang HiCache and for vLLM's native offload alike, and because the GPU pool is the same in both arms, those extra hits can only come from the host: the cached-tokens counter does include them. But the latency shares did not move: strict 0.96 to 0.97 and standard 1.00 in every arm, even with the prefix cache switched off. At 520 users one L40S is at about a third of its edge, while the L4 was at twice its edge. So offload pays only where prefill is the bottleneck. We also tried LMCache, but its version 0.5.0 does not work with vLLM 0.30 and torch 2.13, so we have no number for it.
-->

---

###### Evidence

# Negative results on L4

<div class="cols fixed gap-md" style="--left:1000px">
<figure>
<img src="figures/fig_ours_pd.png" alt="Bars of standard SLO share at 400 and 520 users: prefill/decode split 0.569 and 0.243, length-aware replicas 0.916 and 0.951" width="1000" height="500">
<figcaption>Notes 16 and 18: 2 x L4 over PCIe, Qwen3-4B, 1 seed</figcaption>
</figure>
<div class="col-tight">

<div class="card red">

### Prefill/decode split failed

The cause was the single prefill queue; the KV transfer took only about 0.03 s (notes 16, 18 section 7)

</div>
<div class="card cream">

### vLLM NIXL PD did not start

On Modal L4 (note 19); decision: vLLM PD was not run any more

</div>

</div>
</div>

> Published PD and offload gains are on H100-class hardware; on L4 we saw none (Step 155)

<!--
Not everything worked. We split prefill and decode over two L4 GPUs connected by PCIe. The standard share was 0.569 at 400 users and 0.243 at 520, against 0.916 and 0.951 for two replicas with length-aware routing. The cause was not the transfer: the time between the end of prefill and the first token was only about 0.03 seconds. The cause was the single prefill queue, where all long prompts wait behind each other. We also tried vLLM with NIXL on Modal L4 GPUs, and it did not start, so we stopped that path. These are results for one setup, one seed and L4 hardware. All published gains for prefill and decode splits and for offload that I found are on H100-class hardware or at cluster scale, so a negative result here means not here, not never.
-->

---

###### Closing

# Open problems

<figure class="hero">
<img src="figures/fig_open.png" alt="Three sketches: an early edit makes every later cached block miss; a later turn asks about a token that eviction dropped; a two-way arrow between sharing with hits and leaks, and salting with neither" width="3060" height="1160">
<figcaption>Illustration, no data</figcaption>
</figure>

> Our limits: 1 seed for the L4 offload lift and L40S routing; synthetic generator

<!--
Three open problems, each tied to a technique from this talk. One: reuse beyond exact prefixes. Radix trees and block hashes miss when a single early token changes. CacheBlend reuses non-prefix chunks for retrieval workloads, and VLCache does similar for vision tokens, but the eviction policies of HiCache, KVBM and LMCache are not documented in what I read. Two: lossy methods on real workloads. KIVI, H2O, SnapKV and MagicPIG are evaluated on benchmarks, while we only measured quality for FP8 and INT4 weights, so an eviction method on a multi-turn assistant is untested. Three: sharing against isolation. Every shared cache leaks timing, and on our own idle L40S one probe was enough; per-user salts remove the leak and also the hit rate. Hybrid models add a gap, prefix caching for a fixed state. Our own limits are listed at the bottom: the L4 offload lift and the L40S routing test are one seed each, the generator is synthetic, and there is no L4 offload number from other authors.

Detail moved from the slide (not spoken). 1. Reuse beyond exact prefixes: radix and block hashes miss when one early token changes; CacheBlend reuses non-prefix chunks, VLCache reuses vision KV; eviction policies of HiCache, KVBM and LMCache are not in the user docs (found only in the code or design notes: LRU by default). 2. Lossy methods on real workloads: KIVI, H2O, SnapKV and MagicPIG report benchmark quality; we measured quality only for FP8 and INT4 weights; an eviction method on a multi-turn assistant is untested. 3. Sharing against isolation: every shared cache leaks timing (ours: one probe on an idle L40S); per-user salts remove the leak and the hit rate; hybrid models add a fourth gap, prefix caching of a fixed state. Our limits: the L4 offload lift is 1 seed; L40S routing 1 seed; synthetic generator, no shared system prompt (note 20); no offload number on L4 from anyone else.
-->

---

###### Closing

# Summary: what each technique saves and costs

<figure class="hero">
<img src="figures/fig_summary.png" alt="Top: four steps in order, FP8 weights and KV, prefix cache, balanced routing, large host pool, each with our result. Bottom: fixed at training, lossy and untested, failed on our L4, always on" width="3060" height="1220">
<figcaption>Our evidence from the slides before: L4 and L40S, Qwen3-4B; seeds as marked</figcaption>
</figure>

> FP8, prefix cache, balanced routing, then a big host pool where prefill is the bottleneck

<!--
Here is the whole map in one table. Architecture changes, like fewer KV heads or hybrid layers, save the most and cost nothing at serving time, but they are decided when the model is trained. Quantisation saves bytes per element for a small accuracy cost; our FP8 numbers show it is the cheap first step, and most of it comes from the weights. Eviction and sampling methods keep fewer tokens in GPU memory but lose tokens or accuracy. PagedAttention removes fragmentation and is on in every run we made. Prefix reuse removes prefill work and gave us nine points on one L4 and two to four points on an L40S with three seeds, at the price of needing an identical prefix and creating a timing leak that we measured ourselves. Offload recovers evicted cache: a host pool several times the GPU pool adds ten to thirteen points of hit, but the latency share rose only on an L4 that was far past its edge. Splitting prefill and decode removes interference but moves the whole cache, and failed on our L4 setup; routing helped by balancing queues, not by reuse. For a deployment like ours the order is: FP8, prefix cache, balanced routing, then a large host pool where prefill is the bottleneck.

Detail moved from the slide (not spoken), technique; saves; costs; our evidence. GQA, MQA, MLA: KV heads or latent size; fixed at training time; none (model choice). Sliding window, hybrid layers: tokens kept per layer; forgets distant tokens, state not per token; none. FP8 KV, KIVI: bytes per element; accuracy, calibration; FP8 w + KV about 2x users, the KV part counts near the pool limit. Eviction, MagicPIG: tokens kept in GPU memory; lost tokens, approximation; none. PagedAttention: fragmentation; kernel indirection; on in every run. Prefix reuse: prefill work; needs identical prefix, timing leak; L4 +9 (1 seed), L40S +2 to 4 points (3 seeds), leak measured. Offload (HiCache, vLLM): recompute of evicted KV; host RAM, PCIe; hit +10 to +13 points, SLO gain only on a busy L4 (1 seed). Prefill/decode split, routing: interference, recompute; KV transfer, load skew; split failed on L4, routing wins by balance.
-->

---

###### Closing

# References (1 of 3)

<div class="small">

1. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023. arxiv.org/abs/2309.06180
2. SGLang: Efficient Execution of Structured Language Model Programs. arXiv 2023. arxiv.org/abs/2312.07104; blog lmsys.org/blog/2024-01-17-sglang
3. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP 2023. arxiv.org/abs/2305.13245
4. Fast Transformer Decoding: One Write-Head is All You Need. arXiv 2019. arxiv.org/abs/1911.02150
5. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. arXiv 2024. arxiv.org/abs/2405.04434; config huggingface.co/deepseek-ai/DeepSeek-V3
6. Mistral 7B. arXiv 2023. arxiv.org/abs/2310.06825; config huggingface.co/mistralai/Mistral-7B-v0.1
7. Gemma 3 Technical Report. arXiv 2025. arxiv.org/abs/2503.19786
8. Qwen3-Next-80B-A3B-Instruct, model card and config, 2025. huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct; Qwen3-32B config huggingface.co/Qwen/Qwen3-32B
9. Gated Delta Networks: Improving Mamba2 with Delta Rule. ICLR 2025. arxiv.org/abs/2412.06464
10. Jamba: A Hybrid Transformer-Mamba Language Model. arXiv 2024. arxiv.org/abs/2403.19887
11. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. arXiv 2023. arxiv.org/abs/2312.00752

</div>

<!--
This is the first part of the reference list, numbered in the order the sources appear in the talk. Papers are listed with title, venue and year; for SGLang and MagicPIG I only confirmed the arXiv version, so no conference is claimed. Model configurations come from the public config files on Hugging Face, and the vLLM entries are documentation pages, whose content changes with each release. I read the abstracts of the papers at their primary source on the day I prepared the slides. Numbers on the slides are copied from those abstracts or computed from the configs, and anything I could not confirm is marked unverified. The next two slides list the rest: the other papers, the framework documentation and blogs, the multimodal and security work, and our own repository notes.
-->

---

###### Closing

# References (2 of 3)

<div class="small">

12. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. ICML 2024. arxiv.org/abs/2402.02750
13. vLLM docs: quantized KV cache (docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/) and prefix caching design (docs.vllm.ai/en/latest/design/prefix_caching/)
14. Efficient Streaming Language Models with Attention Sinks. ICLR 2024. arxiv.org/abs/2309.17453
15. H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. NeurIPS 2023. arxiv.org/abs/2306.14048
16. SnapKV: LLM Knows What You are Looking for Before Generation. NeurIPS 2024. arxiv.org/abs/2404.14469
17. MagicPIG: LSH Sampling for Efficient LLM Generation. arXiv 2024. arxiv.org/abs/2410.16179
18. vLLM KV offloading connector, blog 2026-01-08 (vllm.ai/blog/kv-offloading-connector); usage guide docs.vllm.ai/en/latest/features/kv_offloading_usage.html
19. SGLang HiCache, blog 2025-09-10 (lmsys.org/blog/2025-09-10-sglang-hicache); design docs.sglang.io/advanced_features/hicache_design.html
20. TensorRT-LLM KV cache docs, commit 0372799, 2026-10-19 (nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html); GH200 offload blog 2024-10-28 (developer.nvidia.com/blog)
21. NVIDIA Dynamo docs: KVBM, router, disaggregation (docs.nvidia.com/dynamo, v0.9.0 to v1.6.0); launch blog 2025-03-18; NIXL github.com/ai-dynamo/nixl
22. LMCache github.com/LMCache/LMCache; CacheBlend arxiv.org/abs/2405.16444; CacheGen arxiv.org/abs/2310.07240

</div>

<!--
This is the second part of the references. Items 14 to 17 are the eviction and retrieval papers; for H2O and SnapKV the venue is NeurIPS, which I checked against proceedings listings. Items 18 to 22 are documentation and blogs from the frameworks; their numbers are vendor-reported and carry dates or versions because the pages change. LMCache has no benchmark numbers on its own pages, so the CacheBlend and CacheGen papers are cited next to it. Item 23 is Mooncake: the paper page names no venue, and the FAST 2025 award comes from the project README. Item 24 is DistServe and item 25 Splitwise, for which I confirmed only the arXiv version.
-->

---

###### Closing

# References (3 of 3)

<div class="small">

23. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving. arXiv 2024; FAST 2025 per the repo README. arxiv.org/abs/2407.00079; github.com/kvcache-ai/Mooncake
24. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. OSDI 2024. arxiv.org/abs/2401.09670
25. Splitwise: Efficient generative LLM inference using phase splitting. arXiv 2023. arxiv.org/abs/2311.18677
26. Preble: Efficient Distributed Prompt Scheduling for LLM Serving. ICLR 2025. arxiv.org/abs/2407.00023
27. Improved Baselines with Visual Instruction Tuning (LLaVA-1.5). arXiv 2023. arxiv.org/abs/2310.03744; Qwen3-VL report arxiv.org/abs/2511.21631; Qwen2.5-VL and Gemma 3 model cards (Hugging Face)
28. An Image is Worth 1/2 Tokens After Layer 2 (FastV). ECCV 2024. arxiv.org/abs/2403.06764; VisionZip huggingface.co/papers/2412.04467; VLCache arxiv.org/abs/2512.12977
29. The Early Bird Catches the Leak: Unveiling Timing Side Channels in LLM Serving Systems. arXiv 2024 (v5 2025). arxiv.org/abs/2409.20002
30. Auditing Prompt Caching in Language Model APIs. ICML 2025. arxiv.org/abs/2502.07776
31. vLLM CVE-2025-46570 osv.dev/GHSA-4qjh-9fv9-r85r; OpenAI and Anthropic prompt-caching docs (developers.openai.com, platform.claude.com)
32. Our repository notes: docs/notes 05, 07, 12, 16, 18, 19, 20, 41; CHANGELOG steps 155, 158 and 238 to 242 (L40S box runs on Hugging Face)

</div>

<!--
This is the last part of the references. Items 26 and 27 are the routing and multimodal sources. For VisionZip and VLCache I only read a summary or a title, so no number from them is used as fact. Items 29 to 32 are the side-channel papers, an advisory and the providers' own documentation. The last item is our own work: the repository notes on techniques, sessions, simulations and framework research, and changelog steps 155 and 158, plus steps 238 to 242 for the L40S runs. The measurements on the evidence slides come from those notes, they are single-seed where I said so, and none of them is a paper result. Thank you; questions are welcome, and I can open any of these links.
-->
