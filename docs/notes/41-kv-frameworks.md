# 41 — How serving frameworks hold, reuse and offload KV: vLLM, SGLang, TensorRT-LLM, Dynamo, LMCache, Mooncake

*2026-10-23 · desk research, nothing run on a GPU, no cloud or Modal command. Pages read 2026-10-23 through a
summarizing fetch tool (a small model), so exact wording and field names are "as read"; re-check before quoting. Inputs:
four research files (Dynamo, TensorRT-LLM, open frameworks, seminar extras) plus notes 20 and 22.*

**Question.** What does each serving framework do with the KV cache (blocks, prefix reuse, tiers, transfer), what gains
does it publish and on which hardware, and what does that mean for our workload on one or two L4s? Plus three seminar
extras: multimodal KV, architectures that shrink KV, prefix-cache side channels.

```
 Legend   every number carries a source URL in the table row or section it appears in
          UNVERIFIED   not confirmed in a primary source (or only a snippet / another version's docs); never read as fact
          CONFIRMED / CORRECTED   re-checked on 2026-10-23 against a primary source named next to it (see "Verification
                       2026-10-23" at the end of this note); CORRECTED means the first reading was wrong or incomplete
          computed     our own arithmetic from a config; the inputs are named
          vendor       published by the framework's own team, no independent replication found
 Versions vLLM v0.32.0 (released 2026-10-18; docs = "latest" developer preview) · TensorRT-LLM docs "latest",
          commit 0372799, updated 2026-10-19 (= release tag v1.4.0rc1, CONFIRMED: GitHub compare v1.4.0rc1...0372799 is "identical") · Dynamo docs "latest" = v1.6.0 (most pages read
          were dev, v1.2.0 or v0.9.0) · SGLang, LMCache, Mooncake pages show no version
```

## 1. Orientation: how an engine holds KV

Per token, a decoder stores K and V for every layer: `bytes = 2 x layers x kv_heads x head_dim x bytes_per_element`
(formula from the seminar input, §6). The engine cannot give each request a contiguous slab, so all frameworks here use
the same three ideas.

```
 1. PAGED BLOCKS     GPU KV pool = many fixed-size blocks; each request has a block table (logical -> physical)
                     PagedAttention paper: 2-4x throughput vs FasterTransformer / Orca at the same latency
                     https://arxiv.org/abs/2309.06180 (Sep 2023)
 2. PREFIX REUSE     a block (vLLM, TRT-LLM) or a tree node (SGLang) is keyed by a hash of the tokens before it
                     + extras (LoRA id, image hash, cache salt); same prefix -> same key -> skip that prefill
                     freed blocks stay in the table until evicted (LRU or a priority variant)
 3. TIERS            GPU HBM (G1/L1) -> pinned host RAM (G2/L2) -> local disk / remote store (G3/G4/L3)
                     evicted GPU blocks are copied down; a hit copies them back instead of recomputing
```

```
   request tokens ──hash per block──▶ [GPU pool] ──hit──▶ skip prefill for that prefix
                                         │ evict
                                         ▼
                                    [host RAM] ──hit──▶ copy over PCIe, then skip prefill
                                         │ evict
                                         ▼
                                    [disk / object store / peer node]  (needs scale or persistence to pay off)
```

When an offload tier helps is a ratio problem: the host pool only adds what does not fit on the GPU (note 20 §2, §4).

## 2. Comparison table

Gains are vendor-reported unless stated. "Enable" is the flag as read in the docs.

| Framework | Tiers | Eviction | Granularity | Transfer | Enable | Published gain (GPU / model / workload) | Caveats | Source |
|---|---|---|---|---|---|---|---|---|
| vLLM prefix cache (APC) | GPU | LRU over a free-block queue; a freed request's last block goes first | block, full blocks only | none | `--enable-prefix-caching`; default on, CONFIRMED (`CacheConfig.enable_prefix_caching: bool = True`, vllm v0.32.0 `vllm/config/cache.py`) | PagedAttention 2-4x (paper, abstract) | working set larger than the GPU pool is evicted and recomputed; hash default sha256 since v0.11, xxhash is non-cryptographic | https://docs.vllm.ai/en/latest/design/prefix_caching/ |
| vLLM OffloadingConnector | GPU + pinned CPU; `TieringOffloadingSpec` adds fs / S3 (NIXL) / P2P (NIXL), staged through CPU | `lru` (default), `arc`, custom | `block_size`, a multiple of the GPU block size | DMA / custom kernel | `--kv-transfer-config` with `OffloadingConnector` (`cpu_bytes_to_use` required), or `--kv-offloading-size` / `--kv-offloading-backend native\|lmcache` | TTFT 2x-22x lower for one request loaded from CPU; 10,000 x 512-token requests: throughput up to 9x, TTFT ~2x; v0.12.0 vs earlier: 4x TTFT, 5x throughput. H100, Llama-3.1-8B, GPU prefix cache disabled | ~6% throughput loss at 0% hit (kernel mode); CUDA / ROCm / XPU only; hybrid models not optimised; DMA bidirectional peak ~83.4 GB/s at 2 MB blocks | https://vllm.ai/blog/kv-offloading-connector (2026-01-08); https://docs.vllm.ai/en/latest/features/kv_offloading_usage.html |
| SGLang RadixAttention | GPU (tree on CPU) | LRU, leaves inward | token-level radix tree | none | always on | up to 5x throughput vs Guidance / vLLM; A10G, Llama-7B and Mixtral-8x7B (2024) | a miss gives no gain, no noticeable miss overhead | https://lmsys.org/blog/2024-01-17-sglang/ |
| SGLang HiCache | L1 GPU, L2 host (node-local), L3 storage (mooncake, hf3fs, nixl, aibrix, file, dynamic) | LRU by default, CONFIRMED in code (sglang v0.5.20, `HiRadixCache.evict` / `evict_host` use the radix `eviction_strategy`; run log shows `radix_eviction_policy: lru`); the design page names no policy; L3 backends not checked | page (`--page-size`) | kernel or direct IO for L2; backend-specific for L3 | `--enable-hierarchical-cache` | up to 6x throughput, up to 80% TTFT cut (GPU unspecified); Novita coding agent, Qwen3-Coder-480B, 3FS: TTFT -56%, throughput 2x, hit rate 40% -> 80%; Ant, DeepSeek-R1-671B, Mooncake: TTFT -84% vs recompute | benchmarks on 8x H20-3e and 8x H800, none is a 1-2 GPU box; blog figures are chart-only; L3 shared only if the backend is shared | https://lmsys.org/blog/2025-09-10-sglang-hicache/ ; https://docs.sglang.io/advanced_features/hicache_design.html |
| TensorRT-LLM | GPU + host (`host_cache_size`, default 0 = off) | prioritized LRU (priority 0-100, default 35); secondary pool same scheme | block, power of 2 and > 1 (set at engine creation) | host copy; PCIe or NVLink-C2C | `kv_cache_config.enable_block_reuse` (default on), `host_cache_size` in bytes | Llama 3 70B multi-turn: x86 + H100 PCIe up to 14x TTFT vs recompute (5x at ISL 1024, 14x at ISL 7168); GH200 up to 2x vs x86-H100 offload. Early reuse: up to 5x TTFT on system prompts, H100, Llama 70B | no L4 or L40S numbers published (none found, still UNVERIFIED; L40/L40S is listed as supported hardware, CONFIRMED v1.4.0rc1 `docs/source/supported-hardware.md`, L4 is not named); blog text and caption disagree on H200 vs Hopper | https://developer.nvidia.com/blog/nvidia-gh200-superchip-accelerates-inference-by-2x-in-multiturn-interactions-with-llama-models/ (2024-10-28); https://developer.nvidia.com/blog/5x-faster-time-to-first-token-with-nvidia-tensorrt-llm-kv-cache-early-reuse/ (2024-11-08) |
| Dynamo KVBM | G1 GPU, G2 pinned CPU, G3 local NVMe / NFS, G4 object store | CORRECTED: not in the user docs, but in the repo design doc at v1.6.0: v1 inactive pool evicts lowest `priority` first, then oldest returned tick (LRU-like); the newer `kvbm-logical` crate has pluggable LRU / MultiLRU (TinyLFU) / hashmap + ReusePolicy / lineage backends; which one the shipped worker uses was not traced | block (sequence-hash dedup) | CUDA D2H / H2D; NIXL for disk and object | `--kv-transfer-config` on the vLLM worker; `DYN_KVBM_CPU_CACHE_GB`, `DYN_KVBM_DISK_CACHE_GB` | KVBM CPU offload: TTFT 2.2x-12x (by QPS) vs vLLM GPU prefix cache; H100, Qwen3-8B, 20 multi-turn conversations, 15 users, avg 20K/100 tokens (undated page) | doc drift: dev docs list LMCache, HiCache, FlexKV as offload backends; KVBM status in v1.6.0 CORRECTED: still shipped and documented (config reference, `agg_kvbm.sh` / `disagg_kvbm.sh` launch scripts), but the local offload tutorial lists only LMCache, HiCache, FlexKV; docs say a CPU cache smaller than the device cache churns | https://docs.nvidia.com/dynamo/v-0-9-0/design-docs/overall-architecture ; https://docs.nvidia.com/dynamo/v1.2.0/design-docs/component-design/kvbm-design.md |
| Dynamo KV-aware router | indexes blocks across workers | TTL in approximate mode | block hashes in a global radix tree | KV events over NATS / ZMQ | frontend router; `--no-router-kv-events` = approximate | 3x TTFT, 2x lower average latency vs random routing; 100K real R1 queries, R1-Distill-Llama-70B FP8 TP2, 2 H100 nodes (8 workers), avg 4K/800, vLLM | single workload, no independent replication; needs 2 or more workers to matter | https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/ (2025-03-18) |
| LMCache | CPU RAM, local SSD, Redis / Valkey, Mooncake, InfiniStore, S3, NIXL, GDS; P2P CPU sharing | LRU default, CONFIRMED (v0.5.6 `lmcache/v1/config.py` `cache_policy` default "LRU"; classic path also LFU, FIFO, MRU; multiprocess path `EvictionConfig` LRU, ARC, IsolatedLRU, noop; L2 eviction opt-in) | chunk | engine connector | vLLM: `LMCacheConnectorV1` / `LMCacheMPConnector`, or `--kv-offloading-backend lmcache`; SGLang: `--enable-lmcache` (one indirect source) | its own pages give no benchmark numbers; CacheBlend (non-prefix reuse): TTFT 2.2-3.3x, throughput 2.8-5x vs full recompute; CacheGen: KV 3.5-4.3x smaller, fetch delay 3.2-3.7x lower | extra process and dependency; SGLang path weakly sourced; CacheBlend / CacheGen defaults still UNVERIFIED | https://github.com/LMCache/LMCache ; https://arxiv.org/abs/2405.16444 ; https://arxiv.org/abs/2310.07240 |
| Mooncake | pooled DRAM + SSD of GPU servers, across nodes | not read | object | RDMA Transfer Engine (README: up to 87 GB/s on 4x200G RoCE, 190 GB/s on 8x400G, 2.4x / 4.6x vs TCP) | via SGLang, vLLM, LMCache, TensorRT-LLM, NIXL | Kimi production: 75% more requests under SLO; up to 525% throughput in simulated scenarios | cluster scale and RDMA for the headline numbers; single-node speed UNVERIFIED | https://arxiv.org/abs/2407.00079 ; https://github.com/kvcache-ai/Mooncake |

## 3. Per framework

### 3.1 vLLM

- **Blocks and prefix cache.** Only full blocks are cached. Block hash = parent hash + block tokens + extras (LoRA id,
  multimodal hash, cache salt). Hash options `sha256` (default since v0.11), `sha256_cbor`, `xxhash`, `xxhash_cbor` through
  `--prefix-caching-hash-algo`. The v1 block table is append-only, so duplicate blocks with the same hash can exist until
  freed. https://docs.vllm.ai/en/latest/design/prefix_caching/ (page dated 2026-06-23). Default block size: the CLI docs say
  "None = use default" (https://docs.vllm.ai/en/latest/cli/serve/); the value 16 is CONFIRMED (`DEFAULT_BLOCK_SIZE: ClassVar[int] = 16`, vllm v0.32.0 `vllm/config/cache.py`).
- **KV connector API.** `--kv-transfer-config '{"kv_connector":..., "kv_role":"kv_both", "kv_connector_extra_config":{...}}'`,
  marked experimental. Nine connectors listed: Example, LMCacheConnectorV1, LMCacheMPConnector, NixlConnector,
  MooncakeConnector, MoRIIOConnector (ROCm), MultiConnector (chain), OffloadingConnector (CPU), FlexKVConnectorV1.
  https://docs.vllm.ai/en/latest/features/disagg_prefill/ (page dated 2026-10-03).
- **CPU offload.** `OffloadingConnector` extra config: `cpu_bytes_to_use` (required, total across workers), `block_size`,
  `eviction_policy` (`lru` default, `arc`, custom), `offload_prompt_only` (default true). `spec_name` is `CPUOffloadingSpec`
  (default) or `TieringOffloadingSpec`. The shortcut flags `--kv-offloading-size` (default off) and
  `--kv-offloading-backend` (default `native`) are in the CLI docs, not in the usage guide; the IBM / vLLM blog says the flag
  needed PR #24498 (expected 0.14.0). Introduced in v0.11.0, large speedups in 0.12.0. The vLLM doc says a CPU tier smaller
  than the aggregate GPU KV adds little hit rate. The old `--swap-space` flag is gone, CORRECTED: no `swap_space` in vllm v0.32.0
  `vllm/config/cache.py` or `vllm/engine/arg_utils.py`, and not in the CLI page. https://docs.vllm.ai/en/latest/features/kv_offloading_usage.html
- **KV dtype.** `--kv-cache-dtype` = `auto` (default), `fp8` (all scales 1.0, no calibration), `fp8_e4m3`, `fp8_e5m2`.
  Per-head scales only on the FlashAttention backend and need llm-compressor calibration. Sliding-window layers are more
  sensitive (`--kv-cache-dtype-skip-layers`). FP8 halves KV bytes, so about 2x tokens in the same pool (computed).
  https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/

### 3.2 SGLang

- **RadixAttention.** Radix tree keyed by token sequences, values are KV tensors in GPU memory, tree kept on CPU; LRU
  from leaves inward; cache-aware scheduling. https://lmsys.org/blog/2024-01-17-sglang/ (Jan 2024). Match key is
  `RadixKey(token_ids, extra_key)`; `extra_key` partitions the tree (third-party page,
  https://www.mintlify.com/sgl-project/sglang/concepts/prefix-caching).
- **HiCache.** Tiers L1 GPU, L2 host (per instance, node-local), L3 storage. Flags: `--enable-hierarchical-cache`;
  `--hicache-ratio` (host / GPU pool, above 1) or `--hicache-size` (GB per rank); `--hicache-write-policy`
  `write_through | write_through_selective | write_back`; `--hicache-storage-backend`
  `mooncake | hf3fs | nixl | aibrix | file | dynamic`; `--hicache-storage-prefetch-policy` `best_effort | wait_complete |
  timeout` (timeout recommended for SLOs; defaults 2 s base + 0.1 s per 1k tokens, max 30 s; prefetch triggers when the L3
  hit is above 256 tokens); `--hicache-io-backend {direct,kernel}` (kernel recommended); `--hicache-mem-layout`;
  `--page-size`. Eviction policy of the tiers: LRU by default,
  CONFIRMED in code, not in the docs (the design page names none, only write-back "when it is evicted from the upper level"):
  `HiRadixCache(RadixCache)` evicts GPU leaves in `evict` and host leaves in `evict_host` with `self.eviction_strategy`
  (heap on `get_priority`), built in `RadixCache.__init__` from `eviction_policy`; the strategies in `evict_policy.py` are
  lru, lfu, fifo, mru, filo, priority, slru; our run's `server_args` shows `'radix_eviction_policy': 'lru'`
  ([hiradix_cache.py#L1206](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/mem_cache/hiradix_cache.py#L1206),
  [#L1356](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/mem_cache/hiradix_cache.py#L1356),
  [radix_cache.py#L347](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/mem_cache/radix_cache.py#L347),
  [evict_policy.py](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/mem_cache/evict_policy.py), sglang v0.5.20). L3 backends keep their own policy, not checked.
  https://docs.sglang.io/advanced_features/hicache_design.html
- **Published results.** Vendor-reported, chart-only (see table). Run on 8x H20-3e and 8x H800. No 1-2 GPU result
  exists in the sources. https://lmsys.org/blog/2025-09-10-sglang-hicache/ (2025-09-10)

### 3.3 TensorRT-LLM

Sources: https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html (updated 2026-10-19);
https://nvidia.github.io/TensorRT-LLM/latest/features/quantization.html ;
https://nvidia.github.io/TensorRT-LLM/latest/features/disagg-serving.html ;
https://nvidia.github.io/TensorRT-LLM/latest/commands/trtllm-serve/trtllm-serve.html

- **Pool.** `free_gpu_memory_fraction` default 0.9 of the FREE memory after the model (CLI alias
  `--kv_cache_free_gpu_memory_fraction`); `max_tokens` sizes the cache and the lesser allocation wins. Block size is set at
  engine creation, power of 2 and above 1; the 2024-11-08 blog says adjustable 64 down to 2 (block 64 to 8 gave up to 7%
  TTFT). Manager: `use_kv_cache_manager_v2` default `auto`, falls back to the V1 C++ manager. Allocator internals:
  still UNVERIFIED (only that two managers exist and `auto` falls back to V1 is confirmed, v1.4.0rc1 `kvcache.md`).
- **Reuse.** `enable_block_reuse` on by default. Radix search tree, match key is a 256-bit hash digest per block that
  depends on the preceding tokens. `enable_partial_reuse` default on; `copy_on_partial_reuse` copies matched tokens into a
  new block so several requests can partially reuse one block. `cache_salt` restricts reuse to equal salts. Multimodal key =
  BLAKE3(UUID || content); the `trtllm-serve` page says multimodal is not compatible with reuse while the KV page defines a
  key: the contradiction is CONFIRMED in both pages at v1.4.0rc1 (`commands/trtllm-serve/trtllm-serve.rst` "not compatible with
  ``kv_cache_reuse``", `features/kvcache.md` "BLAKE3(UUID || Content)"); which holds per model is still UNVERIFIED.
- **Host offload.** `host_cache_size` (bytes, default 0 = off): evicted GPU blocks are copied to host, stay in the tree,
  and are copied back on reuse. `secondary_offload_min_priority` default 35: blocks below it are dropped. Example script
  `llm_kv_cache_offloading.py`. Numbers in the table. The same blog restates "14x on H100, 28x on GH200" vs recompute; that
  was wrong, CORRECTED: the blog (2024-10-28) never says 28x; it says up to 14x on x86 + H100 PCIe vs recompute (5x at ISL 1024,
  14x at ISL 7168) and GH200 "up to 2x more speedup for TTFT compared to offloading on x86-H100"; 14 x 2 is not a published
  number. PCIe was quoted at 128 GB/s for the H100 test (CONFIRMED).
- **Retention.** `KvCacheRetentionConfig` with `TokenRangeRetentionConfig` (token range, priority 0-100, optional
  `duration_ms`); `decode_retention_policy` for generated tokens. Dependent blocks are evicted before their sources
  (blog 2024-11-08).
- **KV dtype.** `KvCacheConfig(dtype=...)`, default `auto`; `fp8` can be forced; `nvfp4` needs a ModelOpt checkpoint and
  Blackwell. FP8 KV listed for Blackwell, Rubin, Hopper, Ada, Ampere; NVFP4 KV only Blackwell sm100/103 and only for
  LLaMA-v2/3 and Qwen-3. INT8 KV not on the current page: CONFIRMED (v1.4.0rc1 `features/quantization.md` lists only FP8 KV and NVFP4 KV).
- **Disagg.** `cache_transceiver_config.backend: NIXL` is the only documented backend (UCX default transport,
  alternative `LIBFABRIC`). Dynamo is one of two ways to run disagg (the other is `trtllm-serve` with an orchestrator).
- **Attention variants.** Sliding window through a per-layer `max_attention_window` list (blocks leaving the window are
  freed). MLA is not discussed on the KV page: CONFIRMED (no "MLA" or "latent" in v1.4.0rc1 `features/kvcache.md`; it covers MHA, MQA, GQA).
- **Enable.** `trtllm-serve <model> --config config.yml` with `kv_cache_config: {free_gpu_memory_fraction, enable_block_reuse,
  host_cache_size, dtype}`; one override `--set kv_cache_config.enable_block_reuse=false`. Only `enable_block_reuse` was
  shown verbatim; the rest is composed from field names.
- **L4 / Ada.** The support-matrix fetch failed (404). Ada is listed, CONFIRMED: v1.4.0rc1 `docs/source/supported-hardware.md` reads
  "NVIDIA Ada Lovelace: L20, L40/L40S"; L4 is not named. The quantization page confirms FP8 KV on Ada.

### 3.4 NVIDIA Dynamo

Engine-agnostic layer (TensorRT-LLM, vLLM, SGLang) in Rust with Python extension points: frontend, KV-aware router,
workers (optionally split into prefill and decode), a Planner that moves GPUs between prefill and decode from TTFT / ITL
SLOs, KVBM for tiers, NIXL for transfer. https://docs.nvidia.com/dynamo/v-0-9-0/design-docs/overall-architecture ;
launch blog 2025-03-18 (URL in the table). Quickstart: `python3 -m dynamo.frontend --discovery-backend file` avoids etcd;
works on one GPU, aggregated, example Qwen3-0.6B. https://docs.nvidia.com/dynamo/getting-started/quickstart

- **KVBM tiers and life cycle.** G1 GPU, G2 pinned CPU, G3 local NVMe (or NFS / Lustre / GPFS; can onboard straight to G1),
  G4 object store via NIXL. Block states Reset -> Partial -> Complete -> Registered (visible, dedup by sequence hash);
  register emits a StoreEvent, drop a RemoveEvent. G1 -> G2 is a CUDA copy; G2 -> G3 goes through NIXL (POSIX, or GDS if
  available); write-through semantics. Offload policies `pass_all | presence | presence_lfu` (min LFU count default 8),
  AND-combined; `onboard.mode` `inter` (async, default) or `intra` (sync, layer-wise). Knobs: `DYN_KVBM_CPU_CACHE_GB`,
  `DYN_KVBM_DISK_CACHE_GB`, `DYN_KVBM_OBJECT_*`, `DYN_KVBM_MAX_CONCURRENT_TRANSFERS`, `use_gds` (default false). Guidance:
  CPU cache at least 100 GB, disk at least CPU; "if the CPU cache is smaller than the device cache, KVBM churns".
  https://docs.nvidia.com/dynamo/v1.2.0/design-docs/component-design/kvbm-design.md ;
  https://docs.nvidia.com/dynamo/components/kvbm (dev)
- **Doc drift.** In dev / v1.6.0-era docs the offload guide lists LMCache (vLLM), HiCache (SGLang) and FlexKV (vLLM) as
  backends, "each worker uses one offloading backend"; KVBM supported vLLM and TensorRT-LLM, not SGLang, in v1.2.0.
  KVBM in v1.6.0, CORRECTED: it is still shipped. The v1.6.0 tag has the KVBM configuration reference
  (`docs/fern/pages/reference/components/kvbm-configuration.mdx`), the `lib/bindings/kvbm` README ("works with vLLM,
  TensorRT-LLM, and SGLang"), launch scripts `examples/backends/vllm/launch/agg_kvbm.sh`, `disagg_kvbm.sh`, `disagg_kvbm_2p2d.sh`,
  and Rust crates `kvbm-engine`, `kvbm-logical`. But the local offload tutorial (`cli/kv-cache-offloading/overview.mdx`) lists only
  LMCache, HiCache, FlexKV ("alternatives, not cache layers to stack"), so KVBM is no longer the front door; "first class" is
  our wording and is not stated by NVIDIA. Eviction (design doc `lib/kvbm-logical/docs/advancements.md`, v1.6.0): v1 inactive
  pool orders by `priority`, then `returned_tick` ("LRU-like"); `kvbm-logical` offers LRU, MultiLRU (4 frequency tiers from a
  TinyLFU tracker), hashmap + ReusePolicy, lineage; which one the worker uses by default was not traced.
  https://docs.nvidia.com/dynamo/user-guides/kv-cache-offloading ;
  https://github.com/ai-dynamo/dynamo/blob/v1.6.0/lib/kvbm-logical/docs/advancements.md
- **NIXL.** Point-to-point transfer library with plugins over CPU / GPU memory and file, block, object storage; Linux only.
  Plugins named: UCX, GDS, GDS_MT, POSIX, OBJ, Mooncake, AZURE_BLOB, HF3FS, GUSLI, UCCL, GPUNETIO, LIBFABRIC. Blog: async,
  non-blocking, policy engine picks the backend; transports NVLink, InfiniBand, RoCE, Ethernet. Release version and date
  of NIXL: v1.5.0, 2026-09-30 (latest release when checked, GitHub releases API), CONFIRMED. https://github.com/ai-dynamo/nixl
- **Disagg transfer.** The prefill engine computes KV, NIXL copies it VRAM to VRAM to the decode engine, non-blocking.
  `PrefillRouter` picks the prefill worker, injects its result into the decode request, then routes to decode.
  https://docs.nvidia.com/dynamo/v1.2.0/design-docs/disaggregated-serving.md
- **KV-aware router.** Workers publish stored / removed events; a KVIndexer keeps a global radix tree with worker IDs.
  Cost (lower wins) = `(prefill_blocks - weighted credits for device / host / disk / shared hits, floor 0) *
  prefill_load_scale + decode_blocks`; parameters `overlap_score_credit`, `prefill_load_scale`, `host_cache_hit_weight`,
  `disk_cache_hit_weight`, `shared_cache_multiplier`, `router_temperature`. `--no-router-kv-events` gives an approximate
  TTL mode. https://docs.nvidia.com/dynamo/v1.2.0/design-docs/component-design/router-design.md
- **Disagg results (all vendor, "projected, subject to change" in the blog).**

| Claim | Workload | HW | Source |
|---|---|---|---|
| up to 30x more requests served | DeepSeek-R1 671B, TRT-LLM, FP4, 32K/8K | GB200 NVL72 | launch blog 2025-03-18 |
| more than 2x throughput | Llama 70B, vLLM, FP8, 3K/50 | Hopper (H100) | launch blog 2025-03-18 |
| single node about 30% throughput per GPU; two nodes more than 2x | R1-Distill-Llama-70B FP8, vLLM, 3K/150 | H100 | v0.9.0 architecture page (undated) |

- **Hardware requirement.** The K8s doc says Dynamo needs RDMA for disaggregated serving, aggregated does not; it quotes
  about 98 s TTFT over TCP vs 200-500 ms over RDMA with no model or hardware given (anecdotal).
  https://docs.dynamo.nvidia.com/dynamo/kubernetes-deployment/operate/disaggregation-communication (URL as returned:
  `.../operate/disagg-communication`). No NVIDIA doc was found for PCIe-only boxes.
- **One node, 1-2 GPUs.** KVBM / LMCache host offload on 1 GPU is documented (K8s example: Qwen3-0.6B, 1 GPU, 20 GB host
  tier, memory limit 40Gi) and needs no RDMA. The router needs 2 or more workers. Disagg needs at least one prefill and one
  decode worker; 2-GPU guidance, CORRECTED: the v1.6.0 disagg overview says the
  vLLM / SGLang / TensorRT-LLM `launch/disagg.sh` presets start the frontend and both workers "pinned to separate GPUs ...
  Requires 2 GPUs"; it gives no interconnect (PCIe vs NVLink) guidance (`docs/fern/pages/cli/disaggregated-serving/overview.mdx`).

### 3.5 LMCache

A KV management layer outside the engine: reuse across requests, sessions and instances; can run as a standalone daemon
(the cache survives an engine crash); multiprocess (MP) architecture released 2026-04; P2P CPU-memory sharing moved from
experimental to production in a Jan 2026 update. Backends and enable flags are in the table. CacheBlend reuses KV of
non-prefix chunks (RAG) and recomputes a few tokens to repair cross-attention; CacheGen compresses KV to a bitstream for
network fetch. https://github.com/LMCache/LMCache ; https://docs.lmcache.ai/

### 3.6 Mooncake

Paper: Kimi's platform; prefill and decode in separate clusters; idle CPU / DRAM / SSD of GPU servers pooled into a
disaggregated KV cache; KV-centric scheduler; prediction-based early rejection under overload. FAST 2025 Best Paper
(README, 2025-02-25). Open source parts: Transfer Engine (multi-NIC RDMA, topology aware) and Mooncake Store (DRAM + SSD
tiers, striping, zero-copy, replicas, pinning); integrations per the table (README as of Oct 2026).
https://arxiv.org/abs/2407.00079 ; https://github.com/kvcache-ai/Mooncake . On one box it matters only as an SGLang HiCache
backend; the README (v0.3.14-rc1) lists TCP, RDMA, EFA, NVMe-oF, NVLink, CXL transports (a shared-memory transport is not named,
  CORRECTED); their single-node speed is still UNVERIFIED.

## 4. What this means for us

**Our workload (note 20).** Every turn re-sends the whole conversation, there is no system prompt, no shared RAG documents,
corpus bodies start at random offsets. So 48-59% of prompt tokens repeat the user's own earlier tokens, only 0.2-1.0% come
from other sessions. 45% of requests of 3000 tokens or more are first turns (rag, code) that nothing can cache.

**Offload verdict from note 20 (simulation, not a measurement).** Offload helps only when the host pool is several times
the GPU pool. On 1 x L4 (GPU pool 199,770 tokens, 72 KiB per token): +16 GB write-through gives -1 to -2% prefill busy,
+32 GB -13%, +64 GB -20 to -24%, +128 GB -25 to -32%. The PCIe reload is not the limit: a 10x slower reload moves busy by 0.03
at most. A shared pool across GPUs only substitutes for sticky routing, which is already in `src/gateway`.

**How the frameworks line up against that verdict.**

```
 published gain                       why it does not transfer directly
 vLLM 2-22x TTFT (H100, 8B)           GPU prefix cache was disabled in that test; our GPU pool already hits ~15-38%
 TRT-LLM up to 14x (H100 PCIe)        H100, 70B, multi-turn; no L4 number exists
 SGLang HiCache up to 6x, -80% TTFT   8-GPU boxes (H20-3e, H800), shared documents / agent sessions
 Dynamo KVBM 2.2-12x TTFT             H100, 20K-token multi-turn, Qwen3-8B
 Dynamo router 3x TTFT                needs 2+ workers; random routing is the baseline, we already route by prefix hash
 Mooncake +75% requests               cluster scale, RDMA
```

All published gains are either on H100-class hardware or at cluster scale, with recompute (or no cache) as the baseline.
Our baseline already contains a GPU prefix cache and sticky routing, and our hit rate is limited by the pool size, not by
the link. FP8 KV is the cheap first step: it doubles GPU capacity (computed from the vLLM dtype page) before any offload.

**The one open test (note 20 §5.3, not run).** 1 x L4, SGLang `--enable-hierarchical-cache --hicache-size 64` (write-through
default) vs radix only, U 260 and 520, warm-up of at least 20 min, 10-min window. Falsifiable prediction: hit 23 -> 36% (20 min
warm-up) and prefill busy -16%. The host needs more than 64 GB free RAM; the Modal 2 x L4 containers had 32 GB in total.
The earlier HiCache run with `--hicache-size 8` (8 GB = 108k tokens, smaller than the 154k GPU pool) gave no gain; the
simulation reproduces it. HiCache's eviction policy is LRU by default (CONFIRMED in code, §3.2), which matches the LRU assumption of note 20's
whole-segment model (the simulation is still a model, not the code).

**TensorRT-LLM (note 22).** The screen was prepared and then run once on 2026-10-14 (plan `trtllm-l4-screen`, session 19b,
1 x L4 on Modal, FP8, 1 seed): standard attainment 0.667 at U 260 and 0.672 at U 320 against vLLM 0.861 at U 320; the gate
(+10%) was not met and TRT-LLM on L4 was stopped. Single stream TPOT was 80 ms vs about 23 ms for vLLM, cause not found.
That result says "slower in this setup", not "slower in general". Its host offload and priority eviction were never tried
on our workload, and TensorRT-LLM publishes no L4 offload number.

**Single machine, 1-2 GPUs, in one list.**

1. Useful: the CPU tier (not disk, not S3, not RDMA stores), and only with a host pool several times the GPU pool.
2. Not needed on one box: Dynamo's router (needs 2+ workers; our gateway already does prefix-hash routing), NIXL / RDMA
   disagg (the K8s doc says disagg needs RDMA), Mooncake.
3. Cheapest first: FP8 KV, sticky routing, then (optional, gated on host RAM) the single-GPU HiCache test above.
4. Where the published gains could matter for a real deployment and not for our generator: a long shared system prompt or
   shared top-k documents (note 20 §6).

## 5. Seminar extras

### 5.1 Multimodal KV

One visual token costs the same KV bytes as one text token (same decoder), so image cost = visual tokens x bytes per token.

| Model | Pixels per visual token | Range / budget | Source |
|---|---|---|---|
| LLaVA-1.5 | 336 px CLIP ViT-L/14 gives 24 x 24 = 576 tokens (computed; count CONFIRMED: the FastV paper says "LLAVA process 336x336 images into 576 tokens" and VisionZip Table 1 "the vanilla number of visual tokens is 576"; HF `LlavaConfig` default `image_seq_length=576`) | fixed | https://arxiv.org/abs/2310.03744 (v2, 2024-05-15) |
| Qwen2.5-VL | 28 x 28 (patch 14, 2x2 merge; seen only in code, model card says "rounded to multiple of 28") | 4-16384 tokens per image | https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct |
| Qwen3-VL | 32 x 32 (patch_size 16, spatial_merge_size 2; computed from config) | video: temporal_patch_size 2 | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/raw/main/config.json |
| Gemma 3 27B | fixed 256 tokens per image (`mm_tokens_per_image`) | fixed | https://huggingface.co/unsloth/gemma-3-27b-it/raw/main/config.json (mirror of a gated repo) |

- Qwen3-VL report: videos sampled at 2 fps; cap 2048 frames and under 224K video tokens in total; each temporal patch is
  prefixed with a text timestamp. The 2x2 merge into 1 token is in the report; the 32 px figure is our derivation.
  https://arxiv.org/abs/2511.21631 (2025-11-26)
- Worked example (computed): Qwen3-VL-8B has 36 layers, 8 KV heads, head_dim 128, bf16, so 2 x 36 x 8 x 128 x 2 =
  147,456 B = 144 KiB per token. A 1024 x 1024 image is about 1024 tokens, about 144 MiB. One minute of video at 2 fps with an
  assumed 256 tokens per frame pair (60 pairs) is about 15,360 tokens, about 2.1 GiB.
- Pruning visual tokens cuts KV directly. FastV prunes after layer 2 by attention: about 45% FLOPs cut on LLaVA-1.5-13B,
  ECCV 2024; layers 0-2 still hold full KV (https://arxiv.org/abs/2403.06764). VisionZip prunes inside the vision encoder
  (https://huggingface.co/papers/2412.04467). VLCache (title: "Computing 2% Vision Tokens and Reusing 98%"; abstract, read 2026-10-23: on par with full recomputation
  while computing only 2-5% of the tokens, 1.2x-16x TTFT speedups; it reuses non-prefix cache for a repeated image;
  https://arxiv.org/abs/2512.12977 v2). VisionZip at 64 of 576 tokens on LLaVA-1.5 keeps 96.2% of TextVQA with its 30-minute
  projector tuning (VisionZip ‡) and 95.4% training-free (Table 1).
- Caching in serving: vLLM adds the image hash as an extra key to every block covering the image placeholder, so blocks
  match only for the same image at the same position; a processor cache holds HF processor output; V1 `EncoderCacheManager`
  caches vision-encoder outputs with eviction and a token budget. https://docs.vllm.ai/en/latest/design/prefix_caching/ ;
  https://docs.vllm.ai/en/latest/design/mm_processing/ ;
  https://docs.vllm.ai/en/stable/api/vllm/v1/core/encoder_cache_manager/
- Across turns the image KV is reused only if every earlier token plus the same image is identical; editing earlier text
  breaks the chain (consequence of the block-hash design).

### 5.2 Architectures that shrink KV

Full attention: `bytes = 2 x L x H_kv x d_head x bytes_per_elem` (MHA: H_kv = H; MQA: 1; GQA: between). MLA:
`L x (kv_lora_rank + qk_rope_head_dim) x bytes`, one shared latent, no factor 2. DeepSeek-V2 reports -93.3% KV vs
DeepSeek 67B and 5.76x throughput (https://arxiv.org/abs/2405.04434, 2024-05-07). Sliding window caps a layer at
`W x bytes_per_token`. Linear attention / SSM layers keep a fixed-size state per sequence, no per-token KV.

| Model | Config (source) | Computed bytes per token (bf16) |
|---|---|---|
| Qwen3-32B (GQA) | 64 layers, 8 KV heads, head_dim 128. https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json | 2x64x8x128x2 = 262,144 B = 256 KiB |
| DeepSeek-V3 (MLA) | 61 layers, kv_lora_rank 512, qk_rope 64. https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json | 61x(512+64)x2 = 70,272 B = 68.6 KiB; vs naive MHA (128 heads x (192 K + 128 V) x 61 x 2 = 4,997,120 B = 4.77 MiB) about 71x smaller (our comparison) |
| Mistral-7B-v0.1 (GQA + SWA) | 32 layers, 8 KV heads, head_dim 128, window 4096. https://huggingface.co/mistralai/Mistral-7B-v0.1/raw/main/config.json | 131,072 B = 128 KiB; cap 4096 x 128 KiB = 512 MiB per sequence |
| Gemma 3 27B (5 local : 1 global) | 62 layers, 16 KV heads, head_dim 128, window 1024, pattern 6 (mirror https://huggingface.co/unsloth/gemma-3-27b-it/raw/main/config.json) | per layer 8,192 B; all-global 496 KiB per token; with SWA 10 global layers (62 // 6; assignment CONFIRMED: transformers v4.57.0 `configuration_gemma3.py` marks layer i global when (i+1) % 6 == 0, so layers 5, 11, ..., 59) = 80 KiB per token + 52 local layers capped near 416 MiB; at 128k context about 66.6 GB vs 11.2 GB, about 6x less |
| Qwen3-Next-80B-A3B (hybrid) | 48 layers, full_attention_interval 4 gives 12 full-attention layers (computed), 2 KV heads, head_dim 256; 36 Gated DeltaNet layers. https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json | 2x12x2x256x2 = 24,576 B = 24 KiB per token, plus a fixed DeltaNet state per sequence of 36 x 32 x 128 x 128 = 18.9 M elements, about 38 MB bf16 (about 75 MB if fp32; state dtype still UNVERIFIED: it is an engine setting; vLLM v0.32.0 `mamba_ssm_cache_dtype` default "auto" means "inferred from the model config" (bfloat16 in config.json); the real dtype per engine was not checked) |

Ratio for the talk: 256 KiB (GQA, 32B) -> 24 KiB (hybrid, 80B) -> 68.6 KiB (MLA, 671B). Models differ in size, so compare
within a parameter class. The Qwen3-Next "10x throughput over 32K context" claim is for the Base model vs Qwen3-32B-Base
(model card). For our model class: Qwen3-4B's 72 KiB per token is the figure note 20 uses.

### 5.3 Prefix-cache side channels

A prefix hit returns the first token sooner, so TTFT leaks whether a prefix was cached by someone else.

- **Early Bird (Song et al.).** Co-tenant, black-box API, measures TTFT of its own requests. Target SGLang v0.3.0 on
  Llama-3.1-70B-GPTQ-INT4: per-token TTFT miss about 0.45 ms vs hit about 0.22 us. One sample: TPR 0.88 / FPR 0.10; ten
  samples: TPR 0.99 / FPR 0.003. Prompt stealing recovers 89.0% per token with about 112.7 queries and 5.64 guesses per
  token, about $0.001 per token on DeepSeek-chat (2025-03-05 prices). About 15 filler requests of about 200 tokens evict the
  cache in about 5 s. Defence: share only in units of K tokens (simulation: K=4 cuts recovery 91.5% -> 49%).
  https://arxiv.org/abs/2409.20002 (v1 2024-09-30, v5 2025-10-21; read v5 HTML https://arxiv.org/html/2409.20002v5)
- **Auditing Prompt Caching (Gu et al., ICML 2025).** Normal API account, KS test on TTFT of crafted prompts. Global
  cross-user sharing found at 7 providers (Azure embedding, Deep Infra, Fireworks, Lepton, OpenAI embedding model, Perplexity,
  Replicate; audit Sept-Oct 2024); per-org at Anthropic (Claude 3 Haiku) and OpenAI GPT-4o mini; per-user at DeepSeek.
  Detection is stable for prompts of about 1000 tokens or more; full-prompt extraction was not practical in their tests.
  Disclosed Oct 2024, at least 5 providers changed behaviour or docs. https://arxiv.org/abs/2502.07776 (2025-02-11)
- **vLLM CVE-2025-46570 / GHSA-4qjh-9fv9-r85r.** Timing channel in the chunk-based prefix cache, versions below 0.9.0,
  published 2025-05-28, CVSS 3.1 score 2.6 (Low), fix PR #17045, reported AUC 0.99 with an 8-token prefix.
  https://osv.dev/GHSA-4qjh-9fv9-r85r (search snippet).
- **Defences.** vLLM `cache_salt` goes into the hash of the first block, so only same-salt requests reuse KV; xxhash is
  non-cryptographic with collision risk in multi-tenant use (https://docs.vllm.ai/en/latest/design/prefix_caching/).
  TensorRT-LLM has `cache_salt` too (§3.3). OpenAI: "Caches are not shared across organizations"; `prompt_cache_key` only
  routes (https://developers.openai.com/api/docs/guides/prompt-caching). Anthropic: isolated between organizations, also per
  workspace on the Claude API; TTL 5 min default, 1 h option
  (https://platform.claude.com/docs/en/docs/build-with-claude/prompt-caching).
- **Takeaway.** Isolation scope (global, org, user) is the design choice. A per-user salt stops cross-user leakage but also
  cross-user sharing (shared system prompts), so hit rate drops. Delay, noise or block-granular sharing reduce the signal, not
  remove it. For us: the gateway serves one internal tenant and sessions share almost nothing (note 20 §1), so the cost of
  per-session salting would be small; this is our reading, not a measurement.

## 6. Not verified

Copied from the four inputs; none is promoted to a fact.

**Open frameworks**
- vLLM default block size 16. CONFIRMED 2026-10-23 (see Verification).
- `--swap-space` status in current vLLM. CORRECTED 2026-10-23: gone in v0.32.0.
- `--enable-prefix-caching` default in v1. CONFIRMED 2026-10-23: True.
- HiCache eviction policy. CONFIRMED 2026-10-23 in code: LRU by default (L1 and L2).
- LMCache-SGLang integration details (single indirect source: the HiCache page).
- LMCache CacheBlend / CacheGen defaults (still unverified); LMCache eviction: CONFIRMED 2026-10-23, LRU default.
- All vendor throughput numbers (Novita, Ant, SGLang 6x) beyond the blog text.
- The PCIe / prefill arithmetic of the input (128 KB per token for Llama-3.1-8B, about 20 ms reload, 0.5-1.5 s prefill on an
  L4): own arithmetic, not from sources; we do not use it above.
- Mooncake single-node performance; Mooncake eviction (not read).
- Break-even of reload vs recompute: not measured in any source.
- Disk / NVMe tier gain on one box: no primary-source number found.
- Correction kept: PagedAttention is arXiv 2309.06180 (an earlier ID, 2310.06180, was wrong).

**TensorRT-LLM**
- Which release tag equals the docs commit 0372799. CONFIRMED 2026-10-23: v1.4.0rc1.
- Allocator internals (still unverified).
- Multimodal compatibility with block reuse (two pages differ; may depend on the model). Still unverified; the contradiction itself is CONFIRMED at v1.4.0rc1.
- "28x on GH200" = 14x x 2 is our reading. CORRECTED 2026-10-23: the blog has no 28x; GH200 is up to 2x vs x86-H100 offload.
- No L4 / L40S offload numbers (none found); PCIe-attached GPUs benefit less than H100 PCIe 5 (reasoning only).
- INT8 KV cache on current versions; MLA handling on the KV page. CONFIRMED 2026-10-23: neither appears (v1.4.0rc1).
- MPI backend of the disagg transceiver in earlier versions.
- GPU support matrix (fetch failed with 404); the secondary summary naming Ada. CONFIRMED 2026-10-23 from `supported-hardware.md`: Ada L20, L40/L40S; L4 not named.

**Dynamo**
- KVBM eviction policy. CORRECTED 2026-10-23: found in the repo design doc (priority then LRU-like; pluggable in `kvbm-logical`), default of the worker not traced.
- KVBM status and support matrix in v1.6.0 (CORRECTED 2026-10-23: still shipped, not in the offload tutorial); exact v1.6.0 text of all pages (v1.2.0 text may differ).
- NIXL release version and date. CONFIRMED 2026-10-23: v1.5.0, 2026-09-30.
- Behaviour and performance of disagg on PCIe-only 1-2 GPU boxes; whether UCX falls back to cuda_ipc / PCIe / shared memory
  on one host; whether PCIe P2P works without NVLink in the UCX path.
- The model and hardware behind "98 s vs 200-500 ms".
- Dates of the v0.9.0 architecture-page numbers.
- Any independent benchmark of Dynamo.
- No official 2-GPU disagg guidance. CORRECTED 2026-10-23: `disagg.sh` presets "Requires 2 GPUs"; no interconnect guidance.

**Seminar extras**
- LLaVA-1.5 576-token count (computed, abstract only names the encoder). CONFIRMED 2026-10-23 (FastV paper text, VisionZip Table 1).
- VisionZip "96.2% on TextVQA with 64 tokens" (search summary). CORRECTED 2026-10-23: 96.2% is the tuned variant (VisionZip ‡), training-free VisionZip is 95.4%; the ICCV 2025 supplement numbers (KV -49.5% for FastV and
  VisionZip, MMStar -2.0 vs +0.1) are secondhand and not used above.
- VLCache details beyond the title. CORRECTED 2026-10-23: abstract says 2-5% of tokens computed, 1.2x-16x TTFT speedup.
- vLLM `EncoderCacheManager` design rationale (API doc only).
- SGLang pad-value mapping of image hashes (`MM_PAD_SHIFT_VALUE + (mm_hash % 2^30)`): CONFIRMED 2026-10-23 in SGLang's own
  source (v0.5.20 `schedule_batch.py` L254-256, `MM_PAD_SHIFT_VALUE = 1_000_000`). SGLang mapping from API `cache_salt` to `extra_key` and any launch flag.
- Gemma 3 global-layer assignment (62 // 6 = 10 is computed). CONFIRMED 2026-10-23: layers 5, 11, ..., 59 (transformers v4.57.0).
- Qwen3-Next DeltaNet state dtype (still unverified).
- Mamba / SSM hybrids (Jamba, Nemotron-H): not researched, no numbers.
- Prefix caching for hybrid models needing state snapshots at block boundaries: not researched.
- Whether PR #17045 introduced `cache_salt`; CVE-2026-105752 (dropped `cache_salt` on `/v1/responses`, fixed 0.30.0) is a
  snippet only.
- Start date of Anthropic workspace isolation.

## 7. Honest limits

- Desk research through a summarizing fetch tool: wording, field names and some numbers may be off; key ones need a re-read
  before they go in the report or the slides.
- Versions differ per framework (see the legend); the Dynamo pages mix v0.9.0, v1.2.0, dev and "latest" v1.6.0.
- Every gain in §2 is vendor-reported, on different GPUs, models and workloads; they are not comparable with each other and
  none was reproduced here. No L4 number exists for any offload tier in these sources.
- Our own evidence on offload is note 20's CPU simulation and a prediction not yet tested on a GPU. Its limits (synthetic
  generator, simplified whole-segment LRU, no queueing, no PCIe contention) apply to §4.
- Notes 20 and 22 are cited as they stand in the repo; this note adds no new measurement.

## 8. Sources

Read 2026-10-23 unless a date is given.

| Topic | URL | Date / version |
|---|---|---|
| PagedAttention | https://arxiv.org/abs/2309.06180 | Sep 2023 |
| vLLM releases | https://github.com/vllm-project/vllm/releases | v0.32.0, 2026-10-18 |
| vLLM prefix caching | https://docs.vllm.ai/en/latest/design/prefix_caching/ | page dated 2026-06-23 |
| vLLM KV connectors | https://docs.vllm.ai/en/latest/features/disagg_prefill/ | page dated 2026-10-03 |
| vLLM offload usage | https://docs.vllm.ai/en/latest/features/kv_offloading_usage.html | latest dev preview |
| vLLM CLI | https://docs.vllm.ai/en/latest/cli/serve/ | latest dev preview |
| vLLM KV dtype | https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/ | latest dev preview |
| vLLM offload blog | https://vllm.ai/blog/kv-offloading-connector | 2026-01-08 |
| vLLM multimodal processing | https://docs.vllm.ai/en/latest/design/mm_processing/ | latest dev preview |
| vLLM encoder cache | https://docs.vllm.ai/en/stable/api/vllm/v1/core/encoder_cache_manager/ | stable API doc |
| SGLang RadixAttention | https://lmsys.org/blog/2024-01-17-sglang/ | 2024-01-17 |
| SGLang HiCache blog | https://lmsys.org/blog/2025-09-10-sglang-hicache/ | 2025-09-10 |
| SGLang HiCache design | https://docs.sglang.io/advanced_features/hicache_design.html | no version |
| SGLang prefix caching (third party) | https://www.mintlify.com/sgl-project/sglang/concepts/prefix-caching | no version |
| LMCache | https://github.com/LMCache/LMCache ; https://docs.lmcache.ai/ | no version |
| CacheBlend | https://arxiv.org/abs/2405.16444 | arXiv |
| CacheGen | https://arxiv.org/abs/2310.07240 | arXiv |
| Mooncake paper | https://arxiv.org/abs/2407.00079 | arXiv |
| Mooncake repo | https://github.com/kvcache-ai/Mooncake | README as of Oct 2026 |
| TensorRT-LLM KV cache | https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html | commit 0372799, 2026-10-19 |
| TensorRT-LLM quantization | https://nvidia.github.io/TensorRT-LLM/latest/features/quantization.html | same build |
| TensorRT-LLM disagg | https://nvidia.github.io/TensorRT-LLM/latest/features/disagg-serving.html | same build |
| trtllm-serve | https://nvidia.github.io/TensorRT-LLM/latest/commands/trtllm-serve/trtllm-serve.html | same build |
| TensorRT-LLM GH200 offload blog | https://developer.nvidia.com/blog/nvidia-gh200-superchip-accelerates-inference-by-2x-in-multiturn-interactions-with-llama-models/ | 2024-10-28 |
| TensorRT-LLM early reuse blog | https://developer.nvidia.com/blog/5x-faster-time-to-first-token-with-nvidia-tensorrt-llm-kv-cache-early-reuse/ | 2024-11-08 |
| Dynamo launch blog | https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/ | 2025-03-18 |
| Dynamo architecture | https://docs.nvidia.com/dynamo/v-0-9-0/design-docs/overall-architecture | v0.9.0 |
| Dynamo KVBM design | https://docs.nvidia.com/dynamo/v1.2.0/design-docs/component-design/kvbm-design.md | v1.2.0 |
| Dynamo KVBM config | https://docs.nvidia.com/dynamo/components/kvbm | dev |
| Dynamo offload guide | https://docs.nvidia.com/dynamo/user-guides/kv-cache-offloading | dev |
| Dynamo router | https://docs.nvidia.com/dynamo/v1.2.0/design-docs/component-design/router-design.md | v1.2.0 |
| Dynamo disagg design | https://docs.nvidia.com/dynamo/v1.2.0/design-docs/disaggregated-serving.md | v1.2.0 |
| Dynamo K8s RDMA | https://docs.dynamo.nvidia.com/dynamo/kubernetes-deployment/operate/disaggregation-communication | dev |
| Dynamo quickstart | https://docs.nvidia.com/dynamo/getting-started/quickstart | dev |
| NIXL | https://github.com/ai-dynamo/nixl | version not shown |
| LLaVA-1.5 | https://arxiv.org/abs/2310.03744 | v2, 2024-05-15 |
| Qwen2.5-VL card | https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct | model card |
| Qwen3-VL config / report | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/raw/main/config.json ; https://arxiv.org/abs/2511.21631 | report 2025-11-26 |
| FastV / VisionZip / VLCache | https://arxiv.org/abs/2403.06764 ; https://huggingface.co/papers/2412.04467 ; https://arxiv.org/pdf/2512.12977 | 2024-03-11 / HF paper page / arXiv |
| DeepSeek-V2 (MLA) | https://arxiv.org/abs/2405.04434 | 2024-05-07 |
| Model configs | Qwen3-32B, DeepSeek-V3, Mistral-7B-v0.1, Gemma 3 mirror, Qwen3-Next: URLs in §5.2 | config.json files |
| Early Bird | https://arxiv.org/abs/2409.20002 | v5, 2025-10-21 |
| Auditing prompt caching | https://arxiv.org/abs/2502.07776 | 2025-02-11 (v2 2025-07) |
| vLLM CVE | https://osv.dev/GHSA-4qjh-9fv9-r85r | published 2025-05-28 |
| OpenAI prompt caching | https://developers.openai.com/api/docs/guides/prompt-caching | docs page |
| Anthropic prompt caching | https://platform.claude.com/docs/en/docs/build-with-claude/prompt-caching | docs page |
| Our notes | `docs/notes/20-kv-reuse-offload.md`, `docs/notes/22-trtllm.md` | 2026-10-12, 2026-10-13/14 |

## 9. Verification 2026-10-23

Second pass, read-only (no GPU, Modal or cloud). Each claim marked UNVERIFIED above was checked against the primary source
at the version named. Fetched with `curl` / a summarizing fetch tool; code claims were read from the raw files at the tag.
Count over the 27 rows: 14 CONFIRMED, 8 CORRECTED, 5 still UNVERIFIED (one claim can appear in several places above).

| # | Claim | Verdict | Evidence (version) |
|---|---|---|---|
| 1 | vLLM default block size 16 | CONFIRMED | `DEFAULT_BLOCK_SIZE: ClassVar[int] = 16` in `vllm/config/cache.py` (v0.32.0) |
| 2 | vLLM prefix caching on by default in v1 | CONFIRMED | `enable_prefix_caching: bool = True`, same file (v0.32.0) |
| 3 | vLLM `--swap-space` still exists | CORRECTED: removed | no `swap_space` in `vllm/config/cache.py` or `vllm/engine/arg_utils.py` (v0.32.0), none on the CLI page |
| 4 | vLLM OffloadingConnector keys and `lru` / `arc` | CONFIRMED (already in §3.1, re-read) | kv_offloading_usage page, dated 2026-10-22: `eviction_policy` "built-in `lru`/`arc`, or a custom CachePolicy name", default `lru`; `spec_name` `CPUOffloadingSpec` (default) or `TieringOffloadingSpec`; `--kv-offloading-backend` choices "lmcache", "native" |
| 5 | HiCache eviction policy | CONFIRMED in code: LRU by default | `HiRadixCache.evict` / `evict_host` use `self.eviction_strategy` ([hiradix_cache.py#L1206](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/mem_cache/hiradix_cache.py#L1206), [#L1356](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/mem_cache/hiradix_cache.py#L1356)), built from `eviction_policy` ([radix_cache.py#L347](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/mem_cache/radix_cache.py#L347)); our run's `server_args`: `'radix_eviction_policy': 'lru'`; the design page names no policy (sglang v0.5.20) |
| 6 | KVBM eviction policy | CORRECTED | not in user docs; in `lib/kvbm-logical/docs/advancements.md` (dynamo v1.6.0): v1 inactive pool "priority (u32) first, then returned_tick ... LRU-like"; `kvbm-logical` backends LRU, MultiLRU (TinyLFU), hashmap + ReusePolicy, lineage. Default of the shipped worker not traced: still open |
| 7 | KVBM status in Dynamo v1.6.0 | CORRECTED | still shipped: `docs/fern/pages/reference/components/kvbm-configuration.mdx`, `lib/bindings/kvbm/README.md`, `examples/backends/vllm/launch/agg_kvbm.sh`, `disagg_kvbm.sh`; but `cli/kv-cache-offloading/overview.mdx` lists only LMCache, HiCache, FlexKV, and the dev offload page does not mention KVBM. Release v1.6.0 = 2026-10-22 (GitHub releases) |
| 8 | TensorRT-LLM release tag of docs commit 0372799 | CONFIRMED: v1.4.0rc1 (release candidate, 2026-10-22) | GitHub compare `v1.4.0rc1...0372799` returns "identical" |
| 9 | TRT-LLM host offload (`host_cache_size` bytes, default 0; `secondary_offload_min_priority` 35; prioritized LRU 0-100; block size power of 2 > 1) | CONFIRMED | `features/kvcache.md` (commit 0372799 = v1.4.0rc1) |
| 10 | TRT-LLM "28x on GH200" | CORRECTED: not in the blog | blog 2024-10-28 says up to 14x (x86-H100, PCIe 128 GB/s) vs recompute and GH200 "up to 2x more speedup ... compared to offloading on x86-H100"; no "28x" in the page text |
| 11 | TRT-LLM INT8 KV, MLA on the KV page | CONFIRMED absent | `features/quantization.md` lists FP8 KV and NVFP4 KV; `features/kvcache.md` has no MLA (v1.4.0rc1) |
| 12 | TRT-LLM supports Ada | CONFIRMED (L4 not named) | `supported-hardware.md`: "NVIDIA Ada Lovelace: L20, L40/L40S" (v1.4.0rc1) |
| 13 | TRT-LLM multimodal vs block reuse | still UNVERIFIED | both statements exist at v1.4.0rc1: trtllm-serve "not compatible with ``kv_cache_reuse``" and kvcache.md `BLAKE3(UUID || Content)`; which holds per model not tested |
| 14 | TRT-LLM allocator internals | still UNVERIFIED | only the two-manager fact (`use_kv_cache_manager_v2` `auto`) is read |
| 15 | LMCache eviction | CONFIRMED: LRU default | v0.5.6: `lmcache/v1/config.py` `cache_policy` default "LRU" (also LFU, FIFO, MRU in `storage_backend/cache_policy`); multiprocess path `EvictionConfig` Literal "LRU", "ARC", "IsolatedLRU", "noop"; L2 eviction opt-in per adapter (dev `l2_eviction.md`) |
| 16 | LMCache CacheBlend / CacheGen defaults | still UNVERIFIED | not read |
| 17 | NIXL release | CONFIRMED | v1.5.0, 2026-09-30 (latest release when checked) |
| 18 | Dynamo 2-GPU disagg guidance | CORRECTED | v1.6.0 `cli/disaggregated-serving/overview.mdx`: `launch/disagg.sh` "pinned to separate GPUs ... Requires 2 GPUs"; no PCIe vs NVLink guidance |
| 19 | Mooncake single-node speed; shared-memory transport | CORRECTED / still UNVERIFIED | README v0.3.14-rc1 lists TCP, RDMA, EFA, NVMe-oF, NVLink, CXL, no shared-memory transport; single-node speed not found |
| 20 | LLaVA-1.5 576 visual tokens | CONFIRMED | FastV (arXiv 2403.06764 HTML): "LLAVA process 336x336 images into 576 tokens"; VisionZip Table 1: "vanilla number of visual tokens is 576"; HF `LlavaConfig` default `image_seq_length=576` |
| 21 | VisionZip 96.2% TextVQA at 64 tokens | CORRECTED | arXiv 2412.04467 Table 1, 64 tokens: VisionZip ‡ (30-min projector tuning) TextVQA 56.0 vs 58.2 = 96.2%; training-free VisionZip 55.5 = 95.4% |
| 22 | VLCache "98% reused, 2% recomputed" | CORRECTED | title says 2% / 98%; abstract: "only 2-5% of the tokens to compute, yielding 1.2x-16x TTFT speedups" (arXiv 2512.12977 v2) |
| 23 | SGLang image hash folded into radix key | CONFIRMED | `MultimodalDataItem.set_pad_value`: hash -> `pad_value = 1_000_000 + hash % 2^30` replaces image tokens in `input_ids` ([schedule_batch.py#L254](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/managers/schedule_batch.py#L254), [#L426](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/managers/schedule_batch.py#L426)); class comment "enabling per-image RadixAttention caching" (v0.5.20) |
| 24 | vLLM CVE-2025-46570 details | CONFIRMED | advisory GHSA-4qjh-9fv9-r85r: low, CVSS 3.1 score 2.6, vllm < 0.9.0 (fixed 0.9.0), AUC 0.99 with an 8-token prefix (0.571 with 1 token); tested on vLLM v0.5.1, LLaMA2-70B-GPTQ, chunk_size=2 |
| 25 | Gemma 3 27B global layers | CONFIRMED: 10, layers 5, 11, ..., 59 | transformers v4.57.0 `configuration_gemma3.py`: full attention when `(i + 1) % sliding_window_pattern == 0`, pattern 6 (config.json: 62 layers) |
| 26 | Qwen3-Next DeltaNet state dtype | still UNVERIFIED | engine setting; vLLM `mamba_ssm_cache_dtype` default "auto" = inferred from the model config (bfloat16); real dtype per engine not checked |
| 27 | Hybrid models need prefix-cache state snapshots | still UNVERIFIED | vLLM v0.32.0 `CacheConfig.mamba_cache_mode` ("none" / "align" ...) and `mamba_block_size` exist, so snapshots at block boundaries are plausible; not researched |

### 9.1 Does `cached_tokens` count tokens loaded back from the HiCache host tier? (sglang v0.5.20)

**Yes.** Tokens loaded from the host tier (L2) count in `cached_tokens`, the field our `prefix_hit` reads
(`src/measure/adapters/client.py` reads `usage.prompt_tokens_details.cached_tokens`; the run used `--enable-cache-report`).
Code path, in order:

1. Match: `HiRadixCache.match_prefix` returns the device-resident prefix plus `host_hit_length`, the length of evicted
   (host-only) nodes on the path ([hiradix_cache.py#L1741-L1771](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/mem_cache/hiradix_cache.py#L1741)).
2. Admission: when the scheduler admits the request it calls `tree_cache.init_load_back(...)`; the loaded tokens are appended to
   the request's prefix: `req.prefix_indices = torch.cat([req.prefix_indices, new_indices])`
   ([schedule_policy.py#L1450](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/managers/schedule_policy.py#L1450); `host_loaded_length` set at L1400-L1412).
3. The extend batch takes `prefix_lens = [len(r.prefix_indices) for r in reqs]`, so the loaded tokens are inside the prefix
   ([schedule_batch.py#L2645](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/managers/schedule_batch.py#L2645)).
4. `cached_tokens` accumulation: `new_cached = pre_len - req.already_computed; req.cached_tokens += new_cached`
   ([schedule_batch.py#L2733-L2734](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/managers/schedule_batch.py#L2733)). The split by tier is computed once on the first chunk with
   `split_cached_prefix_by_tier(prefix_len=len(req.prefix_indices), host_hit_len=req.materialized_host_hit_len(), ...)`
   ([#L2737-L2753](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/managers/schedule_batch.py#L2737)): `cached_tokens_device`, `cached_tokens_host`, `cached_tokens_storage`.
5. Reporting: the scheduler sends `req.cached_tokens` and `cached_tokens_details`
   ([output_streamer.py#L260-L263](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/managers/scheduler_components/output_streamer.py#L260), details at
   [#L85-L113](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/managers/scheduler_components/output_streamer.py#L85)); the tokenizer manager puts them in `meta_info`
   ([tokenizer_manager.py#L2396-L2420](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/managers/tokenizer_manager.py#L2396)); the OpenAI layer turns `cached_tokens` into
   `usage.prompt_tokens_details.cached_tokens` only when `--enable-cache-report` is set
   ([usage_processor.py#L40-L46](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/entrypoints/openai/usage_processor.py#L40),
   [serving_chat.py#L731](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/entrypoints/openai/serving_chat.py#L731)).

Consequences for note 20 and the 64 GB run (Step 158):

- The 23.1 -> 34.6 % and 16.0 -> 29.2 % `prefix_hit` values therefore include host-tier hits, which is what the simulation
  predicted (hit counted whether the block is on GPU or host). The gain is not an artefact of a separate counter.
- Only host hits that were actually loaded count: `materialized_host_hit_len = min(host_hit_length, host_loaded_length)`
  (a declined load-back is re-prefilled and not credited, [schedule_batch.py#L1381](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/managers/schedule_batch.py#L1381)). `load_back` is
  skipped when fewer than `load_back_threshold = 10` tokens are on the host or the memory quota is exceeded
  ([hiradix_cache.py#L211](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/mem_cache/hiradix_cache.py#L211), [#L1412](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/mem_cache/hiradix_cache.py#L1412)).
- Free split: `meta_info["cached_tokens_details"]` = `{"device": X, "host": Y}` (plus `storage` with an L3 backend). The
  harness does not read it today; reading it would show how much of the hit came from the host tier.
- With chunked prefill the counter is updated per chunk but the tier split only on the first chunk (comment at L2737-L2739);
  `cached_tokens` is not double counted after a retraction (`retracted_stain`).
