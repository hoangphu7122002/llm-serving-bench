# Chapter 2 fact check and audit (2026-10-23)

Sources: repo notes (`docs/notes/NN`), `configs/`, chapters 1, 3, 4, 5 of this branch; literature from arXiv abstract pages, USENIX pages and vendor docs (fetched 2026-10-23).
Status: ok = matches source; fixed = text changed; UNVERIFIED = could not confirm, softened or kept only at abstract level.

## 1. Repository numbers

| Claim | Source | Status |
|---|---|---|
| 36 layers, 32 query / 8 KV heads, head dim 128 | ch04 Table 1 (`config.json`) | ok |
| 4,022,468,096 parameters | `configs/models.yaml` | ok |
| mean request 2,004 prompt / 96 answer tokens | note 12, header | ok |
| 8.04 GFLOP per token; ridge 403 FLOP/B | ch04 Sec 4.1 | ok |
| decode intensity "about one" | ch04: 1 in bf16, 2 in FP8 (one request) | fixed (both given) |
| 0.197 ms per prompt token, 21.6 ms decode step, 110 tokens | note 12 section 4 | ok (110 = 21.6/0.197) |
| batch 32 step 29.5 ms | ch04 | ok |
| 147,456 / 73,728 B per token; 310 / 155 MB; 0.395 s; 0.05 % | ch04 Eq. kv; arithmetic | ok |
| pool 200,067 tokens, 9 running, 11 % at 225 users | note 32 section 4, ch04 | ok |
| 14.8 GB pool | arithmetic 200,067 x 73,728 (no measured GB) | fixed (marked as computed) |
| vLLM blocks 16, SGLang page 1 | note 20 header, `configs/kv_reuse.yaml` | ok |
| "paging was not what separated the engines" | no evidence | fixed: replaced by note 20 result (page 1 vs 16 changes hit by <= 0.3 points) |
| chunk 256, 8 steps, ~50 ms | arithmetic, ch05 | ok |
| "best chunk size depends on the load" | not shown | fixed: replaced with ch05 finding (misses move TPOT<->TTFT, no gain beyond spread) |
| vLLM 0.30.0, SGLang 0.5.20, TRT-LLM 1.3.0rc29 | ch05 Table setup, note 22 | ok |
| TRT-LLM 0.667 / 0.672 at 260 / 320 users | note 22 | ok |
| FlashInfer backend of final config | ch05 | ok |
| 90.4 % BurstGPT resent history | ch03 sessions | ok |
| hit 14.9 %, 8.2 points at 498 users, 59 ms | ch05 prefix, arithmetic | ok |
| hit low "because think time leaves few users with a 2nd turn" | note 20 section 2 names two causes (short level, GPU pool evicts) | fixed |
| our stream ~half resent history | note 20 section 2 (~53 %, 48-53 % steady) | added |
| split 0.000 vs 0.894 +- 0.009 at 800 users | ch01 contributions | ok |
| 300 GB/s, 13.4 vs 26.8 ms | ch04 | ok |
| INT4 3.4 GB, group 128; FP8 E4M3 block scales | `configs/models.yaml`, ch05 | ok |
| 242 vs 121 TFLOPS | ch04 Table gpu | ok |
| EAGLE-3 TPOT 33.9 -> 41.2 ms | ch05 sd | ok |
| answer medians "8 to 46" | ch03: 8 to 41 by source (46 only in KS table) | fixed (8 to 41) |
| offload: 0.2 ms/token, 3 us reload, 64 GB saves 20-24 % | note 20 header, 3a | ok (64 GB = 4.3-4.7x the pool) |
| 8 GB HiCache no gain "because pool never filled" | note 20 section 2 says pool did fill; 8 GB = 108k tokens < 154k GPU pool, write-through | fixed. NOTE: ch05 (line ~158, Table summary line ~62, line ~279) still says "pool never filled"; contradicts note 20, fix in ch05 |
| 225 users, Z 351.5 s, +3 s, 0.63 req/s, 2,285/h, 1.1 USD/h, 2,077, 205 | ch01, ch03, ch04 sim; arithmetic | ok; "205 users per dollar" reworded to one hour of service for 205 users; borderline edge explained by ch01 pass rule |
| TPOT "= one decode step" | ch01 defines TPOT as mean gap (E2E-TTFT)/(n-1) | fixed |
| Ch06 forward refs (split evidence, MoE, multi-LoRA), Ch07/08/09 content | chapters still stubs | open: check when written |

## 2. Literature claims

| Claim | Primary source | Status |
|---|---|---|
| Orca 36.9x vs FasterTransformer, GPT-3 175B, same latency | USENIX OSDI'22 page | ok |
| vLLM near-zero waste; 2-4x vs FasterTransformer and Orca | arXiv 2309.06180 | ok |
| vLLM prefix cache: hash of block tokens + parent, full blocks only | docs.vllm.ai design/prefix_caching | ok |
| vLLM default block 16 (as a default) | docs give no default | not claimed in text; text cites our runs (note 20) |
| Kwon et al. "three losses" | paper: reserved, internal, external fragmentation; plus no sharing | fixed wording |
| SGLang up to 6.4x; LRU leaf eviction; longest-prefix scheduling | arXiv 2312.07104 + paper | ok; baseline column fixed to "state-of-the-art systems of the time" |
| SGLang HiCache: host tier + storage backends | docs.sglang.io hicache_design | ok |
| Sarathi-Serve 2.6x Mistral-7B 1 A100, 3.7x Yi-34B 2 A100, stall-free | arXiv 2403.02310 | ok |
| DistServe 7.4x / 12.6x, >90 % | arXiv 2401.09670 | ok; goodput "90 %" softened to "a chosen target" (abstract does not define it) |
| Splitwise 1.4x at 20 % lower cost / 2.35x same cost+power; token phase no latest GPU; back-plane links | arXiv 2311.18677 | ok |
| Mooncake 75 % real, 525 % simulated; CPU/DRAM/SSD pool | arXiv 2407.00079 | ok |
| EAGLE-3 up to 6.5x; 1.38x at batch 64 in SGLang | arXiv 2503.01840 | ok; "usual argument" about batch rewritten as our untested reading |
| Andes 4.7x QoE or 61 % GPU saving | arXiv 2404.16283 v2 (v1 says 3.2x / 1.6x) | ok, version 2 named in table and bib note |
| Melange up to 77 % conversational | arXiv 2404.14527 | ok |
| Vidur <9 %, 1 h on CPU vs 42K GPU hours (LLaMA2-70B) | arXiv 2405.05465 | ok |
| Leviathan 2-3x on T5-XXL vs T5X | arXiv 2211.17192 | ok |
| BurstGPT concurrency varies by service; response/request length relations | arXiv 2401.17644 | ok |
| Azure 2024 traces from DynamoLLM study | AzurePublicDataset AzureLLMInferenceDataset2024.md | ok |
| Schroeder et al. open vs closed, scheduling policies | USENIX NSDI'06 paper | ok |
| MLPerf server: Poisson arrivals, metric = QPS meeting latency bound | arXiv 1911.02549 | ok |
| AWQ ~1 % salient weights, activation-aware; GPTQ second-order, 3-4 bits | arXiv 2306.00978, 2210.17323 | ok (AWQ wording tightened) |
| TRT-LLM KV cache: blocks, reuse, host offload (off by default) | nvidia.github.io TRT-LLM kvcache page | fixed: "paged" -> "in blocks" |
| Dynamo "transfer library" (NIXL for KV) | README mentions NIXL only for weights; docs pages empty to fetcher | UNVERIFIED -> removed; row now: KV-aware router, disaggregated workers, KVBM (GPU/CPU/SSD/remote) |
| LMCache: CPU memory, disk, remote storage | abstract: moves KV out of GPU, shares across engines/queries, offload + PD | fixed: tiers list removed, abstract-level wording |
| ServerlessLLM: start time of a replica | arXiv 2401.14351 (checkpoint loading, cold start) | ok |
| CacheGen compact bitstream for network | arXiv 2310.07240 | ok |
| CacheBlend non-prefix reuse with partial recompute | arXiv 2405.16444 | ok (wording made specific) |
| Prompt Cache: reusable prompt modules | arXiv 2311.04934 | ok |
| FlashAttention-2 work partitioning | arXiv 2307.08691 | ok |
| Positioning text: "on hardware the original papers did not use" | not checkable for all papers (Melange evaluates several GPU types) | fixed: "a setting none of the headline results above describes" |
| "rate-based papers give neither people nor price" | Melange gives cost | fixed: only think time is missing |

## 3. Bibliography (21 new + 2 docs)

- `cheng2025lmcache` -> renamed `liu2025lmcache` (first author Yuhan Liu; author list was already correct). Only ch02 cites it.
- `liu2024andes`: note added that numbers are from version 2.
- Authors, titles, arXiv ids match arXiv for all 21 entries.
- Human check still needed (venue/year/pages not on arXiv pages):
  - `schroeder2006open` pages 239-252
  - venues: `ainslie2023gqa` (EMNLP 2023), `pope2022scaling` (MLSys 2023), `reddi2020mlperf` (ISCA 2020), `agrawal2024vidur` (MLSys 2024), `fu2024serverlessllm` year (OSDI'24 per arXiv comment, year not shown), `vaswani2017attention` (NeurIPS 2017)
  - `sheng2023slora` (published at MLSys 2024?) and `yao2024cacheblend` (EuroSys 2025?) are cited as arXiv preprints; consider updating to the venue
  - `nvidia2026tensorrtllm`, `nvidia2026dynamo`: URLs of living docs; the Dynamo URL gave no content to the fetcher (README used instead)

## 4. Writing audit (STYLE.md)

- Intro: split one long colon-chained sentence into a 3-sentence roadmap paragraph; "paper numbers" -> "numbers from this study"; Little's law now points at Eq. ch01-little (not Ch4).
- Spine terms (users, edge, pass rule, tiers, TTFT, TPOT) referenced to Sec. 1.2 by `\ref`; TPOT definition aligned with Ch1.
- Unsupported mechanism claims removed or marked as our reading: paging vs engines, best chunk size, EAGLE-3 batch effect, prefix hit cause, HiCache cause.
- Positioning: removed the repeated "unit" paragraph, softened overclaims, added citations to every "prior work" cell, replaced "a service around the edges" (clash with the spine term "edge").
- Term drift: figure text "big model" -> "large model" (matches prose).
- No company names/logos beyond cited system names (Azure trace and NVIDIA appear only as cited sources/doc authors).

## 5. Build and layout

- `make -C docs/report pdf`: 0 errors, 0 undefined refs/cites, 0 Overfull (whole report).
- Half-empty float page with Table 6 alone fixed: tables 6 and 7 `\footnotesize`, `[!t]`, moved to the start of their sections.
- Figures: paged (label "1,180" overlapping hatch), radix ("3 tokens" contradicted caption), spec-decode ("no speedup" label crossed by curve) fixed in `ch02_figs.py` and regenerated.

> Reprice (2026-10-23): every price-dependent number in this file (1.1 USD/h, users per USD/h, USD per 100 users, scaling-simulation costs, "27 % lower") is superseded by `reprice.md`; the base is now 0.80 USD per L4-hour, GPU only.
