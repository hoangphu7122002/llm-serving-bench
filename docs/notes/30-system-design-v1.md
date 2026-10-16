# 30 — System design v1: a serving endpoint (LLM + embedding + VLM) on a fixed fleet of K x L4 (2026-10-16)

Decided with the owner in a grilling session (one question at a time). Supersedes note 25 where they differ (note 25 assumed Modal autoscaling and a VLM on the LLM's GPU).
Extended by [note 33](33-system-design-v2-proxy.md) (stateless proxy, shared Redis queue, Batch API, event-driven scaling; replaces the gateway / controller / queue parts below).
Diagrams of this design (architecture, request flows, lifecycle, scaling loop, failure handling): [note 31](31-system-design-diagrams.md).
Scope: **one region**. The company will hand over **K L4 GPUs (K unknown)**; Modal is only the place where we measure the best configuration. Sizing for a given K is done when the company gives K and a user target.

## 1. Requirements
- Promise the **standard** SLO tier (TTFT <= 1 s, TPOT <= 50 ms, >= 0.90 of requests). Strict never passes on any layout we measured (ceiling ~0.71: ~29% of prompts are >= 3000 tokens); relaxed is the fallback tier.
- Three services: text LLM (chat, code, RAG answers), embedding (query and indexing, e.g. file search as IDEs do), VLM (images, rare, small traffic).
- Never drop a user request without a visible reason; fair between departments; survive a replica failure (N+1 inside the region).

## 2. Architecture (one region, K GPUs)
```
 users / tools ──► GATEWAY (>= 2 copies, stateless, OpenAI-style API, SSE)
                    1 auth (API key -> department)
                    2 rate limit: work-conserving fair share, two classes (chat > batch); over limit -> 429 + Retry-After
                    3 bounded queue, wait <= T = 30 s, "status: queued" SSE frames; fleet full -> serve at relaxed
                    4 router: by model name; LLM: length-aware (prompt >= 3000 tokens -> long, else short), least-loaded in group
                    5 measure: TTFT, TPOT, queue wait -> SLO attainment per tier and class, 5 min window -> /metrics
        ┌───────────────┼───────────────────────────┬────────────────────────────┐
        ▼ text          ▼ embedding                 ▼ images (and text if wanted)
  POOL LLM (SGLang)   POOL EMBEDDING (own container) POOL VLM (vLLM, on demand)
  Qwen3-4B FP8        Qwen3-Embedding-0.6B            Qwen3-VL-4B-FP8
  1 GPU per replica   query: shares an LLM GPU        starts on the first image request,
  long x a, short x b  (K <= 3), <= ~1 call/s         stops after 10 min idle (borrows a GPU
                      bulk indexing: borrows a GPU     from the LLM pool, gives it back)
                      off-peak (~36k tokens/s)
  CONTROLLER (one copy): in-flight per group, age of the oldest queued request, SLO attainment
                         -> start / drain replicas; lend / return GPUs to VLM and indexing
```
Region B exists only as a paragraph in the report (disaster recovery, symbolic); inside the region one replica of headroom (N+1) covers a GPU failure.

## 3. Decisions
| # | Topic | Decision | Why (evidence) |
|---|---|---|---|
| 1 | Out of capacity | queue with a deadline T = 30 s, then 503 + Retry-After; fleet full -> relaxed tier | admission control that rejected at once made standard worse (18n: 0.751 vs 0.838, 15% rejected) |
| 2 | Rate limit | fair share when contended (weights per department), hard cap only above ~3x the fair share; chat > batch | load is high by day, low by night: fixed caps would block idle capacity |
| 3 | Scale up / down | up: in-flight > 70% of the state's edge for 60 s, or queue wait p50 > 5 s; down: below 300 (4->2) / 100 (2->1) users and queue empty for 10 min, with drain <= 120 s; no spare warm replica in v1 | edges 225 / 640 / 1200; replica start ~3 min (assumed, not measured) |
| 4 | Disaster recovery | one region; region B described, not built; N+1 in region | owner |
| 5 | Final product | a table by K (users at standard, GPU split), measured vs extrapolated points marked | sizing waits for the company's K |
| 6 | VLM | K <= 2: no VLM; K >= 3: borrows one GPU on demand, returns it after 10 min idle; K >= 5: may be pinned if images are frequent | a VLM on the LLM's GPU broke the LLM (25c: 0.508) |
| 7 | Indexing | small updates through the query path; a large corpus borrows a GPU off-peak, low priority, checkpointed per chunk | co-hosted ceiling ~1 call/s = ~512 tokens/s per GPU (51 M tokens: ~7 h on 4 GPUs) vs ~36k tokens/s alone (~24 min) |
| 8 | Health measure | SLO attainment measured at the gateway (5 min window), per tier and class; alerts: standard < 0.90 for 5 min, queue at T, 503 rate > 1%, no /health, embedding p95 > 100 ms | same metric as the benchmarks |
| 9 | Failures and updates | /health every 5 s; replica without a first token -> transparent retry on another; mid-stream break -> `finish_reason: error` + "regenerate"; rolling update with drain; canary 10% is optional (later) | no standard exists to resume a stream |
| 10 | Containers and engines | one container, image and pool per service; engine per service by measurement (section 5) | owner: use each engine where it is best |

## 4. Client contract (UX of the API)
| System state | Server signal | User sees (suggested) |
|---|---|---|
| queued (<= T) | connection held, SSE `status: queued` + keep-alive pings | "Waiting in line..." with an estimate |
| replica or VLM starting | SSE `status: starting`, `estimated_time` | "The system is starting (~3 min)" |
| department over its share | 429 + `Retry-After` + RateLimit-* headers (IETF draft) | "Your department used its share, retry in X s" |
| out of capacity beyond T | 503 + `Retry-After` | "System busy, retrying" (client retry with jitter, capped total time) |
| stream broken | no `finish_reason` | "Regenerate" button |
- Precedents: Hugging Face 503 + `estimated_time` while a model loads (forum reports, old); 429 = your quota vs 503/529 = our capacity (Anthropic, OpenAI docs); Nielsen thresholds 0.1 / 1 / 10 s; show the reply bubble at once and stream (perceived latency = TTFT). No source on showing a queue position in chat: this frame set is ours and must be tested with real clients (many OpenAI-compatible clients ignore unknown SSE events).

## 5. Engine per service (measured)
| Service | Engine | Evidence | Open |
|---|---|---|---|
| LLM text | SGLang | best layout measured at 1 / 2 / 4 GPUs: standard holds at 225 / 640 / 1200 (3 seeds); length-aware routing +~2.8x over 1 GPU at 2 | vLLM looked better at 1 GPU in single seeds (U=225: 0.953, U=300: 0.912; 3 seeds at 320: 0.861 ± 0.045); no multi-replica run with vLLM |
| VLM | vLLM | images: SGLang holds standard at 350 users (0.958) and fails at 400 (0.756; 27c, 2 load workers, lag 31-34 ms); vLLM holds 300 and fails 400 (0.719; 27b, lag 60 ms: bracket only); text on the VL model: vLLM text-only 0.888 vs SGLang 0.605 (SGLang disables the prefill CUDA graph for multimodal models) | vLLM text is 1 seed; vLLM images not pinned between 300 and 400 |
| Embedding | vLLM or SGLang | alone on one L4: vLLM 68.8 calls/s at p95 60 ms, 33.9k tokens/s batch; SGLang 59.8 calls/s at p95 82 ms, 36.6k tokens/s batch | difference is small, one run each |

## 6. Measured numbers used
- LLM, SGLang, FP8 + FP8 KV, chunk 256: 1 x L4 standard 0.906 ± 0.017 at U=225 (24a), 0.886 ± 0.021 at 260 fails; 2 x L4 length-aware 0.931 ± 0.014 at 640, 0.894 ± 0.009 at 800 fails; 4 x L4 2 long + 2 short 0.924 ± 0.006 at 1200, 0.838 at 1500 fails. Dropped: TP2, PD split, sticky prefix, threshold 4000, admission control, TRT-LLM, MoE 30B-A3B (standard 0.669 already at U=160 on 2 x L4).
- Embedding sharing a GPU with the LLM (U=225, standard of the LLM; seed 1 unless noted): 0 calls/s 0.889; 0.2/s 0.882 (3 seeds 0.904 ± 0.020 vs 0.906 ± 0.017); 1/s 0.870; 2/s 0.858; 20/s 0.462. Trace mix needs ~0.08 calls/s at U=225 (~0.4 at U=1200 for the whole fleet).
- LLM + embedding + VLM on one GPU: LLM 0.508 ± 0.028, VLM TPOT p95 58-61 ms: the VLM leaves the LLM's GPU.
- Model choice rationale: note 27 (rule picks Qwen3-4B on an 18-month window; the embedding rule picked another model, kept Qwen3-Embedding-0.6B by the owner).

## 7. Not measured (assumptions)
1. Replica start time (~3 min), behaviour on a sudden spike, queue behaviour with real clients.
2. 3 GPUs and 5 or more GPUs (the table by K extrapolates ~300 users per GPU from 2 and 4).
3. Whether other tokenizers / prompt mixes of the company change the edges; the edges come from the repo's trace mix (chat 76.6 / rag 13.4 / code 10 %).
4. Preemption does not exist on a fixed fleet, but hardware failures do: N+1 and the health check cover them on paper, not by test.
5. vLLM as the LLM engine at 2 and 4 replicas.

## 8. Sizing method (when the company gives K)
- Users at standard ~ 300 x (K - borrowed GPUs), minus the N+1 replica; 1 / 2 / 4 GPU points are measured, others are extrapolated and marked.
- VLM borrows one GPU only for K >= 3; indexing borrows one off-peak. A table by K = 1 .. 8 lists users at standard, GPU split and which cells are measured.

## 9. Next
- 27c (pin the image edge), results PR for 26c / 27 / 28; 3 seeds for embedding at 1 call/s and the VL text on vLLM if one model for text and images is wanted.
- Prototype of the gateway (queue, fair share, SSE status frames) and the controller; software work is later.
