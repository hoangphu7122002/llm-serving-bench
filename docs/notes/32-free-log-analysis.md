# Note 32 - Free analyses of existing run logs (no GPU)

Inputs: downloaded run dirs of 24a, 25a, 26a, 26c, 27a, 27b, 28a, 28b (server.log, session.log, levels/*.parquet). Nothing re-measured.

## 1. Replica cold-start time

| Part | Time |
|---|---|
| Container + image (spawn -> first log) | 90-185 s |
| Setup before engine (record -> engine) | 41-55 s |
| SGLang engine (weights 1-6 s, CUDA graph 32-64 s) | 74-108 s |
| vLLM engine (torch.compile 51-95 s, graph 5-54 s) | 125-195 s |
| **Total to ready** | **SGLang ~220-270 s, vLLM ~270-420 s** |

- Old assumption 3 min -> use **4 min** (SGLang). `autoscale_sim.py` START_MIN = 4: spike violating minutes 4 -> 5, cost unchanged.
- 28a total (4382 s) is a timing artifact (wrong spawn mark), ignored.
- Setup and container time are Modal specific; AWS will differ (image pull, EBS).

## 2. Attainment by prompt length (24a, 1 x L4, U=225, 3 seeds pooled, 1120 requests)

| Prompt tokens | n | TTFT p50 | strict | standard | relaxed |
|---|---|---|---|---|---|
| <1k | 443 | 0.13 s | 0.76 | 0.92 | 0.98 |
| 1-3k | 411 | 0.42 s | 0.69 | 0.94 | 0.99 |
| >=3k | 266 | 1.02 s | 0.32 | 0.79 | 0.99 |
| all | 1120 | 0.40 s | 0.63 | 0.896 | 0.985 |

- Prompts >=3k (24%) drag standard down; <3k already pass 0.90. Supports long/short split. Pooled 0.896 vs reported 0.906: small TPOT-calc difference.

## 3. Little's law (24a, U=225)

L = lambda x W per seed: lambda 0.54-0.71 req/s, W 2.7-3.3 s, L = 1.7-2.2 requests in flight on average. Implied think time ~310-420 s per user, i.e. each simulated user sends one request every ~5-7 min. U is "registered users", not concurrent requests: ~2 in flight at the edge. Peak is higher (server log: 9 running, 12 queued).

## 4. KV peak (24a, SGLang)

Pool 200,067 tokens (FP8). Max token usage 0.11 (~22k tokens), max running 9. KV is not the limit on 1 x L4; prefill compute is. (Contrast: 3-model co-host leaves a 28.8k pool and breaks the LLM, note 26.)

## Not covered
Little's law and KV peak only for 24a; other runs not checked.
