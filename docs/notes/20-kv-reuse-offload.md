# 20 — KV offload, a shared KV pool and PD: a CPU simulation of prefix reuse on our workload

*2026-10-12 · CPU only, nothing run on a GPU. Code: `src/predict/domain/kv_stream.py` (the benchmark's request stream with
prefix identity), `src/predict/domain/kv_reuse.py` (GPU / host pools, routing, PD), `src/cli/kv_reuse.py`; config
`config/kv_reuse.yaml`. Re-run: `make kv-reuse` (~11 min on 10 cores; `ARGS=check` alone takes seconds). Outputs:
`results/analysis/kv_reuse/` (`check.csv`, `warmup.csv`, `sharing.csv`, `tables.md`; `grid.csv` is regenerated, not in git).*

**Question.** Would KV-cache offloading (GPU VRAM -> host RAM), a KV pool shared by 2-4 GPUs, or both, cut the prefill load
of our assistant workload — and does any of it combine with prefill/decode disaggregation (PD)? Decide on data before a GPU
session.

```
 the stream      the load generator itself: run_users' rngs, stationary start, sample_session, the prompt builder's draws
 a prompt        segments with prefix identity: [chat-template head][class head][corpus body @ offset][answer][message]...
 a pool          GPU: 199 770 tokens / L4 (SGLang FP8 + FP8 KV log)  ·  host: 16 / 32 / 64 / 128 GB at 72 KiB / token
 topologies      1 / 2 / 4 L4 x round_robin · prefix_hash (sticky) · random (= least_loaded) · length_aware
                 x host none / private / shared, write-through or write-back  ·  PD 1P+1D 1P+3D 2P+2D 3P+1D
 cost            prefill 0.2 ms / token (L4, note 12) · reload 3 us / token (ESTIMATE) x 1 / 3 / 10
 window          steady: 60 min warm-up + 60 min counted · bench: 5 min + 10 min (what a measured level does)
 seeds           0 1 2 (tables: mean), pages 16 and 1
```

## 1. The sharing structure our generator really produces

Token counts are exact by construction: the prompt builder makes every message exactly `n_tok` tokens of the Qwen3
tokenizer. The template overheads (3 tokens `<|im_start|>user\n`, 10 for the rag instruction line, ~19 for a code instruction,
5-8 per message wrap) and the corpus stream lengths (offset range of the builder's `randrange`) were measured with the cached
Qwen3-4B-Instruct-2507 tokenizer on `data/corpus` part `load` (chat 141 189, rag 2 997 940, code 3 961 626 tokens, 1 815 code
instructions; `stream_tokens.json`). A unit test checks the simulated draws leave the rng in the same state as the real builder,
so a user's sessions, lengths and think times are the ones a GPU run with that seed sends.

Read from the code (`workload/spec/domain/prompts.py`, `measure/domain/users.py`): every turn re-sends the whole conversation
(the real answers included); corpus bodies start at a random offset ("no shared accidental prefix"); there is no system prompt
(Qwen3-2507's template adds none); rag and code sessions are single-turn. So **cross-user sharing is almost nil by design**:
only the template head, the rag instruction line, a code instruction drawn twice, and the rare same-offset corpus body.

```
 share of prompt tokens (steady window, 3 seeds, U 150-1100)      own session   other sessions   new
 repeats of earlier tokens of ...                                  48-59 %       0.2-1.0 %        40-52 %
 requests with turn >= 1: 53-58 %

 long prompts (>= 3000 tokens, U 520, seed 0): 28 % of requests, 58 % of prompt tokens  (the "29 % / 60 %" of note 16)
   of these, 45 % are first turns: rag 427, code 156, chat 97 of 680 -> NOT cacheable by anything
   55 % are chat follow-ups (history + a short message) -> cacheable
   with a perfect cache the requests that still prefill >= 3000 NEW tokens: 13 % (from 28 %)
```

No shared-document RAG, no shared system prompt: real deployments often have both; the generator does not, so they are **not**
simulated (§6).

## 2. Is the simulation consistent with what we measured? Yes, closely

Same conditions as the measured runs (seed, users, window, page size, pool size from the run's own log):

```
 run                                                       measured   simulated
 note 07 §4, SGLang radix on, U 498, page 1, pool 154 343    14.9 %     14.9 %   (821 requests vs 826 measured)
 note 07 §4, HiCache --hicache-size 8 (host 8 GB)            14.6 %     14.9 %, host hits 0  -> "no gain" reproduced
 7a vLLM U 450, page 16, pool 211 392                        13.3 %     14.5 %
 8b vLLM levels on one engine U 150/225/300/600/750/900      20.1 14.6 17.2 11.9 8.5 8.3 %
                                                             20.5 14.3 16.9 11.3 8.3 10.2 %  (U 900: +1.9, queueing not modelled)
 same note-07 stream with an INFINITE GPU pool                -         28.2 %
```

Why HiCache gave nothing: `--hicache-size 8` is 8 GB = 108 k tokens of host pool, SMALLER than the 154 k-token GPU pool,
and HiCache writes through (the host copy shadows the GPU). A host pool only adds what does not fit on the GPU, so it must be
several times the GPU pool. Note 07 said "the pool never filled"; the simulation says the opposite: it filled and evicted, but
the host tier was too small to keep anything extra.

Why the hit is only ~15 % although ~53 % of tokens are re-sent history: the GPU pool forgets fast. It holds 2-4 min of new KV
traffic at U 260 (841 tokens/s), 2 min at U 520, ~1 min at U 1100, while a user's think time has median 116 s, mean 351 s,
p90 ~1 570 s. Two causes, not one (note 13 §3 blamed only the short window): (a) a 10-min level after 5 min warm-up sees few
long histories (infinite-pool hit 28 % vs 48-53 % steady) and (b) the GPU pool evicts most histories before the user returns.

The +9 points standard of the prefix cache (note 07) came from ~15 % fewer prefill tokens. The simulation has no queue, so it
cannot predict attainment; it predicts prefill tokens. The direction agrees with the measurement; nothing contradicts it.

## 3. Results (steady state, page 16, mean of 3 seeds; hit = GPU + host share of prompt tokens; busy = prefill busy fraction per cache GPU, reload x1)

Page 1 vs 16 differs by <= 0.3 points everywhere (histories are thousands of tokens). Seed spread of a hit share: +-2-3 points.
Reload cost x3 / x10: busy +0.002 to +0.03 at most (128 GB, U 520-1100); it never changes a conclusion below.

### 3a. 1 x L4: offload (one host pool)

```
 U                        150             225             260             520
 no cache        busy     0.196           0.298           0.335           0.677
 GPU pool only   hit/busy 37.9 % / 0.122  32.8 % / 0.200  31.0 % / 0.231  21.6 % / 0.531
 + 16 GB write-through    39.0 / 0.120    33.8 / 0.197    32.1 / 0.227    22.7 / 0.523    -1 to -2 %   (no)
 + 16 GB write-back       45.5 / 0.107    41.0 / 0.176    39.8 / 0.202    31.0 / 0.468    -12 %
 + 32 GB write-through    46.1 / 0.106    41.8 / 0.174    40.7 / 0.199    32.0 / 0.462    -13 %
 + 64 GB write-through    50.3 / 0.098    48.4 / 0.154    47.7 / 0.176    40.5 / 0.405    -20 to -24 %
 + 128 GB write-through   53.3 / 0.092    52.3 / 0.143    51.9 / 0.162    47.3 / 0.360    -25 to -32 %
 (% = prefill busy vs GPU pool only)
```

### 3b. 2 x L4 (2 replicas): routing and a host pool

```
 U                                 520             800             1100            (no cache busy 0.339 / 0.519 / 0.715)
 round_robin                       17.9 % / 0.278  13.6 / 0.449    10.9 / 0.638
 random (stands for least_loaded)  17.6 / 0.279    13.7 / 0.448    10.7 / 0.639
 prefix_hash (sticky)              30.6 / 0.235    24.8 / 0.391    20.2 / 0.571    -15 / -13 / -10 % vs round robin
 length_aware (15c, >= 3000 -> 0)  29.0 / 0.241    23.5 / 0.397    19.0 / 0.580    hits ~ sticky, but GPU 0 busy 0.295 / 0.485 / 0.705
 round_robin + 64 GB private       26.0 / 0.251    21.1 / 0.411    18.0 / 0.587
 round_robin + 64 GB shared        40.5 / 0.203    35.1 / 0.339    30.7 / 0.498    -27 / -25 / -22 % vs round robin
 sticky + 64 GB shared             40.5 / 0.202    35.1 / 0.338    30.7 / 0.497    -14 / -14 / -13 % vs sticky
 sticky + 64 GB private            40.4 / 0.202    35.0 / 0.339    30.6 / 0.498    = shared
 any route + 128 GB shared         47.3 / 0.180    43.0 / 0.298    39.4 / 0.437
```

### 3c. 4 x L4

```
 U                                 520             1100            (no cache busy 0.169 / 0.358)
 round_robin                       14.1 % / 0.145  9.0 / 0.325
 prefix_hash (sticky)              39.4 / 0.103    29.5 / 0.252    -29 / -22 % vs round robin
 length_aware (2 long + 2 short)   23.0 / 0.130    15.6 / 0.302    random inside a group loses locality; long GPUs max 0.160 / 0.371
 round_robin + 64 GB private       14.7 / 0.144    9.5 / 0.324     (16 GB per GPU: below its GPU pool -> nothing)
 round_robin + 64 GB shared        40.5 / 0.101    30.7 / 0.249
 sticky + 64 GB shared             40.7 / 0.101    30.8 / 0.247    -2 % vs sticky (no)
 sticky + 128 GB shared            47.3 / 0.089    39.4 / 0.217    -13 / -14 % vs sticky
```

### 3d. PD: the cache lives on the prefill GPU(s); busy = per prefill GPU

```
 U                                 520             800             1100
 1P+1D = 1P+3D (one cache)         21.6 % / 0.531  16.0 / 0.872    11.8 / 1.26  (overloaded)
 1P + 64 GB host                   40.5 / 0.405    35.1 / 0.677    30.7 / 0.996
 1P + 128 GB host                  47.3 / 0.360    43.0 / 0.596    39.4 / 0.873
 2P+2D least_loaded (~random)      17.6 / 0.279    13.7 / 0.448    10.7 / 0.639  = 2 x L4 colocated, same routes
 2P+2D sticky prefill              30.6 / 0.235    24.8 / 0.391    20.2 / 0.571
 3P+1D least_loaded                15.6 / 0.191    12.2 / 0.304     9.6 / 0.431
 3P+1D sticky prefill              36.3 / 0.144    30.0 / 0.242    25.8 / 0.354  -25 / -20 / -18 %
 3P+1D least_loaded + 64 GB shared 40.5 / 0.135    35.1 / 0.226    30.7 / 0.332
```

The decode GPUs hold no reusable prefix; the prefill side behaves exactly like the same number of colocated GPUs (same pool
in this model; in reality a PD prefill GPU has a bit more free KV because no decode batch lives there).

### 3e. What a measured 10-min level would show (page 1, seed 0, `warmup.csv`)

```
 case                     warm-up   GPU only: hit / busy   + 64 GB host: hit / busy   busy change
 1 x L4, U 260            5 min     16.9 % / 0.251         25.2 % / 0.226             -10 %
                          20 min    22.9 / 0.266           35.8 / 0.222               -16 %
                          60 min    24.7 / 0.239           41.1 / 0.188               -21 %
 1 x L4, U 520            5 min     15.1 / 0.454           25.4 / 0.400               -12 %
                          60 min    17.8 / 0.543           36.8 / 0.419               -23 %
 2 x L4 sticky, U 520     5 min     20.6 / 0.212           25.4 / 0.200                -6 %
                          60 min    25.4 / 0.246           36.8 / 0.209               -15 %
```

Our standard level (5 min warm-up, 10 min window) shows about half of the steady-state effect. A GPU test of offload needs a
warm-up of >= 20-60 min, or it will under-report.

## 4. Verdict in plain words

- **Offload (GPU -> host RAM) helps only if the host pool is several times the GPU pool.** At 8-16 GB (write-through) it
  adds nothing — exactly the HiCache result. At 64 GB per L4 it cuts prefill work by ~20-24 % in steady state, at 128 GB by
  ~25-32 %. The PCIe reload is not the problem (even 10x slower reload changes busy by <= 0.03). It does **not** touch the
  real bottleneck: long first-turn prompts (rag, code, 45 % of the >= 3000-token requests) are new tokens; head-of-line
  blocking and the strict tier stay as they are. It lowers the average prefill load, which helps the standard / relaxed
  tiers the way the radix cache did (+9 points from ~15 % fewer tokens).
- **A shared pool across GPUs is a substitute for sticky routing, not an addition.** With round robin, private caches lose
  locality (2 x L4: 17.9 % hit vs 30.6 % sticky; 4 x L4: 14.1 % vs 39.4 %). Sticky routing (`prefix_hash`, already in
  `src/gateway`) recovers it for free: -15 % prefill busy on 2 x L4 at U 520, -29 % on 4 x L4. A shared host pool on top of
  sticky routing equals a private one (difference <= 1 point) and adds only when it exceeds the GPUs' total pool (4 x L4 =
  800 k tokens = 59 GB: 64 GB adds 1 point, 128 GB adds 8).
- **PD combines with offload, but does not add reuse.** The cache sits on the prefill GPU(s) and behaves like the same number
  of colocated GPUs. 1P+xD has perfect locality but one GPU's pool and all the prefill on one GPU (busy 0.53 at U 520, > 0.87
  at 800 even with the cache; 64 GB host brings 800 down to 0.68). 2P / 3P layouts need sticky routing among the prefill GPUs
  (our `pd` policy is least-loaded = loses locality: 3P+1D 15.6 % vs 36.3 % hit at U 520). PD still moves the full KV of every
  prompt to the decode GPU, cache hit or not, and PD does not yet work on our L4 boxes (notes 18 / 19).
- **Length-aware routing (our best measured layout, 15c)** keeps nearly all the locality of sticky routing on 2 GPUs (29.0 %
  vs 30.6 %), so the 15c result already includes most of the cache benefit. On 4 GPUs, random-inside-a-group loses it
  (23 % vs 39 %).

## 5. Recommendation: do not build an offload or shared-pool stack now

1. **Build nothing in the KV layer** (no Mooncake store, no LMCache server, no vLLM MultiConnector): on our workload a shared
   pool buys nothing that sticky routing does not, and the bottleneck (uncacheable long first prompts) is untouched.
2. **Cheap, worth doing for any >= 3-GPU layout:** keep a session on one replica. For 4 x L4 that means `length_aware` with
   `prefix_hash` inside each group (a small gateway change, CPU-testable) instead of least-loaded inside the group; for PD with
   >= 2 prefill GPUs, sticky choice of the prefill GPU.
3. **Optional single GPU check, only if host RAM allows** (prepared 2026-10-23, not run: plans `one-l4-hicache-radix` 29a +
   `one-l4-hicache-64` 29b, 128 GiB Modal container, ~$9.8 for 3 seeds, runbook [`docs/ops/plans/hicache-offload.md`](../ops/plans/hicache-offload.md)): 1 x L4, SGLang `--enable-hierarchical-cache --hicache-size 64`
   (write-through default) vs radix only, same U (260 and 520), **warm-up >= 20 min**, 10-min window, read `prefix_hit` and
   attainment. Prediction to falsify: hit 23 -> 36 % (20 min warm-up) and prefill busy -16 %. The host needs > 64 GB RAM free
   for KV: the Modal 2 x L4 containers had 32 GB in total, the GCP L4 Studio is smaller — ask before paying for a bigger box.
   vLLM equivalents if ever needed: `--kv-transfer-config` with `OffloadingConnector` (CPU offload) or LMCache; a shared pool
   = SGLang HiCache + Mooncake store backend, or vLLM `MultiConnector` with `MooncakeStoreConnector` — all unverified here.

## 6. Honest limits

- **The reuse structure is our synthetic generator's**: history re-sent verbatim, no system prompt, no shared RAG documents,
  random corpus offsets. Real assistants with a long shared system prompt or shared top-k documents would see cross-user hits
  that make a shared pool more valuable. The answer re-sent by the client is assumed to tokenize back to the generated tokens
  (the measured hit rates match, so this holds well enough).
- **Simplified cache**: whole-segment LRU (a message or an answer is one unit), leaves first; no SGLang node splitting, no
  vLLM block-level free queue; the pool is not reduced by the KV of running requests (in reality ~10-20 % of it is busy);
  the HiCache / LMCache admission and prefetch policies are not modelled.
- **No queueing feedback**: response time = 0.2 ms x prompt + 30 ms x output without a queue, the same for every config;
  a faster prefill would shift arrivals in reality. Busy fractions are mean loads, not latency; attainment is not predicted.
- **PCIe contention is not modelled** (reload competes with weights traffic and, under PD, with the KV transfer); the
  3 us / token reload (72 KiB over ~25 GB/s) is an estimate, hence the x3 / x10 sensitivity.
- `least_loaded` is approximated by random choice (load is not modelled); its locality loss is the same as round robin's.
- PD: the prefill GPU's pool is taken equal to a colocated one; the KV transfer cost is not counted.
