# 29 — Embedding model alone on one L4: maximum load (plan, nothing run, 2026-10-16)

Owner question: should the embedding model stay **co-hosted** with the LLM (a sidecar on the LLM's GPU, note 26) or get
**its own pool**? Note 26 measured the co-host side: the LLM loses ~0.02 standard attainment at ~1 call/s per GPU and
collapses at 20 calls/s (0.889 → 0.462). This note measures the other side: what ONE L4 serving only Qwen3-Embedding-0.6B
can do.

Two uses, two shapes of call:
- **Query embedding**: one call per RAG question, latency-sensitive. Owner limit: p95 <= 100 ms for <= 512 input tokens.
- **Indexing**: chunk files (IDE-style codebase indexing), embed the chunks in the background. Throughput matters, latency
  does not.

## Method
`PROBE_MODE: embedding` (`cli.probe --embedding`, `measure/domain/embed.py`, `measure/adapters/sidecar.py embed_closed_loop`).
- One embedding server alone on the GPU, no LLM. Closed loop: C clients, each sends its next `/v1/embeddings` call as soon as
  the last one returned. C = 1, 2, 4, … 256 (single), 1 … 64 (batch).
- Request modes: **single** = 1 input of 512 tokens per call; **batch** = 32 inputs of 512 tokens per call (a list `input`).
- Texts: corpus documents (rag class, as the sidecar) cut to exactly 512 tokens by the embedding model's own tokenizer
  (`PromptBuilder`); the server may append one end token (513 computed). 128 distinct texts, prefix / radix cache off, so a
  repeat is computed again.
- Per level: 10 s warm-up, then a 45 s window (extended to >= 200 calls, at most 60 s). A call counts when it ENDS in the
  window (closed loop: throughput = completions per second). Recorded: n, failures, calls/s, inputs/s (= chunks/s),
  tokens/s, latency p50 / p95 / p99 / max, window s → `probe/probe.json`, `probe/embed.parquet`, every call in
  `probe/levels/<variant>_<mode>_C=<c>.parquet`.
- Derived (`probe/embed-capacity.json`, report section "Embedding probe"):
  - **capacity at the query SLO** = the level with the most calls/s among levels with p95 <= 100 ms and 0 failures (single);
  - **saturation** = the most tokens/s of any level (batch), whatever the latency;
  - with the C where each is reached.

## Plans (both DRAFT, NOT RUN; backup account, weights already in its Volume)
| plan | session | engine | cap | cost (estimate) |
|---|---|---|---|---|
| `one-l4-embed-capacity-sglang` | 28a | SGLang `--is-embedding`, radix cache off, context 2048, mem 0.85, 512 running, prefill budget 32768 | 0.6 h | ~$0.4 |
| `one-l4-embed-capacity-vllm` | 28b | vLLM 0.30.0 `--runner pooling --convert embed`, no prefix cache, max-model-len 2048, 512 seqs, 32768 batched tokens | 0.6 h | ~$0.4 |

How each engine batches embeddings:
- **SGLang**: a list input becomes one request per item; the scheduler runs embedding requests as prefill-only batches and
  fills one forward pass with queued requests up to `max-prefill-tokens` (default 16384 = 31 x 513, so we raise it to 32768:
  a whole 32 x 513 call fits one pass). No decode, so no CUDA graph for decode.
- **vLLM**: the pooling runner schedules embedding requests like prefills; one step packs queued requests up to
  `max-num-batched-tokens` (32768) and `max-num-seqs` (512). Qwen3-Embedding pools the last token (its Sentence Transformers
  config), for which vLLM would turn prefix caching on by default: we turn it off for a fair, cache-free measurement.

## How to read the result
- **Query**: compare single's capacity at the SLO with the trace-mix query load: one embedding per rag request ≈
  **0.08 calls/s at U=225**, **~0.4 calls/s at U=1200**.
- **Indexing**: compare batch's saturation with the need. Example: 10,000 files x 10 chunks x 512 tokens ≈ 51 M tokens; done
  in 10 min that is **~85k tokens/s**.
- Load-generator check: one Python process sends all calls. If calls/s stops growing with C while p95 stays low, the client
  is the limit, not the GPU (GPU use is not sampled in this plan).

## Decision rule (numbers filled after the run)
- Co-hosting costs the LLM ~0.02 at ~1 call/s per GPU (note 26). **Co-host query embedding** while its load per LLM GPU stays
  under ~50% of that ceiling (≤ ~0.5 calls/s per GPU; the trace mix needs ~0.08 at U=225), so the LLM's loss stays well under
  0.02.
- **Separate pool for indexing** when the indexing throughput need is above what co-hosting can spare: at ~1 call/s x 512
  tokens a co-hosted sidecar gives only ~0.5k tokens/s per GPU, so the 85k tokens/s example needs a pool of
  ⌈85k / saturation tokens/s of one L4⌉ GPUs (from 28a / 28b).
- The pool's size for queries alone = ⌈query calls/s / capacity at the SLO⌉ (likely 1 GPU for any U we model).

| engine | single: calls/s at p95 <= 100 ms (C) | single: tokens/s there | batch: saturation tokens/s (C) | batch: chunks/s |
|---|---|---|---|---|
| SGLang (28a) | 59.8 (C=4, p95 82 ms) | 30,604 | 36,591 (C=64) | 71.5 |
| vLLM (28b) | 68.8 (C=4, p95 60 ms) | 35,201 | 33,856 (C=32) | 66.1 |

Results (2026-10-16, Qwen3-Embedding-0.6B alone on one L4, closed loop, one run each): both engines reach the same ceiling, ~36k tokens/s. Single 512-token queries: vLLM keeps p95 lower (60 vs 82 ms at C=4); SGLang saturates at 71 calls/s (p95 932 ms at C=64). Batch (32 x 512 tokens per call): SGLang +8% tokens/s (36.6k vs 33.9k), but no level meets p95 <= 100 ms (batch calls take seconds: 15.6 s to 28.9 s at saturation).
- Trace-mix query load is ~0.08 calls/s at U=225 (~0.4 at U=1200 for a fleet): ~170x below the single-GPU capacity. The ~1 call/s ceiling when sharing a GPU with the LLM (note 26) comes from the LLM being hurt, not from the embedding model.
- Indexing example (10,000 files x 10 chunks x 512 tokens = 51 M tokens): ~24-26 min on one GPU at ~34-36k tokens/s; sharing a GPU (~512 tokens/s per GPU at 1 call/s) it takes ~7 h on 4 GPUs.
- Decision (note 30): query embedding stays on the shared path (K <= 3) with a rate guard; bulk indexing borrows one GPU off-peak.
- Cost (estimate): ~$0.4 each.

## Assumptions to verify in a 3-minute smoke start on the GPU (not verifiable offline)
- SGLang 0.5.20: `--max-prefill-tokens` bounds one embedding batch as described; a list `input` returns one vector per item
  (the record step checks the flags exist in `sglang-help.txt`).
- vLLM 0.30.0 (read from the v0.30.0 source, `vllm/config/model.py`, `vllm/engine/arg_utils.py`): `--runner pooling` with
  `--convert embed` (no `--task embed` any more), `--no-enable-prefix-caching` (BooleanOptionalAction), `/v1/embeddings`
  with `model: default` (the preset's served name). The record step checks SGLang flags only: a bad vLLM flag fails at start.
