# Lessons

A blog-style series about this repository: what we built to serve LLMs on one L4 and what the measurements showed. Readers are engineers new to the repo. Posts are in English only and short (series/concept up to 1,500 words, fieldnote/method up to 800); each opens with a "Key results" block and uses PNG figures drawn by scripts in `figures/`.

Posts are drafts here. The hub repo (`cms`) publishes only posts with `status: approved`.

## Kinds

| kind | question it answers | length | open with |
|---|---|---|---|
| `series` | what is this system and how does it work (branch A, parts 0-10) | 1,500-2,500 words | 3-5 line Motivation, then a results table |
| `fieldnote` | what surprised us (branch B, about 13 posts) | about 1,000 words | the symptom |
| `concept` | how does one mechanism work (KV cache, paged attention, ...) | 1,500-2,500 words | a worked numeric example |
| `method` | how do we measure or decide | 1,000-1,500 words | the question and the rule |

## Files

- `NN-slug.md`, flat, `NN` is a running number in the order files are created.
- `TEMPLATE.md` is the skeleton. `STYLE.md` is the writing checklist. Neither is a post.
- Front matter fields: `title`, `description`, `pubDatetime`, `kind`, `series`, `part`, `tags`, `status` (`draft`, `review`, `approved`).

## Checks before a human reads a draft

```bash
python scripts/lessons_check.py              # all posts
python scripts/lessons_check.py docs/lessons/NN-slug.md
```

1. Author writes.
2. `scripts/lessons_check.py` checks that numbers appear in the repo's sources, that nothing private leaks, and that the post has the required shape.
3. An independent reviewer checks every numeric sentence and flags prose that sounds machine-written.

Then `status` moves `draft` to `review` to `approved`. The user approves.

## Index

| file | kind | title | status |
|---|---|---|---|
| [01-anatomy-of-one-l4.md](01-anatomy-of-one-l4.md) | series | Anatomy of one L4 | approved |
| [02-trtllm-token-budget.md](02-trtllm-token-budget.md) | fieldnote | TRT-LLM and the 256-token budget | approved |
| [03-kv-cache-and-paged-attention.md](03-kv-cache-and-paged-attention.md) | concept | KV cache and paged attention | approved |
| [04-paper-model-vs-measured.md](04-paper-model-vs-measured.md) | fieldnote | Our capacity model was 17 times too optimistic | approved |
| [05-pdmux.md](05-pdmux.md) | fieldnote | pdmux on one L4: four attempts, no measurement | approved |
| [06-disaggregation-vs-length-aware.md](06-disaggregation-vs-length-aware.md) | fieldnote | Prefill/decode split lost to length-aware routing | approved |
| [07-int4-quality-gate.md](07-int4-quality-gate.md) | fieldnote | INT4 needs a quality gate, and bf16 ran out of memory | approved |
| [08-admission-control.md](08-admission-control.md) | fieldnote | Admission control did not rescue an overloaded gateway | approved |
| [09-vlm-prefill-graph.md](09-vlm-prefill-graph.md) | fieldnote | Serving a vision-language model: the prefill graph we lost | approved |
| [10-kv-offload-hit-rate.md](10-kv-offload-hit-rate.md) | fieldnote | Host KV offload: more cache hits, same SLO | approved |
| [11-gpu-memory-fraction.md](11-gpu-memory-fraction.md) | fieldnote | GPU memory fraction: 0.75 or 0.60 | approved |
| [12-serverless-gpu-traps.md](12-serverless-gpu-traps.md) | fieldnote | Serverless GPU traps for benchmarks | approved |
| [13-llamacpp-on-a-mac.md](13-llamacpp-on-a-mac.md) | fieldnote | llama.cpp on a Mac as a serving baseline | approved |
| [14-moe-spike.md](14-moe-spike.md) | fieldnote | A 30B MoE on two L4s: fast alone, out of users at 160 | approved |
| [15-aws-deployment-bugs.md](15-aws-deployment-bugs.md) | fieldnote | Bugs from deploying a serving stack on AWS | approved |
| [16-closed-loop-load.md](16-closed-loop-load.md) | method | Closed-loop load: users, not requests per second | approved |
| [17-slo-attainment-and-capacity.md](17-slo-attainment-and-capacity.md) | method | SLO attainment and capacity | approved |
| [18-continuous-batching-chunked-prefill.md](18-continuous-batching-chunked-prefill.md) | concept | Continuous batching and chunked prefill | approved |
| [19-prefix-caching.md](19-prefix-caching.md) | concept | Prefix caching: hash blocks or a radix tree | approved |
| [20-start-here.md](20-start-here.md) | series | Start here: serving an LLM on L4 GPUs | approved |
| [21-three-engines.md](21-three-engines.md) | series | vLLM, SGLang and TensorRT-LLM on one workload | approved |
| [22-sizing-the-kv-pool.md](22-sizing-the-kv-pool.md) | series | Sizing the KV pool | approved |
| [23-scaling-out.md](23-scaling-out.md) | series | Scaling out from one L4 to four | approved |
| [24-sharing-a-gpu.md](24-sharing-a-gpu.md) | series | Sharing one GPU between an LLM, embeddings and a VLM | approved |
| [25-the-endpoint.md](25-the-endpoint.md) | series | The public endpoint in front of the GPUs | approved |
| [26-serverless-gpu.md](26-serverless-gpu.md) | series | Serving on serverless GPUs: cold start, scale-to-zero and cost | approved |
| [27-what-we-would-do-next.md](27-what-we-would-do-next.md) | series | What we would do next | approved |
| [28-quantization.md](28-quantization.md) | concept | Quantization: bf16, FP8, INT4 and the FP8 KV cache | approved |
| [29-length-aware-routing.md](29-length-aware-routing.md) | concept | Length-aware routing: long and short replicas | approved |
| [30-choosing-engine-knobs.md](30-choosing-engine-knobs.md) | method | Choosing engine knobs: one at a time, against a noise band | approved |
