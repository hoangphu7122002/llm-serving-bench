# 39 - MacBook (llama.cpp) serving bench

Question: how does a laptop serve a small LLM, to compare with one L4 on Modal (SGLang, qwen3-4b, `--max-running-requests 8`)?

## Setup
- MacBook Pro M1 Pro (`MacBookPro18,1`), 16 GB, macOS 15, otherwise idle (an idle `ollama serve` was running, no model loaded).
- llama.cpp `llama-server` build 5150 (Homebrew), Metal, `-ngl 99 --flash-attn --cont-batching -c 16384`, port 8099.
- Model: `unsloth/Qwen3-4B-Instruct-2507-GGUF` Q4_K_M (2.5 GB). Same family as the Modal pool, but a 4-bit GGUF, not the pool's weights.
- Load: `endpoint/scripts/local_bench.py`, closed loop, 16 streaming chats per level, ~200-token prompt (unique prefix), `max_tokens=256`, one warm-up request. One run per cell (no repeats).

## Results
| --parallel | C | TTFT p50 | TTFT p95 | agg tok/s | per-req tok/s | errors |
|---|---|---|---|---|---|---|
| 8 | 1 | 0.75 s | 0.94 s | 29.0 | 31.9 | 0 |
| 8 | 2 | 1.53 s | 2.00 s | 31.3 | 17.3 | 0 |
| 8 | 4 | 2.70 s | 2.97 s | 55.4 | 16.1 | 0 |
| 8 | 8 | 5.27 s | 5.39 s | 62.7 | 9.3 | 0 |
| 4 | 1 | 0.69 s | 0.95 s | 33.2 | 36.4 | 0 |
| 4 | 2 | 1.39 s | 1.54 s | 37.3 | 20.7 | 0 |
| 4 | 4 | 3.06 s | 3.27 s | 56.7 | 16.8 | 0 |
| 4 | 8 | 20.19 s | 20.74 s | 57.8 | 16.8 | 0 |

`C` = requests in flight. With `--parallel 4` and C=8, four requests wait for a slot, so TTFT is queue time.

## Reading
- One stream decodes ~32-36 tok/s. Decode on Apple silicon is memory-bandwidth bound, so extra streams add throughput slowly.
- Throughput saturates near 55-63 tok/s at C=4 to 8 (about 2x one stream). Past C=4 there is almost no gain; per-request speed halves (9 tok/s at C=8).
- TTFT grows ~linearly with C (about 0.65 s per extra request): prompts are prefilled one after another and share the same GPU as decode. At C=8 a user waits 5 s for the first token.
- `--parallel 8` vs `4` gives the same aggregate; 8 only helps TTFT at C=8 (5 s vs 20 s, no queue) and costs no tok/s here. C=2 gained little over C=1 in both runs (noise or scheduling; single runs).
- Bottleneck: the one GPU (shared prefill + bandwidth), not memory (16k context x 8 slots fit) and not errors (0).

## Cost per 1M output tokens
| Option | $/h | tok/s used | $/1M output tok |
|---|---|---|---|
| L4 on Modal | 0.80 ($0.222 per 1000 s) | not measured here | not computed |
| EC2 Mac `mac2-m2.metal` | ~0.878 host, 24 h minimum (~$21) | 62.7 (M1 Pro figure as proxy) | ~3.89 at 100% utilization |
| Laptop (M1 Pro) | electricity only | 62.7 | ~0 (hardware already owned) |

EC2 line: 0.878 / (62.7 x 3600 / 1e6) = $3.89. It is a lower bound on cost per token: it assumes the host is busy 24 h a day, and the 24 h minimum means a short test costs ~$21.

## Not measured
- L4 / SGLang throughput on the same prompt shape (take it from notes 35 / 38, do not compare with these numbers without the same load).
- M2 (the `mac2-m2.metal` chip) speed; M1 Pro is only a proxy. M2 metal has 24 GB; 16 GB here.
- MLX (not installed), other quants, longer prompts, repeats, power draw, thermal throttling over long runs.
- Quality of Q4_K_M versus the pool's weights.
