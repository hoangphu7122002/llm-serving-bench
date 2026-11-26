# Final capacity summary: how many users per layout (Qwen3-4B-Instruct-2507, L4)

One page for the report. Every number is a cell of [results-slo-table.md](results-slo-table.md) (rule: pass = mean - sd >= 0.90 over 3 seeds, mean >= 0.90 for 1 seed; failures count as misses).
Config of every row: SGLang, FP8 weights + FP8 KV, chunked prefill 256, flashinfer, mixed chunk. Tiers: strict 0.5 s / 30 ms, standard 1 s / 50 ms, relaxed 2 s / 100 ms.

## Edge per layout

| Layout | standard holds at | standard fails at | relaxed holds at | strict |
|---|---|---|---|---|
| 1 x L4 | borderline at **225** (3 seeds, 24a: 0.906 ± 0.017, mean - sd 0.889 = just under the rule; 1 seed 8a: 0.956); 240 not measured | 260 (3 seeds, 12a: 0.886 ± 0.021) | 260 (3 seeds, 0.973 ± 0.020) | never (0.60 at 260) |
| 2 x L4, length-aware (2 replicas, threshold 3000) | **640** (3 seeds, 15f: 0.931 ± 0.014) | 800 (3 seeds: 0.894 ± 0.009) | 800 (3 seeds: 0.981 ± 0.006) | never (0.55-0.63) |
| 4 x L4, 2 long + 2 short, threshold 3000, least-loaded | **1200** (3 seeds: 0.924 ± 0.006) | 1500 (1 seed, 0.838) | 1500 (1 seed, 0.925) | never (0.67 at 1200, ceiling ~0.71) |

> **Correction (2026-11-01, Step 197):** 4 x L4 relaxed holds at 1800 (18h, 1 seed, 0.930), the last level run; 1500 (0.925) is not the highest pass. The users-per-$ table below uses ~1.1 USD per L4-hour (GPU + CPU/RAM); the report's base is 0.80 USD per L4-hour, GPU only (assumed, Step 164): 281 / 400 / 375 users per USD-hour (`cost-per-user.md`).

## Users per GPU and per $ (cost = estimate: L4 ~ $1.1 per GPU-hour on Modal)

| Layout | users at the standard edge | per GPU | users per $/h |
|---|---|---|---|
| 1 x L4 | ~225 (borderline) | ~225 | ~205 |
| 2 x L4 | 640-800 (holds 640) | ~320 | ~290 |
| 4 x L4 | 1200-1500 (holds 1200) | ~300 | ~270 |

> **Update (2026-11-01, Step 198):** at the exact all-in price 0.80 + 0.32 = 1.12 USD per L4-hour the three values are 201 / 286 / 268 users per USD-hour (report Ch9 sensitivity).

## Reading it

- **Scaling is close to linear.** 2 x L4 gives 2.5-2.8x the 1 x L4 edge (routing by prompt length is what makes it more than 2x: long prompts no longer block short ones); 4 x L4 gives 1.9x the 2 x L4 edge. More GPUs do not make a user cheaper after 2.
- **Strict never passes**, on any layout: ~29% of prompts are >= 3000 tokens and their prefill alone exceeds 0.5 s (ceiling ~0.71). To make strict pass, the SLO must be per prompt length class, not one TTFT for all.
- **What did not help** (all measured, notes 16 / 18 / 22): TP=2 (PCIe), PD split (2P+2D: single prefill queue, standard 0.000 at U=1500), sticky prefix routing, threshold 4000, admission control (0.751 at U=1500), TRT-LLM (standard 0.67), MoE 30B-A3B (standard 0.669 already at U=160 on 2 x L4, note 23).
- **Open:** 1 x L4 edge between 225 and 260 (U=240 was cut by a cancelled run); the 4 x L4 edge between 1200 and 1500 is 1 seed above 1200 (the knife edge is not pinned).
