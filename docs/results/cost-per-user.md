# Cost per user: users per USD-hour from the standard edges (plan 0.7)

Standard tier (TTFT 1 s, TPOT 50 ms), the edge = highest tested U that passes the repo rule (3 seeds: mean - sd >= 0.90; 1 seed: mean >= 0.90).
Price = GPU only, per GPU-hour: L4 **0.80 USD** (CHANGELOG Step 164, also `docs/plan/roadmap-features.md`), L40S **1.95 USD** (`docs/plan/roadmap-features.md`, Step 165).
CPU, RAM, idle time, failed attempts and cold starts are not in the price.

| Layout | Users at edge | USD per hour | Users per USD-hour | USD per hour per 1000 users | Edge source (`results-slo-table.md`) |
|---|---|---|---|---|---|
| 1 x L4, SGLang FP8 | 225 | 0.80 | 281 | 3.56 | 24a, 3 seeds, borderline (mean - sd 0.889, just under the rule) |
| 2 x L4, length-aware | 640 | 1.60 | 400 | 2.50 | 15f, 3 seeds, holds; 800 fails |
| 4 x L4, 2 long + 2 short | 1200 | 3.20 | 375 | 2.67 | 18m, 3 seeds, holds; 1500 fails (1 seed) |
| 1 x L40S, SGLang FP8 | 1434 | 1.95 | 735 | 1.36 | 10a, 1 seed, holds 0.914; 1518 fails (0.849) |
| 1 x L40S, vLLM FP8 | 1602 | 1.95 | 822 | 1.22 | 10b, 1 seed, holds 0.934; 1687 fails (0.883) |

Recompute: `python scripts/analysis/cost_fit.py` (section 4 of `results/analysis/report/cost-fit.txt`; edges and prices are constants at the top of the script, each with its source).

## Reading

- 2 x L4 is the cheapest L4 layout per user (400 vs 281 and 375): routing by prompt length gives more than twice the edge for twice the price; 4 x L4 gives back some of that (375).
- One L40S gives 2.6-2.9x the users per USD-hour of one L4 (735-822 vs 281) at the edges above. It is the cheapest row of the table.
- Strict tier is not in the table: it never passes on any layout (`final-capacity-summary.md`).
  > **Correction (2026-11-01, Step 197):** it never passes on any L4 layout; one L40S holds strict at 900 users (1 seed).

## Limits

- The L40S edges are 1 seed and lower bounds on the true edge (first failing level is the next tested one: 1518 and 1687); the 1 x L4 edge is borderline. Differences of 10 % between rows are inside this uncertainty.
- The price is a list price at the time of Step 164 / 165, not read from a bill. L4 on Modal as a container with CPU and RAM costs more (the compute log uses ~2.2 USD/h for 2 x L4 containers).
- Edges of different rows come from different runs and different machines (Modal gives a different GPU per container); the request mix is the same assistant mix, think time 351.5 s (note 12).
