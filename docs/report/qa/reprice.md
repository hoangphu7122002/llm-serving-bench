# Reprice and new evidence (this branch)

Decision (coordinator): cost basis = L4 at 0.80 USD per GPU-hour, GPU only, Modal list price (runbook-gpu-session-modal.md table, `scripts/vendors/modal/accounts.py` GPU_USD_PER_H, note 39). Modal bills CPU and memory separately; the runbook adds 0.32 USD/h for the 4 cores + 16 GiB of an L4 container (0.80 + 0.32 = 1.12, "about 1.1"). That all-in figure is the sensitivity only. The 1.1 of `docs/reports/final-capacity-summary.md` is the same number with no stated basis; it is not used as a base. Rule: users per USD/h = edge / (GPUs x price); cost per 100 users = 100 n p / edge. Rounding: half up.

## Changed numbers (old -> new; source = edges of final-capacity-summary.md, recomputed)

| Where | Quantity | Old (1.1) | New (0.80) |
|---|---|---|---|
| Ch1, Ch2, Ch6, Ch8, Ch9 | users per USD/h, standard, 1/2/4 L4 | 205 / 291 / 273 | 281 / 400 / 375 (225/0.8, 640/1.6, 1200/3.2) |
| Ch9 Table edges, Fig edges | relaxed per USD/h 1/2/4 L4 | 236 / 364 / 409 | 325 / 500 / 563 (260/0.8, 800/1.6, 1800/3.2; 562.5 rounded up) |
| Ch9 Table edges | bf16 baseline per USD/h, standard / relaxed | 15 / 25 | 20 / 35 |
| Ch6 Table summary | per USD/h: 520 RR 236, 3,000 length 291, 4,000 length 236, 4 L4 273, 1 L4 205 | as left | 325, 400, 325, 375, 281 |
| Ch9 Table cost, Fig cost(a) | USD per 100 users, standard 1/2/4 L4 | 0.49 / 0.34 / 0.37 | 0.36 / 0.25 / 0.27 (old values kept as "with CPU, RAM" column) |
| Ch9 Table cost | relaxed 1/2/4 L4 | 0.42 / 0.28 / 0.24 | 0.31 / 0.20 / 0.18 |
| Ch9 Table cost | L40S SGLang / vLLM, standard | 0.16 / 0.14 | 0.14 / 0.12 (1.95 USD/h GPU only; relaxed 0.12 / 0.12) |
| Ch9 L40S, Table L40S | users per USD/h SGLang / vLLM | 623 / 697 (2.3 USD/h) | 735 / 822 (1.95 USD/h); 2.6x one L4 (281), 2.0x four L4 (375); was 3.0x and 2.3x |
| Ch9 cost text | 1,000 users at once: 5 L4; 4 L4 | 5.5 USD/h, 0.55 per 100; 4.4 USD/h, 0.44 | 4.0 USD/h, 0.40; 3.2 USD/h, 0.32 |
| Ch9 Fig cost(b) | USD per million output tokens 1/2/4 L4, L40S, best case | 5.32 / 3.72 / 3.80 / 1.72 / 0.27 | 3.87 / 2.71 / 2.77 / 1.46 / 0.20 |
| Ch9 | 100 users at Z = 30 s on 1 L4 | 5.2 vs 0.49 USD/h | 3.8 vs 0.36 |
| Ch9 | rented Mac 100 users vs one L4 | 2.14 USD/h, 4.4x of 0.49 | 2.14 USD/h (EC2 price unchanged), 5.9x of 0.36 |
| Ch9 price sensitivity | text, Fig sensitivity(a) | 0.80 as a "27 % lower" case | 0.80 base; 1.1 (+0.32 CPU/RAM, runbook) as sensitivity: 281 -> 205, 400 -> 291, 375 -> 273, L40S 735 -> 623; marketplace 0.33 USD = 2.4x base |
| Ch8 Table cost | users per USD/h; USD per 1,000 user-hours | 205/291/273; 4.89/3.44/3.67 | 281/400/375; 3.56/2.50/2.67 |
| Ch8 Table sim, Fig autoscale-day | cost/day weekday, weekend, spike; static 4 L4 | 57 / 26 / 29; 106 (105.6) | 42 (41.52) / 19 (19.2) / 21 (21.23); 77 (76.8). Savings 46/75/72 %, violations 0/0/5, worst U/edge unchanged |
| Ch8 | static 1 L4 per day; warm replica per day; warm 2 x 9.5 h | 26 / 26.4 / 20.9 | 19 / 19.2 / 15.2 |
| Ch8 cost text | autoscaled weekday per 1,000 user-hours; static 4 L4; weekend | 5.83 / 10.78 / 22.0 and 88.0 | 4.24 / 7.84 / 16.0 and 64.0; ratios 1.6 and 2.9 unchanged |
| Ch8 | best-case L4 USD per million tokens | 0.27 | 0.20 |
| Ch8 "27 % lower" sentence | removed; replaced by "all-in raises every figure by 40 %" (1.12/0.80) | | |

Simulation: `scripts/analysis/autoscale_sim.py` has a module constant PRICE_GPU_H = 1.1 and no price argument. `docs/report/figures/src/ch08_extract.py` now sets `sim.PRICE_GPU_H = 0.80` before running the same code (cost = GPU-minutes/60 x price, so exact; checked: 41.52, 19.2, 21.2267, static 76.8 / 19.2). The script, `docs/reports/autoscale-sim.md` and the notes were NOT changed (outside report/); they still say 1.1.
L40S price: 1.95 USD/h GPU only is in the runbook table and `accounts.py`; "about 2.3" (with 4 CPU, 16 GiB) is in the runbook table and line 104. Both sourced; 2.3 is the sensitivity.
Not sourced / not touched: the repo-wide uses of 1.1 outside report/ (docs/reports/final-capacity-summary.md, autoscale-sim.md, note 25, config/plans comments, CHANGELOG step note). Not a report problem; the coordinator may fix them.

## New evidence

| Where | Content | Source |
|---|---|---|
| Ch5 sec:ch05-prefix, new Table ch05-hicache64; overview table row | HiCache 64 GB, one L4, one seed per cell, no error bars: hit 23.1 -> 34.6 % (U=260), 16.0 -> 29.2 % (520); prefill busy 0.210 -> 0.179, 0.489 -> 0.414; standard 0.914 -> 0.927, 0.582 -> 0.770; relaxed 0.992 = 0.992 (260), 0.869 -> 0.951 (520). 8 GB null result kept. `cached_tokens` and host-tier loads: open. | CHANGELOG step 158; note 20 section 5 item 3; `python3 scripts/analysis/hicache_compare.py <29a> <29b>` on the two run folders (read only; relaxed at 260 read from it) |
| Ch5 | warm-up of 20 min is the plan (docs/ops/plans/hicache-offload.md), not checked in the run's logs | plan |
| Ch9 ablation paragraph | same numbers, "not in figure, waits for 3 seeds", cross-ref Ch5 and \ref{sec:ch07} | same |
| Ch1 Q6 row | HiCache 8 GB null + one-seed 64 GB gain | same |
| Ch8 deploy section, new paragraph sec:ch08-aws-real, Table failure row, Fig deployment, Fig lambda, summary, Ch1 Q5 item | AWS in front of a real Modal pool: A pass (first chat 200 after 28 s), D pass (both before #211); B FAIL gate 71 % of 193 (gate 80 %), capacity 8 -> 16; H FAIL gate 194 of 200 in 1,800 s, 0 failed, chat 100 % of 258; D FAIL invariant (2 samples capacity 8 above ready 0); scaler 0 -> 1 within 17 s, 0.5-0.7 s per set_replicas; quota 10 -> 1,000 confirmed; stale-scaler-memory fix (#211); fresh deploy invalidated snapshot, ~291 s, gateway 503 after 90 s; one deploy per run, no variance | docs/notes/42-aws-serverless-results.md |
| Removed false claims | "never exercised end to end" (Fig deployment caption and figure), "schedules disabled", "real pool behind the AWS gateway untested", "request to raise quota is open", "wait ... has not run there", Table row "Lambda limit: Not tested" | note 42 |
| Old rows superseded | 02 row 39; 05 rows 138, 237; 06 rows 6, 72; 08 rows 43, 44, 81-84, 142, 148, 152; 09 rows for per-USD, price, L40S, 3.67/5.83 | this file |
