# Fact-check: docs/report/chapters/06-multi-gpu.tex

Checked against the repo, not copied from the draft. "SLO" = docs/results/results-slo-table.md, "CAP" = docs/results/final-capacity-summary.md, "N16/N17/N18/N19/N20/N23/N08" = docs/notes, "HW" = configs/hardware.yaml, "CH1/CH5" = chapters 1 and 5 (ch05 as merged on main).

| # | claim (short) | value in text | source | verdict |
|---|---|---|---|---|
| 1 | one-L4 standard edge | 225 (borderline), fails 260 | CAP; SLO 24a 0.906 ± 0.017, 12a 0.886 ± 0.021 | ok |
| 2 | 2xL4 length-aware edge | holds 640 (0.931 ± 0.014), fails 800 (0.894 ± 0.009) | SLO 15f; CAP; CH1 | ok |
| 3 | 15f sd at 800 users | 0.009 | SLO 0.009; N16 §8 says 0.010 (from rounded seeds) | ok (kept SLO/CAP/CH1 value) |
| 4 | 4xL4 2+2 edge | holds 1,200 (0.924 ± 0.006), fails 1,500 (0.838, 1 seed) | N16 §9.6; CAP | ok |
| 5 | ratios 640/225, 520/225, 1,200/640 | 2.8, 2.3, 1.9 | arithmetic | ok |
| 6 | users per USD/h | 205, 291, 273 (236 for 520 on 2xL4) | 225/1.1, 640/2.2, 1200/4.4, 520/2.2; price CAP, CH1 | ok |
| 7 | per-GPU brackets | 225-260, 320-400, 300-375 | CAP edges / GPUs | ok |
| 8 | 2xL4 table, all cells | 15a, 15b, 15c-15f, 16d, 16e | SLO rows 135-160 | ok |
| 9 | 15d seeds at 520 | 0.902 / 0.935 / 0.956, mean 0.931, sd 0.027 | N16 §8; SLO | ok |
| 10 | 15c single runs | 0.951 at 520, 0.882 at 800, 0.709 at 1,100 | SLO | ok |
| 11 | threshold 4,000 vs 3,000 (2xL4) | 0.930/0.951, 0.824/0.882; strict 0.587/0.724, 0.345/0.502 | SLO 15c, 15e; N16 §8 | ok |
| 12 | threshold 4,000 (4xL4) | 0.845 vs 0.838; strict 0.361 vs 0.514 | SLO 18j, 18h | ok |
| 13 | 4xL4 table, row 1,200 strict / relaxed | was 0.670 / 0.976 (18m seeds 2-3 only) | N16 §9.6: 3-seed means 0.669 / 0.974 | **fixed** (tex + ch06_extract.py pooled row, CSV regenerated) |
| 14 | 4xL4 table, other rows | 18s, 18e, 18h, 18i, 18j, 18n, 18k incl. failed 1, 1, 458, 2,416 | SLO rows 161-173; N16 §9.5-9.7 | ok |
| 15 | requests per 4xL4 run | 1,355 to 4,072 | SLO n req | ok |
| 16 | 1 long + 3 short at 800 | 0.883; strict "0.55 -> 0.76" | SLO 18s 0.758; 2xL4 strict at 800 = 0.546 (15f); N16 §9.3 gives 0.50 (vs 15c) | **fixed** wording: 0.546 -> 0.758 |
| 17 | long replica of 18s | p50 1.45 s, p90 16.5 s, in flight 3.8 / 23, 32 % <= 1 s; short 93-94 % | N16 §9.3 table | ok |
| 18 | 2+2 long replicas p90 at 800 | 1.8 s; standard 0.883 -> 0.956 | N16 §9.5 (1.79, 1.84) | ok |
| 19 | TTFT figure values | medians 0.84-1.10 / 0.18-0.27 s; short p90 < 0.75 s; only 18s long > 3.2 s | N16 §9.3, §9.5 | ok |
| 20 | sticky / thr-4,000 vs 18h at 1,500 | "within 0.011 of the first" | 0.834, 0.845 vs 0.838 -> max gap 0.007 | **fixed** (0.007) |
| 21 | simulated prefix hits | 14.1 % RR vs 39.4 % sticky, 4xL4 | N20 lines 116-117, 167 | ok (source now note 20) |
| 22 | sticky "extra hits did not turn into a gain" | claim | hit rate of 18i never read from engine logs (N16 §9.6) | **fixed**: stated as unknown |
| 23 | admission control | 458 of 3,069 = 14.9 %, 0.751, bar 0.888 | N16 §9.7; SLO 18n | ok |
| 24 | load-generator lag | 43.6 ms at 800, 58.8 ms at 1,100 (2xL4); 5-30 ms on 4xL4 with 4 processes | SLO lag column; N16 §8, §9.5-9.7 | ok (section ref widened from 9.4 to 9.4-9.7) |
| 25 | router overhead (laptop, fake engine) | 1.8 ms median | N16 §4 | ok |
| 26 | long-prompt share | 29 % of requests, ~60 % of prompt tokens; 28 % / 58 % in simulation | N16 §3; N20 line 42 | ok |
| 27 | length estimate | characters / 3.8 | N16 §3 | ok |
| 28 | strict at edges | 0.632 ± 0.056 (640), 0.669 ± 0.032 (1,200); best single 0.770 (18e) | SLO 15f; N16 §9.6; SLO 18e | ok |
| 29 | strict prefill bound | was "3,000 tok = 591 ms, whatever the layout; rag/code above ~5,000" | CH1 §1.2 uses 2,550 / 5,100; TP would halve prefill, so "whatever the layout" was wrong | **fixed** (aligned with CH1, limited to replicas) |
| 30 | strict ceiling | ~0.71 vs 18e 0.770 | CAP; kept as rough bound (writer's handling) | ok (kept) |
| 31 | relaxed | 0.981 ± 0.006 at 800 (2xL4), 0.930 at 1,800, fails 0.844 at 1,100, 0.787 at 2,400 | SLO 15f, 18h, 15c | ok |
| 32 | TP modelled | 4.0 GB -> 2.0 GB, 13.4 -> 6.7 ms at 300 GB/s; chunk 50 -> 25 ms | N16 §3; HW bw 300 | ok |
| 33 | all-reduce count / bytes | 72 per pass; 256 x 2,560 x 2 B = 1.31 MB; 94 MB per chunk | Qwen3-4B 36 layers, hidden 2,560; arithmetic | ok |
| 34 | paper model TP | 4.9 ms / chunk, 1.3 ms / step, 25 GB/s, 15 us, 2.3x, ~15x optimistic | N16 §3 | ok |
| 35 | PCIe | PCIe 4.0 x16, ~25 GB/s, no NVLink | HW interconnect_gb_s 25 | ok |
| 36 | TP results | 0.880, 0.872, 0.641, 0.000; relaxed 0.984 / 0.881; 1,581 req, 237 tok/s | SLO 15b; N16 §8 | ok |
| 37 | link probe | 5.83 GB/s GPU0->GPU1, 12.7 GB/s GPU->host, peer access true | N19 §10.1 | ok |
| 38 | 94 MB at 5.83 GB/s | 16 ms; 50 -> 41 ms | arithmetic | ok |
| 39 | KV per token | 72 KiB = 36 x 8 x 128 x 2 x 1 B | N17 §3 | ok |
| 40 | KV of mean prompt | 2,004 x 72 KiB = 141 MiB | arithmetic | ok |
| 41 | 16a | 257 requests, queue-full up to 512 in 5 ms, 447 / 448 messages, first request 110 s | N18 §2 (109.6 s) | ok |
| 42 | failed-session list | after one failure, never cleared by default; maintainers: intended | N18 H2 | ok ("by design" rephrased) |
| 43 | hypotheses | eight, leading = queue overflow, 18,432 slices of 1 KiB vs 1,024 + 1,024 | N18 §3 (H1-H8) | ok |
| 44 | 16b | 8 of 11 variants pass every phase | N18 §7.1 table: 8 OK, 2 fail at c64, fake no start; N18 text says "9 of 11" | ok (kept 8; note text inconsistent with its own table) |
| 45 | 16b pool off | "Cannot assign requested address" at 64 in flight | N18 §7.1 | ok |
| 46 | 16d fixes | page 16, deeper queues, failed-session probe | N18 §7.2 | ok |
| 47 | 16d / 16e failed requests | 342 at 1,100 (16d); 0 or 1 per level (16e) | SLO n failed; N16 §8 says "29-57 from minute 45" | ok (kept SLO table, writer's handling) |
| 48 | 17c vLLM | 8 NIXL variants die at start (UCX /sys/class/net); Mooncake TCP c16 ok, 3 of 64 at c64; stop 2026-10-13 | N19 §10 | ok |
| 49 | 16d logs | ~0.03 s transfer; prefill wait 0.9-4 s / 85-315 s; 150-420 waiting; ~5,500 tok/s; 4.8 % vs ~15 % hits; pool 0.79, 72-77 waiting | N18 §7.2; N16 §8 | ok |
| 50 | prefill busy share | 5.7 tok/s per user; 45, 58, 90, 124 % at 400 / 520 / 800 / 1,100 | N17 §7 (> 100 %); 1,100 x 2,004 / 351.5 x 0.197 ms = 123.5 % | ok |
| 51 | 18k | 0.000 all tiers, 2,416 of 2,629 failed | SLO; N16 §9.6 | ok |
| 52 | "a second engine" made PD measurable | claim | vLLM never worked (N19); only the SGLang rerun 16d did | **fixed** ("a debug matrix and one rerun") |
| 53 | MoE model | 128 experts, 8 per token, 30.5 B total, 3.3 B active, ~31 GB FP8, 15.5 GB per GPU | N23 header | ok |
| 54 | MoE probe table | C = 1/4/8/16: TTFT 91/254/419/2,703 ms; TPOT 11.1/23.0/36.4/85.3; tok/s 67/93/144/106; standard 0.960/0.798/0.673/0.017; ep2 TPOT 12.1/24.8/38.6/87.2 | N23 M1 result | ok |
| 55 | 4B single stream | 43-46 tok/s, TPOT ~22 ms | N23; CH5 | ok |
| 56 | MoE capacity | 160 users: 0.669 / 0.421 / 0.890, 290 req, 44 tok/s; < 80 per GPU | SLO 23b; N23 M2 | ok |
| 57 | LoRA arithmetic | 2r/d = 1.3 % (r 16), 5 % (r 64), d = 2,560 | arithmetic | ok |
| 58 | LoRA adapters on attention projections | claim | not in N08 §3 | **removed** |
| 59 | Zipf exponent 1; 61 used, top 8 = 58 %; uniform top 8 = 21 % | N08 §2; configs/plans/lora/lora-cap-vllm.yaml (s = 1.0); src/measure/users.py | ok |
| 60 | slots min(8, n+1), csgmv, LRU, 0.19 GB at 8 slots r16 | N08 §1, §3, §5 | ok |
| 61 | LoRA at 450 table | 4i 0.785, 6b-6f 0.650/0.637/0.644/0.563/0.560; miss shares and p90 | SLO; N08 §2 | ok |
| 62 | cost vs reference | 14 to 19 points (4i 0.785, 4e 0.842) | SLO 4e at 450 = 0.842 | ok |
| 63 | queue p90 3 -> 6-7; decode 21 -> 20-21 ms | N08 §2 | ok |
| 64 | 6g Triton | 0.621 | SLO 6g | ok |
| 65 | knee table + differences | 13a-13d values, -2.8 ... -13.9 vs 8a 0.898 / 0.956 | N08 §7; SLO | ok |
| 66 | 13a at 300; vs 24a | 0.795; +1.9 vs 0.906 | SLO | ok |
| 67 | vLLM LoRA | 0.860 / 0.750 vs 0.953 / 0.912; cost 9 / 16 points; preflight identical answers | N08 §7; SLO 14b, 8b | ok |
| 68 | heatmap text | "fail by 1 to 7 points at 400 per GPU" | 0.894 ... 0.824 (and 0.834-0.845 at 375) -> up to 7.6 | **fixed** ("1 to 8 points at 375 and 400 per GPU") |
| 69 | single-run spread | "about 3 points" | N16 §8 "3-5 points"; CH5 "about 5 points between days" | **fixed** ("3 to 5 points", cites CH5) |
| 70 | summary table | holds / fails / per GPU / per USD of every row | rows above | ok |
| 71 | heatmap / attainment CSV | standard values per cell | ch06-attainment.csv vs SLO | ok |
| 72 | GPU price | 1.1 USD per L4-hour (earlier plan 0.80) | CAP; CH1; N16 §5 | ok (0.80 mention dropped in trim) |
| 73 | flow-routing figure | estimate = chars / 3.65-4.2; threshold 3,000; least loaded inside group; 503 at cap; policies measured (round robin, 3,000, 4,000, sticky short group, caps 12/16) vs not run alone (least loaded over all GPUs) | src/gateway/policies.py docstring; gateway/proxy.py handle(); N16 §9.2, §9.7; chapter tables | ok |
| 74 | flow-tp figure | 2 all-reduces per layer, 36 layers = 72, 256 x 2,560 16-bit = 1.31 MB, 94 MB per chunk; split of attention and feed-forward weights in halves | chapter TP section; N16 §3 (E3); Megatron split is from the cited paper, not from our code | ok (no column/row labels drawn) |
| 75 | flow-pd figure | 141 MiB, ~0.03 s transfer, queue-1 median 0.9 to 4 s and 85 to 315 s, 72 to 77 waiting, pool 79 %, chunk 256, router sends request to prefill and decode | chapter PD section; N18 §7.2; gateway/proxy.py _handle_pd | ok |
| 76 | flow-lora figure | request field lora_path, all adapters in CPU memory, 8 slots, LRU, csgmv, y = Wx + B(Ax) in q/k/v/o x 36 | N08 §3-§4 (lines on WithLoRA, slots, LRU); chapter eq. ch06-lora | ok |

> Reprice (2026-10-23): every price-dependent number in this file (1.1 USD/h, users per USD/h, USD per 100 users, scaling-simulation costs, "27 % lower") is superseded by `reprice.md`; the base is now 0.80 USD per L4-hour, GPU only.
