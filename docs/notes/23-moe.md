# 23 — MoE spike: Qwen3-30B-A3B-Instruct-2507 FP8 on 2 x L4 (plan, nothing run, 2026-10-14)

Company question 4 (roadmap): on 2-4 L4, many 4B replicas or a 30B-A3B MoE: more users, or better answers? ADR-0004: MoE stays in scope as a small spike.
Model: 128 experts, 8 per token, 3.3 B active, 30.5 B total; FP8 weights ~31 GB = 15.5 GB per GPU on 2 x L4 (24 GB each), the rest is the KV pool.

## M1 — probe (plan `moe-l4-probe`, session 23a, 2 x L4, cap 1.0 h, ~$1.3)
- Experiment `config/experiments/moe-probe.yaml`: variants `tp2` (tensor parallel 2) and `ep2` (tp 2 + expert parallel 2); probe C = 1 / 4 / 8 / 16, think time 0, 60 s each, >= 100 requests.
- Same flags as the 4B runs otherwise (flashinfer, mixed chunk, FP8 KV, chunk 256, `enable-p2p-check`).
- Reads: does it start; TTFT / TPOT / tok/s per C for each variant. The 4B reference: ~43-46 tok/s single stream on one L4.
- Decision: the faster variant is used in M2 (edit `VALIDATE_ENGINE_ARGS` of `moe-l4-capacity` if it is ep2). If C=1 TPOT is far above the 4B's (~22 ms), M2 is dropped (the MoE is slow on L4: PCIe all-reduce or expert all-to-all).
- Before the run (CPU only, no GPU cost): `modal run scripts/vendors/modal/app.py::setup --models qwen3-30b-a3b-fp8` (on the account that runs it; ~31 GB into its models Volume).

## M2 — capacity search (plan `moe-l4-capacity`, session 23b, 2 x L4, cap 1.5 h, ~$2.2-3.3)
- New plan param `VALIDATE_MODEL` (a `config/models.yaml` key) swaps the weights of the reused config; everything else as the 4B plans.
- Coarse search: start 160, max 640, rel_tol 0.25, standard tier, 1 seed (owner's rules). Compare with the 4B on the same 2 x L4: best layout (length-aware) holds standard at 640, fails at 800.
- Answer-quality comparison (30B vs 4B) is not part of M1/M2: different models cannot use KL; needs a graded answer set (to be designed).

## After M1/M2 (not planned yet)
- M3: INT4 AWQ on 1 x L4 (may not fit). M4: 4 x L4, 2 replicas of 30B (TP=2 each) against 4B 2 long + 2 short at the same U: this answers the company's question.

## M1 result (2026-10-14, run `results/runs/20261014-2100_session23a_moe-l4-probe`, ~$0.9 estimate)
Both variants start and serve. probe, think time 0, 60 s per level; attainment = standard-tier share of requests.

| C | tp2 TTFT p50 | tp2 TPOT p50 | tp2 tok/s | tp2 standard | ep2 TPOT p50 | ep2 tok/s |
|---|---|---|---|---|---|---|
| 1 | 91 ms | 11.1 ms | 67 | 0.960 | 12.1 ms | 67 |
| 4 | 254 ms | 23.0 ms | 93 | 0.798 | 24.8 ms | 89 |
| 8 | 419 ms | 36.4 ms | 144 | 0.673 | 38.6 ms | 136 |
| 16 | 2703 ms | 85.3 ms | 106 | 0.017 | 87.2 ms | 103 |

- C=1 TPOT 11 ms is well under the 22 ms drop line (the 4B: ~22 ms): M2 stays. tp2 is a little faster than ep2 at every C: **M2 uses tp2** (plan unchanged).
- Single stream is ~2x faster than the 4B (3.3 B active), but under load TPOT grows fast (C=8 36 ms) and C=16 collapses (TTFT 2.7 s, throughput drops 144 -> 106 tok/s).

## M2 result (2026-10-14, run `results/runs/20261014-2157_session23b_moe-l4-capacity`, ~$1.0 estimate)
30B-A3B FP8, tp2, one server on 2 x L4, standard-tier search, start 160, 1 seed, lag p99 2.8 ms.

| U | strict | standard | relaxed | n | failed | tok/s |
|---|---|---|---|---|---|---|
| 160 | 0.421 | **0.669** | 0.890 | 290 | 0 | 44 |

- **The first level already fails: the standard edge is < 160 users** (4B on the same 2 x L4, length-aware: holds at 640). At least 4x fewer users, and the MoE is not even saturated (44 tok/s; M1 reached 144 at C=8): it fails on TTFT (long prompts, chunk 256 prefill over PCIe TP2), not on decode.
- The level after the failed `start` was U=1 (empty, n = 0): the known pitfall (note 16 §9.1), ~10 min lost. Not a result.
- Not searched below 160: the MoE is not competitive on throughput per $; the open question is answer quality (needs a graded set), M3/M4 are not worth the GPU time until then.
