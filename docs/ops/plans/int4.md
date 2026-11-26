# Plan `int4` — do 4-bit weights or a 4-bit KV cache beat FP8 on one L4?

`configs/plans/early/int4.yaml` · steps `preflight · quality · probe · winner · report · push` ·
run: `make session VENDOR=lightning PLAN=int4 SESSION_NO=4c ID=<id>` (dry: `make dry PLAN=int4 SESSION_NO=4c`).
GPU session **#4c** (`results/runs/…_session4c_int4`). Why: session #4 dropped INT4 at the preflight (no chat
template, fixed in PR #50) and its bf16 quality reference OOMed (fixed in PR #51). Yardstick: FP8, re-probed the same day.

```
 preflight ─────► quality ─────────► probe ─────────────► winner ─► report ─► push
 int4 starts?     bf16 · fp8 ·        fp8 · int4-kvfp8     gate       one page   heavy files
 NVFP4 KV         int4-kvfp8          × C 4/8/16/32        passers    answers    → HF runs repo
 starts?          (no noise label)                         only       vs fp8
```

| step | question | time (1×L4) | main output |
|---|---|---|---|
| preflight | do INT4 weights and an NVFP4 KV cache start on Ada (sm_89)? | ~12 min (INT4 kernel prep ~6.5 min) | `preflight.json` |
| quality | do INT4 + FP8 KV and FP8 answer like bf16? | ~25 min | `quality_gate.json`, `report/quality.md` |
| probe | does INT4 hold more requests in flight than FP8? | ~20 min | `probe/probe.parquet` |
| winner | best variant whose quality passed (CPU) | < 1 min | `probe/winner.json` |
| report · push | one page + answers vs FP8 · heavy files → HF | ~5 min | `report/`, `HF.txt` |

Total ~1 h 05, cap 1 h 30 (~0.9 credits). Lean on purpose (2026-10-09): no bf16-noise label (one engine start
saved; session #4's complete bf16-noise raw file can be the floor when re-scoring on CPU), no plain `int4`
(bf16 KV), no chunk-256 or NVFP4-KV probe — those are single cells in `docs/notebooks/session4_quant_cache/experiment.ipynb`.
No capacity / validate / cache: if INT4 wins, its capacity run goes in the next session.

Failed preflight engine → dropped everywhere (`plan_steps.failed_keys`): `int4` drops all INT4 labels / variants;
`fp8-kvfp4` drops only entries with FP8 weights **and** NVFP4 KV.

Why no FP4 *weights* (decided 2026-10-09):

```
 decode step = read every weight from memory (slow: 300 GB/s) ──► math (fast, idle most of the time)
 bf16  8 GB/step  ████████████████  ~34 ms (measured)
 FP8   4 GB/step  ████████          ~24 ms (session #4)
 INT4  2 GB/step  ████              ?      (#4c)
 FP4   2 GB/step  ████              ≈ INT4: same 4 bits, same bytes
```

- The L4 is bound by reading weights, not by math: FP4 and INT4 read the same bytes per step.
- FP4's own edge (FP4 tensor cores, 2× FP8 math) is Blackwell-only (B200, RTX 50). SGLang can still run FP4
  weights on Ada (`--fp4-gemm-backend marlin`), but by dequantizing to bf16, exactly like INT4 (Marlin).
- Quality: NVFP4's small-block scales could keep a little more than INT4, but the INT4 GPTQ checkpoint already
  recovers ~99–100 % (model card); no ready NVFP4 checkpoint of Qwen3-4B-2507 is assumed.
- So INT4 answers "what do 4-bit weights buy on an L4". FP4 is measured only as the **KV cache** (NVFP4): it does
  not speed up the math, it halves KV memory → more tokens in cache; the preflight says whether it runs on Ada.
