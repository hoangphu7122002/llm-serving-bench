# 09 — GPU session #4j / #6g / #7a: pdmux, LoRA triton backend, vLLM (one L4)

*2026-10-10 12:47–13:19 (Studio UTC), plans 4j, 6g, 7a of ONE Lightning start (third attempt) · runs
`results/runs/20261010-1632_session{4j,6g,7a}_*` · method as #4d–#4i: U = 450, real think time, 10 min.*

## 1. Results @ U = 450, 10 min, 0 failed requests

std = standard SLO attainment (TTFT 1.0 s, rag/code 2.0 s; TPOT 50 ms).

```
run                              n    std    TTFT miss  TPOT miss  TTFT p50  TTFT p90  TPOT p50  TPOT p90  longest-gap p90
4d SGLang default               711   0.817    6.5%      12.9%      0.30 s    1.12 s    27 ms     55 ms     617 ms
4e SGLang chunk 256 (ref)       710   0.842   13.0%       4.6%      0.43 s    1.64 s    27 ms     43 ms     104 ms
4i SGLang lpm (same day)        740   0.785   17.4%       7.8%      0.51 s    2.10 s    29 ms     48 ms     103 ms
7a vLLM 0.30.0 budget 256       737   0.607   32.0%      18.5%      0.77 s    3.59 s    31 ms     57 ms     111 ms
6c LoRA r16x16 zipf csgmv       741   0.637   30.8%      17.5%      0.78 s    3.63 s    32 ms     56 ms     105 ms
6g LoRA r16x16 zipf triton      741   0.621   32.5%      18.5%      0.80 s    3.41 s    33 ms     56 ms     113 ms
```

7a prefix hit 0.13 (from `cached_tokens`).

## 2. #4j pdmux: engine crashed at start (not an L4 limit)

`validate` failed after 119 s. SGLang 0.5.20 bug, `server.log`:

```
  File ".../sglang/srt/managers/scheduler.py", line 560, in __init__
    self.init_pdmux()
  File ".../sglang/srt/multiplex/multiplexing_mixin.py", line 40, in init_pdmux
    initialize_stream_groups(self.gpu_id, self.pdmux_config)
AttributeError: 'Scheduler' object has no attribute 'gpu_id'
```

0.5.20 moved it to `self.ps.gpu_id` (`scheduler.py:1009`); the pdmux path is untested upstream. Fix later (user):
one-line patch in the staged venv, or a newer SGLang. Then re-run #4j.

## 3. #7a vLLM 0.30.0: 0.61 vs SGLang 0.84

- `server.log`: "Your GPU does not have native support for FP8 computation but FP8 quantization is being used.
  Weight-only FP8 compression will be used leveraging the Marlin kernel". On L4 (sm89) vLLM runs FP8 weights
  weight-only (bf16 compute + dequant); SGLang runs real FP8 → slower prefill → longer queue → TTFT misses.
- `max-num-batched-tokens 256` counts decode tokens too → less prefill room per step than SGLang chunk 256.
- FlashInfer attention auto-picked; FP8 KV scale 1.0 (no checkpoint scales).
- Startup ~7 min (torch.compile 70 s, piecewise CUDA graph capture, first size 82 s); KV cache 13.17 GiB;
  KV usage < 6 %, running <= ~8, waiting 0 in the logged samples.
- Verdict: SGLang stays the engine on L4. vLLM only worth retrying with a real-FP8 path (not on sm89) or bf16
  weights (not planned).

## 4. #6g LoRA triton backend

triton ≈ csgmv (0.62 vs 0.64, within run-to-run spread). It does not win back the LoRA cost (extra prefill work).

## 5. Caveat

All 2026-10-10 SGLang runs are ~5 pt below #4e (4i 0.79, 4h 0.75). Decision: NOT to re-measure a noise control.

## 6. Cost: 3 attempts

- #1 failed at tmux launch (`could not start the chain in tmux:` with empty stdout; the watcher captures only
  stdout → capture stderr too). Studio up ~15 min incl. a 10 min scp copy-back timeout.
- #2 never started: laptop lost DNS to lightning.ai; watcher stop retries failed but the Studio was already Stopped.
- #3 ran OK.
- ~1 h L4 total ≈ 0.8 credit. Watcher copy-back still fails (no rsync/scp timeout); results pulled from HF with
  `make runs-pull SESSION=runs/<dir>`.

---

# Part 2 (2026-10-11): vLLM with a real-FP8 kernel, and pdmux stopped

*Runs `results/runs/20261011-{1637_session7b,1637_session7c,1712_session4k,1725_session4l,1734_session4m,1734_session4n}_*`.
Same method: U = 450, 10 min, 0 failed requests.*

## 7. Results: vLLM `--linear-backend triton`

```
run                                    n    std    TTFT miss  TPOT miss  TTFT p90  TPOT p90  longest-gap p90
4e SGLang chunk 256 (ref)             710   0.842   13.0%       4.6%      1.64 s    43 ms     104 ms
7a vLLM Marlin (budget 256)           737   0.607   32.0%      18.5%      3.59 s    57 ms     111 ms
7b vLLM + triton linear, budget 256   741   0.825   16.9%       0.8%      2.01 s    42 ms      90 ms
7c vLLM + triton linear, budget 512   740   0.780   14.1%      13.6%      1.62 s    55 ms     123 ms
```

7b prefix hit 0.14.

- 7b `server.log`: "Selected TritonFp8BlockScaledMMKernel for Fp8LinearMethod"; no "Weight-only FP8" / Marlin
  warning (0 matches in 7b and 7c logs) -> real W8A8 block FP8. 7a's loss was the Marlin fallback.
- Why 7a fell back (from vLLM 0.30 source reading, not re-checked): the block-FP8 kernels tried before Marlin are
  sm90+ only (DeepGEMM / Cutlass block / B12x). An L40S is sm89 too -> same fallback without the flag.
- Conclusion: at its best config (budget 256) vLLM ~ SGLang chunk 256 (0.825 vs 0.842; the gap is within the ~5 pt
  day-to-day spread seen on 2026-10-10). vLLM: far fewer TPOT misses (0.8% vs 4.6%), more TTFT misses (16.9% vs 13.0%).
- Budget 512 is worse for both engines (SGLang chunk 512 #4f: 0.80). 256 is best.

## 8. pdmux: STOPPED (not measured)

```
#4j  AttributeError self.gpu_id / self.tp_size     (0.5.20 moved them to self.ps) -> patched in the staged venv by stage_env.sh (PR #74)
#4k  green contexts work on L4 (8 SM groups, prefill/decode 40/18 ... 30/28 of 58 SMs)
     ValueError: auto mem-fraction-static = -0.099 under pdmux                      -> PR #77: 0.80
#4l  0.80: CUDA OOM in decode CUDA graph capture (GPU 22.01/22.03 GiB, 48 MiB in graph pools)
#4m  sm-group-num 4, 0.65, graph bs 16: IndexError decode_attn_backend_group[stream_idx]   (PR #78)
#4n  sm-group-num 3, 0.55, bs 8: same IndexError after 49 s
```

Root cause (SGLang v0.5.20 source): `attention_backend_setup.py:115` builds the attention-backend list with
`--sm-group-num` entries, but `pdmux_context.PDMuxConfig` sizes the stream groups from the config FILE (default 8;
`init_pdmux` ignores the CLI value). Capture loops over 8 streams and indexes 4 backends. A fix needs
`--pdmux-config-path` with `sm_group_num` AND `--sm-group-num` equal (plans #4o/#4p were written; PR #79 closed unmerged).

Verdict: pdmux is not usable on SGLang 0.5.20 without more patches. User decision 2026-10-11: STOP; dropped, not
measured. `validate-pdmux.yaml` and `validate-pdmux-lean.yaml` now carry a "STOPPED" first line.

## 9. Cost and ops

- 7b + 7c (one session, 20261011-1637): validate 908 s + 781 s, ~0.7 h L4. 4k, 4l, 4m+4n: one short start each (~5-15 min
  incl. boot). Each pdmux crash cost only 2-4 min of GPU after boot (validate 144 / 166 / 211 / 49 s).
- Total approx 1.2 h L4 ~ 1 credit.
- The new watcher (PR #76: tar copy-back, stderr in errors) worked: Studio stopped each time; no launch retry needed.
  All launches OK this day (10-10 had a lost tmux launch).
