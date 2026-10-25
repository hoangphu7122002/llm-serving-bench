---
title: "TRT-LLM and the 256-token budget"
description: "We copied a 256-token budget from vLLM into TensorRT-LLM; on one L40S that cost it the standard tier (0.001), and with 2,048 it held 1,518 users."
pubDatetime: 2026-10-25T00:00:00Z
kind: fieldnote
series: field notes
part: 4
project: llm-serving-bench
tags: [tensorrt-llm, l4, l40s, token-budget]
status: draft
---

## 1. Symptom

On one L40S, TensorRT-LLM (TRT-LLM, NVIDIA's serving engine) met the standard SLO for 0.001 of requests at 1,350 and 1,518 users. vLLM and SGLang, on the same GPU and the same request stream, scored 0.985 and 0.982 at 1,350. The engine produced 257 output tokens per second with a KV pool of 477,952 tokens and the GPU at 48 % utilisation (run 30a, CHANGELOG Step 167). A busy engine that leaves half the GPU idle and finishes almost nothing looked like a setting problem, so we went looking for one.

## 2. What we expected

We gave all three engines the "same" settings: FP8 weights, FP8 KV cache, prefix reuse on, and a token budget of 256. The budget is the cap on tokens one scheduler step may process. In vLLM it is `--max-num-batched-tokens`, and in SGLang the prefill chunk size plays the same role. The TRT-LLM preset copied the number:

```yaml
# config/engines/trtllm-default.yaml:13
  max_num_tokens: 256   # per-iteration token budget (decode tokens first, then context chunks)
```

On one L4 this value had served vLLM and SGLang well: they were equal within noise, standard 0.861 ± 0.045 at U=320 and 0.886 ± 0.021 at U=260 (3 seeds each, note 15). We expected the same flag to put TRT-LLM on the same footing, so that any gap would come from its kernels.

## 3. What happened

### 3.1 How we found it

The story starts on the L4, nine days before the L40S run. Our screen (session 19b, note 22) had one gate: continue only if TRT-LLM beat vLLM by at least 10 % in standard attainment at the same load. It reached 0.667 at U=260 and 0.672 at U=320, against 0.861 for vLLM at 320. Its 523 and 615 requests all completed, with 0 failures. Relaxed held (0.929 and 0.907), strict did not (0.373 and 0.317). A single stream in the smoke test took 80 ms per output token, against about 23 ms for vLLM. Step 80 recorded the decision: "TRT-LLM on L4 stops", with no capacity search.

The L40S run (30a) was meant to give the engine a second look on a bigger GPU with the same chip family. The 0.001 result made us run two lighter levels. At U=450 and U=900 with the budget still at 256 (run 30c), standard was 0.82 and 0.89, where the other two engines scored about 1.0. The per-request data showed a pattern by prompt length: median TTFT (time to first token) was 0.14 s for prompts under 500 tokens and 1.02 s for prompts over 6,000 tokens, at light load.

Then we changed one flag. With `max_num_tokens 2048` (run 30d, same U=450 and U=900), TTFT p90 stayed under 0.6 s for every prompt length, 0.52 s for the longest prompts. Run 30e then repeated the original levels with seed 0, the same request stream the SGLang and vLLM runs used:

| U | TRT-LLM, budget 2,048 | SGLang, chunk 256 | vLLM, budget 256 |
|---|---|---|---|
| 1,350 | 0.950 | 0.982 | 0.985 |
| 1,518 | 0.933 | 0.849 | 0.959 |
| 1,687 | 0.891 | 0.733 | 0.883 |

Standard attainment, one seed per cell, one L40S (CHANGELOG Step 167). Single runs differ by 0.02 to 0.05 from run to run, so at 1,518 and 1,687 users TRT-LLM and vLLM are within noise of each other. SGLang falls behind both there. The pass line is 0.90.

### 3.2 The cause

The budget is per iteration, and decode tokens take their share first:

```
 one TRT-LLM iteration, max_num_tokens = 256
 +---------------------------+-----------------------------+
 | decode tokens of running  | chunk of a waiting prompt   |
 | requests (served first)   | (whatever is left of 256)   |
 +---------------------------+-----------------------------+
 L40S, 6,000-token prompt: about 24 iterations x about 30 ms
```

One TRT-LLM iteration on the L40S took about 30 ms, so a 6,000-token prompt needed about 24 iterations before its first token (Step 167). That is roughly 0.72 s of prefill alone at light load (computed: 24 x 30 ms), <!-- calc: 24 * 30 / 1000 = 0.72 --> and under load the decode share leaves even less room per iteration. In vLLM and SGLang an iteration with a 256 budget is cheaper, so the same number gave different behaviour. The changelog states the cause from these runs, and the 30d fix (TTFT p90 0.52 s for the longest prompts) supports it. Nobody profiled why one TRT-LLM iteration costs about 30 ms.

The larger budget did not remove every gap. In run 30d standard was still 0.79 and 0.96 because TPOT (time per output token) p90 was 66 ms against the 50 ms limit; the median was 29.6 ms. A single stream on the L40S took 28.6 ms per token, which is high for that GPU. CPU or per-iteration overhead is only a hypothesis; we did not find the cause.

## 4. Lesson

A flag with the same name and value in two engines is a different setting when the engines spend their iterations differently. Tune a token budget per engine, starting from TTFT by prompt length: in 30c that one view separated 0.14 s from 1.02 s and pointed straight at prefill.

Second, a result measured under a setting later shown invalid needs a label. The L4 screen ran with the same `max_num_tokens 256` (its `engine_cmd.txt` shows it), so the Step 80 verdict "TRT-LLM on L4 stops" rests on the setting that sank the engine on the L40S. We now read that verdict as doubtful. A rerun at budget 2,048 and 1,024 on the L4 is planned (`docs/plan/gpu-optimization-plan.md`, item 1.2) and has not run.

## 5. Limits

The budget does not explain the 80 ms single-stream TPOT on the L4. The smoke test measured 80.7 ms per token for one 256-token request with nothing else running (`tpot_s` 0.08071 in `smoke.json`), <!-- src: results/runs/20261014-0200_session19b_trtllm-l4-screen/smoke.json --> <!-- calc: 0.08071 * 1000 = 80.7 --> and a lone request leaves the budget almost idle. That number also does not fit the load results: a request passes standard only if its TPOT is at most 50 ms (`src/measure/domain/metrics.py:42`), and 0.667 of requests passed at U=260, so at least two thirds of them had a TPOT of 50 ms or less. Note 22 lists warm-up or settings as candidates. We do not know.

The L4 light files keep attainment per class but no TTFT or TPOT split, so we cannot say whether the L4 misses were prefill or decode. The per-class numbers are mixed. At U=260, standard for rag (the class with the longest prompts) was 0.492 against 0.739 for chat; <!-- src: results/runs/20261014-0200_session19b_trtllm-l4-screen/report/report.md --> at U=320, rag was 0.622 and code 0.615. <!-- src: results/runs/20261014-0200_session19b_trtllm-l4-screen/report/report.md -->

Every TRT-LLM number here is one seed. The L40S run folders (30a, 30c, 30d, 30e) are not in this repository; the evidence for them is CHANGELOG Step 167, report chapter 7 and the compute log, not raw files we can re-read. The L4 screen compares one TRT-LLM seed with a 3-seed vLLM mean. Host KV offload in TRT-LLM was off in both runs.

## 6. Reproduce

L4 screen (session 19b, about 0.5 GPU hours, about $1.5 estimated):

```bash
python scripts/vendors/modal/cli.py check --engine trtllm
python scripts/vendors/modal/cli.py session --plan trtllm-l4-screen --session 19b --image trtllm --hours 1.5
```

Run id `20261014-0200_session19b_trtllm-l4-screen`. Steps: record 14 s, smoke 249 s, validate 1,425 s.

L40S with budget 2,048 (session 30e; plan `config/plans/trtllm-l40s-2048.yaml` sets `max_num_tokens` to 2048):

```bash
python scripts/vendors/modal/cli.py check --engine trtllm --gpu L40S
python scripts/vendors/modal/cli.py session --plan trtllm-l40s-2048 --session 30e --gpu L40S --image trtllm --hours 1.1
```

The 30a to 30e runs cost about $3.5 together (estimate: half of the $7.95 measured for Steps 167 and 168). Raw runs are on the project's Hugging Face results repository, not in git.

## 7. Sources

- CHANGELOG Step 80 (L4 screen, stop decision) and Step 167 (L40S runs 30a, 30c, 30d, 30e).
- Note 22 (`docs/notes/22-trtllm.md`), sections 6 to 8: gate, MPI fix, screen result.
- `results/runs/20261014-0200_session19b_trtllm-l4-screen/`: `report/report.md` (per-class attainment), `smoke.json` (TPOT 80.7 ms), `validate/engine_cmd.txt` (`--max_num_tokens 256`).
- Report chapter 7, section "TensorRT-LLM: a token budget that was not the same setting"; chapter 5, engines section.
- `docs/ops/compute-log.md`, rows for 19b and 30a to 30e.
- `docs/plan/gpu-optimization-plan.md`, item 1.2 (proposed L4 rerun, not run).
- `config/slo.yaml` (standard: TTFT 1 s, 2 s for rag and code; TPOT 50 ms), `config/engines/trtllm-default.yaml`.

> **Học nhanh**
>
> - Cùng cờ `max_num_tokens 256` không có nghĩa là cùng cách chạy giữa các engine.
> - Trên L40S, budget 256 làm TRT-LLM chỉ đạt 0.001 ở 1,518 người dùng.
> - Đổi budget lên 2,048, TRT-LLM giữ mức standard ở 1,518 người dùng (0.933).
> - Prompt trên 6,000 token cần khoảng 24 vòng lặp, mỗi vòng khoảng 30 ms.
> - Kết luận "dừng TRT-LLM trên L4" (0.667) cũng dùng budget 256, nên chưa chắc đúng.
> - TPOT 80 ms khi chạy một luồng trên L4 vẫn chưa rõ nguyên nhân.

Written with Claude Code. Numbers checked against the runs under Sources.
