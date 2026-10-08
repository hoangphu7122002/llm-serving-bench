# FP8 quality check (F7) — Modal 2×L4, 2026-10-09 00:39–00:51

bf16 `flashinfer-mixed` (GPU 0) vs FP8 weights + FP8 KV, same flags (GPU 1); 200 corpus prompts, 32 tokens, top-5.
Inputs: the #3b session (`../20261008-2029`, winner re-run with PR #29), uploaded to the Modal Volume as
`session3/20261009-fp8`. Command: `modal run scripts/vendors/modal/app.py::session --session-id 20261009-fp8
--gpu L4:2 --steps 04_quality`.

| | mean KL | top-1 agreement |
|---|---|---|
| FP8 vs bf16 | 0.0268 | 95.4 % |
| bf16 vs the same bf16 engine ("noise") | 0 | 100 % |

Gate verdict "not within noise" is an artefact: the noise floor re-queries the SAME deterministic engine, so it is
0 and any change fails. A meaningful floor compares two harmless bf16 configs (e.g. triton vs flashinfer
attention). FP8 capacity was started and stopped after ~3 min (credit); planned for GPU session #4.
