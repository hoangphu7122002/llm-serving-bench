# GPU session 20261011-2250_session11a_quality-vllm

## Steps

```
quality ok 244 s
```

## Probe (F6): not run

## Quality pack (vs bf16)

| label | chat acc % | chat PPL | chat agree % | chat div (words) | rag acc % | rag PPL | rag needle % | rag quote % | code acc % | code PPL | code line exact % | code line valid % | code instr valid % | repetitive % | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | 49.9 | 15.4 | 100.0 | 90.0 | 54.6 | 9.46 | 100.0 | 76.0 | 74.6 | 3.49 | 28.0 | 84.0 | 90.0 | 0.00 | 0 |
| bf16-noise | 49.9 | 15.4 | 68.0 | 55.0 | 54.7 | 9.45 | 100.0 | 72.0 | 74.6 | 3.49 | 28.0 | 84.0 | 90.0 | 0.00 | 0 |
| fp8 | 49.4 | 15.4 | 12.0 | 10.0 | 54.3 | 9.49 | 100.0 | 74.0 | 74.5 | 3.52 | 27.0 | 80.0 | 86.0 | 0.00 | 0 |
| vllm-fp8 | 50.1 | 15.4 | 20.0 | 10.0 | 54.4 | 9.50 | 100.0 | 68.0 | 74.3 | 3.52 | 26.0 | 81.0 | 88.0 | 0.00 | 0 |

- **bf16-noise** vs bf16: chat acc % -0.0 pt · chat PPL -0.0 % · chat agree % -32.0 pt · chat div (words) -35.0 · rag acc % +0.1 pt · rag PPL -0.1 % · rag needle % +0.0 pt · rag quote % -4.0 pt · code acc % +0.0 pt · code PPL -0.0 % · code line exact % +0.0 pt · code line valid % +0.0 pt · code instr valid % +0.0 pt · repetitive % +0.0 pt · errors +0.0
- **fp8** vs bf16: chat acc % -0.5 pt · chat PPL +0.1 % · chat agree % -88.0 pt · chat div (words) -80.0 · rag acc % -0.3 pt · rag PPL +0.3 % · rag needle % +0.0 pt · rag quote % -2.0 pt · code acc % -0.0 pt · code PPL +0.8 % · code line exact % -1.0 pt · code line valid % -4.0 pt · code instr valid % -4.0 pt · repetitive % +0.0 pt · errors +0.0
- **vllm-fp8** vs bf16: chat acc % +0.1 pt · chat PPL -0.2 % · chat agree % -80.0 pt · chat div (words) -80.0 · rag acc % -0.2 pt · rag PPL +0.4 % · rag needle % +0.0 pt · rag quote % -8.0 pt · code acc % -0.3 pt · code PPL +0.9 % · code line exact % -2.0 pt · code line valid % -3.0 pt · code instr valid % -2.0 pt · repetitive % +0.0 pt · errors +0.0

Metrics and thresholds: docs/ops/quality-pack.md

### Gate

| label | gate | reasons |
|---|---|---|
| bf16 | PASS | reference |
| bf16-noise | PASS | chat_agree 68.0 (info only: exact-text sameness, not quality); quote tolerance widened to 8.5 pt (sampling error); line_exact tolerance widened to 6.3 pt (sampling error); line_valid tolerance widened to 5.2 pt (sampling error); instr_valid tolerance widened to 6.0 pt (sampling error) |
| fp8 | PASS | chat_agree 12.0 (info only: exact-text sameness, not quality); quote tolerance widened to 8.5 pt (noise floor bf16-noise / sampling error); line_exact tolerance widened to 6.3 pt (noise floor bf16-noise / sampling error); line_valid tolerance widened to 5.2 pt (noise floor bf16-noise / sampling error); instr_valid tolerance widened to 6.0 pt (noise floor bf16-noise / sampling error) |
| vllm-fp8 | PASS | chat_agree 20.0 (info only: exact-text sameness, not quality); quote tolerance widened to 8.5 pt (noise floor bf16-noise / sampling error); line_exact tolerance widened to 6.3 pt (noise floor bf16-noise / sampling error); line_valid tolerance widened to 5.2 pt (noise floor bf16-noise / sampling error); instr_valid tolerance widened to 6.0 pt (noise floor bf16-noise / sampling error) |

## Capacity (F8): not run

## Validation: not run
