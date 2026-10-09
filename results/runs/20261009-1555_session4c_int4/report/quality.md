# Quality pack — n=50, seed=0, reference=bf16

| label | chat acc % | chat PPL | chat agree % | chat div (words) | rag acc % | rag PPL | rag needle % | rag quote % | code acc % | code PPL | code line exact % | code line valid % | code instr valid % | repetitive % | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | 49.9 | 15.4 | 100.0 | 90.0 | 54.6 | 9.46 | 100.0 | 76.0 | 74.6 | 3.49 | 28.0 | 84.0 | 90.0 | 0.00 | 0 |
| fp8 | 49.4 | 15.4 | 12.0 | 10.0 | 54.3 | 9.49 | 100.0 | 74.0 | 74.5 | 3.52 | 27.0 | 80.0 | 86.0 | 0.00 | 0 |
| int4-kvfp8 | 48.9 | 17.1 | 4.00 | 5.00 | 53.4 | 9.97 | 100.0 | 74.0 | 73.5 | 3.67 | 27.0 | 83.0 | 86.0 | 0.00 | 0 |

- **fp8** vs bf16: chat acc % -0.5 pt · chat PPL +0.1 % · chat agree % -88.0 pt · chat div (words) -80.0 · rag acc % -0.3 pt · rag PPL +0.3 % · rag needle % +0.0 pt · rag quote % -2.0 pt · code acc % -0.0 pt · code PPL +0.8 % · code line exact % -1.0 pt · code line valid % -4.0 pt · code instr valid % -4.0 pt · repetitive % +0.0 pt · errors +0.0
- **int4-kvfp8** vs bf16: chat acc % -1.1 pt · chat PPL +10.9 % · chat agree % -96.0 pt · chat div (words) -85.0 · rag acc % -1.2 pt · rag PPL +5.3 % · rag needle % +0.0 pt · rag quote % -2.0 pt · code acc % -1.1 pt · code PPL +5.3 % · code line exact % -1.0 pt · code line valid % -1.0 pt · code instr valid % -4.0 pt · repetitive % +0.0 pt · errors +0.0

Metrics and thresholds: docs/ops/quality-pack.md
