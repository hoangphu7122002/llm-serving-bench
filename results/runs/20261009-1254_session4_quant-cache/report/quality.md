# Quality pack — n=50, seed=0, reference=bf16

| label | chat acc % | chat PPL | chat agree % | chat div (words) | rag acc % | rag PPL | rag needle % | rag quote % | code acc % | code PPL | code line exact % | code line valid % | code instr valid % | repetitive % | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | 49.9 | 15.4 | – | – | 53.4 | 10.1 | 0.00 | 0.00 | – | – | 0.00 | 0.00 | 0.00 | – | 353 |
| bf16-noise | 49.9 | 15.4 | – | – | 54.7 | 9.45 | 100.0 | 72.0 | 74.6 | 3.49 | 28.0 | 84.0 | 90.0 | 0.00 | 0 |
| fp8 | 49.4 | 15.4 | – | – | 54.3 | 9.49 | 100.0 | 72.0 | 74.5 | 3.52 | 27.0 | 80.0 | 90.0 | 0.00 | 0 |

- **bf16-noise** vs bf16: chat acc % +0.0 pt · chat PPL -0.0 % · chat agree % – pt · chat div (words) – · rag acc % +1.2 pt · rag PPL -6.3 % · rag needle % +100.0 pt · rag quote % +72.0 pt · code acc % – pt · code PPL – % · code line exact % +28.0 pt · code line valid % +84.0 pt · code instr valid % +90.0 pt · repetitive % – pt · errors -353.0
- **fp8** vs bf16: chat acc % -0.5 pt · chat PPL +0.1 % · chat agree % – pt · chat div (words) – · rag acc % +0.9 pt · rag PPL -5.9 % · rag needle % +100.0 pt · rag quote % +72.0 pt · code acc % – pt · code PPL – % · code line exact % +27.0 pt · code line valid % +80.0 pt · code instr valid % +90.0 pt · repetitive % – pt · errors -353.0

Metrics and thresholds: docs/ops/quality-pack.md
