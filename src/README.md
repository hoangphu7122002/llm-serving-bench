# src/ — where to start

Folders follow the study, in order. Start in `cli/`: one file per `make` command, each only wires the parts below.

```
src/
├── cli/          START HERE — make predict · traces · corpus · analysis · run · probe · quality · route · pd-debug · best-case
├── workload/     ① what users send
│   ├── traces/       download + normalize real request traces        (make traces)
│   ├── analysis/     s1_lengths.py + s1_lengths_io.py, s2_… — two modules per analysis step  (make analysis STEP=…)
│   ├── corpus/       real text used as prompt content                (make corpus / data-pull)
│   └── spec/         workload spec → sessions → token-exact prompts
├── predict/      ② paper model: roofline, KV cache, Little's law     (make predict)
├── measure/      ③ real measurement: simulated users, capacity search, engine, GPU, records (make run / probe)
├── quality/      ④ do FP8 / LoRA change the answers?                 (make quality)
├── report/       ⑤ one page per GPU session: tables, figure, verdicts (make report)
├── gateway/      replica router in front of N engines (G3, 2xL4): policies + streaming proxy (make route)
└── shared/       types (pure) · config loading · HF config fetch
```

Inside every feature the same two layers (rules enforced by `tests/test_architecture.py`):

| file / folder | what | may import |
|---|---|---|
| a module in `PURE` | pure logic — tested in milliseconds, no GPU, no network | stdlib, `shared.types`, other pure modules, yaml |
| a module in `IO` | the outside world — HTTP, processes, files, polars, matplotlib | pure modules, `shared`, any library |

Every package is flat and holds one concept per module; `PURE` / `IO` in
`tests/test_architecture.py` say which side each is on (an I/O twin of a pure module ends in `_io`).
Reading one feature = open its folder: the pure modules first (the rules), then the I/O ones (how data gets in and out),
then its test in `tests/unit/<area>/`.

`ops/` — GPU-vendor code (Lightning, Modal, Dynamo; `ops/serve/` deploys the endpoint), run as scripts, not imported.
Science code never imports `ops` (`tests/test_architecture.py`).

`serve/` — the serving endpoint (gateway, scaler, Batch API; layers core · adapters · apps, own venv `.venv-serve`,
`make serve-*`): start at [`serve/README.md`](serve/README.md). The benchmark never imports `serve`.
