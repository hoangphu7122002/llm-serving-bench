# AGENTS.md — the serving endpoint (`src/serve`)

Rules for every coding agent working on the serving endpoint: `src/serve/`, `tests/serve/`, `scripts/serve/`,
`src/ops/serve/` (deploy), `configs/serve/`, `docker/` (`Dockerfile.serve`, `compose.serve*.yml`, `serve.mk`).
The repo-wide rules of [`AGENTS.md`](../../AGENTS.md) apply too. Talk to the user in Vietnamese; write code,
comments, commits and docs in English.

## Read before doing anything
| Doing what | Read |
|---|---|
| Anything | this file |
| Naming anything | [`GLOSSARY.md`](GLOSSARY.md) (endpoint terms) |
| Adding or moving code | [`structure.md`](structure.md): the layers, what goes where |
| Asking why | [`adr/`](adr) |
| The design and its numbers | [`docs/notes/33-system-design-v2-proxy.md`](../notes/33-system-design-v2-proxy.md), notes 35 / 36 / 38 |

## Rules
1. **Layers**: `serve.core` imports the standard library and `serve.core` only. `serve.adapters` implement
   `serve.core.ports`. `serve.apps` wire ports to adapters. A vendor SDK is imported only in `adapters/`. Imports
   are absolute (`from serve.core.errors import ...`). `tests/serve/test_architecture.py` enforces it; the root
   `tests/test_architecture.py` keeps the benchmark (`cli`, `measure`, ...) from importing `serve`.
2. **Logic lives in classes with one job** (`FairShareLimiter`, `SlotLedger`, `Router`, `ScalingPolicy`, ...);
   a module in `core/` is a folder per concept (`routing/`, `ratelimit/`, `admission/`, `slo/`, `scaling/`, `batch/`,
   `gateway/`, `ports/`).
3. **A port is a small `Protocol`** in `core/ports/`. A new vendor = a new adapter file, never an `if vendor ==`.
4. **Operator knobs have no defaults in code** (keys, routes, pools): a missing one fails at start
   (`src/serve/apps/gateway/config.py`).
5. **Every adapter passes the contract test of its port** (`tests/serve/contract/`) with the vendor faked (fakeredis,
   moto, an injected client); a port without a contract test is not finished.
6. Gateway copies are stateless: anything that must be shared goes behind a port (`Admission`, `UsageStore`).
7. `make serve-test` and `make serve-lint` pass before a PR (and the root `make lint test`); `docs/serve/structure.md`
   is updated with the layout.
