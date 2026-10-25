# AGENTS.md — llm-endpoint

Entry point for every coding agent in this folder. `CLAUDE.md` points here. Talk to the user in Vietnamese;
write code, comments, commits and docs in English.

## Read before doing anything
| Doing what | Read |
|---|---|
| Anything | this file |
| Naming anything | [`GLOSSARY.md`](GLOSSARY.md) |
| Adding or moving code | [`docs/structure.md`](docs/structure.md): the layers, what goes where |
| Asking why | [`docs/adr/`](docs/adr) |
| The design and its numbers | [`../docs/notes/33-system-design-v2-proxy.md`](../docs/notes/33-system-design-v2-proxy.md), notes 35 / 36 / 38 |

## Rules
1. **Layers**: `core` imports the standard library and `core` only. `adapters` implement `core.ports`. `apps` wire
   ports to adapters. A vendor SDK is imported only in `adapters/`. `tests/test_architecture.py` enforces it.
2. **Logic lives in classes with one job** (`FairShareLimiter`, `SlotLedger`, `Router`, `ScalingPolicy`, ...);
   a module in `core/` is a folder per concept (`routing/`, `ratelimit/`, `admission/`, `slo/`, `scaling/`, `batch/`,
   `gateway/`, `ports/`).
3. **A port is a small `Protocol`** in `core/ports/`. A new vendor = a new adapter file, never an `if vendor ==`.
4. **Operator knobs have no defaults in code** (keys, routes, pools): a missing one fails at start
   (`apps/gateway/config.py`).
5. **Every adapter passes the contract test of its port** (`tests/contract/`) with the vendor faked (fakeredis,
   moto, an injected client); a port without a contract test is not finished.
6. Gateway copies are stateless: anything that must be shared goes behind a port (`Admission`, `UsageStore`).
7. `make test` and `make lint` pass before a PR; `docs/structure.md` is updated with the layout.
