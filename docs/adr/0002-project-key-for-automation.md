# ADR-0002: Use the teamspace-scoped project key for all Lightning automation

## Status

Accepted (2026-09-26).

## Context

Lightning offers two kinds of credentials:

| | Personal key (`LIGHTNING_USER_ID` + `LIGHTNING_API_KEY`) | Project key (org → API keys) |
|---|---|---|
| Scope | Whole account | One teamspace (`inference-optimization-project`) |
| Budget cap | No | Yes (per key) |
| Revocation | Affects everything | Delete just this key |

Verified 2026-09-26: the project key alone authenticates `lightning-sdk` (it must **not** be combined with
`LIGHTNING_USER_ID` — that combination fails), and it also authorizes Lightning's OpenAI-compatible Model API
(`/api/v1/models`, `/api/v1/chat/completions`), which bills credits per call.

Scripts, and Claude acting on the user's behalf, will start/stop GPU Studios. A forgotten running Studio or a
runaway script is the main way to lose credits.

## Decision

- All automation (`scripts/studio.py`, Makefile targets, Claude) authenticates with `LIGHTNING_PROJECT_KEY`,
  mapped to `LIGHTNING_API_KEY` at runtime with `LIGHTNING_USER_ID` removed from the environment.
- The project key gets a **budget cap** in the Lightning UI (suggested 10–15 credits; raise deliberately).
- The personal key stays in `.env` only as a fallback for manual use.
- We never call the Model API — we self-host models; it is out of scope and costs credits.

## Consequences

- Worst-case spend from automation is bounded by the key's budget.
- If the key leaks, revoking it doesn't lock the user out of their account.
- Scripts must build their own environment (can't rely on whatever `LIGHTNING_*` vars the shell has).
