# ADR-0004: No defaults in code for what the operator must decide

**Status:** accepted (2026-10-17).
**Decision.** API keys, routes and pools have no default: the gateway refuses to start with a message when one is
missing or inconsistent (a route naming a pool that does not exist). Numeric tuning knobs (T, status delay, fair-share
capacity) have defaults taken from the measured design and are overridable in the same file.
**Why.** A wrong default for who may call, or where requests go, fails silently in production; a missing value fails
loudly at start.
