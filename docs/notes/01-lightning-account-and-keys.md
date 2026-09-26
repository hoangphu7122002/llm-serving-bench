# 01 — Lightning AI: account, teamspace, Studio, and the two kinds of keys

*2026-09-26*

## What Lightning gives us
- **Teamspace** `inference-optimization-project` — owns our Studios and spends our **30 free credits**.
- **Studio** `inference-devbox` — one persistent cloud machine. Its disk persists; the hardware is switchable
  (CPU ↔ L4 GPU). We pay only while it's running, and the GPU rate is much higher than CPU.

## Two kinds of keys (what I was confused about)
- **Personal key** (`LIGHTNING_USER_ID` + `LIGHTNING_API_KEY`, from account settings) = "I am this user",
  full access to everything in the account.
- **Project key** (org → *API keys* → Create, starts with `sk-`) = "a robot allowed into one teamspace",
  with an optional **budget** cap. It works on its own — adding the user id makes auth *fail*.

The project key opens two doors:
1. **Platform control** via `lightning-sdk` — start/stop Studios, run commands. ← we use this.
2. **Model API** — an OpenAI-compatible endpoint that proxies hosted LLMs (Claude, GPT, …), billed per call.
   ← we do **not** use this: our project is about *hosting* models ourselves.

Decision recorded in [ADR-0002](../adr/0002-project-key-for-automation.md).

## Takeaways
- Put a budget on the project key: the realistic failure mode is "forgot to stop the Studio", not hacking.
- `make studio-status` / `studio-start` / `studio-stop` wrap `scripts/studio.py`.
