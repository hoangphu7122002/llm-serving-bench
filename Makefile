# Dev tasks. See docs/structure.md. Secrets come from .env (never committed).
# studio-* targets use LIGHTNING_PROJECT_KEY (docs/adr/0002-project-key-for-automation.md).

.PHONY: setup fmt lint test studio-status studio-start studio-switch studio-stop

setup:
	uv sync

fmt:
	uv run ruff format src scripts tests

lint:
	uv run ruff check src scripts tests

test:
	uv run pytest

# --- Lightning Studio (L4 costs credits while running — always studio-stop at the end) ---
MACHINE ?= L4

studio-status:
	uv run python scripts/studio.py status

studio-start:
	uv run python scripts/studio.py start --machine $(MACHINE)

studio-stop:
	uv run python scripts/studio.py stop

studio-switch:
	uv run python scripts/studio.py switch $(MACHINE)
