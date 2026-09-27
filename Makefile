# Dev tasks. See docs/structure.md. Secrets come from .env (never committed).
# studio-* targets use LIGHTNING_PROJECT_KEY (docs/adr/0002-project-key-for-automation.md).

.PHONY: setup fmt lint test predict run studio-status studio-start studio-switch studio-stop

setup:
	uv sync

fmt:
	uv run ruff format src scripts tests

lint:
	uv run ruff check src scripts tests

test:
	uv run pytest

# Paper-model prediction, e.g. make predict ARGS="--model qwen3-4b-fp8 --kv-dtype fp8"
predict:
	PYTHONPATH=src uv run python -m predict $(ARGS)

# One capacity experiment, e.g. make run EXP=config/experiments/g2-baseline.yaml (ARGS="--run-dir …" to resume)
run:
	PYTHONPATH=src uv run python -m bench.run $(EXP) $(ARGS)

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
