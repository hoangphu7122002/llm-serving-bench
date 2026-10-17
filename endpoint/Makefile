# Dev tasks of the endpoint. `make` lists them. Run from this folder; uses the repo's .venv (or any python 3.12 with the gateway group).
PY ?= ../.venv/bin/python
.DEFAULT_GOAL := help

help:  ## list the commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

test:  ## unit tests + architecture rules (seconds, no network, no vendor)
	$(PY) -m pytest -q

lint:  ## ruff check + format check
	$(PY) -m ruff check src tests && $(PY) -m ruff format --check src tests

fmt:  ## ruff format
	$(PY) -m ruff format src tests

dev:  ## the gateway on :8080 with a fake pool (no engine, no GPU)
	PYTHONPATH=src $(PY) -m apps.gateway.entrypoint --config config/example.yaml --fake

run:  ## the gateway against the pools in CONFIG (default config/example.yaml)
	PYTHONPATH=src $(PY) -m apps.gateway.entrypoint --config $(or $(CONFIG),config/example.yaml)
