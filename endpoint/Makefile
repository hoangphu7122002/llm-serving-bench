# Dev tasks of the endpoint. `make` lists them. Run from this folder; uses the repo's .venv (or any python 3.12 with the gateway group).
PY ?= .venv/bin/python
.DEFAULT_GOAL := help

help:  ## list the commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:  ## create .venv with everything the tests need (gateway, redis, aws, prometheus, fakes)
	uv venv .venv --python 3.12
	uv pip install --python .venv/bin/python "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "pyyaml>=6" \
	  pytest ruff "redis>=5" boto3 prometheus-client "fakeredis[lua]>=2.26" "moto[sqs,s3,autoscaling,ec2]>=5"

test:  ## unit + contract tests + architecture rules + architecture rules (seconds, no network, no vendor)
	$(PY) -m pytest -q

lint:  ## ruff check + format check
	$(PY) -m ruff check src tests && $(PY) -m ruff format --check src tests

fmt:  ## ruff format
	$(PY) -m ruff format src tests

dev:  ## the gateway on :8080 with a fake pool (no engine, no GPU)
	PYTHONPATH=src $(PY) -m apps.gateway.entrypoint --config config/example.yaml --fake

run:  ## the gateway against the pools in CONFIG (default config/example.yaml)
	PYTHONPATH=src $(PY) -m apps.gateway.entrypoint --config $(or $(CONFIG),config/example.yaml)
