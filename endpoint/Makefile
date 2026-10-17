# Dev tasks of the endpoint. `make` lists them. Run from this folder; `make setup` makes .venv first.
PY ?= .venv/bin/python
.DEFAULT_GOAL := help

help:  ## list the commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:  ## create .venv with everything the tests need (gateway, redis, aws, prometheus, fakes)
	uv venv .venv --python 3.12
	uv pip install --python .venv/bin/python "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "pyyaml>=6" \
	  pytest ruff "redis>=5" boto3 prometheus-client python-multipart "fakeredis[lua]>=2.26" "moto[sqs,s3,autoscaling,ec2]>=5"

test:  ## unit + contract tests + architecture rules
	$(PY) -m pytest -q

lint:  ## ruff check + format check
	$(PY) -m ruff check src tests && $(PY) -m ruff format --check src tests

fmt:  ## ruff format
	$(PY) -m ruff format src tests

dev:  ## the gateway on :8080 with a fake pool (no engine, no GPU)
	PYTHONPATH=src $(PY) -m apps.gateway.entrypoint --config config/example.yaml --fake

run:  ## the gateway against the pools in CONFIG (default config/example.yaml)
	PYTHONPATH=src $(PY) -m apps.gateway.entrypoint --config $(or $(CONFIG),config/example.yaml)

integration:  ## contract tests against real Redis + LocalStack (needs Docker); stops them after
	docker compose up -d --wait redis localstack
	ENDPOINT_REDIS_URL=redis://localhost:6379/15 ENDPOINT_AWS_URL=http://localhost:4566 $(PY) -m pytest -q tests/contract tests/unit/apps/test_scaler_redis.py; \
	  code=$$?; docker compose down; exit $$code

rules:  ## check and unit-test the Prometheus alert rules + Alertmanager config (needs Docker)
	cd config/prometheus && docker run --rm -v "$$PWD":/c -w /c --entrypoint promtool prom/prometheus:v2.55.1 test rules rules_test.yml
	cd config/prometheus && docker run --rm -v "$$PWD":/c --entrypoint amtool prom/alertmanager:v0.27.0 check-config /c/alertmanager.yml
