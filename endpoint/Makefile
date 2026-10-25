# Dev tasks of the endpoint. `make` lists them. Run from this folder; `make setup` makes .venv first.
PY ?= .venv/bin/python
.DEFAULT_GOAL := help

help:  ## list the commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:  ## create .venv with everything the tests need (gateway, redis, aws, prometheus, fakes)
	uv venv .venv --python 3.12
	uv pip install --python .venv/bin/python "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "pyyaml>=6" \
	  pytest ruff "redis>=5" boto3 prometheus-client python-multipart "modal==1.6.1" "fakeredis[lua]>=2.26" "moto[sqs,s3,autoscaling,ec2]>=5"

test:  ## unit + contract tests + architecture rules
	$(PY) -m pytest -q

lint:  ## ruff check + format check
	$(PY) -m ruff check src tests scripts deploy && $(PY) -m ruff format --check src tests scripts deploy

fmt:  ## ruff format
	$(PY) -m ruff format src tests scripts deploy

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
	cd config/compose && docker run --rm -v "$$PWD":/c -w /c --entrypoint promtool prom/prometheus:v2.55.1 check rules rules.yml
	cd config/prometheus && docker run --rm -v "$$PWD":/c --entrypoint amtool prom/alertmanager:v0.27.0 check-config /c/alertmanager.yml

stack:  ## the whole endpoint on a fake engine, in Docker (gateway :18080, Batch API :18081, scaler :18090, Prometheus :9090)
	docker compose --profile stack build fake-engine
	docker compose --profile stack up -d --wait

stack-down:  ## stop the stack and remove its containers
	docker compose --profile stack down

e2e:  ## start the stack, run scripts/smoke.py against it, stop it (needs Docker; ~3 min)
	docker compose --profile stack build fake-engine
	docker compose --profile stack up -d --wait
	$(PY) scripts/smoke.py; code=$$?; \
	  if [ $$code -ne 0 ]; then docker compose --profile stack logs --tail=40 gateway scaler batch-worker; fi; \
	  docker compose --profile stack down; exit $$code

chaos:  ## failure checks on the stack: scale down, gateway restart, worker killed, engine down (stack up; ~8 min)
	$(PY) scripts/chaos.py

modal-up:  ## the endpoint on the laptop with its pool on Modal (needs .env.modal and the pool deployed); Ctrl-C stops
	$(PY) scripts/modal_stack.py

modal-down:  ## stop every llmep-* app on Modal
	$(PY) deploy/modal/down.py
