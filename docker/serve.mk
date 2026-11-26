# Dev tasks of src/serve (the serving endpoint), included by the root Makefile: `make` lists them.
# Run from the repo root. src/serve has its own venv (.venv-serve, `make serve-setup`), apart from the root uv
# project: its deps (fastapi, redis, boto3, modal, moto, ...) are not in pyproject.toml / uv.lock.
SERVE_PY ?= .venv-serve/bin/python
SERVE_COMPOSE := docker compose -f docker/compose.serve.yml
SERVE_PATHS := src/serve tests/serve scripts/serve src/ops/serve
SERVE_CONFIG ?= configs/serve/example.yaml

.PHONY: serve-setup serve-test serve-lint serve-fmt serve-dev serve-run serve-integration serve-rules serve-stack \
        serve-stack-down serve-e2e serve-chaos serve-modal-up serve-modal-down serve-figs

serve-setup:  ## serve: create .venv-serve with everything its tests need (gateway, redis, aws, prometheus, fakes)
	uv venv .venv-serve --python 3.12
	uv pip install --python $(SERVE_PY) "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "pyyaml>=6" \
	  pytest ruff "redis>=5" boto3 prometheus-client python-multipart "modal==1.6.1" "fakeredis[lua]>=2.26" "moto[sqs,s3,autoscaling,ec2]>=5"

serve-test:  ## serve: unit + contract tests + layer rules (tests/serve, .venv-serve)
	SERVE_TESTS=1 $(SERVE_PY) -m pytest -q tests/serve

serve-lint:  ## serve: ruff check + format check of src/serve, tests/serve, scripts/serve, src/ops/serve
	$(SERVE_PY) -m ruff check $(SERVE_PATHS) && $(SERVE_PY) -m ruff format --check $(SERVE_PATHS)

serve-fmt:  ## serve: ruff format
	$(SERVE_PY) -m ruff format $(SERVE_PATHS)

serve-dev:  ## serve: the gateway on :8080 with a fake pool (no engine, no GPU)
	PYTHONPATH=src $(SERVE_PY) -m serve.apps.gateway.entrypoint --config configs/serve/example.yaml --fake

serve-run:  ## serve: the gateway against the pools in SERVE_CONFIG (default configs/serve/example.yaml)
	PYTHONPATH=src $(SERVE_PY) -m serve.apps.gateway.entrypoint --config $(SERVE_CONFIG)

serve-integration:  ## serve: contract tests against real Redis + LocalStack (needs Docker); stops them after
	$(SERVE_COMPOSE) up -d --wait redis localstack
	SERVE_TESTS=1 ENDPOINT_REDIS_URL=redis://localhost:6379/15 ENDPOINT_AWS_URL=http://localhost:4566 \
	  $(SERVE_PY) -m pytest -q tests/serve/contract tests/serve/unit/apps/test_scaler_redis.py; \
	  code=$$?; $(SERVE_COMPOSE) down; exit $$code

serve-rules:  ## serve: check and unit-test the Prometheus alert rules + Alertmanager config (needs Docker)
	cd configs/serve/prometheus && docker run --rm -v "$$PWD":/c -w /c --entrypoint promtool prom/prometheus:v2.55.1 test rules rules_test.yml
	cd configs/serve/compose && docker run --rm -v "$$PWD":/c -w /c --entrypoint promtool prom/prometheus:v2.55.1 check rules rules.yml
	cd configs/serve/prometheus && docker run --rm -v "$$PWD":/c --entrypoint amtool prom/alertmanager:v0.27.0 check-config /c/alertmanager.yml

serve-stack:  ## serve: the whole endpoint on a fake engine in Docker (gateway :18080, Batch API :18081, scaler :18090, Prometheus :9090)
	$(SERVE_COMPOSE) --profile stack build fake-engine
	$(SERVE_COMPOSE) --profile stack up -d --wait

serve-stack-down:  ## serve: stop the stack and remove its containers
	$(SERVE_COMPOSE) --profile stack down

serve-e2e:  ## serve: start the stack, run scripts/serve/smoke.py against it, stop it (needs Docker; ~3 min)
	$(SERVE_COMPOSE) --profile stack build fake-engine
	$(SERVE_COMPOSE) --profile stack up -d --wait
	$(SERVE_PY) scripts/serve/smoke.py; code=$$?; \
	  if [ $$code -ne 0 ]; then $(SERVE_COMPOSE) --profile stack logs --tail=40 gateway scaler batch-worker; fi; \
	  $(SERVE_COMPOSE) --profile stack down; exit $$code

serve-chaos:  ## serve: failure checks on the stack: scale down, gateway restart, worker killed, engine down (stack up; ~8 min)
	$(SERVE_PY) scripts/serve/chaos.py

serve-modal-up:  ## serve: the endpoint on the laptop, its pool on Modal (needs .env.modal at the repo root + the pool deployed); Ctrl-C stops
	$(SERVE_PY) scripts/serve/modal_stack.py

serve-modal-down:  ## serve: stop every llmep-* app on Modal
	$(SERVE_PY) src/ops/serve/modal/down.py

serve-figs:  ## serve: draw docs/serve/figures (AWS diagram style, -color + -bw PNGs; needs Chrome, root uv venv)
	uv run python docs/serve/figures/src/make_aws_figs.py
