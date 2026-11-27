# Named commands for this repo. `make` (or `make help`) lists them.
# Layout and rules: docs/reference/structure.md. Secrets come from .env (never committed).
# studio-* targets use LIGHTNING_PROJECT_KEY (docs/ADR/0001-project-key-for-automation.md).

.DEFAULT_GOAL := help
.PHONY: help setup fmt lint test test-all ci predict run capacity probe winner answers quality corpus traces analysis kv-reuse report slides slides-todo slides-clean data-pull data-push runs-push runs-pull \
        studio-status studio-start studio-switch studio-stop session dry score box pd-debug best-case side-channel

help:  ## list the commands (serve-*: the serving endpoint, docker/serve.mk)
	@grep -hE '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-17s %s\n", $$1, $$2}'

# --- develop -------------------------------------------------------------------------------------
setup:  ## install dependencies (uv sync)
	uv sync

fmt:  ## format code
	uv run ruff format src scripts tests

lint:  ## lint code
	uv run ruff check src scripts tests

test:  ## fast checks: unit tests + architecture rules (no processes, no network)
	uv run pytest tests/unit tests/test_architecture.py

test-all:  ## every test, including integration (real processes, git, tokenizer download)
	uv run pytest

ci: lint test-all  ## the gate before pushing: lint + every test

# --- study commands ------------------------------------------------------------------------------
predict:  ## paper-model users per SLO tier, e.g. ARGS="--model qwen3-4b-fp8 --kv-dtype fp8"
	PYTHONPATH=src uv run python -m cli.predict $(ARGS)

run:  ## one capacity experiment: EXP=configs/experiments/<x>.yaml (ARGS="--run-dir …" resumes)
	PYTHONPATH=src uv run python -m cli.run $(EXP) $(ARGS)

capacity:  ## capacity in concurrent requests C (Z=0) + users by Little's law: EXP=configs/experiments/<x>.yaml
	PYTHONPATH=src uv run python -m cli.capacity $(EXP) $(ARGS)

probe:  ## compare engine variants at fixed concurrency: EXP=configs/experiments/<probe>.yaml
	PYTHONPATH=src uv run python -m cli.probe $(EXP) $(ARGS)

winner:  ## pick the winning variant of a probe run: RUN=results/<probe run>
	PYTHONPATH=src uv run python -m cli.winner $(RUN) $(ARGS)

answers:  ## quality of the answers streamed in load tests: RUN=results/<run or session> (ARGS="--reference base")
	PYTHONPATH=src uv run python -m cli.answers $(RUN) $(ARGS)

quality:  ## quality guardrail against running servers, e.g. ARGS="kl --reference URL --candidate URL"
	PYTHONPATH=src uv run python -m cli.quality $(ARGS)

corpus:  ## rebuild data/corpus from the public datasets (usually use data-pull instead)
	PYTHONPATH=src uv run python -m cli.corpus $(ARGS)

traces:  ## F3 step 0: download request traces (~2 GB once) → data/traces/requests.parquet, ARGS="--sources burstgpt"
	PYTHONPATH=src uv run python -m cli.traces $(ARGS)

pd-debug:  ## PD debug matrix against a validated config (GPU, note 18): ARGS="--experiment … --spec '{…}' --out …"
	PYTHONPATH=src uv run python -m cli.pd_debug $(ARGS)

best-case:  ## best-case throughput, short prompts + no think time, C sweep (GPU, note 21); usually via PLAN=best-case-l4: ARGS="--experiment … --spec '{…}' --out …"
	PYTHONPATH=src uv run python -m cli.best_case $(ARGS)

side-channel:  ## prefix-cache TTFT side channel, own engine + synthetic tokens only (GPU); usually via PLAN=l40s-box-side-channel: ARGS="--experiment … --spec '{…}' --out …"
	PYTHONPATH=src uv run python -m cli.side_channel $(ARGS)

route:  ## replica router in front of running engines: ARGS="--upstream URL --upstream URL --policy least_loaded --port 8000"
	PYTHONPATH=src uv run python -m cli.route $(ARGS)

pd-vllm-matrix:  ## vLLM PD debug matrix against GPUs (note 19); usually via PLAN=pd-debug-vllm: ARGS="--experiment … --replicas … --variants … --out …"
	PYTHONPATH=src uv run python -m cli.pd_vllm_matrix $(ARGS)

report:  ## one-page report of a GPU session: SESSION=results/runs/<id>_session<N>_<plan>
	PYTHONPATH=src uv run python -m cli.report $(SESSION)

STEP ?= lengths
analysis:  ## trace analysis step → results/traces/, e.g. STEP=lengths
	PYTHONPATH=src uv run python -m cli.analysis $(STEP) $(ARGS)

kv-reuse:  ## KV-reuse simulation (CPU, note 20): offload / shared pool / PD → results/analysis/kv_reuse/, ARGS="check|grid"
	PYTHONPATH=src uv run python -m cli.kv_reuse $(ARGS)

DATA_TAG ?= v2
data-pull:  ## fetch the published data snapshot (DATA_TAG=v2: corpus + traces), no token needed
	uv run python scripts/data/data_hub.py pull --tag $(DATA_TAG)

data-push:  ## publish data/corpus as DATA_TAG (needs HF_TOKEN with write)
	uv run python scripts/data/data_hub.py push --tag $(DATA_TAG)

runs-push:  ## upload a session's outputs to the HF runs repo + write HF.txt: SESSION=results/runs/<id>_session<N>_<plan>
	uv run python scripts/data/data_hub.py push-run --session $(SESSION)

runs-pull:  ## fetch a session from the HF runs repo into results/: SESSION=runs/<id>_session<N>_<plan> (ARGS="--include 'report/*'")
	uv run python scripts/data/data_hub.py pull-run --session $(SESSION) $(ARGS)

# --- Lightning Studio (GPU machines cost credits while running — always studio-stop at the end) ---
MACHINE ?= L4
STUDIO ?= inference-devbox-gcp

studio-status:  ## Studio state (STUDIO=inference-devbox-gcp)
	uv run python src/ops/lightning/studio.py --studio $(STUDIO) status

studio-start:  ## start the Studio on MACHINE (default L4 — costs credits)
	uv run python src/ops/lightning/studio.py --studio $(STUDIO) start --machine $(MACHINE)

studio-switch:  ## switch a running Studio to MACHINE
	uv run python src/ops/lightning/studio.py --studio $(STUDIO) switch $(MACHINE)

studio-stop:  ## stop the Studio (ALWAYS at the end of a session)
	uv run python src/ops/lightning/studio.py --studio $(STUDIO) stop

# --- GPU sessions: one set of verbs for every vendor (src/ops/<vendor>/cli.py) ---
VENDOR ?= lightning
PLAN ?= quant-cache
SESSION_NO ?= 4
ID ?= $(shell date +%Y%m%d-%H%M)
HOURS ?=

session:  ## run plan(s) on a GPU (costs credits — ask first): VENDOR=… PLAN=a[,b] SESSION_NO=N[,M] ID=… [HOURS=…]; resume = same ID
	uv run python src/ops/$(VENDOR)/cli.py session --plan $(PLAN) --session $(SESSION_NO) --id $(ID) $(if $(HOURS),--hours $(HOURS)) $(ARGS)

dry:  ## rehearse a plan on the laptop: fake engine, no Studio, no cost: PLAN=… SESSION_NO=N
	uv run python src/ops/lightning/cli.py session --plan $(PLAN) --session $(SESSION_NO) --id dry-$(ID) --dry-run $(ARGS)

box:  ## the shared 2x L40S lab box (src/ops/box/cli.py; GPU verbs: ask first): ARGS="check|status|push|pull --run R|session --plan P --session N [--gpus 0]"
	uv run python src/ops/box/cli.py $(ARGS)

score:  ## CPU scoring of a pushed run from the HF runs repo: VENDOR=… SESSION_NO=N PLAN=… ID=… (ARGS="--reference base")
	uv run python src/ops/$(VENDOR)/cli.py score --session $(SESSION_NO) --id $(ID) --plan $(PLAN) $(ARGS)

# --- slides (Markdown -> PDF / HTML / PPTX with Marp; guide: docs/slides/README.md) ---------------------
slides:  ## build every deck in docs/slides/ to docs/slides/build/<deck>.pdf .html .pptx (needs Node, Chrome)
	$(MAKE) -C docs/slides slides

slides-todo:  ## list every [TBD ...] left in the decks (deck, slide, text); exit 1 if any
	@$(MAKE) --no-print-directory -C docs/slides slides-todo

slides-clean:  ## delete docs/slides/build/
	$(MAKE) -C docs/slides slides-clean

# --- the serving endpoint (src/serve): its own venv and targets, all named serve-* ----------------------
include docker/serve.mk
