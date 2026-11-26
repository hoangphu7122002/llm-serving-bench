# MOVED: old path -> new path (reorganisation of 2026-11-26)

The repo follows the law-rag layout: the root keeps only entry files, everything to read lives in `docs/`,
and `scripts/` is grouped by purpose. The first commit is a pure `git mv` (history kept:
`git log --follow <new path>`); the second fixes references. Historical text (`docs/CHANGELOG.md`, `docs/notes/`,
`docs/ops/compute-log.md`, `results/`) still mentions the old paths on purpose: use this table.

| old | new |
|---|---|
| `GLOSSARY.md` | `docs/GLOSSARY.md` |
| `CHANGELOG.md` | `docs/CHANGELOG.md` |
| `notebooks/` | `docs/notebooks/` |
| `report/` (LaTeX report) | `docs/report/` (`make -C docs/report pdf`) |
| `slides/` (Marp decks) | `docs/slides/` (`make slides` unchanged) |
| `docs/slides/` (first HTML intro deck) | `docs/slides/legacy-html/` |
| `scripts/run_plan.sh` | `scripts/ops/run_plan.sh` |
| `scripts/steps/` | `scripts/ops/steps/` |
| `scripts/plan_steps.py` | `scripts/ops/plan_steps.py` |
| `scripts/spike.py`, `scripts/spike/` | `scripts/ops/spike.py`, `scripts/ops/spike/` |
| `scripts/data_hub.py` | `scripts/data/data_hub.py` |
| `scripts/make_random_lora.py` | `scripts/data/make_random_lora.py` |
| `config/` | `configs/` (+ `configs/base.yaml`; experiments now diff-only) |
| `scripts/vendors/` (lightning, modal, dynamo) | `src/ops/` |
| `workloads/specs/` | `configs/workloads/` (an old run config's `workload:` path is mapped on load) |
| `docs/reports/` (result tables, session overviews) | `docs/results/` (`docs/report/` = the LaTeX report, unchanged) |
| `configs/plans/<plan>.yaml` | `configs/plans/<family>/<plan>.yaml` (found by name: `make session PLAN=<plan>` unchanged) |
| `gateway/domain.py` · `adapters.py` | `gateway/policies.py` · `proxy.py` |
| `report/domain.py` · `adapters.py` | `report/tables.py` · `page.py` |
| `predict/adapters.py` · `workload/spec/adapters.py` | `predict/loaders.py` · `workload/spec/tokenizer.py` |
| `workload/traces/domain.py` · `adapters.py` | `workload/traces/schema.py` · `download.py` |
| `workload/corpus/domain.py` · `adapters.py` | `workload/corpus/split.py` · `build.py` |
| `workload/analysis/s<N>_<name>/{domain,adapters}.py` | `workload/analysis/s<N>_<name>.py` · `s<N>_<name>_io.py` |
| `src/{measure,predict,quality}/domain/X.py`, `…/adapters/X.py`, `src/workload/spec/domain/X.py` | `src/<pkg>/X.py`; an adapter with the same name as a pure module → `X_io.py` (`measure.best_case_io`, `pd_debug_io`, `pd_vllm_matrix_io`, `telemetry_io`, `workers_io`) |
| `endpoint/src/{core,adapters,apps}` (imports `core.…`, `adapters.…`, `apps.…`) | `src/serve/{core,adapters,apps}` (imports `serve.core.…`, `serve.adapters.…`, `serve.apps.…`; `python -m serve.apps.gateway.entrypoint`) |
| `endpoint/tests/` | `tests/serve/` (`make serve-test`; the root pytest skips it unless `SERVE_TESTS=1`) |
| `endpoint/scripts/` | `scripts/serve/` |
| `endpoint/deploy/` (aws/, modal/) | `src/ops/serve/` (Lambda zips now land in `<repo>/build/aws`) |
| `endpoint/config/` | `configs/serve/` |
| `endpoint/Dockerfile`, `endpoint/.dockerignore` | `docker/Dockerfile.serve`, `docker/Dockerfile.serve.dockerignore` (build context = repo root) |
| `endpoint/docker-compose.yml` | `docker/compose.serve.yml` (project name still `endpoint`) |
| `endpoint/docker-compose.serverless.yml` | `docker/compose.serve-serverless.yml` (project name still `endpoint-sls`) |
| `endpoint/docs/structure.md`, `endpoint/docs/adr/` | `docs/serve/structure.md`, `docs/serve/adr/` |
| `endpoint/GLOSSARY.md`, `endpoint/AGENTS.md` | `docs/serve/GLOSSARY.md`, `docs/serve/AGENTS.md` |
| `endpoint/README.md` | `src/serve/README.md` |
| `endpoint/Makefile` (`make -C endpoint test` …) | `docker/serve.mk`, included by the root `Makefile`: `make serve-setup`, `serve-test`, `serve-lint`, `serve-fmt`, `serve-dev`, `serve-run`, `serve-integration`, `serve-rules`, `serve-stack`, `serve-stack-down`, `serve-e2e`, `serve-chaos`, `serve-modal-up`, `serve-modal-down` |
| `endpoint/.venv`, `endpoint/.env.modal`, `endpoint/.modal-run/` (git-ignored) | `.venv-serve` (`make serve-setup`), `.env.modal`, `.modal-run/` at the repo root |
| `endpoint/pyproject.toml` (ruff per-file ignores), `endpoint/CLAUDE.md`, `endpoint/.gitignore` | root `pyproject.toml`, deleted, root `.gitignore` |

Not moved: `report/` **inside a run** (`results/runs/<session>/report/`) is the session report, unchanged.
Sessions already in the HF runs repo keep their old `command.txt` paths; re-running one uses the new paths.
