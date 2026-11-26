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
| `configs/plans/<plan>.yaml` | `configs/plans/<family>/<plan>.yaml` (found by name: `make session PLAN=<plan>` unchanged) |
| `gateway/domain.py` · `adapters.py` | `gateway/policies.py` · `proxy.py` |
| `report/domain.py` · `adapters.py` | `report/tables.py` · `page.py` |
| `predict/adapters.py` · `workload/spec/adapters.py` | `predict/loaders.py` · `workload/spec/tokenizer.py` |
| `workload/traces/domain.py` · `adapters.py` | `workload/traces/schema.py` · `download.py` |
| `workload/corpus/domain.py` · `adapters.py` | `workload/corpus/split.py` · `build.py` |
| `workload/analysis/s<N>_<name>/{domain,adapters}.py` | `workload/analysis/s<N>_<name>.py` · `s<N>_<name>_io.py` |
| `src/{measure,predict,quality}/domain/X.py`, `…/adapters/X.py`, `src/workload/spec/domain/X.py` | `src/<pkg>/X.py`; an adapter with the same name as a pure module → `X_io.py` (`measure.best_case_io`, `pd_debug_io`, `pd_vllm_matrix_io`, `telemetry_io`, `workers_io`) |

Not moved: `report/` **inside a run** (`results/runs/<session>/report/`) is the session report, unchanged.
Sessions already in the HF runs repo keep their old `command.txt` paths; re-running one uses the new paths.
