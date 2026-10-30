# Length and wait: TTFT by prompt bucket and by pending long prefill (plan 0.1), prefix hit by bucket (plan 0.2)

Recompute: `uv run --with pandas --with pyarrow python scripts/analysis/length_wait.py --runs <dir holding the run dirs> --out results/analysis/report/length-wait.md`

Miss = TTFT above the standard tier limit of the request's class (config/slo.yaml). Only ok requests. Pending = another request with >= 3000 prompt tokens was sent earlier and had no first token yet. Seeds pooled per (run, U). Every row is labelled with its source run.

## Runs that could not be computed

| run | reason |
|---|---|
| 9a | 20261011-1815_session9a_validate-u-chunk256: no per-request level parquet (heavy files live in the HF runs repo; only light level JSON is in git) |
| 9b | 20261011-1815_session9b_validate-u-vllm: no per-request level parquet (heavy files live in the HF runs repo; only light level JSON is in git) |
| 12a | 20261012-0003_session12a_final-l4-sglang: no per-request level parquet (heavy files live in the HF runs repo; only light level JSON is in git) |
| 12b | 20261012-0003_session12b_final-l4-vllm: no per-request level parquet (heavy files live in the HF runs repo; only light level JSON is in git) |
| 24a | 20261014-2347_session24a_one-l4-edge-seeds: no per-request level parquet (heavy files live in the HF runs repo; only light level JSON is in git) |
| 32a | run directory *_session32a_* not found under the runs dir |
| 32b | run directory *_session32b_* not found under the runs dir |
| 33a | run directory *_session33a_* not found under the runs dir |
| 33b | run directory *_session33b_* not found under the runs dir |


## Answer identity (plan 0.3): 32a vs 32b, 33a vs 33b

Recompute: `scripts/analysis/answers_compare.sh <out_dir> <runs_root> (after pulling the answers.parquet files)`

| run | answer files |
|---|---|
| 32a | run directory not found |
| 32b | run directory not found |
| 33a | run directory not found |
| 33b | run directory not found |

Identical/different counts for 32a vs 32b and 33a vs 33b CANNOT be computed from what is stored here: `cli.answers` (called by `scripts/analysis/answers_compare.sh`) reads `U=*.answers.parquet`, which is gitignored. Pull those files from the HF runs repo, then run the script.
