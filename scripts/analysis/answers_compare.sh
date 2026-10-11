#!/usr/bin/env bash
# Answer agreement across engines (note 11 §D). cli.answers does not follow symlinks, so copy the answer files
# of each run into <tmp>/<group>/<config>/levels/ and run it once per group (same GPU), reference = first config.
# usage: answers_compare.sh <out_dir> <runs_root>      runs_root holds the run dirs (heavy files, not in git)
set -euo pipefail
OUT=${1:?out dir}; R=${2:?runs root}; T=$(mktemp -d)
mk() { # group config run "levels"
  mkdir -p "$T/$1/$2/levels"
  for u in $4; do cp "$R/$3/validate/levels/U=$u".answers.parquet "$R/$3/validate/levels/U=$u".canary.jsonl "$T/$1/$2/levels/"; done
}
mk l4 sglang-chunk256 20261011-1753_session8a_validate-u-chunk256 "150 225 600 750 900"
mk l4 vllm-triton256 20261011-1753_session8b_validate-u-vllm "150 225 600 750 900"
mk l40s sglang-chunk256 20261011-1815_session9a_validate-u-chunk256 "450 900"
mk l40s vllm-triton256 20261011-1815_session9b_validate-u-vllm "450 900"
mk l40s sglang-default 20261011-1815_session9c_validate-u-chunk256 "450 900"
mkdir -p "$OUT"
for g in l4 l40s; do
  PYTHONPATH=src uv run python -m cli.answers "$T/$g" --reference sglang-chunk256 --out "$OUT/answers-$g.md" > /dev/null
done
rm -rf "$T"
