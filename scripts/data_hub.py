"""Push / pull the project's derived data to a public Hugging Face dataset repo.

    uv run python scripts/data_hub.py push --tag v2     # data/corpus + data/traces → HF, tagged
    uv run python scripts/data_hub.py pull --tag v2     # HF → data/  (GPU machines, other laptops)

One fixed snapshot means every platform (Lightning, Vast.ai, RunPod) builds the same prompts.
Record the tag in each run's metadata. Pull needs no token; push needs HF_TOKEN (write) in .env or the
environment. The token is never printed.
The repo is public (private storage is over quota); each file keeps its source license (see the card).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OWNER = "hoangphu7122002ai"
REPOS = {  # repo → (private?, files under data/, dataset card)
    f"{OWNER}/llm-serving-bench-data": (
        False,
        [
            "corpus/chat.jsonl",
            "corpus/rag.jsonl",
            "corpus/code.jsonl",
            "corpus/code_instructions.jsonl",
            "traces/requests.parquet",  # from tag v2
        ],
        """---
license: other
---
# llm-serving-bench data

Derived data for the LLM serving capacity study in https://github.com/hoangphu7122002/llm-serving-bench,
built by `src/workloads/corpus.py` (sources, versions and licenses: `src/workloads/README.md`).
Each file keeps the license of its source:

- `corpus/chat.jsonl` — user turns sampled from ShareGPT V3 (anon8231489123/ShareGPT_Vicuna_unfiltered,
  Apache-2.0 on the Hub; conversations with ChatGPT — research use).
- `corpus/rag.jsonl` — English Wikipedia 20231101 articles. CC BY-SA 3.0, attribution: Wikipedia contributors.
- `corpus/code.jsonl` — codeparrot-clean-valid Python files, only MIT / Apache-2.0 / BSD / ISC licensed files.
- `corpus/code_instructions.jsonl` — CodeAlpaca-20k instructions (sahil2801/CodeAlpaca-20k), CC BY 4.0.
- `traces/requests.parquet` (from tag `v2`) — request lengths and arrival times only, no text.
  Schema `ts, source, kind, in_tok, out_tok, session_id, elapsed_s`, built by `workloads/adapters/traces.py`.
  CC BY 4.0:
  - Azure LLM inference trace 2024 (Azure/AzurePublicDataset, conv + code, 1 week). Cite: Stojkovic et al.,
    "DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency", HPCA 2025.
  - BurstGPT v2.0 `BurstGPT_3.csv` (HPMLL/BurstGPT). Cite: Wang et al., "BurstGPT: A Real-world Workload
    Dataset to Optimize LLM Serving Systems".

Versions: `v1` = corpus only · `v2` = v1 corpus unchanged + traces.
""",
    ),
}


def _token(required: bool = True) -> str | None:
    """HF_TOKEN from the environment or .env; only push needs it (the repo is public)."""
    token = os.environ.get("HF_TOKEN") or dotenv_values(ROOT / ".env").get("HF_TOKEN")
    if required and not token:
        raise SystemExit("HF_TOKEN missing (set it in .env or the environment)")
    return token


def push(tag: str) -> None:
    api = HfApi(token=_token())
    for repo, (private, files, card) in REPOS.items():
        api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
        api.upload_file(
            path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset"
        )
        for f in files:
            api.upload_file(
                path_or_fileobj=str(DATA_DIR / f),
                path_in_repo=f,
                repo_id=repo,
                repo_type="dataset",
                commit_message=f"{f} ({tag})",
            )
        api.create_tag(repo, tag=tag, repo_type="dataset", exist_ok=True)
        print(f"pushed {files} → https://huggingface.co/datasets/{repo} (tag {tag}, private={private})")


def pull(tag: str) -> None:
    for repo, (_, files, _) in REPOS.items():
        rev = tag
        snapshot_download(
            repo,
            repo_type="dataset",
            revision=rev,
            local_dir=DATA_DIR,
            token=_token(required=False),
            allow_patterns=files,
        )
        print(f"pulled {repo}@{rev[:12]} → {DATA_DIR}: {files}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--tag", required=True, help="data version, e.g. v1")
    a = ap.parse_args()
    push(a.tag) if a.action == "push" else pull(a.tag)
