"""Push / pull the project's derived data to a public Hugging Face dataset repo.

    uv run python scripts/data_hub.py push --tag v2     # data/corpus + data/traces → HF, tagged
    uv run python scripts/data_hub.py pull --tag v2     # HF → data/  (GPU machines, other laptops)
    uv run python scripts/data_hub.py push-run --session results/session4/<id>        # run outputs → HF
    uv run python scripts/data_hub.py pull-run --session session4/<id> --dest results [--include "report/*"]

Input data lives in llm-serving-bench-data (tagged). From GPU session #4 on, every heavy run output (answers,
canary, server logs, level parquets, quality raw files) lives in ONE public dataset repo,
llm-serving-bench-runs, under the same path as in results/ (results/session4/<id> → session4/<id>/…). Git
keeps only light files plus <session>/HF.txt = "hf://datasets/<repo>/<path> @ <commit sha>". The runs repo's
README.md is an index: one line per pushed session (path, date, git commit of the code that produced it).

One fixed snapshot means every platform (Lightning, Vast.ai, RunPod) builds the same prompts.
Record the tag in each run's metadata. Pull needs no token; push needs HF_TOKEN (write) in .env or the
environment. The token is never printed.
The repo is public (private storage is over quota); each file keeps its source license (see the card).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import EntryNotFoundError

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OWNER = "hoangphu7122002ai"
RUNS_REPO = f"{OWNER}/llm-serving-bench-runs"
POINTER = "HF.txt"
INDEX_HEADER = """---
license: cc-by-4.0
---
# llm-serving-bench runs

Heavy outputs of the GPU sessions of https://github.com/hoangphu7122002/llm-serving-bench (answers, canary,
server logs, per-level parquets, quality-pack raw files). Paths mirror `results/` in the repo; the git repo
keeps the reports and an `HF.txt` pointer. Pull one session:
`uv run python scripts/data_hub.py pull-run --session session4/<id> --dest results`.

## Sessions

"""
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
built by `make corpus` (sources, versions and licenses: `src/workload/README.md`).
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


# ── run outputs (session folders) ────────────────────────────────────────────────────────────────────────


def run_path(session: str | Path) -> str:
    """Session folder → path in the runs repo (<session>/<id>): results/session4/x → session4/x.

    An absolute folder outside results/ (e.g. /results/session4/x in a Modal container) keeps its last two
    parts."""
    p = Path(session)
    if p.is_absolute():
        try:
            parts = list(p.resolve().relative_to(RESULTS_DIR.resolve()).parts)
        except ValueError:
            parts = list(p.parts[-2:])
    else:
        parts = [x for x in p.as_posix().split("/") if x not in ("", ".")]
        if parts and parts[0] == "results":
            parts = parts[1:]
    if len(parts) < 2 or ".." in parts:
        raise SystemExit(f"expected results/<session>/<id> (or <session>/<id>), got {session}")
    return "/".join(parts)


def pointer(repo: str, path: str, sha: str) -> str:
    return f"hf://datasets/{repo}/{path} @ {sha}\n"


def session_meta(session_dir: Path) -> dict:
    """{date, git_commit} from the session's metadata.json (its own, else the first one of its runs)."""
    files = [session_dir / "metadata.json", *sorted(session_dir.rglob("metadata.json"))]
    for f in files:
        if f.exists():
            meta = json.loads(f.read_text())
            return {"date": str(meta.get("started_at", ""))[:10], "git_commit": meta.get("git_commit", "")}
    return {"date": "", "git_commit": ""}


def index_line(path: str, date: str, git_commit: str, repo: str = RUNS_REPO) -> str:
    commit = git_commit[:12] if git_commit else "—"
    return f"- [`{path}`](https://huggingface.co/datasets/{repo}/tree/main/{path}) · {date or '—'} · {commit}"


def update_index(readme: str, line: str, path: str) -> str:
    """README with one line per session: replace this session's line (re-push) or add it, sorted."""
    head, sep, body = readme.partition("## Sessions\n")
    if not sep:  # new repo (or a README without the section): start from the standard header
        head, body = INDEX_HEADER.partition("## Sessions\n")[0], ""
    marker = f"[`{path}`]"
    lines = [x for x in body.splitlines() if x.startswith("- ") and marker not in x]
    return head + "## Sessions\n\n" + "\n".join(sorted([*lines, line])) + "\n"


def push_run(session: Path, repo: str = RUNS_REPO) -> str:
    """Upload the whole session folder to <repo>/<path>, update the index, write <session>/HF.txt."""
    session = session.resolve()
    if not session.is_dir():
        raise SystemExit(f"no such session folder: {session}")
    path = run_path(session)
    api = HfApi(token=_token())
    api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(session),
        path_in_repo=path,
        repo_id=repo,
        repo_type="dataset",
        commit_message=f"{path}",
        ignore_patterns=[POINTER, "**/__pycache__/**", "**/.DS_Store"],
    )
    sha = info.oid
    try:
        readme = Path(api.hf_hub_download(repo, "README.md", repo_type="dataset")).read_text()
    except EntryNotFoundError:
        readme = ""
    meta = session_meta(session)
    line = index_line(path, meta["date"] or time.strftime("%Y-%m-%d"), meta["git_commit"], repo)
    api.upload_file(
        path_or_fileobj=update_index(readme, line, path).encode(),
        path_in_repo="README.md",
        repo_id=repo,
        repo_type="dataset",
        commit_message=f"index: {path}",
    )
    (session / POINTER).write_text(pointer(repo, path, sha))
    print(f"pushed {session} → https://huggingface.co/datasets/{repo}/tree/main/{path} @ {sha[:12]}")
    return sha


def pull_run(session: str, dest: Path, include: list[str] | None = None, repo: str = RUNS_REPO) -> Path:
    """Download <repo>/<path> (only files matching --include globs, relative to the session) → dest/<path>."""
    path = run_path(session)
    patterns = [f"{path}/{g}" for g in include] if include else [f"{path}/**"]
    snapshot_download(
        repo, repo_type="dataset", local_dir=dest, token=_token(required=False), allow_patterns=patterns
    )
    print(f"pulled {repo}/{path} ({patterns}) → {dest / path}")
    return dest / path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["push", "pull", "push-run", "pull-run"])
    ap.add_argument("--tag", help="data version, e.g. v2 (push / pull)")
    ap.add_argument("--session", help="push-run: results/session4/<id> · pull-run: session4/<id>")
    ap.add_argument("--repo", default=RUNS_REPO, help="runs repo (push-run / pull-run)")
    ap.add_argument("--dest", type=Path, default=RESULTS_DIR, help="pull-run: files land at <dest>/<session>")
    ap.add_argument("--include", nargs="*", help='pull-run: globs in the session, e.g. "report/*"')
    a = ap.parse_args()
    if a.action in ("push", "pull"):
        if not a.tag:
            ap.error("--tag is required for push / pull")
        push(a.tag) if a.action == "push" else pull(a.tag)
    else:
        if not a.session:
            ap.error("--session is required for push-run / pull-run")
        if a.action == "push-run":
            push_run(Path(a.session), a.repo)
        else:
            pull_run(a.session, a.dest, a.include, a.repo)
