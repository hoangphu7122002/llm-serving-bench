"""Architecture rules, enforced (docs/reference/structure.md §2).

    kernel/        imports nothing first-party
    */domain/      pure: stdlib, kernel, other domains, yaml parsing — no adapters, no infra, no I/O libraries
    */adapters/    may import domain + infra
    entrypoints    (*/__main__.py, bench/run.py) wire everything

The second test proves the checker still REJECTS violations, so a broken rule can't pass silently.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
FIRST_PARTY = {"kernel", "infra", "predict", "workloads", "bench", "quality", "analysis", "gateway"}
IO_LIBS = {
    "httpx",
    "requests",
    "subprocess",
    "socket",
    "urllib",
    "polars",
    "duckdb",
    "matplotlib",
    "tokenizers",
    "huggingface_hub",
    "dotenv",
    "pynvml",
    "sglang",
    "vllm",
}


def imported_modules(source: str) -> set[str]:
    mods = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module)
    return mods


def violations(source: str, rel_path: str) -> list[str]:
    parts = rel_path.split("/")
    out = []
    for mod in imported_modules(source):
        top = mod.split(".")[0]
        if parts[0] == "kernel" and top in FIRST_PARTY - {"kernel"}:
            out.append(f"{rel_path}: kernel must not import {mod}")
        if "domain" in parts[:-1]:
            if top in IO_LIBS:
                out.append(f"{rel_path}: domain must not import I/O library {mod}")
            if top == "infra" or ".adapters" in mod or mod.endswith(("__main__", "bench.run")):
                out.append(f"{rel_path}: domain must not import {mod}")
    return out


def test_source_tree_follows_the_dependency_rules():
    found = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        found += violations(path.read_text(), rel)
    assert found == []


def test_the_checker_rejects_violations():
    assert violations("import httpx\n", "bench/domain/x.py")
    assert violations("from bench.adapters.client import stream_chat\n", "bench/domain/x.py")
    assert violations("from infra.config import read_yaml\n", "workloads/domain/x.py")
    assert violations("from predict.domain.capacity import prefill_s\n", "kernel/x.py")
    assert not violations("import asyncio\nfrom kernel.types import SLO\nimport yaml\n", "bench/domain/x.py")
    assert not violations("import httpx\nfrom bench.domain.metrics import ttft\n", "bench/adapters/x.py")
