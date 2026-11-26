"""Architecture rules, enforced (docs/reference/structure.md §2).

    shared/types.py        pure shared types: imports nothing first-party
    domain  (domain.py or */domain/)   pure: stdlib, shared.types, other domains, yaml parsing —
                                       no adapters, no shared I/O (config, hf), no I/O libraries, no cli
    adapters                           may import domain + shared, any library — not cli
    cli/                               the entrypoints (one per make command) wire everything
    ops/                               GPU-vendor scripts (lightning, modal, dynamo): may import anything;
                                       nothing else may import ops (science never depends on a vendor)

The second test proves the checker still REJECTS violations, so a broken rule can't pass silently.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
FIRST_PARTY = {"shared", "cli", "workload", "predict", "measure", "quality", "report", "gateway", "ops"}
SHARED_IO = {"shared.config", "shared.hf"}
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
    is_domain = "domain" in parts[:-1] or parts[-1] == "domain.py"
    out = []
    for mod in imported_modules(source):
        top = mod.split(".")[0]
        if rel_path == "shared/types.py" and top in FIRST_PARTY:
            out.append(f"{rel_path}: shared types must not import {mod}")
        if top == "ops" and parts[0] != "ops":
            out.append(f"{rel_path}: science must not import the vendor layer {mod}")
        if top == "cli" and parts[0] != "cli":
            out.append(f"{rel_path}: only cli/ may import the entrypoint {mod}")
        if is_domain:
            if top in IO_LIBS:
                out.append(f"{rel_path}: domain must not import I/O library {mod}")
            if mod in SHARED_IO or mod.endswith(".adapters") or ".adapters." in mod:
                out.append(f"{rel_path}: domain must not import {mod}")
    return out


def test_source_tree_follows_the_dependency_rules():
    found = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        found += violations(path.read_text(), rel)
    assert found == []


def test_the_checker_rejects_violations():
    assert violations("import httpx\n", "measure/domain/x.py")
    assert violations("import polars\n", "workload/traces/domain.py")
    assert violations("from measure.adapters.client import stream_chat\n", "measure/domain/x.py")
    assert violations("from workload.spec.adapters import load_tokenizer\n", "workload/traces/domain.py")
    assert violations("from shared.config import read_yaml\n", "workload/spec/domain/x.py")
    assert violations("from predict.domain.capacity import prefill_s\n", "shared/types.py")
    assert violations("from cli.run import ROOT\n", "measure/adapters/x.py")
    assert violations("from ops.modal import accounts\n", "measure/adapters/x.py")
    assert not violations(
        "import asyncio\nfrom shared.types import SLO\nimport yaml\n", "measure/domain/x.py"
    )
    assert not violations("import httpx\nfrom measure.domain.metrics import ttft\n", "measure/adapters/x.py")
    assert not violations(
        "import polars\nfrom workload.traces.domain import COLUMNS\n", "workload/traces/adapters.py"
    )
    assert not violations("from cli.run import ROOT\n", "cli/probe.py")
