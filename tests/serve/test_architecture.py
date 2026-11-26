"""Layer rules of src/serve, enforced (docs/serve/structure.md). The second group proves the checker still
REJECTS violations. Paths are relative to src/serve; imports are absolute (`serve.core`, `serve.apps`, ...).

core      standard library + serve.core only: no web framework, no vendor SDK, no adapters, no apps
adapters  serve.core + any library; the vendor SDKs (modal, boto3, redis, ...) are imported ONLY here
apps      serve.core + serve.adapters + any library except the vendor SDKs (composition roots, HTTP faces)
"""

import ast
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "serve"
VENDOR_SDKS = {"modal", "boto3", "botocore", "redis", "litellm", "prometheus_client", "opentelemetry"}
FIRST_PARTY = {"core", "adapters", "apps"}
STDLIB = set(sys.stdlib_module_names)


def _root(module: str) -> str:
    """`serve.core.x` -> `serve.core` (the layer); anything else -> its top-level name."""
    parts = module.split(".")
    return ".".join(parts[:2]) if parts[0] == "serve" else parts[0]


def imported_roots(source: str) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots |= {_root(a.name) for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(_root(node.module))
    return roots


def violations(source: str, rel_path: str) -> list[str]:
    layer = rel_path.split("/")[0]
    out = []
    for root in sorted(imported_roots(source)):
        if layer == "core" and root not in STDLIB | {"serve.core"}:
            out.append(f"{rel_path}: core imports {root} (standard library and serve.core only)")
        if layer == "adapters" and root == "serve.apps":
            out.append(f"{rel_path}: adapters must not import apps")
        if layer == "apps" and root in VENDOR_SDKS:
            out.append(f"{rel_path}: apps must not import the vendor SDK {root}: put it in an adapter")
        if layer in FIRST_PARTY and root in FIRST_PARTY:
            out.append(f"{rel_path}: import {root} as serve.{root} (one absolute name for each module)")
    return out


def test_the_tree_obeys_the_layer_rules():
    bad = []
    for path in sorted(SRC.rglob("*.py")):
        bad += violations(path.read_text(), path.relative_to(SRC).as_posix())
    assert not bad, "\n".join(bad)


def test_every_folder_of_core_is_a_package():
    missing = [
        d.as_posix()
        for d in SRC.rglob("*")
        if d.is_dir() and d.name != "__pycache__" and not (d / "__init__.py").exists()
    ]
    assert not missing, missing


def test_checker_rejects_a_framework_or_vendor_in_core():
    assert violations("import fastapi", "core/x.py")
    assert violations("import modal", "core/x.py")
    assert violations("from serve.adapters.memory import keys", "core/x.py")


def test_checker_rejects_a_vendor_sdk_outside_adapters():
    assert violations("import modal", "apps/gateway/x.py")
    assert violations("import boto3", "apps/x.py")
    assert not violations("import modal", "adapters/modal_scaler.py")


def test_checker_rejects_the_old_top_level_names():
    assert violations("from core.ports import Clock", "core/x.py")
    assert violations("from core.errors import UpstreamError", "adapters/x.py")
    assert violations("from adapters.memory import keys", "apps/x.py")


def test_checker_rejects_adapters_importing_apps_and_allows_the_good_cases():
    assert violations("from serve.apps.gateway import app", "adapters/x.py")
    assert not violations("import asyncio\nfrom serve.core.ports import Clock", "core/x.py")
    assert not violations(
        "import httpx\nfrom serve.core.errors import UpstreamError", "adapters/http_upstream.py"
    )
