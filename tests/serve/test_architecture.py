"""Layer rules, enforced (docs/structure.md). The second group proves the checker still REJECTS violations.

core      standard library + core only: no web framework, no vendor SDK, no adapters, no apps
adapters  core + any library; the vendor SDKs (modal, boto3, redis, ...) are imported ONLY here
apps      core + adapters + any library except the vendor SDKs (composition roots, HTTP faces)
"""

import ast
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
VENDOR_SDKS = {"modal", "boto3", "botocore", "redis", "litellm", "prometheus_client", "opentelemetry"}
FIRST_PARTY = {"core", "adapters", "apps"}
STDLIB = set(sys.stdlib_module_names)


def imported_roots(source: str) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def violations(source: str, rel_path: str) -> list[str]:
    layer = rel_path.split("/")[0]
    out = []
    for root in sorted(imported_roots(source)):
        if layer == "core" and root not in STDLIB | {"core"}:
            out.append(f"{rel_path}: core imports {root} (standard library and core only)")
        if layer == "adapters" and root == "apps":
            out.append(f"{rel_path}: adapters must not import apps")
        if layer == "apps" and root in VENDOR_SDKS:
            out.append(f"{rel_path}: apps must not import the vendor SDK {root}: put it in an adapter")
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
    assert violations("from adapters.memory import keys", "core/x.py")


def test_checker_rejects_a_vendor_sdk_outside_adapters():
    assert violations("import modal", "apps/gateway/x.py")
    assert violations("import boto3", "apps/x.py")
    assert not violations("import modal", "adapters/modal_scaler.py")


def test_checker_rejects_adapters_importing_apps_and_allows_the_good_cases():
    assert violations("from apps.gateway import app", "adapters/x.py")
    assert not violations("import asyncio\nfrom core.ports import Clock", "core/x.py")
    assert not violations("import httpx\nfrom core.errors import UpstreamError", "adapters/http_upstream.py")
