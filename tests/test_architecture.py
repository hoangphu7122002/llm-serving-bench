"""Architecture rules, enforced (docs/reference/structure.md §2).

    shared/types.py        pure shared types: imports nothing first-party
    pure   (PURE below)            stdlib, shared.types, other pure modules, yaml parsing —
                                   no I/O module (IO below), no shared I/O (config, hf),
                                   no I/O libraries, no cli
    I/O    (IO below)              may import pure modules + shared, any library — not cli
    cli/                               the entrypoints (one per make command) wire everything
    ops/                               GPU-vendor scripts (lightning, modal, dynamo, serve deploy): may import
                                       anything; nothing else imports ops (science never depends on a vendor)
    serve/                             the serving endpoint (own layers: tests/serve/test_architecture.py);
                                       science packages and cli never import serve; serve never imports cli

The second test proves the checker still REJECTS violations, so a broken rule can't pass silently.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
FIRST_PARTY = {
    "shared", "cli", "workload", "predict", "measure", "quality", "report", "gateway", "ops", "serve"
}  # fmt: skip
# the benchmark: never depends on the serving endpoint (serve may only be imported by itself and ops)
SCIENCE = {"workload", "predict", "measure", "quality", "report", "gateway", "shared", "cli"}
SHARED_IO = {"shared.config", "shared.hf"}
# Flat packages (law-rag style): one concept per module; these tables say which side each module is on.
PURE = {
    "gateway.policies",
    "gateway.vllm_pd",
    "measure.best_case",
    "measure.embed",
    "measure.little",
    "measure.metrics",
    "measure.box_guard",
    "measure.noise",
    "measure.paired",
    "measure.prom",
    "measure.pd_debug",
    "measure.pd_vllm_matrix",
    "measure.side_channel",
    "measure.repeats",
    "measure.search",
    "measure.telemetry",
    "measure.users",
    "measure.vlm",
    "measure.winner",
    "measure.workers",
    "predict.calibration",
    "predict.capacity",
    "predict.engine_sim",
    "predict.hardware",
    "predict.kv_reuse",
    "predict.kv_stream",
    "predict.model_spec",
    "quality.compare",
    "quality.gsm8k",
    "quality.load_checks",
    "quality.score",
    "quality.tasks",
    "report.tables",
    "workload.analysis.s1_lengths",
    "workload.analysis.s2_classes",
    "workload.analysis.s3_prefill_decode",
    "workload.analysis.s4_arrivals",
    "workload.analysis.s5_sessions",
    "workload.analysis.s6_think_time",
    "workload.analysis.s7_export_spec",
    "workload.corpus.split",
    "workload.spec.prompts",
    "workload.spec.sampler",
    "workload.spec.spec",
    "workload.traces.schema",
}
IO = {
    "gateway.proxy",
    "gateway.vllm_pd_proxy",
    "measure.best_case_io",
    "measure.client",
    "measure.closed_loop",
    "measure.engine",
    "measure.gpu",
    "measure.lag",
    "measure.pd_debug_io",
    "measure.pd_vllm_matrix_io",
    "measure.prom_io",
    "measure.record",
    "measure.replicas",
    "measure.side_channel_io",
    "measure.sidecar",
    "measure.box_guard_io",
    "measure.telemetry_io",
    "measure.workers_io",
    "predict.loaders",
    "quality.gsm8k_data",
    "quality.logprobs",
    "quality.pack",
    "report.page",
    "workload.analysis.s1_lengths_io",
    "workload.analysis.s2_classes_io",
    "workload.analysis.s3_prefill_decode_io",
    "workload.analysis.s4_arrivals_io",
    "workload.analysis.s5_sessions_io",
    "workload.analysis.s6_think_time_io",
    "workload.analysis.s7_export_spec_io",
    "workload.corpus.build",
    "workload.spec.tokenizer",
    "workload.traces.download",
}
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
    module = rel_path.removesuffix(".py").replace("/", ".")
    is_domain = module in PURE
    out = []
    for mod in imported_modules(source):
        top = mod.split(".")[0]
        if rel_path == "shared/types.py" and top in FIRST_PARTY:
            out.append(f"{rel_path}: shared types must not import {mod}")
        if top == "ops" and parts[0] != "ops":
            out.append(f"{rel_path}: science must not import the vendor layer {mod}")
        if top == "serve" and parts[0] in SCIENCE:
            out.append(f"{rel_path}: the benchmark must not import the serving endpoint {mod}")
        if top == "cli" and parts[0] != "cli":
            out.append(f"{rel_path}: only cli/ may import the entrypoint {mod}")
        if is_domain:
            if top in IO_LIBS:
                out.append(f"{rel_path}: pure module must not import I/O library {mod}")
            if mod in SHARED_IO or mod in IO:
                out.append(f"{rel_path}: pure module must not import {mod}")
    return out


def test_source_tree_follows_the_dependency_rules():
    found = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        found += violations(path.read_text(), rel)
    assert found == []


def test_the_checker_rejects_violations():
    assert violations("import httpx\n", "measure/metrics.py")
    assert violations("import polars\n", "workload/traces/schema.py")
    assert violations("from measure.client import stream_chat\n", "measure/metrics.py")
    assert violations("from workload.spec.tokenizer import load_tokenizer\n", "workload/traces/schema.py")
    assert violations("from shared.config import read_yaml\n", "workload/spec/sampler.py")
    assert violations("from predict.capacity import prefill_s\n", "shared/types.py")
    assert violations("from cli.run import ROOT\n", "measure/client.py")
    assert violations("from ops.modal import accounts\n", "measure/client.py")
    assert violations("from serve.core.slo.tier import TIERS\n", "measure/metrics.py")
    assert violations("from serve.apps.gateway.app import GatewayHttp\n", "gateway/adapters.py")
    assert violations("import serve.core.errors\n", "cli/run.py")
    assert violations("from cli.run import ROOT\n", "serve/apps/gateway/entrypoint.py")
    assert violations("from ops.modal import accounts\n", "serve/adapters/modal_scaler.py")
    assert not violations("import asyncio\nfrom shared.types import SLO\nimport yaml\n", "measure/metrics.py")
    assert not violations("import httpx\nfrom measure.metrics import ttft\n", "measure/client.py")
    assert not violations(
        "import polars\nfrom workload.traces.schema import COLUMNS\n", "workload/traces/download.py"
    )
    assert not violations("from cli.run import ROOT\n", "cli/probe.py")
    assert not violations("from serve.core.errors import UpstreamError\n", "serve/adapters/http_upstream.py")
    assert not violations("from serve.core.slo.tier import TIERS\n", "ops/serve/aws/build.py")


def test_every_module_is_on_one_side():
    """Every science module is listed in PURE or IO: its rule is a choice, not an accident."""
    skip = {"cli", "shared", "ops", "serve"}
    missing = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC)
        mod = rel.with_suffix("").as_posix().replace("/", ".")
        if rel.parts[0] not in skip and path.stem != "__init__" and mod not in PURE | IO:
            missing.append(mod)
    assert missing == []
