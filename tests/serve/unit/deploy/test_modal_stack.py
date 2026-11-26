import importlib.util
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).parents[4] / "scripts" / "serve" / "modal_stack.py"
spec = importlib.util.spec_from_file_location("modal_stack", SCRIPT)
stack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stack)

ENV = {
    "MODAL_POOL_URL": "https://acme--serve.modal.run",
    "MODAL_PROXY_KEY": "wk-1",
    "MODAL_PROXY_SECRET": "ws-2",
}


def test_templates_render_to_valid_yaml_with_the_values(tmp_path):
    paths = stack.render_all(ENV, tmp_path)
    by_name = {p.name: yaml.safe_load(p.read_text()) for p in paths}
    gw = by_name["gateway.yaml"]
    assert gw["pools"]["llm-short"]["url"] == "https://acme--serve.modal.run"
    assert gw["upstream_headers"] == {"Modal-Key": "wk-1", "Modal-Secret": "ws-2"}
    assert by_name["scaler.yaml"]["platform"] == "modal"
    assert by_name["scaler.yaml"]["pools"]["llm-short"]["target"] == "llmep-llm-short/serve"
    assert (tmp_path / "gateway.yaml").stat().st_mode & 0o077 == 0  # holds the secret


def test_missing_variable_fails_at_render():
    with pytest.raises(SystemExit, match="MODAL_PROXY_KEY"):
        stack.render("k: ${MODAL_PROXY_KEY}", {})


def test_rendered_configs_pass_the_apps_own_loaders(tmp_path):
    from serve.apps.common.batch_config import BatchConfig
    from serve.apps.gateway.config import GatewayConfig
    from serve.apps.scaler.config import ScalerConfig

    paths = {p.name: yaml.safe_load(p.read_text()) for p in stack.render_all(ENV, tmp_path)}
    GatewayConfig.from_dict(paths["gateway.yaml"])
    ScalerConfig.from_dict(paths["scaler.yaml"])
    BatchConfig.from_dict(paths["batch.yaml"], need="worker")
