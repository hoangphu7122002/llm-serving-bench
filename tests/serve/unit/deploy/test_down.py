import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[4] / "src" / "ops" / "serve" / "modal" / "down.py"
spec = importlib.util.spec_from_file_location("down", SCRIPT)
down = importlib.util.module_from_spec(spec)
spec.loader.exec_module(down)


def app(app_id, name, state):
    return {"app_id": app_id, "description": name, "state": state}


def test_only_live_endpoint_apps_are_stopped():
    apps = [
        app("ap-1", "llmep-llm-short", "deployed"),
        app("ap-2", "llmep-embed", "ephemeral"),
        app("ap-3", "llmep-llm-long", "stopped"),
        app("ap-4", "bench-runner", "deployed"),  # another project: never touched
    ]
    assert down.apps_to_stop(apps) == ["ap-1", "ap-2"]


def test_nothing_to_stop():
    assert down.apps_to_stop([]) == []
