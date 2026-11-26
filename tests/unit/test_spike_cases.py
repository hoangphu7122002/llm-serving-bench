"""The spike's case table is wired correctly (cheap guard against config typos that cost GPU minutes)."""

import importlib.util
from pathlib import Path

SPIKE = Path(__file__).parents[2] / "scripts" / "ops" / "spike.py"
spec = importlib.util.spec_from_file_location("spike", SPIKE)
spike = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spike)


def test_every_case_env_belongs_to_a_known_case():
    assert set(spike.CASE_ENV) <= set(spike.CASES)


def test_case_env_reaches_the_engine_process(tmp_path, monkeypatch):
    seen = {}

    class Recorder:
        def __init__(self, *a, env=None, **kw):
            seen["env"] = env or {}

        def __enter__(self):
            raise spike.EngineError("stop here")  # like a real engine failing to start

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(spike, "Engine", Recorder)
    monkeypatch.setitem(
        spike.CASES, "eagle3-4b", (tmp_path, *spike.CASES["eagle3-4b"][1:])
    )  # model dir exists
    spike.run_case("eagle3-4b", tmp_path, python="python")
    assert seen["env"].get("SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN") == "1"


def test_every_check_named_by_a_case_is_implemented():
    import asyncio

    for _, _, _, checks in spike.CASES.values():
        for c in checks:
            try:
                asyncio.run(spike.check(c, http=None, extra={}))
            except ValueError as e:
                raise AssertionError(f"check {c!r} is not implemented") from e
            except Exception:
                pass  # any other error is fine: it got past the dispatch (no server here)
