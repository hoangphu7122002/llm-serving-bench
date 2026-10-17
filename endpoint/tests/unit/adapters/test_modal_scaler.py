"""ModalScaler against a fake `modal` module: the SDK is never imported."""

import asyncio
from types import SimpleNamespace

from adapters.modal_scaler import ModalScaler


class FakeFunction:
    def __init__(self, calls, key):
        self.calls, self.key = calls, key

    def update_autoscaler(self, **kw):
        self.calls.append((self.key, kw))

    def get_current_stats(self):
        return SimpleNamespace(num_total_runners=3)


def fake_modal(calls):
    return SimpleNamespace(Function=SimpleNamespace(from_name=lambda app, fn: FakeFunction(calls, (app, fn))))


def test_set_replicas_writes_min_containers_of_the_pool_function():
    calls = []
    s = ModalScaler({"llm-short": ("llm-app", "serve")}, modal_module=fake_modal(calls))
    asyncio.run(s.set_replicas("llm-short", 2))
    assert calls == [(("llm-app", "serve"), {"min_containers": 2})]


def test_ready_replicas_reads_runner_count():
    s = ModalScaler({"p": ("a", "f")}, modal_module=fake_modal([]))
    assert asyncio.run(s.ready_replicas("p")) == 3
