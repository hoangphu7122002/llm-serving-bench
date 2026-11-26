"""ModalScaler against a fake `modal` module: the SDK is never imported."""

import asyncio
from types import SimpleNamespace

from serve.adapters.modal_scaler import ModalScaler


class FakeServer:
    def __init__(self, calls, key, containers):
        self.calls, self.key, self.containers = calls, key, containers

    def update_autoscaler(self, **kw):
        self.calls.append((self.key, kw))

    def _experimental_list_containers(self):
        return [object()] * self.containers


def fake_modal(calls, containers=3):
    return SimpleNamespace(
        Server=SimpleNamespace(from_name=lambda app, name: FakeServer(calls, (app, name), containers))
    )


def test_set_replicas_writes_min_containers_of_the_pool_server():
    calls = []
    s = ModalScaler({"llm-short": ("llm-app", "serve")}, modal_module=fake_modal(calls))
    asyncio.run(s.set_replicas("llm-short", 2))
    assert calls == [(("llm-app", "serve"), {"min_containers": 2})]


def test_ready_replicas_counts_containers_registered_to_serve():
    s = ModalScaler({"p": ("a", "f")}, modal_module=fake_modal([], containers=3))
    assert asyncio.run(s.ready_replicas("p")) == 3
    s = ModalScaler({"p": ("a", "f")}, modal_module=fake_modal([], containers=0))
    assert asyncio.run(s.ready_replicas("p")) == 0
