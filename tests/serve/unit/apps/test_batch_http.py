"""The Batch API over HTTP (OpenAI-style) with a worker loop behind it, and the gateway client."""

import asyncio
import json

import httpx
import pytest
from fake_gateway import FakeGateway

from serve.adapters.http_gateway_client import HttpGatewayClient
from serve.adapters.memory.batches import InMemoryBatchStore
from serve.adapters.memory.blobs import InMemoryBlobStore
from serve.adapters.memory.tasks import InMemoryTaskQueue
from serve.adapters.system_clock import SystemClock
from serve.apps.batch_api.entrypoint import build as build_api
from serve.apps.batch_worker.entrypoint import build as build_worker
from serve.apps.common.batch_config import BatchConfig, ConfigError

RAW = {
    "state": {"backend": "memory"},
    "tasks": {"backend": "memory"},
    "blobs": {"backend": "memory"},
    "keys": {"sk-sales": {"department": "sales"}, "sk-ops": {"department": "ops"}},
    "worker": {"gateway_url": "http://gw", "department_keys": {"sales": "sk-sales"}, "poll_interval_s": 0.01},
}
LINE = json.dumps(
    {"custom_id": "r1", "method": "POST", "url": "/v1/embeddings", "body": {"model": "e", "input": "hi"}}
)
H = {"Authorization": "Bearer sk-sales"}


def test_openai_style_flow_upload_create_poll_download():
    store, blobs, tasks = InMemoryBatchStore(SystemClock()), InMemoryBlobStore(), InMemoryTaskQueue()
    api = build_api(BatchConfig.from_dict(RAW, "api"), store, tasks, blobs).build()
    loop = build_worker(BatchConfig.from_dict(RAW, "worker"), store, tasks, blobs, FakeGateway())

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://t") as c:
            assert (await c.post("/v1/files", files={"file": ("in.jsonl", LINE.encode())})).status_code == 401
            f = (
                await c.post(
                    "/v1/files",
                    headers=H,
                    files={"file": ("in.jsonl", LINE.encode())},
                    data={"purpose": "batch"},
                )
            ).json()
            r = await c.post(
                "/v1/batches",
                headers=H,
                json={"input_file_id": f["id"], "endpoint": "/v1/embeddings", "completion_window": "24h"},
            )
            b = r.json()
            assert r.status_code == 200 and b["status"] == "in_progress" and b["request_counts"]["total"] == 1
            await loop.worker.run_once()
            b = (await c.get(f"/v1/batches/{b['id']}", headers=H)).json()
            out = await c.get(f"/v1/files/{b['output_file_id']}/content", headers=H)
            other = await c.get(f"/v1/batches/{b['id']}", headers={"Authorization": "Bearer sk-ops"})
            bad = await c.post("/v1/batches", headers=H, json={"endpoint": "/v1/embeddings"})
            return b, out, other.status_code, bad.status_code

    b, out, other, bad = asyncio.run(go())
    assert b["status"] == "completed" and b["request_counts"] == {"total": 1, "completed": 1, "failed": 0}
    assert json.loads(out.text.strip())["custom_id"] == "r1"
    assert (other, bad) == (404, 400)


def test_worker_config_needs_a_gateway_and_keys():
    with pytest.raises(ConfigError, match="gateway_url"):
        BatchConfig.from_dict({k: v for k, v in RAW.items() if k != "worker"}, "worker")
    with pytest.raises(ConfigError, match="keys"):
        BatchConfig.from_dict({k: v for k, v in RAW.items() if k != "keys"}, "api")
    with pytest.raises(ConfigError, match="redis_url"):
        BatchConfig.from_dict({**RAW, "state": {"backend": "redis"}}, "api")
    with pytest.raises(ConfigError, match="bucket"):
        BatchConfig.from_dict({**RAW, "blobs": {"backend": "s3"}}, "api")


def test_example_config_loads_for_both_apps():
    assert BatchConfig.from_file("configs/serve/batch.example.yaml", "api").keys
    assert BatchConfig.from_file("configs/serve/batch.example.yaml", "worker").gateway_url


def test_gateway_client_sends_department_key_and_batch_priority_and_maps_failures():
    seen = {}

    def handler(request):
        seen["h"] = dict(request.headers)
        return httpx.Response(200, content=b"{}")

    async def go():
        c = HttpGatewayClient(
            "http://gw/",
            {"sales": "sk-sales"},
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        ok = await c.call("sales", "/v1/embeddings", {"model": "e"})
        no_key = await c.call("ops", "/v1/embeddings", {})
        dead = HttpGatewayClient(
            "http://gw",
            {"sales": "k"},
            client=httpx.AsyncClient(
                transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("down")))
            ),
        )
        return ok, no_key, await dead.call("sales", "/x", {})

    ok, no_key, dead = asyncio.run(go())
    assert (
        ok[0] == 200
        and seen["h"]["x-priority"] == "batch"
        and seen["h"]["authorization"] == "Bearer sk-sales"
    )
    assert no_key[0] == 401 and dead[0] is None  # None = transport trouble: the worker retries it


def test_dynamo_batch_state_needs_a_table_and_builds_the_store():
    from serve.apps.common.batch_config import BatchConfig, ConfigError
    from serve.apps.common.batch_wiring import build_store

    raw = {
        "state": {"backend": "dynamo"},
        "tasks": {"backend": "memory"},
        "blobs": {"backend": "memory"},
        "keys": {"sk-test": {"department": "sales"}},
    }
    with pytest.raises(ConfigError, match="state.table"):
        BatchConfig.from_dict(raw, "api")
    raw["state"] = {"backend": "dynamo", "table": "llmep-batches", "region_name": "ap-southeast-1"}
    cfg = BatchConfig.from_dict(raw, "api")
    assert cfg.dynamo == {"table": "llmep-batches", "region_name": "ap-southeast-1"}
    assert type(build_store(cfg, clock=None)).__name__ == "DynamoBatchStore"
