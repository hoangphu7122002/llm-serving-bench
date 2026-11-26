"""The Lambda entry points: worker (SQS event), sweeper, scaler loop, parameter-store secrets, web."""

import asyncio

import boto3
import httpx
import yaml
from batch_env import Env, req
from fake_clock import FakeClock
from fake_gateway import FakeGateway
from moto import mock_aws

from serve.adapters.memory.admission import InMemoryAdmission
from serve.adapters.memory.scaler import InMemoryScaler
from serve.adapters.ssm_params import export_to_env
from serve.apps.scaler.config import ScalerConfig
from serve.apps.scaler.entrypoint import build_service
from serve.apps.serverless import scaler as scaler_lambda
from serve.apps.serverless import web
from serve.apps.serverless.worker import process, sweep
from serve.core.batch.lifecycle import BatchStatus
from serve.core.batch.service import TASK_QUEUE
from serve.core.batch.sweeper import BatchSweeper


def sqs_event(messages):
    """What the SQS trigger delivers for tasks the queue handed out."""
    import json

    return {
        "Records": [
            {"messageId": f"m{i}", "receiptHandle": receipt, "body": json.dumps(dict(task))}
            for i, (receipt, task, _) in enumerate(messages)
        ]
    }


def test_the_worker_handles_each_message_with_its_own_receipt_and_finishes_the_batch():
    env = Env()

    async def go():
        batch = await env.submit(req("a"), req("b"))
        event = sqs_event(await env.tasks.receive(TASK_QUEUE, 10))
        result = await process(event, env.worker)
        return result, (await env.store.get(batch.id)).status

    result, status = asyncio.run(go())
    assert result == {"batchItemFailures": []} and status == BatchStatus.COMPLETED
    assert len(env.gateway.calls) == 2


def test_a_message_that_raises_is_reported_failed_and_the_others_still_run():
    env = Env()

    class Flaky(FakeGateway):
        async def call(self, department, path, body):
            if len(self.calls) == 0:
                self.calls.append(1)
                raise RuntimeError("gateway unreachable")
            return await super().call(department, path, body)

    env.worker.gateway = Flaky()

    async def go():
        await env.submit(req("a"), req("b"))
        event = sqs_event(await env.tasks.receive(TASK_QUEUE, 10))
        return await process(event, env.worker), len(event["Records"])

    result, n = asyncio.run(go())
    assert n == 2 and len(result["batchItemFailures"]) == 1


def test_the_sweeper_handler_closes_a_batch_whose_window_ended():
    env = Env()

    async def go():
        batch = await env.submit(req("a"))
        env.clock.advance(25 * 3600)
        done = await sweep(BatchSweeper(env.store, env.worker.finalizer, env.clock, 300))
        return done, (await env.store.get(batch.id)).status

    done, status = asyncio.run(go())
    assert done["expired"] == 1 and status == BatchStatus.EXPIRED


SCALER_RAW = {
    "platform": "memory",
    "state": {"backend": "memory"},
    "reconcile_interval_s": 10,
    "pools": {"llm": {"min_replicas": 1, "max_replicas": 3, "max_inflight_per_replica": 8}},
}


def test_the_scaler_lambda_looks_every_interval_until_the_window_is_used():
    config = ScalerConfig.from_dict(SCALER_RAW)
    clock = FakeClock(1.0)
    service = build_service(config, InMemoryAdmission(clock), InMemoryScaler())
    slept, t = [], {"now": 0.0}

    async def sleep(s):
        slept.append(s)
        t["now"] += s

    out = asyncio.run(scaler_lambda.run(config, 35, service, sleep, lambda: t["now"]))
    assert out["ticks"] == 4 and slept == [10, 10, 10] and clock.now() == 1.0


@mock_aws
def test_secrets_go_from_parameter_store_to_the_environment_only():
    ssm = boto3.client("ssm", region_name="ap-southeast-1")
    ssm.put_parameter(Name="/llmep/modal-token-id", Value="ak-1", Type="SecureString")
    ssm.put_parameter(Name="/llmep/modal-token-secret", Value="as-2", Type="SecureString")
    environ = {}
    export_to_env(
        {"/llmep/modal-token-id": "MODAL_TOKEN_ID", "/llmep/modal-token-secret": "MODAL_TOKEN_SECRET"},
        client=ssm,
        environ=environ,
    )
    assert environ == {"MODAL_TOKEN_ID": "ak-1", "MODAL_TOKEN_SECRET": "as-2"}


def test_the_web_factories_build_the_apps_from_the_packaged_config(tmp_path, monkeypatch):
    gw = tmp_path / "gateway.yaml"
    gw.write_text(
        yaml.safe_dump(
            {
                "state": {"backend": "memory"},
                "keys": {"sk-test": {"department": "sales"}},
                "routes": {"llm": {"pool_short": "short"}},
                "pools": {"short": {"url": "http://x", "max_in_flight": 1}},
            }
        )
    )
    batch = tmp_path / "batch.yaml"
    batch.write_text(
        yaml.safe_dump(
            {
                "state": {"backend": "memory"},
                "tasks": {"backend": "memory"},
                "blobs": {"backend": "memory"},
                "keys": {"sk-test": {"department": "sales"}},
            }
        )
    )

    async def health(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            return (await c.get("/health")).status_code

    monkeypatch.setenv("LLMEP_CONFIG", str(gw))
    assert asyncio.run(health(web.gateway())) == 200
    monkeypatch.setenv("LLMEP_CONFIG", str(batch))
    assert isinstance(web.batch_api().routes, list)
