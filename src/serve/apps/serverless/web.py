"""The two HTTP apps as ASGI factories, for a Lambda that serves HTTP (Function URL, response streaming).

The AWS Lambda Web Adapter runs the server inside the function and turns invocations into requests:
    gateway    python -m uvicorn --factory serve.apps.serverless.web:gateway --port 8080
    batch API  python -m uvicorn --factory serve.apps.serverless.web:batch_api --port 8080
`LLMEP_CONFIG` names the YAML file packaged with the function (same files as the Compose stack).
"""

from __future__ import annotations

import os

from serve.apps.batch_api.entrypoint import build as build_batch_api
from serve.apps.common.batch_config import BatchConfig
from serve.apps.gateway.config import GatewayConfig
from serve.apps.gateway.entrypoint import build as build_gateway


def gateway():
    return build_gateway(GatewayConfig.from_file(os.environ["LLMEP_CONFIG"])).build()


def batch_api():
    return build_batch_api(BatchConfig.from_file(os.environ["LLMEP_CONFIG"], need="api")).build()
