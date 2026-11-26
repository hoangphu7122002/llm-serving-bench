#!/bin/sh
# Started by the AWS Lambda Web Adapter (handler = run-gateway.sh): the gateway under uvicorn, config from the
# config layer. The code is at /var/task, the dependency layer at /opt/python.
export PYTHONPATH=/var/task:/opt/python
exec python3 -m uvicorn --factory serve.apps.serverless.web:gateway --host 0.0.0.0 --port 8080
